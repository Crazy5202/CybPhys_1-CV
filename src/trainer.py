import torch
from numpy import inf

import src.loss as module_loss
import src.metric as module_metric
from src.util import MetricTracker, model_info, prepare_device
from src.config import ConfigParser

class Trainer:
    def __init__(self, model: torch.nn.Module, data_loader, config_path: str = "./config.json", log_path: str = "./log_config.json"):
        config = ConfigParser(config_path=config_path, log_path=log_path)

        self.model = model

        self.data_loader = data_loader
        self.valid_data_loader = data_loader.split_validation()
        self.len_epoch = len(self.data_loader)
        self.do_validation = self.valid_data_loader is not None

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        
        self.monitor = cfg_trainer.get('monitor', 'off')

        if self.monitor == 'off':
            self.mnt_mode = 'off'
            self.mnt_best = 0
        else:
            self.mnt_mode, self.mnt_metric = self.monitor.split()
            assert self.mnt_mode in ['min', 'max']

            self.mnt_best = inf if self.mnt_mode == 'min' else -inf
            self.early_stop = cfg_trainer.get('early_stop', inf)
            if self.early_stop <= 0:
                self.early_stop = inf

        self.criterion = getattr(module_loss, config['loss'])

        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        self.optimizer = config.init_obj('optimizer', torch.optim, trainable_params)

        self.lr_scheduler = config.init_obj('lr_scheduler', torch.optim.lr_scheduler, self.optimizer)
        if config['warmup'] == True:
            warmup_scheduler = config.init_obj('warmup_scheduler', torch.optim.lr_scheduler, self.optimizer)
            self.lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, self.lr_scheduler],
                milestones=[config['warmup_scheduler']['args']['total_iters']]
            )

        self.metric_ftns = [getattr(module_metric, met) for met in config['metrics']]
        self.train_metrics = MetricTracker('loss', *[m.__name__ for m in self.metric_ftns])
        if self.do_validation == True:
            self.valid_metrics = MetricTracker('loss', *[m.__name__ for m in self.metric_ftns])

        self.device, device_ids = prepare_device(config['n_gpu'])
        model = model.to(self.device)
        if len(device_ids) > 1:
            model = torch.nn.DataParallel(model, device_ids=device_ids)

        self.logger = config.get_logger()

        self.bf16 = config['bf_16'] if torch.cuda.is_bf16_supported() else False

        self.grad_clip_val = config['grad_clip_val']
        self.grad_accum_steps = config['grad_accum_steps']

    def _train_epoch(self, epoch):
        self.model.train()
        self.train_metrics.reset()

        loader = self.data_loader

        data_iter = iter(loader)

        next_batch = next(data_iter)
        next_batch = [_.to(self.device, non_blocking=True) for _ in next_batch]

        self.optimizer.zero_grad()

        for batch_idx in range(len(loader)):

            (data, target) = next_batch 

            if batch_idx + 1 != len(loader): 

                next_batch = next(data_iter)
                next_batch = [ _.to(self.device, non_blocking=True) for _ in next_batch]
            
            if self.bf16 == True:
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    output = self.model(data)
                    loss = self.criterion(output, target)
                    loss = loss / self.grad_accum_steps
                    loss.backward()
            else:
                output = self.model(data)
                loss = self.criterion(output, target)
                loss = loss / self.grad_accum_steps
                loss.backward()

            if (batch_idx + 1) % self.grad_accum_steps == 0:
                if self.grad_clip_val is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_val)

                self.optimizer.step()
                self.optimizer.zero_grad()

            unscaled_loss = loss.detach().item() * self.grad_accum_steps

            self.train_metrics.update('loss', unscaled_loss)
            for met in self.metric_ftns:
                met_value = met(self.device, output, target)
                self.train_metrics.update(met.__name__, met_value)

            self.logger.debug('Train Epoch: {} {} Loss: {:.6f}'.format(
                epoch,
                self._progress(batch_idx),
                unscaled_loss))

        log = self.train_metrics.result()

        if self.do_validation:
            val_log = self._valid_epoch()
            log.update(**{'val_'+k : v for k, v in val_log.items()})

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return log

    def _valid_epoch(self):
        self.model.eval()
        self.valid_metrics.reset()

        with torch.no_grad():

            loader = self.valid_data_loader

            data_iter = iter(loader)

            next_batch = next(data_iter)
            next_batch = [_.to(self.device, non_blocking=True) for _ in next_batch]

            for batch_idx in range(len(loader)):

                (data, target) = next_batch 

                if batch_idx + 1 != len(loader): 

                    next_batch = next(data_iter)
                    next_batch = [ _.to(self.device, non_blocking=True) for _ in next_batch]

                if self.bf16 == True:
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                        output = self.model(data)
                        loss = self.criterion(output, target)
                else:
                    output = self.model(data)
                    loss = self.criterion(output, target)

                self.valid_metrics.update('loss', loss.detach().item())
                for met in self.metric_ftns:
                    met_value = met(self.device, output, target)
                    self.valid_metrics.update(met.__name__, met_value)

        return self.valid_metrics.result()

    def _progress(self, batch_idx):
        base = '[{}/{} ({:.0f}%)]'
        total = self.data_loader.n_samples
        current = min((batch_idx + 1) * self.data_loader.batch_size, total)
        return base.format(current, total, 100.0 * current / total)

    def train(self):
        self.logger.info(model_info(self.model))
        for epoch in range(1, self.epochs + 1):
            result = self._train_epoch(epoch)
            log = {'epoch': epoch}
            log.update(result)

            for key, value in log.items():
                self.logger.info('    {:15s}: {}'.format(str(key), value))

            if self.mnt_mode != 'off':
                try:
                    improved = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.mnt_best) or \
                               (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.mnt_best)
                except KeyError:
                    self.logger.warning("Warning: Metric '{}' is not found. "
                                        "Model performance monitoring is disabled.".format(self.mnt_metric))
                    self.mnt_mode = 'off'
                    improved = False

                if improved:
                    self.mnt_best = log[self.mnt_metric]
                    not_improved_count = 0
                    self.logger.info("New best {}: {}!".format(self.mnt_metric, self.mnt_best))

                else:
                    not_improved_count += 1

                if not_improved_count > self.early_stop:
                    self.logger.info("Validation performance didn\'t improve for {} epochs. "
                                     "Training stops.".format(self.early_stop))
                    break