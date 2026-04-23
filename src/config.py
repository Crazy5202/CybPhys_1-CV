import logging

from src.util import read_json, setup_logging

class ConfigParser:
    def __init__(self, config_path: str = "./config.json", log_path = "./log_config.json"):

        self._config = read_json(config_path)

        setup_logging(log_path)

    def init_obj(self, name, module, *args, **kwargs):
        """
        Finds a function handle with the name given as 'type' in config, and returns the
        instance initialized with corresponding arguments given.

        `object = config.init_obj('name', module, a, b=1)`
        is equivalent to
        `object = module.name(a, b=1)`
        """
        module_name = self[name]['type']
        module_args = dict(self[name]['args'])
        assert all([k not in module_args for k in kwargs]), 'Overwriting kwargs given in config file is not allowed'
        module_args.update(kwargs)
        return getattr(module, module_name)(*args, **module_args)

    def __getitem__(self, name):
        """Access items like ordinary dict."""
        return self.config[name]

    def get_logger(self, name=None):#, verbosity=2):
        logger = logging.getLogger(name)
        #logger.setLevel(self.log_levels[verbosity])
        return logger

    @property
    def config(self):
        return self._config