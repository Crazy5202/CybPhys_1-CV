import torch
from torchmetrics import Accuracy

def OA(device, output, target):
    with torch.no_grad():
        metric = Accuracy(task='multiclass', num_classes = 4, average='micro')
        metric.to(device=device)

        pred = torch.argmax(output, dim=1)
        label = torch.argmax(target, dim=1)
        result = metric(pred, label)
    return result

def AA(device, output, target):
    with torch.no_grad():
        metric = Accuracy(task='multiclass', num_classes = 4, average='macro')
        metric.to(device=device)

        pred = torch.argmax(output, dim=1)
        label = torch.argmax(target, dim=1)
        result = metric(pred, label)
    return result