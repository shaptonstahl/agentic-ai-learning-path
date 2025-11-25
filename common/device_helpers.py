import torch

def describe_device():
    if torch.cuda.is_available():
        return {
            'device': 'cuda',
            'name': torch.cuda.get_device_name(0),
            'capability': torch.cuda.get_device_capability(0),
        }
    else:
        return {'device': 'cpu'}
