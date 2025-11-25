import torch

def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def to_device(obj, device=None):
    if device is None:
        device = get_device()
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_device(v, device) for v in obj]
    return obj
