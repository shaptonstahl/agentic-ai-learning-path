import torch
from time import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Using device:", device)

x = torch.randn(4096, 4096, device=device)
y = torch.randn(4096, 4096, device=device)

if device == 'cuda':
    torch.cuda.synchronize()
t0 = time()
z = x @ y
if device == 'cuda':
    torch.cuda.synchronize()
print("Matmul ms:", (time() - t0) * 1000)

if device == 'cuda':
    print("Max allocated MB:", torch.cuda.max_memory_allocated() / 1024**2)
