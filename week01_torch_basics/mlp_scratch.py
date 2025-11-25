import torch
import torch.nn.functional as F

torch.manual_seed(42)

# Hyperparameters
N = 128       # batch size
D_in = 1000
H = 256
D_out = 10
lr = 1e-3
steps = 2000

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Synthetic data
x = torch.randn(N, D_in, device=device)
y = torch.randn(N, D_out, device=device)

# Parameters
W1 = torch.randn(D_in, H, device=device, requires_grad=True)
b1 = torch.zeros(H, device=device, requires_grad=True)
W2 = torch.randn(H, D_out, device=device, requires_grad=True)
b2 = torch.zeros(D_out, device=device, requires_grad=True)

for step in range(steps):
    # Forward
    h = x @ W1 + b1
    h_relu = F.relu(h)
    y_pred = h_relu @ W2 + b2

    loss = (y_pred - y).pow(2).mean()

    # Backward
    loss.backward()

    # SGD
    with torch.no_grad():
        for p in [W1, b1, W2, b2]:
            p -= lr * p.grad
            p.grad.zero_()

    if step % 200 == 0:
        print(f"step {step} loss {loss.item():.4f}")
