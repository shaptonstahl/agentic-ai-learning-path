import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, D_in, H, D_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_in, H),
            nn.ReLU(),
            nn.Linear(H, D_out)
        )

    def forward(self, x):
        return self.net(x)

def main():
    torch.manual_seed(0)
    N, D_in, H, D_out = 128, 1000, 256, 10
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    x = torch.randn(N, D_in).to(device)
    y = torch.randn(N, D_out).to(device)

    model = MLP(D_in, H, D_out).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for step in range(1000):
        opt.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()

        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f}")

if __name__ == "__main__":
    main()
