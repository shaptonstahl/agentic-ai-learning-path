import torch
import torch.nn as nn
import torch.nn.functional as F
from attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(self, d_model=256, expansion=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.ReLU(),
            nn.Linear(expansion * d_model, d_model)
        )

    def forward(self, x):
        return self.fc(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model=256, num_heads=8, expansion=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.att = MultiHeadAttention(d_model, num_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, expansion)

    def forward(self, x):
        x = x + self.att(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

if __name__ == "__main__":
    B, T, D = 2, 16, 256
    x = torch.randn(B, T, D)
    block = TransformerBlock(d_model=D, num_heads=8)
    y = block(x)
    print("out shape:", y.shape)
