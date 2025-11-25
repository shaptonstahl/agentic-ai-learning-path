import torch
from transformer_block import TransformerBlock

def main():
    B, T, D = 4, 32, 256
    x = torch.randn(B, T, D)
    block = TransformerBlock(d_model=D, num_heads=8)

    for i in range(10):
        x = block(x)
        assert x.shape == (B, T, D)

    print("All shape tests passed.")

if __name__ == "__main__":
    main()
