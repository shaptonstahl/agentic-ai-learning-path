# Week 1 — PyTorch Foundations

**Goal:** Gain mastery of tensors, autograd, modules, and the basic training loop in PyTorch. Everything that follows (transformers, local LLMs, agentic systems) depends on these fundamentals.

## Learning Objectives
- Understand tensor operations, shapes, broadcasting, indexing, and `einsum`.
- Build and train a 2-layer MLP from scratch using `autograd` without `nn.Module`.
- Rebuild the same MLP using `nn.Module` and an optimizer.
- Use GPU (`cuda`) explicitly and inspect memory usage.
- Practice debugging numerical issues and gradient flow.

## Hours (5 total)
- 0.5h – Environment setup & GPU testing  
- 1h – Tensor fundamentals  
- 1.5h – Autograd and manual neural network implementation  
- 1h – `nn.Module` + training loop  
- 1h – CUDA, profiling, mixed precision  

## Checklist

### Setup
- Install PyTorch with CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```
- Verify CUDA:
```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

### Tensor Operations
- Create tensors of various shapes.  
- Practice broadcasting.  
- Write several `einsum` expressions.  
- Verify shapes.  
- Compare autograd gradients to finite differences.  

### Autograd and MLP (scratch)
- Manual parameters with `requires_grad=True`.  
- Forward → loss → backward.  
- Manual SGD updates with `torch.no_grad()`.  

### Using `nn.Module`
- Rewrite MLP using `nn.Linear`.  
- Training loop with optimizer (`Adam` or `SGD`).  
- Use `F.relu`, `F.mse_loss`.  

### CUDA and Profiling
- Move model/data to GPU.  
- Measure step time.  
- Use `torch.cuda.max_memory_allocated()`.  
- Try `torch.autocast` for mixed precision.  

## Recommended Reading
- https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html  
- https://pytorch.org/docs/stable/notes/autograd.html  

## Deliverables
- `mlp_scratch.py` — manual MLP with autograd.  
- `mlp_nnmodule.py` — `nn.Module` version.  
- `cuda_memory.py` — memory and speed benchmark.  
- `tensors.ipynb` — tensor experiments.  
