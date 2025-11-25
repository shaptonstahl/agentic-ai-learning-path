# Week 2 — Transformer Building Blocks

**Goal:** Implement multi-head attention and a full transformer block forward pass, and fine-tune a small pretrained transformer model.

## Learning Objectives
- Implement multi-head attention step-by-step.
- Build a transformer block with residual connections and LayerNorm.
- Check shape invariants and validate attention behavior.
- Fine-tune a pretrained model using HuggingFace + PyTorch.
- Understand numerical stability, mixed precision, and gradient clipping.

## Hours (5 total)
- 2h – Implement multi-head attention  
- 1h – Implement a transformer block  
- 1h – Fine-tune DistilBERT on IMDB  
- 1h – Stability, efficiency, and debugging  

## Checklist

### Multi-Head Attention
- Implement Q, K, V projections with `nn.Linear`.  
- Reshape into `(batch, heads, seq, head_dim)`.  
- Compute scaled dot-product attention.  
- Validate shapes throughout with `assert`.  
- Combine heads and project output with `Wo`.  

### Transformer Block
- Create two `LayerNorm` layers.  
- Implement `FeedForward` network (4× expansion).  
- Add residual connections correctly.  
- Verify the output shape equals the input shape.  

### Fine-Tuning Task
- Use HuggingFace tokenizers to preprocess IMDB.  
- Train DistilBERT for 1–3 epochs.  
- Monitor GPU usage.  
- Validate the model runs inference without errors.  

### Stability & Efficiency
- Add gradient clipping (e.g., `clip_grad_norm_`).  
- Use mixed-precision (`torch.autocast`) in the training loop.  
- Profile memory pre- and post-optimization.  
- Benchmark CPU vs GPU throughput.  

## Recommended Reading
- https://nlp.seas.harvard.edu/annotated-transformer/  
- https://www.youtube.com/watch?v=kCc8FmEb1nY  
- https://huggingface.co/docs/transformers/training  

## Deliverables
- `attention.py` — implementation of multi-head attention.  
- `transformer_block.py` — complete transformer block.  
- `test_block_shapes.py` — automated shape testing.  
- `finetune_distilbert.py` — minimal fine-tuning script.  
