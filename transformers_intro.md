# Lesson: Introduction to Transformers

## 1. What Are Transformers?

Transformers are a type of neural network architecture introduced in the 2017 paper **“Attention Is All You Need”** by Vaswani et al. Unlike RNNs or LSTMs, transformers process entire sequences in parallel using *self-attention*.  
They quickly became the foundation of state-of-the-art models in NLP (BERT, GPT, T5) and beyond (Vision Transformers, CLIP).

---

## 2. Core Concepts

### Attention Mechanism
The idea is that instead of processing tokens strictly left-to-right, each token can "attend" to all others in the sequence.

**Scaled Dot-Product Attention formula:**

\[
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

- **Q (Query)**: What we’re trying to match.
- **K (Key)**: What we compare against.
- **V (Value)**: The information we gather.

### Self-Attention vs. Cross-Attention
- **Self-attention**: Each token attends to others in the same sequence.  
- **Cross-attention**: Tokens attend to another sequence (e.g., encoder → decoder in translation).  

### Positional Encoding
Since transformers don’t process sequentially, we add position info (sinusoidal or learned embeddings).

---

## 3. Transformer Architecture

A transformer is built from **encoder** and **decoder** stacks.

- **Encoder**: Multiple layers of self-attention + feedforward.  
- **Decoder**: Similar, but includes *cross-attention* to the encoder outputs.  

Each layer typically has:
1. Multi-head self-attention  
2. Add & Norm (residual connections + layer normalization)  
3. Feedforward network  

---

## 4. Hands-On with Code (PyTorch Example)

Below is a minimal PyTorch example for self-attention and a transformer block.

```python
import torch
import torch.nn as nn
import math

class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        assert (
            self.head_dim * heads == embed_size
        ), "Embed size must be divisible by heads"

        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys   = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries= nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out = nn.Linear(heads * self.head_dim, embed_size)

    def forward(self, values, keys, query, mask=None):
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        # Split embedding into self.heads pieces
        values = values.reshape(N, value_len, self.heads, self.head_dim)
        keys   = keys.reshape(N, key_len, self.heads, self.head_dim)
        queries= query.reshape(N, query_len, self.heads, self.head_dim)

        values = self.values(values)
        keys   = self.keys(keys)
        queries= self.queries(queries)

        # Energy: (N, heads, query_len, key_len)
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        attention = torch.softmax(energy / math.sqrt(self.head_dim), dim=3)

        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(
            N, query_len, self.heads * self.head_dim
        )

        return self.fc_out(out)
