import math

import torch
import torch.nn as nn

from data import P, VOCAB_SIZE

N_CTX = 3  # context length


class Transformer(nn.Module):
    # 1-layer transformer w/o layernorm
    def __init__(self, d_model=64, n_heads=4, d_mlp=256):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.empty(N_CTX, d_model))
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.mlp_in = nn.Linear(d_model, d_mlp)
        self.mlp_out = nn.Linear(d_mlp, d_model)
        self.unembed = nn.Linear(d_model, P, bias=False) 
        self._init_weights()

    def _init_weights(self):
        # normally distributed initialized weights
        d_model = self.pos.shape[1]
        nn.init.normal_(self.embed.weight, std=1 / math.sqrt(d_model))
        nn.init.normal_(self.pos, std=1 / math.sqrt(d_model))
        for lin in [self.W_Q, self.W_K, self.W_V, self.W_O, self.mlp_in, self.mlp_out, self.unembed]:
            nn.init.normal_(lin.weight, std=1 / math.sqrt(lin.in_features))
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def _heads(self, x):
        # reshape data for attention heads
        return x.view(*x.shape[:-1], self.n_heads, self.d_head)

    def forward(self, tokens):
        # positional + token embeddings
        x = self.embed(tokens) + self.pos           
        last = x[:, -1]                              

        # attention query, key, and value
        q = self._heads(self.W_Q(last))              
        k = self._heads(self.W_K(x))                
        v = self._heads(self.W_V(x))                

        # attention scores
        scores = torch.einsum("bhd,bthd->bht", q, k) / math.sqrt(self.d_head)
        attn = scores.softmax(dim=-1)                
        z = torch.einsum("bht,bthd->bhd", attn, v)   

        # MLP + unembedding
        h = last + self.W_O(z.flatten(1))            
        h = h + self.mlp_out(torch.relu(self.mlp_in(h)))
        return self.unembed(h)                       
