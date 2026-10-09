"""A lean T5 decoder for Emuru's one-latent-at-a-time generation loop.

Hugging Face's T5 spends most of each decoding step in Python (cache objects, mask
building, hundreds of small kernel launches), so the GPU sits idle. This decoder uses the
same weights, keeps every buffer preallocated at a fixed size, and on CUDA records one
step as a CUDA graph that is replayed for every new latent column.
"""
import torch
import torch.nn.functional as F
from transformers.models.t5.modeling_t5 import T5Attention


def _rms(x: torch.Tensor, norm) -> torch.Tensor:
    var = x.float().pow(2).mean(-1, keepdim=True)
    return norm.weight * (x.float() * torch.rsqrt(var + norm.variance_epsilon)).to(norm.weight.dtype)


def _clamp(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float16:  # as Hugging Face's T5Block does, keep fp16 activations finite
        big = torch.finfo(x.dtype).max - 1000
        x = x.clamp(-big, big)
    return x


class FastT5Decoder:
    def __init__(self, t5, enc_hidden: torch.Tensor, enc_mask: torch.Tensor, max_len: int):
        dec, cfg = t5.decoder, t5.config
        self.blocks, self.final_norm = dec.block, dec.final_layer_norm
        self.h, self.dk = cfg.num_heads, cfg.d_kv
        self.out_scale = cfg.d_model ** -0.5 if cfg.tie_word_embeddings else 1.0
        b, dev, dt = enc_hidden.shape[0], enc_hidden.device, enc_hidden.dtype
        self.b, self.max_len, self.dtype = b, max_len, dt
        neg = torch.finfo(dt).min
        self.cross_mask = ((1.0 - enc_mask[:, None, None, :].to(dt)) * neg)  # [B,1,1,S]
        # Cross-attention keys/values never change: project the encoder output once.
        self.cross_kv = []
        for blk in self.blocks:
            a = blk.layer[1].EncDecAttention
            self.cross_kv.append((self._heads(a.k(enc_hidden)), self._heads(a.v(enc_hidden))))
        self.k = torch.zeros(len(self.blocks), b, self.h, max_len, self.dk, device=dev, dtype=dt)
        self.v = torch.zeros_like(self.k)
        # Decoder self-attention relative position bias for every (query, key) pair, causal.
        sa0 = self.blocks[0].layer[0].SelfAttention
        pos = torch.arange(max_len, device=dev)
        rel = pos[None, :] - pos[:, None]
        bucket = T5Attention._relative_position_bucket(rel, bidirectional=False,
                                                       num_buckets=sa0.relative_attention_num_buckets,
                                                       max_distance=sa0.relative_attention_max_distance)
        bias = sa0.relative_attention_bias(bucket).permute(2, 0, 1).to(dt)  # [H,Q,K]
        self.bias = bias + torch.triu(torch.full((max_len, max_len), neg, device=dev, dtype=dt), 1)
        self.graph = None

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], -1, self.h, self.dk).transpose(1, 2)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x: [B,T,D] embeddings for positions `pos` ([T] long tensor). Writes the K/V cache."""
        b, t, _ = x.shape
        bias = self.bias.index_select(1, pos)[None]  # [1,H,T,max_len]; future positions masked
        for i, blk in enumerate(self.blocks):
            sa, ln = blk.layer[0].SelfAttention, blk.layer[0].layer_norm
            y = _rms(x, ln)
            q = self._heads(sa.q(y))
            self.k[i].index_copy_(2, pos, self._heads(sa.k(y)))
            self.v[i].index_copy_(2, pos, self._heads(sa.v(y)))
            a = F.scaled_dot_product_attention(q, self.k[i], self.v[i], attn_mask=bias, scale=1.0)  # T5: no scaling
            x = _clamp(x + sa.o(a.transpose(1, 2).reshape(b, t, -1)))
            ca, ln = blk.layer[1].EncDecAttention, blk.layer[1].layer_norm
            ck, cv = self.cross_kv[i]
            q = self._heads(ca.q(_rms(x, ln)))
            a = F.scaled_dot_product_attention(q, ck, cv, attn_mask=self.cross_mask, scale=1.0)
            x = _clamp(x + ca.o(a.transpose(1, 2).reshape(b, t, -1)))
            ff, ln = blk.layer[2].DenseReluDense, blk.layer[2].layer_norm
            x = _clamp(x + ff.wo(F.relu(ff.wi(_rms(x, ln)))))
        return _rms(x, self.final_norm) * self.out_scale

    def step(self, x: torch.Tensor, pos: int) -> torch.Tensor:
        """One new token per sequence: x [B,1,D] at position `pos`."""
        if x.device.type != "cuda":
            return self.forward(x, torch.tensor([pos], device=x.device))
        if self.graph is None:
            self._x, self._pos = x.clone(), torch.tensor([pos], device=x.device)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):  # warm up kernels before recording
                self.forward(self._x, self._pos)
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._out = self.forward(self._x, self._pos)
        self._x.copy_(x)
        self._pos.fill_(pos)
        self.graph.replay()
        return self._out
