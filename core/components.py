from collections.abc import Collection
import itertools
import math
from functools import lru_cache
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn
from torch.utils.checkpoint import checkpoint

from .modes import Mode


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    pairs = x.unflatten(-1, (-1, 2))
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            x.float(), (self.weight.shape[0],), self.weight.float(), self.eps
        ).to(dtype=x.dtype)


class MultiHeadAttentionWithRoPE(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        local_window_size: int,
        is_global: bool,
        use_flash: bool,
        local_block_size: int = 256,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.local_window_size = int(local_window_size)
        self.local_block_size = int(local_block_size)
        self.is_global = is_global
        self.use_flash = use_flash

        self.wqkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        rotary_freqs: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        total_tokens, _ = x.shape

        qkv = self.wqkv(x).view(total_tokens, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=1)
        cos, sin = rotary_freqs

        q = (q * cos + rotate_half(q) * sin).to(q.dtype)
        k = (k * cos + rotate_half(k) * sin).to(k.dtype)

        if self.use_flash:
            window_size = (
                (-1, -1)
                if self.is_global
                else (self.local_window_size, self.local_window_size)
            )

            out = cast(
                torch.Tensor,
                varlen_attn(
                    q,
                    k,
                    v,
                    cu_seqlens,
                    cu_seqlens,
                    max_seqlen,
                    max_seqlen,
                    window_size=window_size,
                ),
            )
        else:
            out = self._forward_torch(q, k, v, cu_seqlens)
        return self.wo(out.view(total_tokens, self.d_model))

    def _to_sdpa_4d(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, 1).unsqueeze(0).contiguous().float()

    def _from_sdpa_4d(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return x.squeeze(0).transpose(0, 1).contiguous().to(dtype)

    @staticmethod
    @lru_cache(maxsize=32)
    @torch.inference_mode(False)
    def _local_block_mask(
        q_len: int,
        kv_len: int,
        q_offset: int,
        window: int,
        device: torch.device,
    ) -> torch.Tensor:
        q_idx = torch.arange(q_len, device=device) + q_offset
        kv_idx = torch.arange(kv_len, device=device)
        mask = (q_idx[:, None] - kv_idx[None, :]).abs() <= window
        return mask.unsqueeze(0).unsqueeze(0)

    def _forward_local_chunked_one(
        self,
        q4: torch.Tensor,
        k4: torch.Tensor,
        v4: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = q4.shape[-2]
        block = self.local_block_size
        window = self.local_window_size

        chunks = []
        for q_start in range(0, seq_len, block):
            q_end = min(q_start + block, seq_len)
            kv_start = max(0, q_start - window)
            kv_end = min(seq_len, q_end + window)
            mask = self._local_block_mask(
                q_end - q_start,
                kv_end - kv_start,
                q_start - kv_start,
                window,
                q4.device,
            )
            out = F.scaled_dot_product_attention(
                q4[:, :, q_start:q_end, :],
                k4[:, :, kv_start:kv_end, :],
                v4[:, :, kv_start:kv_end, :],
                attn_mask=mask,
                dropout_p=0.0,
            )
            chunks.append(out)

        return torch.cat(chunks, dim=-2)

    def _forward_torch_one(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = q.shape[0]
        q4 = self._to_sdpa_4d(q)
        k4 = self._to_sdpa_4d(k)
        v4 = self._to_sdpa_4d(v)

        if self.is_global or seq_len <= self.local_window_size:
            out4 = F.scaled_dot_product_attention(q4, k4, v4, dropout_p=0.0)
        else:
            out4 = self._forward_local_chunked_one(q4, k4, v4)

        return self._from_sdpa_4d(out4, v.dtype)

    def _forward_torch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        bounds = cu_seqlens.tolist()
        return torch.cat(
            [
                self._forward_torch_one(q[start:end], k[start:end], v[start:end])
                for start, end in itertools.pairwise(bounds)
            ]
        )


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, dim_feedforward: int):
        super().__init__()
        self.w13 = nn.Linear(d_model, dim_feedforward * 2, bias=False)
        self.w2 = nn.Linear(dim_feedforward, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * value)


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float,
        is_global: bool,
        local_window_size: int,
        activation_checkpointing: bool,
        use_flash: bool,
        local_block_size: int = 256,
    ):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing

        self.self_attn = MultiHeadAttentionWithRoPE(
            d_model,
            n_heads,
            local_window_size=local_window_size,
            is_global=is_global,
            use_flash=use_flash,
            local_block_size=local_block_size,
        )

        self.ffn = SwiGLU(d_model, dim_feedforward)

        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.norm2(x))

    def forward(
        self,
        x: torch.Tensor,
        rotary_freqs: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        attended = self.self_attn(
            self.norm1(x),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            rotary_freqs=rotary_freqs,
        )
        x = x + self.dropout(attended)
        if self.training and self.activation_checkpointing:
            fed = checkpoint(self.feed_forward, x, use_reentrant=False)
        else:
            fed = self.feed_forward(x)
        return x + self.dropout(fed)


class FeatureTokenizer(nn.Module):
    normalization: torch.Tensor
    numeric_indices: torch.Tensor
    numeric_mask: torch.Tensor
    categorical_indices: torch.Tensor
    categorical_cardinalities: torch.Tensor
    category_offsets: torch.Tensor

    def __init__(
        self,
        mode: Mode,
        d_feat: int,
        d_model: int,
        excluded: Collection[str] = (),
    ):
        super().__init__()
        self.mode = mode
        excluded_set = set(excluded)
        numeric_indices, numeric_mask, sizes, group_names = [], [], [], []
        for group in mode.groups:
            kept = [name for name in group if name not in excluded_set]
            if not kept:
                continue
            indices = [mode.index[name] for name in kept]
            numeric_indices.append(indices + [indices[0]] * (3 - len(indices)))
            numeric_mask.append([1.0] * len(indices) + [0.0] * (3 - len(indices)))
            sizes.append(len(indices))
            group_names.append(kept[0])
        self.group_names = tuple(group_names)
        self.numeric_weight = nn.Parameter(torch.zeros(len(sizes), 3, d_feat))
        self.numeric_bias = nn.Parameter(torch.empty(len(sizes), d_feat))
        for index, size in enumerate(sizes):
            nn.init.xavier_uniform_(
                self.numeric_weight[index, :size].T,
                gain=nn.init.calculate_gain("tanh"),
            )
            bound = 1 / size**0.5
            nn.init.uniform_(self.numeric_bias[index], -bound, bound)
        self.register_buffer(
            "numeric_indices", torch.tensor(numeric_indices), persistent=False
        )
        self.register_buffer(
            "numeric_mask", torch.tensor(numeric_mask), persistent=False
        )

        self.categorical_names = tuple(name for name, _ in mode.categorical)
        cardinalities = [cardinality for _, cardinality in mode.categorical]
        offsets = [1 + sum(cardinalities[:i]) for i in range(len(cardinalities))]
        self.register_buffer(
            "categorical_indices",
            torch.tensor([mode.index[name] for name in self.categorical_names]),
            persistent=False,
        )
        self.register_buffer(
            "categorical_cardinalities", torch.tensor(cardinalities), persistent=False
        )
        self.register_buffer(
            "category_offsets", torch.tensor(offsets), persistent=False
        )
        self.categorical_weight = nn.Parameter(
            torch.empty(1 + sum(cardinalities), d_feat)
        )
        nn.init.normal_(self.categorical_weight, std=d_feat**-0.5)
        with torch.no_grad():
            self.categorical_weight[0].zero_()
        self.register_buffer(
            "normalization",
            torch.stack(
                (torch.zeros(len(mode.features)), torch.ones(len(mode.features)))
            ),
        )
        self.out = nn.Linear(
            (len(sizes) + len(cardinalities)) * d_feat, d_model, bias=False
        )
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numeric = x[..., self.numeric_indices] * self.numeric_mask.to(x.dtype)
        hidden = (numeric[..., None] * self.numeric_weight).sum(dim=-2)
        numeric_tokens = torch.tanh(hidden + self.numeric_bias) - torch.tanh(
            self.numeric_bias
        )
        numeric_tokens = (
            numeric_tokens * self.mode.gate_mask(x, self.group_names)[..., None]
        )
        ids = x[..., self.categorical_indices].round().long().clamp_min(0)
        ids = torch.minimum(ids, self.categorical_cardinalities - 1)
        lookup = torch.where(
            self.mode.gate_mask(x, self.categorical_names),
            ids + self.category_offsets,
            torch.zeros_like(ids),
        )
        categorical_tokens = F.embedding(lookup, self.categorical_weight, padding_idx=0)
        features = torch.cat(
            (numeric_tokens.flatten(-2), categorical_tokens.flatten(-2)), dim=-1
        )
        return self.norm(self.out(features))


class MaskedDepthwiseConv1d(nn.Module):
    def __init__(self, d_model: int, kernel_size: int):
        super().__init__()
        assert kernel_size >= 3 and kernel_size % 2 == 1
        self.kernel_size = kernel_size
        self.radius = kernel_size // 2
        self.weight = nn.Parameter(torch.zeros(kernel_size, d_model))
        with torch.no_grad():
            nn.init.normal_(self.weight, std=0.02)
            self.weight[self.radius].zero_()
        self.norm = RMSNorm(d_model)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        event_positions: torch.Tensor,
    ) -> torch.Tensor:
        n = x.shape[0]
        if n <= 1:
            return x
        seq_ids = torch.bucketize(
            torch.arange(n, device=x.device), cu_seqlens[1:], right=True
        )
        h = self.norm(x)
        acc = torch.zeros_like(h)
        w = self.weight.to(h.dtype)
        for idx, offset in enumerate(range(-self.radius, self.radius + 1)):
            if offset == 0:
                acc = acc + h * w[idx]
                continue
            if offset < 0:
                shift = -offset
                if shift >= n:
                    continue
                valid = (seq_ids[shift:] == seq_ids[:-shift]) & (
                    event_positions[shift:] - event_positions[:-shift] == shift
                )
                contrib = h[:-shift] * (w[idx] * valid[:, None].to(h.dtype))
                acc = torch.cat((acc[:shift], acc[shift:] + contrib), dim=0)
            else:
                shift = offset
                if shift >= n:
                    continue
                valid = (seq_ids[:-shift] == seq_ids[shift:]) & (
                    event_positions[shift:] - event_positions[:-shift] == shift
                )
                contrib = h[shift:] * (w[idx] * valid[:, None].to(h.dtype))
                acc = torch.cat((acc[:-shift] + contrib, acc[-shift:]), dim=0)
        return x + acc * self.gate.to(x.dtype)


class PLRFeatureTokenizer(nn.Module):
    normalization: torch.Tensor
    cont_indices: torch.Tensor
    categorical_indices: torch.Tensor
    categorical_cardinalities: torch.Tensor
    category_offsets: torch.Tensor

    def __init__(
        self,
        mode: Mode,
        d_feat: int,
        d_model: int,
        n_frequencies: int = 16,
        sigma: float = 0.10,
        excluded: Collection[str] = (),
    ):
        super().__init__()
        self.mode = mode
        excluded_set = set(excluded)
        self.cont_names = tuple(
            name for name in mode.continuous if name not in excluded_set
        )
        n_cont = len(self.cont_names)
        self.register_buffer(
            "cont_indices",
            torch.tensor([mode.index[name] for name in self.cont_names]),
            persistent=False,
        )
        self.frequencies = nn.Parameter(torch.randn(n_cont, n_frequencies) * sigma)
        in_dim = 2 * n_frequencies + 1
        self.plr_weight = nn.Parameter(
            torch.randn(n_cont, in_dim, d_feat) * (in_dim**-0.5)
        )
        self.plr_bias = nn.Parameter(torch.zeros(n_cont, d_feat))

        self.categorical_names = tuple(name for name, _ in mode.categorical)
        cardinalities = [cardinality for _, cardinality in mode.categorical]
        offsets = [1 + sum(cardinalities[:i]) for i in range(len(cardinalities))]
        self.register_buffer(
            "categorical_indices",
            torch.tensor([mode.index[name] for name in self.categorical_names]),
            persistent=False,
        )
        self.register_buffer(
            "categorical_cardinalities", torch.tensor(cardinalities), persistent=False
        )
        self.register_buffer(
            "category_offsets", torch.tensor(offsets), persistent=False
        )
        self.categorical_weight = nn.Parameter(
            torch.empty(1 + sum(cardinalities), d_feat)
        )
        nn.init.normal_(self.categorical_weight, std=d_feat**-0.5)
        with torch.no_grad():
            self.categorical_weight[0].zero_()
        self.register_buffer(
            "normalization",
            torch.stack(
                (torch.zeros(len(mode.features)), torch.ones(len(mode.features)))
            ),
        )
        self.out = nn.Linear((n_cont + len(cardinalities)) * d_feat, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x[..., self.cont_indices].float()
        angles = (2.0 * math.pi) * xc.unsqueeze(-1) * self.frequencies.float()
        periodic = torch.cat(
            (angles.sin(), angles.cos(), xc.unsqueeze(-1)), dim=-1
        ).to(x.dtype)
        cont_tokens = F.silu(
            torch.einsum("nck,ckd->ncd", periodic, self.plr_weight.to(x.dtype))
            + self.plr_bias.to(x.dtype)
        )
        cont_tokens = cont_tokens * self.mode.gate_mask(x, self.cont_names)[..., None]

        ids = x[..., self.categorical_indices].round().long().clamp_min(0)
        ids = torch.minimum(ids, self.categorical_cardinalities - 1)
        lookup = torch.where(
            self.mode.gate_mask(x, self.categorical_names),
            ids + self.category_offsets,
            torch.zeros_like(ids),
        )
        categorical_tokens = F.embedding(lookup, self.categorical_weight, padding_idx=0)
        features = torch.cat(
            (cont_tokens.flatten(-2), categorical_tokens.flatten(-2)), dim=-1
        )
        return self.norm(self.out(features))


class MaskedLMHead(nn.Module):
    def __init__(
        self,
        mode: Mode,
        d_model: int,
        excluded: Collection[str] = (),
    ):
        super().__init__()
        excluded_set = set(excluded)
        n_cont = sum(1 for name in mode.continuous if name not in excluded_set)
        self.sizes = (
            n_cont,
            *(cardinality for _, cardinality in mode.categorical),
        )
        self.proj = nn.Linear(d_model, sum(self.sizes))

    def forward(self, packed_output: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.proj(packed_output).split(self.sizes, dim=-1)
