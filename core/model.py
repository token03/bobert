import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_model, save_model
from torch import nn

from .artifacts import CONFIG_FILE, MODEL_FILE, read_config, replace_atomically
from .components import (
    EncoderLayer,
    FeatureTokenizer,
    MaskedDepthwiseConv1d,
    MaskedLMHead,
    PLRFeatureTokenizer,
    RMSNorm,
)
from .dataset import Packed, pack
from .modes import MODES, Mode
from .osu import parse_beatmap


def excluded_features(mode: Mode, drop_rhythm_phase: bool) -> tuple[str, ...]:
    if not drop_rhythm_phase:
        return ()
    return tuple(
        name
        for name in mode.continuous
        if name.endswith("_rhythm_cos") or name.endswith("_rhythm_sin")
    )


@dataclass(frozen=True, slots=True)
class EncoderOutputs:
    embedding: torch.Tensor
    tokens: torch.Tensor
    taps: torch.Tensor
    global_tokens: list[torch.Tensor] | None


class EmbeddingAdapter(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(embeddings), dim=-1)


def configure_inductor() -> None:
    inductor = torch._inductor.config
    inductor.max_autotune_prune_choices_based_on_shared_mem = True
    inductor.autotune_num_choices_displayed = 0
    inductor.online_softmax = False
    inductor.triton.mix_order_reduction = False


@dataclass(frozen=True)
class EncoderConfig:
    mode: str
    d_model: int
    n_heads: int
    n_layers: int
    dim_feedforward: int
    local_attention_window: int
    local_attention_block_size: int
    global_attention_layers: list[int]
    dropout: float
    max_seq_len: int
    feature_token_dim: int
    labels: list[str] = field(default_factory=list)
    local_conv_kernel: int = 0
    fp32_rope: bool = False
    drop_rhythm_phase: bool = False
    tokenizer_type: str = "tanh"
    plr_frequencies: int = 16
    plr_sigma: float = 0.10


class BobertEncoder(nn.Module):
    layer_means: torch.Tensor
    rotary_angles: torch.Tensor

    def __init__(
        self,
        config: EncoderConfig,
        use_flash: bool = False,
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        self.config = config
        self.metadata: dict[str, Any] = {}
        self.mode = MODES[config.mode]
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.global_attention_layers = set(config.global_attention_layers)
        self.use_flash = use_flash
        self.max_seq_len = config.max_seq_len
        self.excluded_features = excluded_features(self.mode, config.drop_rhythm_phase)
        if config.tokenizer_type == "plr":
            self.tokenizer: FeatureTokenizer | PLRFeatureTokenizer = PLRFeatureTokenizer(
                self.mode,
                config.feature_token_dim,
                config.d_model,
                n_frequencies=config.plr_frequencies,
                sigma=config.plr_sigma,
                excluded=self.excluded_features,
            )
        elif config.tokenizer_type == "tanh":
            self.tokenizer = FeatureTokenizer(
                self.mode,
                config.feature_token_dim,
                config.d_model,
                excluded=self.excluded_features,
            )
        else:
            raise ValueError(f"Unknown tokenizer_type {config.tokenizer_type!r}")
        self.local_conv = (
            MaskedDepthwiseConv1d(config.d_model, config.local_conv_kernel)
            if config.local_conv_kernel > 0
            else None
        )
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    config.d_model,
                    config.n_heads,
                    config.dim_feedforward,
                    config.dropout,
                    is_global=i in self.global_attention_layers,
                    local_window_size=config.local_attention_window,
                    local_block_size=config.local_attention_block_size,
                    activation_checkpointing=activation_checkpointing,
                    use_flash=use_flash,
                )
                for i in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.register_buffer(
            "layer_means",
            torch.zeros(len(self.global_attention_layers), config.d_model),
        )
        self.adapter = EmbeddingAdapter(config.d_model)
        self.label_head = (
            nn.Linear(config.d_model, len(config.labels)) if config.labels else None
        )
        head_dim = config.d_model // config.n_heads
        inverse = 1.0 / 10000 ** (torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.arange(config.max_seq_len).float()[:, None] * inverse
        self.register_buffer(
            "rotary_angles",
            angles if config.fp32_rope else angles.bfloat16().float(),
            persistent=False,
        )

    @classmethod
    def from_pretrained(cls, directory: Path, device: torch.device) -> Self:
        saved = read_config(directory / CONFIG_FILE)
        model = cls(
            EncoderConfig(**saved.pop("model")), use_flash=device.type == "cuda"
        )
        saved.pop("features")
        model.metadata = saved
        load_model(model, directory / MODEL_FILE)
        return model.to(device).eval()

    def save_pretrained(self, directory: Path) -> None:
        config = {
            "model": asdict(self.config),
            "features": list(self.mode.field_names),
            **self.metadata,
        }
        replace_atomically(
            directory / CONFIG_FILE,
            lambda temporary: temporary.write_text(json.dumps(config, indent=2)),
        )
        replace_atomically(
            directory / MODEL_FILE, lambda temporary: save_model(self, str(temporary))
        )

    def set_labels(
        self, names: list[str], weight: np.ndarray, bias: np.ndarray
    ) -> None:
        self.config = replace(self.config, labels=names)
        self.label_head = nn.Linear(self.d_model, len(names))
        with torch.no_grad():
            self.label_head.weight.copy_(torch.from_numpy(weight.T))
            self.label_head.bias.copy_(torch.from_numpy(bias))

    @property
    def calibrated(self) -> bool:
        return bool(self.layer_means.any())

    def compile_encoder(self, mode: str = "default") -> None:
        configure_inductor()
        torch._dynamo.config.cache_size_limit = 64
        self._tokenize = torch.compile(self._tokenize, mode=mode)
        self._encode = torch.compile(self._encode, mode=mode)

    def _rotary_freqs(
        self,
        packed_output: torch.Tensor,
        cu_seqlens: torch.Tensor,
        positions: torch.Tensor,
        rotary_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angles = self.rotary_angles[: positions.shape[0]]
        if rotary_indices is None:
            tokens = torch.arange(packed_output.shape[0], device=packed_output.device)
            sequences = torch.bucketize(tokens, cu_seqlens[1:], right=True)
            rotary_indices = tokens - cu_seqlens[sequences]
        token_angles = angles[rotary_indices].repeat_interleave(2, -1).unsqueeze(1)
        return token_angles.cos(), token_angles.sin()

    def _event_positions(
        self,
        n_tokens: int,
        cu_seqlens: torch.Tensor,
        rotary_indices: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if rotary_indices is not None:
            return rotary_indices
        indices = torch.arange(n_tokens, device=device)
        starts = cu_seqlens[torch.bucketize(indices, cu_seqlens[1:], right=True)]
        return indices - starts

    def _tokenize(
        self,
        packed_vectors: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.tokenizer(packed_vectors)
        if self.local_conv is not None:
            ev_pos = self._event_positions(
                packed_vectors.shape[0], cu_seqlens, rotary_indices, packed_vectors.device
            )
            tokens = self.local_conv(tokens, cu_seqlens, ev_pos)
        return tokens

    def _encode(
        self,
        packed_embeddings: torch.Tensor,
        cu_seqlens: torch.Tensor,
        positions: torch.Tensor,
        global_embeddings: list[torch.Tensor],
        rotary_indices: torch.Tensor | None = None,
        section_embeddings: list[torch.Tensor] | None = None,
        global_tokens: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        packed_output = packed_embeddings
        rotary_freqs = self._rotary_freqs(
            packed_output, cu_seqlens, positions, rotary_indices
        )
        for i, layer in enumerate(self.layers):
            packed_output = layer(
                packed_output,
                rotary_freqs=rotary_freqs,
                cu_seqlens=cu_seqlens,
                max_seqlen=positions.shape[0],
            )
            if i in self.global_attention_layers:
                normalized = self.final_norm(packed_output)
                global_embeddings.append(self._get_embedding(normalized, cu_seqlens))
                if section_embeddings is not None:
                    section_embeddings.append(
                        self._get_section_embeddings(
                            normalized, cu_seqlens, rotary_indices
                        )
                    )
                if global_tokens is not None:
                    global_tokens.append(normalized)
        packed_output = self.final_norm(packed_output)
        return packed_output

    def _get_section_embeddings(self, values, cumulative, event_positions=None):
        lengths = (cumulative[1:] - cumulative[:-1]).long()
        if event_positions is None:
            indices = torch.arange(len(values), device=values.device)
            starts = cumulative[torch.bucketize(indices, cumulative[1:], right=True)]
            event_positions = indices - starts
        first = (event_positions // 8 % 2 == 0).float()
        first_sum = torch.segment_reduce(
            values.float() * first[:, None], "sum", lengths=lengths, unsafe=True
        )
        first_count = torch.segment_reduce(first, "sum", lengths=lengths, unsafe=True)
        second_sum = torch.segment_reduce(
            values.float() * (1 - first[:, None]),
            "sum",
            lengths=lengths,
            unsafe=True,
        )
        second_count = lengths - first_count
        return torch.stack(
            (
                first_sum / first_count[:, None].clamp_min(1),
                second_sum / second_count[:, None].clamp_min(1),
            )
        )

    def _get_embedding(
        self,
        packed_output: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        if packed_output.device.type == "cpu" and cu_seqlens.numel() == 2:
            return packed_output.mean(dim=0, keepdim=True, dtype=torch.float32)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
        pooled = torch.segment_reduce(
            packed_output.float(), reduce="mean", lengths=lengths, unsafe=True
        )
        return pooled.masked_fill(lengths[:, None] == 0, 0.0)

    def encode(
        self, batch: Packed, *, keep_global_tokens: bool = False
    ) -> EncoderOutputs:
        packed_vectors, cu_seqlens = batch.vectors, batch.cu_seqlens
        positions = torch.arange(batch.max_seqlen, device=packed_vectors.device)
        torch._dynamo.mark_dynamic(packed_vectors, 0)
        torch._dynamo.maybe_mark_dynamic(cu_seqlens, 0)
        torch._dynamo.mark_dynamic(positions, 0, min=1, max=self.max_seq_len)
        global_embeddings: list[torch.Tensor] = []
        global_tokens: list[torch.Tensor] | None = [] if keep_global_tokens else None
        device_type = packed_vectors.device.type
        with torch.autocast(
            device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"
        ):
            tokens = self._encode(
                self._tokenize(packed_vectors, cu_seqlens),
                cu_seqlens,
                positions,
                global_embeddings,
                global_tokens=global_tokens,
            )
        taps = torch.stack(global_embeddings)
        return EncoderOutputs(self.pool(taps), tokens, taps, global_tokens)

    def pool(self, layers: torch.Tensor) -> torch.Tensor:
        layers = F.normalize(layers.float(), dim=-1)
        layers = F.normalize(layers - self.layer_means[:, None], dim=-1)
        return self.adapter(F.normalize(layers.mean(0), dim=-1))

    def embed(self, batch: Packed) -> torch.Tensor:
        return self.encode(batch).embedding

    @torch.inference_mode()
    def calibrate(self, batches: Iterable[Packed]) -> int:
        total = torch.zeros_like(self.layer_means, dtype=torch.float64)
        maps = 0
        for batch in batches:
            taps = F.normalize(self.encode(batch).taps.float(), dim=-1)
            total += taps.sum(dim=1, dtype=torch.float64)
            maps += taps.shape[1]
        self.layer_means.copy_(total / maps)
        return maps

    def embed_osu_bytes(
        self, content: bytes, beatmap_id: int | None = None
    ) -> np.ndarray:
        beatmap = parse_beatmap(
            content,
            beatmap_id,
            max_hitobject_lines=16384,
            max_curve_points=32768,
        )
        if beatmap is None:
            raise ValueError("could not parse a valid beatmap")
        vectors = self.mode.beatmap_tensor(beatmap, self.max_seq_len)
        batch = pack([vectors], self.tokenizer.normalization)
        with torch.inference_mode():
            embedding = self.embed(batch.to(self.layer_means.device))
        return embedding[0].cpu().numpy()


class BobertForPretraining(nn.Module):
    def __init__(
        self,
        bert: BobertEncoder,
        section_contrast_weight: float = 0.02,
        strain_weight: float = 1.0,
        crop_contrast_weight: float = 0.0,
        crop_projector: bool = True,
        crop_count: int = 1,
        obj_strain_weight: float = 0.0,
        obj_strain_dim: int = 9,
        tok_turn_weight: float = 0.0,
        tok_turn_dim: int = 5,
    ):
        super().__init__()
        if crop_count < 1:
            raise ValueError("Crop count must be at least one")
        if bert.n_heads % 2:
            raise ValueError("Pretraining requires even attention heads")
        if section_contrast_weight < 0:
            raise ValueError("Section contrast weight must be nonnegative")
        self.bert = bert
        self.section_contrast_weight = section_contrast_weight
        self.strain_weight = strain_weight
        self.crop_contrast_weight = crop_contrast_weight
        self.crop_count = crop_count
        self.obj_strain_weight = obj_strain_weight
        self.tok_turn_weight = tok_turn_weight
        width = bert.d_model // 2
        self.decoder_projection = nn.Linear(bert.d_model, width, bias=False)
        self.decoder_mask = nn.Parameter(torch.randn(1, width) * 0.02)
        self.decoder = nn.ModuleList(
            [
                EncoderLayer(
                    width,
                    bert.n_heads // 2,
                    bert.config.dim_feedforward // 2,
                    0.0,
                    is_global=False,
                    local_window_size=32,
                    activation_checkpointing=False,
                    use_flash=bert.use_flash,
                )
                for _ in range(2)
            ]
        )
        self.decoder_norm = RMSNorm(width)
        self.mlm_head = MaskedLMHead(bert.mode, width, excluded=bert.excluded_features)
        self.strain_head = (
            nn.Linear(bert.d_model, len(bert.mode.strains)) if strain_weight > 0 else None
        )
        self.crop_proj = (
            nn.Sequential(
                nn.Linear(bert.d_model, bert.d_model, bias=False),
                RMSNorm(bert.d_model),
                nn.GELU(),
                nn.Linear(bert.d_model, 256, bias=False),
            )
            if crop_contrast_weight > 0 and crop_projector
            else None
        )
        self.obj_strain_head = (
            nn.Linear(bert.d_model, obj_strain_dim) if obj_strain_weight > 0 else None
        )
        self.tok_turn_head = (
            nn.Linear(bert.d_model, tok_turn_dim) if tok_turn_weight > 0 else None
        )

    def _contrast_loss(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        contrast_groups: torch.Tensor,
        tau: float = 0.1,
    ) -> torch.Tensor:
        a = F.normalize(a.float() - a.float().mean(0).detach(), dim=-1)
        b = F.normalize(b.float() - b.float().mean(0).detach(), dim=-1)
        logits = (a @ b.T) / tau
        related = (contrast_groups[:, None] == contrast_groups[None]).any(-1)
        related &= ~torch.eye(len(a), dtype=torch.bool, device=a.device)
        logits = logits.masked_fill(related, float("-inf"))
        labels = torch.arange(len(a), device=a.device)
        return (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        ) * 0.5

    def forward_packed(
        self,
        packed_vectors: torch.Tensor,
        masked_idx: torch.Tensor,
        cu_seqlens: torch.Tensor,
        positions: torch.Tensor,
        visible_idx: torch.Tensor,
        visible_positions: torch.Tensor,
        visible_cu_seqlens: torch.Tensor,
        contrast_groups: torch.Tensor,
        crop_vectors: torch.Tensor | None = None,
        crop_cu_seqlens: torch.Tensor | None = None,
        crop_positions: torch.Tensor | None = None,
    ):
        global_embeddings: list[torch.Tensor] = []
        sections: list[torch.Tensor] = []
        encoded = self.bert._encode(
            self.bert._tokenize(
                packed_vectors[visible_idx], visible_cu_seqlens, visible_positions
            ),
            visible_cu_seqlens,
            positions,
            global_embeddings=global_embeddings,
            rotary_indices=visible_positions,
            section_embeddings=sections,
        )
        full = (
            self.decoder_mask.to(encoded.dtype).expand(len(packed_vectors), -1).clone()
        )
        full = full.index_copy(0, visible_idx, self.decoder_projection(encoded))
        freqs = self.bert._rotary_freqs(full, cu_seqlens, positions)
        for layer in self.decoder:
            full = layer(
                full,
                rotary_freqs=freqs,
                cu_seqlens=cu_seqlens,
                max_seqlen=positions.shape[0],
            )
        first, second = torch.stack(sections).mean(0).unbind(0)
        contrast = self._contrast_loss(first, second, contrast_groups, tau=0.1)
        pooled = torch.stack(global_embeddings).mean(0)

        crop_contrast = torch.zeros((), device=pooled.device, dtype=torch.float32)
        if self.crop_contrast_weight > 0 and crop_vectors is not None:
            assert crop_cu_seqlens is not None and crop_positions is not None
            crop_globals: list[torch.Tensor] = []
            self.bert._encode(
                self.bert._tokenize(crop_vectors, crop_cu_seqlens),
                crop_cu_seqlens,
                crop_positions,
                global_embeddings=crop_globals,
            )
            crop_pooled = torch.stack(crop_globals).mean(0)
            if self.crop_proj is not None:
                proj_dtype = cast(nn.Linear, self.crop_proj[0]).weight.dtype
                z_full = self.crop_proj(pooled.to(proj_dtype))
                z_crop = self.crop_proj(crop_pooled.to(proj_dtype))
            else:
                z_full = pooled
                z_crop = crop_pooled
            crop_contrast = torch.stack(
                [
                    self._contrast_loss(z_full, z, contrast_groups, tau=0.1)
                    for z in z_crop.chunk(self.crop_count)
                ]
            ).mean()

        out: dict[str, Any] = {
            "mlm": self.mlm_head(self.decoder_norm(full[masked_idx])),
            "contrast": contrast,
            "crop_contrast": crop_contrast,
        }
        if self.strain_head is not None:
            out["strain"] = self.strain_head(pooled)
        if self.obj_strain_head is not None:
            out["obj_strain"] = self.obj_strain_head(
                encoded.to(self.obj_strain_head.weight.dtype)
            )
        if self.tok_turn_head is not None:
            out["tok_turn"] = self.tok_turn_head(
                encoded.to(self.tok_turn_head.weight.dtype)
            )
        return out, packed_vectors[masked_idx]
