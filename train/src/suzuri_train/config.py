"""モデル・学習設定 v3（Rust `ModelConfig` と 100% 一致）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 256
    d_embed: int = 128
    mrl_dims: list[int] = field(default_factory=lambda: [32, 64, 128])
    n_fast_layers: int = 4
    n_fast_heads: int = 8
    n_global_slots: int = 8
    n_cand_layers: int = 2
    n_rerank_layers: int = 2
    max_global_chunks: int = 64
    max_chunk_tokens: int = 96
    max_cand_tokens: int = 64
    stage1_topk: int = 16
    max_local_mem_tokens: int = 32
    n_cross_heads: int = 4

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_fast_heads == 0
        return self.d_model // self.n_fast_heads

    @property
    def cross_head_dim(self) -> int:
        assert self.d_embed % self.n_cross_heads == 0
        return self.d_embed // self.n_cross_heads


@dataclass
class TrainConfig:
    batch_size: int = 64
    max_steps: int = 12000
    muon_lr: float = 0.02
    adamw_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 600
    grad_clip: float = 1.0
    annotation_drop_prob: float = 0.25
    prior_drop_prob: float = 0.0
    global_shuffle_prob: float = 0.50
    kl_temp: float = 2.0
    kl_weight_max: float = 0.5
    hard_margin_weight: float = 0.10
    ema_decay: float = 0.999


def load_configs(toml_path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    with open(toml_path, "rb") as f:
        raw = tomllib.load(f)
    m = ModelConfig(**raw.get("model", {}))
    t = TrainConfig(**raw.get("train", {}))
    return m, t
