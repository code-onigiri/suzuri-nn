"""Muon (形状バッチ化 Newton-Schulz 直交化) + Fused AdamW ハイブリッドオプティマイザ。

2 次元の隠れ重み行列には高速収束の Muon を適用し、
Embedding・1 次元パラメータ・バイアス・出力ヘッドには AdamW (`fused=True` on CUDA) を適用する。
"""

from __future__ import annotations

import torch
from torch.optim import AdamW, Optimizer


@torch.no_grad()
def _zeropower_via_newtonschulz5_batched(gs: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """同形状の行列群 `[N, R, C]` をバッチ `bmm` で一括 5-step Newton-Schulz 直交化する。"""
    assert gs.ndim == 3
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = gs.float()
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7
    x = x / norms
    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(1, 2)
    return x.to(gs.dtype)


class Muon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            # 同一 (shape, dtype, device) ごとにグルーピングして Newton-Schulz を一括 bmm 化
            buckets: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(g)
                    state["momentum_buffer"] = buf
                buf.mul_(beta).add_(g)
                update = g + beta * buf
                key = (tuple(p.shape), p.dtype, p.device)
                buckets.setdefault(key, []).append((p, update))

            for (shape, _dtype, _dev), items in buckets.items():
                ps = [p for p, _ in items]
                stacked = torch.stack([u for _, u in items], dim=0)
                orths = _zeropower_via_newtonschulz5_batched(stacked, steps=ns_steps)
                scale = max(1.0, shape[0] / shape[1]) ** 0.5
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_add_(ps, list(orths.unbind(0)), alpha=-lr * scale)
        return loss


class HybridMuonAdamW:
    """2D 隠れ重みに Muon、その他に Fused AdamW を振り分けるラッパー。"""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.02,
        adamw_lr: float = 1e-3,
        weight_decay: float = 0.01,
    ) -> None:
        muon_params = []
        adamw_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_hidden_2d = (
                p.ndim == 2
                and "tok_embed" not in name
                and "out_head" not in name
                and min(p.shape) >= 8
            )
            if is_hidden_2d:
                muon_params.append(p)
            else:
                adamw_params.append(p)

        self.optimizers: list[Optimizer] = []
        if muon_params:
            self.optimizers.append(
                Muon(muon_params, lr=muon_lr, weight_decay=weight_decay)
            )
        if adamw_params:
            use_fused = all(p.is_cuda for p in adamw_params)
            try:
                self.optimizers.append(
                    AdamW(
                        adamw_params,
                        lr=adamw_lr,
                        weight_decay=weight_decay,
                        fused=use_fused,
                    )
                )
            except Exception:
                self.optimizers.append(
                    AdamW(adamw_params, lr=adamw_lr, weight_decay=weight_decay)
                )

    def zero_grad(self) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def state_dict(self) -> list[dict]:
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states: list[dict]) -> None:
        for opt, st in zip(self.optimizers, states):
            opt.load_state_dict(st)
