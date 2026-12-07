"""v3/v4 損失関数: Stage 1 MRL + Stage 2 Listwise CE + sarashina2.2-1b KL 蒸留 + 任意 Hard-Negative Margin。

高速化改善:
- `bool(...any())` および毎ステップの `.item()` による GPU⇄CPU 同期ストールを完全撤去。
- ログ出力ステップのみ `materialize_metrics=True` で一括転送する。
- Step 4 / v4 向けに、Top-16 内で「gold vs 最強の誤候補」を引き離す軽量 Pairwise Logistic Loss
  (`hard_margin_weight`) をオプション搭載。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def suzuri_v3_loss(
    outputs: dict[str, torch.Tensor],
    targets: torch.Tensor,
    cand_mask: torch.Tensor,
    mrl_dims: list[int],
    teacher_valid: torch.Tensor | None = None,
    kl_temp: float = 2.0,
    kl_weight: float = 0.0,
    stage1_weight: float = 0.5,
    hard_margin_weight: float = 0.0,
    materialize_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float] | None]:
    ctx = outputs["context_vec"].float()
    cands = outputs["cand_vecs"].float()
    temp = outputs["temperature"].float()
    prior_contrib = outputs["prior_contrib"].detach().float()

    # 1. Stage 1 MRL Loss（prior 加算残差として純粋文脈弁別を学習: 静的頻度の二重学習を防止）
    mrl_loss = ctx.new_tensor(0.0)
    valid_dims = [d for d in mrl_dims if d <= ctx.shape[-1]] or [ctx.shape[-1]]
    for dim in valid_dims:
        c_sub = F.normalize(ctx[:, :dim], p=2, dim=-1, eps=1e-5)
        e_sub = F.normalize(cands[:, :, :dim], p=2, dim=-1, eps=1e-5)
        logits_sub = temp * torch.einsum("bd,bkd->bk", c_sub, e_sub) + prior_contrib
        logits_sub = logits_sub.masked_fill(~cand_mask, -1e4)
        mrl_loss = mrl_loss + F.cross_entropy(logits_sub, targets)
    mrl_loss = mrl_loss / len(valid_dims)

    # 2. Stage 1 Full-List KL 蒸留（全候補 cand_mask に対して教師分布を直接注入）
    s1_kl_loss = ctx.new_tensor(0.0)
    if (
        kl_weight > 0.0
        and "teacher_full_logits" in outputs
        and teacher_valid is not None
    ):
        t_full = outputs["teacher_full_logits"].float().masked_fill(~cand_mask, -1e4)
        t_top3_full = t_full.topk(min(3, t_full.shape[-1]), dim=-1).indices
        gold_in_t_top3_full = (t_top3_full == targets.unsqueeze(1)).any(dim=-1)
        s1_kl_active_f = (teacher_valid & gold_in_t_top3_full).float()
        s1_full_logits = outputs["stage1_with_prior"].float().masked_fill(~cand_mask, -1e4)
        p_t_full = F.softmax(t_full / kl_temp, dim=-1)
        log_p_s1 = F.log_softmax(s1_full_logits / kl_temp, dim=-1)
        s1_kl_per = F.kl_div(log_p_s1, p_t_full, reduction="none").sum(dim=-1)
        s1_kl_loss = (
            (s1_kl_per * s1_kl_active_f).sum() / s1_kl_active_f.sum().clamp_min(1.0)
        ) * (kl_temp * kl_temp)

    # 3. Stage 2 Listwise CE（オンライン Top-16、ホスト同期なしマスク平均）
    top_mask = outputs["topk_mask"]
    top_logits = outputs["final_top_logits"].float().masked_fill(~top_mask, -1e4)
    top_targets = outputs["topk_targets"]
    active = outputs["stage2_active"]
    active_f = active.float()
    ce_per = F.cross_entropy(top_logits, top_targets, reduction="none")
    stage2_loss = (ce_per * active_f).sum() / active_f.sum().clamp_min(1.0)

    # 4. Stage 2 Shortlist KL 蒸留（T=2、gold が教師 Top-3 内のサンプルのみ・同期ゼロ）
    s2_kl_loss = ctx.new_tensor(0.0)
    kl_ratio_t = ctx.new_tensor(0.0)
    if (
        kl_weight > 0.0
        and "teacher_top_logits" in outputs
        and teacher_valid is not None
    ):
        t_logits = outputs["teacher_top_logits"].float()
        t_masked = t_logits.masked_fill(~top_mask, -1e4)
        t_top3 = t_masked.topk(min(3, t_masked.shape[-1]), dim=-1).indices
        gold_in_t_top3 = (t_top3 == top_targets.unsqueeze(1)).any(dim=-1)
        kl_active = active & teacher_valid & gold_in_t_top3
        kl_active_f = kl_active.float()
        kl_ratio_t = kl_active_f.mean()

        p_teacher = F.softmax(t_masked / kl_temp, dim=-1)
        log_p_student = F.log_softmax(top_logits / kl_temp, dim=-1)
        kl_per = F.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=-1)
        s2_kl_loss = ((kl_per * kl_active_f).sum() / kl_active_f.sum().clamp_min(1.0)) * (
            kl_temp * kl_temp
        )

    # 5. Hard-Negative Pairwise Logistic Loss（Top-16 内で gold vs 最強の誤候補）
    hard_loss = ctx.new_tensor(0.0)
    if hard_margin_weight > 0.0:
        b, k_top = top_logits.shape
        gold_mask = F.one_hot(top_targets, num_classes=k_top).bool()
        gold_logit = top_logits.gather(1, top_targets.unsqueeze(1)).squeeze(1)
        wrong_mask = top_mask & (~gold_mask)
        has_wrong = wrong_mask.any(dim=-1)
        strongest_wrong = top_logits.masked_fill(~wrong_mask, -1e4).max(dim=-1).values
        pair_per = F.softplus(-(gold_logit - strongest_wrong))
        pair_active_f = (active & has_wrong).float()
        hard_loss = (pair_per * pair_active_f).sum() / pair_active_f.sum().clamp_min(1.0)

    # v4-a KL 配分: Stage 1 Full-List = 1.0 * kl_weight (max 0.50), Stage 2 Shortlist = 0.7 * kl_weight (max 0.35)
    total = (
        stage1_weight * mrl_loss
        + kl_weight * s1_kl_loss
        + stage2_loss
        + (0.7 * kl_weight) * s2_kl_loss
        + hard_margin_weight * hard_loss
    )

    if not materialize_metrics:
        return total, None

    with torch.no_grad():
        s1_preds = outputs["stage1_with_prior"].float().masked_fill(~cand_mask, -1e9).argmax(dim=-1)
        full_preds = outputs["final_logits"].float().masked_fill(~cand_mask, -1e9).argmax(dim=-1)
        packed = torch.stack(
            [
                total.detach(),
                mrl_loss.detach(),
                stage2_loss.detach(),
                s1_kl_loss.detach(),
                s2_kl_loss.detach(),
                kl_ratio_t.detach(),
                hard_loss.detach(),
                (s1_preds == targets).float().mean(),
                (full_preds == targets).float().mean(),
                outputs["stage2_deltas"].float().abs().mean(),
            ]
        ).cpu().tolist()

    metrics = {
        "loss": float(packed[0]),
        "mrl_loss": float(packed[1]),
        "stage2_loss": float(packed[2]),
        "s1_kl_loss": float(packed[3]),
        "kl_loss": float(packed[4]),
        "kl_ratio": float(packed[5]),
        "hard_loss": float(packed[6]),
        "s1_top1": float(packed[7]),
        "top1_acc": float(packed[8]),
        "delta_abs": float(packed[9]),
    }
    return total, metrics
