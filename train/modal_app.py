"""Modal GPU フルパイプラインランナー v3:
1. データ & コーパス頻度テーブル生成 (FineWeb2-Edu 60% + Wiki 30% + 青空新字新仮名 10%)
2. `sbintuitions/sarashina2.2-1b` (MIT) オフライン 2-View LCP KV-cache 蒸留
3. Stage 2 Multi-Head Cross-Attention + 16k 単漢字語彙 + KL 蒸留 + EMA 学習 & 書き出し

使い方:
  # 1% スモークゲート（~5 分で全 3 ゲート検証 + parity_ref.json 生成）
  uvx modal run modal_app.py --mode smoke-v3

  # 本番 v3 ワンショット実行（25 万サンプル + sarashina2.2-1b 蒸留 + 12,000 step）
  uvx modal run modal_app.py --mode v3
"""

from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("suzuri-nn-pipeline-v3")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "numpy>=1.26",
        "datasets>=3.0",
        "sudachipy>=0.6",
        "sudachidict-core>=20240409",
        "transformers>=4.45",
        "accelerate>=0.34",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
    )
    .env(
        {
            "PYTHONPATH": "/root",
            "HF_HOME": "/artifacts/hf_cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir("src/suzuri_train", remote_path="/root/suzuri_train")
    .add_local_dir("configs", remote_path="/root/configs")
)

vol = modal.Volume.from_name("suzuri-nn-artifacts", create_if_missing=True)


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    timeout=60 * 60 * 3,
    volumes={"/artifacts": vol},
)
def build_data_v3_remote(
    max_samples: int = 250_000,
    max_wiki_articles: int = 100_000,
    dataset_name: str = "train_v3.jsonl",
    freq_name: str = "freq_v3.json",
    rebuild: bool = False,
) -> tuple[str, str]:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.dataset_builder import build_hf_dataset_v3
    from suzuri_train.fetch_dicts import download_skk_dicts
    from suzuri_train.wiki_dict import build_wiki_skk_dict

    dict_dir = Path("/artifacts/skk_dicts")
    wiki_dict_path = dict_dir / "SKK-JISYO.wiki.clean"
    data_dir = Path("/artifacts/data_v3")
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = data_dir / dataset_name
    freq_path = data_dir / freq_name

    if dataset_path.exists() and freq_path.exists() and not rebuild:
        print(f"Reusing existing v3 dataset & freq_table: {dataset_path}, {freq_path}", flush=True)
        return str(dataset_path), str(freq_path)

    download_skk_dicts(dict_dir)
    if not wiki_dict_path.exists():
        build_wiki_skk_dict(wiki_dict_path, max_articles=max_wiki_articles)
    build_hf_dataset_v3(
        dict_dir=dict_dir,
        out_jsonl=dataset_path,
        freq_table_out=freq_path,
        extra_dicts=[wiki_dict_path],
        max_samples=max_samples,
        require_sudachi=True,
    )
    vol.commit()
    return str(dataset_path), str(freq_path)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 60 * 4,
    volumes={"/artifacts": vol},
)
def distill_v3_remote(
    in_name: str = "train_v3.jsonl",
    out_name: str = "train_v3_distilled.jsonl",
    min_val_top1: float = 0.55,
    rebuild: bool = False,
) -> str:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.teacher_distill import distill_dataset_jsonl

    data_dir = Path("/artifacts/data_v3")
    in_path = data_dir / in_name
    out_path = data_dir / out_name

    if rebuild and out_path.exists():
        out_path.unlink()

    distill_dataset_jsonl(
        in_jsonl=in_path,
        out_jsonl=out_path,
        min_teacher_val_top1=min_val_top1,
        resume=not rebuild,
        on_checkpoint=vol.commit,
        commit_every=15_000,
    )
    vol.commit()
    return str(out_path)


@app.function(
    image=image,
    gpu="L4",
    cpu=6,
    memory=24576,
    timeout=60 * 60 * 6,
    volumes={"/artifacts": vol},
)
def train_v3_remote(
    config_name: str = "base.toml",
    steps: int = 12_000,
    dataset_name: str = "train_v3_distilled.jsonl",
    freq_name: str = "freq_v3.json",
    out_subdir: str = "v3",
) -> str:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.train import run_training_v3

    dict_dir = Path("/artifacts/skk_dicts")
    wiki_dict_path = dict_dir / "SKK-JISYO.wiki.clean"
    data_dir = Path("/artifacts/data_v3")
    dataset_path = data_dir / dataset_name
    freq_path = data_dir / freq_name
    out_dir = Path("/artifacts/models") / out_subdir

    run_training_v3(
        config_path=Path("/root/configs") / config_name,
        out_dir=out_dir,
        dataset_path=dataset_path,
        dict_dir=dict_dir,
        freq_table_path=freq_path if freq_path.exists() else None,
        extra_dicts=[wiki_dict_path] if wiki_dict_path.exists() else None,
        steps=steps,
        quantize_i8=True,
        num_workers=4,
        on_checkpoint=vol.commit,
    )
    vol.commit()
    return str(out_dir)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 20,
    volumes={"/artifacts": vol},
)
def gate1_ajimee_remote(
    teacher_model_name: str = "sbintuitions/sarashina2.2-1b",
    trace_name: str = "ajimee_v3_traces.jsonl",
) -> None:
    import json
    import sys
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.teacher_distill import score_views_batched_lcp

    def _lev(a: str, b: str) -> int:
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            curr = [i] + [0] * len(b)
            for j, cb in enumerate(b, 1):
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
            prev = curr
        return prev[-1]

    def _min_cer(refs: list[str], hyp: str) -> float:
        return min(_lev(r, hyp) / max(1, len(r)) for r in refs)

    trace_path = Path("/artifacts/data_v3") / trace_name
    items = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    print(f"[Gate 1] Loaded {len(items)} AJIMEE items from {trace_path}", flush=True)

    device = "cuda"
    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(teacher_model_name, use_fast=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(teacher_model_name, dtype=dtype).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(teacher_model_name, torch_dtype=dtype).to(device)
    model.eval()

    # --- 1. Frozen-v3-prefix replay (exact same visible prefix & candidate list) ---
    t0 = time.perf_counter()
    views: list[tuple[str, str, list[str]]] = []
    meta: list[dict] = []
    for it in items:
        for seg in it["segments"]:
            if seg["type"] != "conv":
                continue
            surfs = [c[0] for c in seg["cands"]]
            views.append((seg["v3_left"], "", surfs))
            meta.append(seg)

    all_scores = score_views_batched_lcp(
        model, tok, views, device=device, prefill_batch_size=32, suf_batch_size=256, verify_first_n=4
    )
    dt = time.perf_counter() - t0
    print(f"[Gate 1] Scored {len(views)} frozen-prefix spans in {dt:.2f}s ({len(views) / max(dt, 1e-6):.1f} span/s)", flush=True)

    for label, p_w in [("Teacher Only (frozen-v3 prefix)", 0.0), ("Teacher + Prior (frozen-v3 prefix)", 1.0)]:
        t1 = t3 = 0
        mrr = 0.0
        rescued_all = rescued_r23 = regressed = 0
        for seg, sc in zip(meta, all_scores):
            cands = seg["cands"]
            gold = seg["gold"]
            v3_rank = int(seg["v3_rank"])
            comb = [
                sc[k] + p_w * (2.0 * float(cands[k][2]) + 0.5 * float(cands[k][1]))
                for k in range(len(cands))
            ]
            order = sorted(range(len(cands)), key=lambda k: -comb[k])
            ranked_surfs = [cands[k][0] for k in order]
            r = ranked_surfs.index(gold) + 1
            if r == 1:
                t1 += 1
                if v3_rank > 1:
                    rescued_all += 1
                    if v3_rank <= 3:
                        rescued_r23 += 1
            else:
                if v3_rank == 1:
                    regressed += 1
            if r <= 3:
                t3 += 1
            mrr += 1.0 / r
        n = len(meta)
        print(
            f"=== {label} ===\n"
            f"  Span Top-1 = {t1 / n * 100:.2f}% ({t1}/{n}) | Top-3 = {t3 / n * 100:.2f}% | MRR = {mrr / n:.4f}\n"
            f"  vs v3: rescued={rescued_all}/160 (from rank2-3: {rescued_r23}/126), regressed={regressed}/457, net={rescued_all - regressed:+d}",
            flush=True,
        )

    # --- 2. Autoregressive Rollout (own predicted prefix, NO right, NO global) ---
    for label, p_w in [("Teacher Only (AR rollout)", 0.0), ("Teacher + Prior (AR rollout)", 1.0)]:
        t1 = t3 = n_sp = 0
        mrr = 0.0
        cer_all = cer_ctx = cer_noctx = 0.0
        em_all = em_ctx = em_noctx = 0
        n_ctx = n_noctx = 0
        # バッチ単位でアイテムを並列ロールアウト（各ステップ全アクティブアイテムを1バッチで採点）
        states = [
            {
                "item": it,
                "pos": 0,
                "committed": it["context_text"],
                "hyp": "",
            }
            for it in items
        ]
        while True:
            batch_views = []
            active_idx = []
            for idx, st in enumerate(states):
                segs = st["item"]["segments"]
                while st["pos"] < len(segs) and segs[st["pos"]]["type"] != "conv":
                    txt = segs[st["pos"]]["text"]
                    st["committed"] += txt
                    st["hyp"] += txt
                    st["pos"] += 1
                if st["pos"] < len(segs):
                    seg = segs[st["pos"]]
                    surfs = [c[0] for c in seg["cands"]]
                    batch_views.append((st["committed"], "", surfs))
                    active_idx.append(idx)
            if not active_idx:
                break
            b_scores = score_views_batched_lcp(
                model, tok, batch_views, device=device, prefill_batch_size=32, suf_batch_size=256
            )
            for idx, sc in zip(active_idx, b_scores):
                st = states[idx]
                seg = st["item"]["segments"][st["pos"]]
                cands = seg["cands"]
                gold = seg["gold"]
                comb = [
                    sc[k] + p_w * (2.0 * float(cands[k][2]) + 0.5 * float(cands[k][1]))
                    for k in range(len(cands))
                ]
                order = sorted(range(len(cands)), key=lambda k: -comb[k])
                ranked_surfs = [cands[k][0] for k in order]
                r = ranked_surfs.index(gold) + 1
                n_sp += 1
                if r == 1:
                    t1 += 1
                if r <= 3:
                    t3 += 1
                mrr += 1.0 / r
                pred = ranked_surfs[0]
                st["committed"] += pred
                st["hyp"] += pred
                st["pos"] += 1

        for st in states:
            it = st["item"]
            cer = _min_cer(it["expected_output"], st["hyp"])
            em = int(st["hyp"] in it["expected_output"])
            cer_all += cer
            em_all += em
            if it["context_text"]:
                n_ctx += 1
                cer_ctx += cer
                em_ctx += em
            else:
                n_noctx += 1
                cer_noctx += cer
                em_noctx += em
        n_it = len(states)
        print(
            f"=== {label} ===\n"
            f"  Overall ({n_it:3d}): MinCER = {cer_all / n_it * 100:.2f}% | Exact@1 = {em_all}/{n_it} ({em_all / n_it * 100:.1f}%)\n"
            f"  WithCtx ({n_ctx:3d}): MinCER = {cer_ctx / max(1, n_ctx) * 100:.2f}% | Exact@1 = {em_ctx}/{n_ctx} ({em_ctx / max(1, n_ctx) * 100:.1f}%)\n"
            f"  NoCtx   ({n_noctx:3d}): MinCER = {cer_noctx / max(1, n_noctx) * 100:.2f}% | Exact@1 = {em_noctx}/{n_noctx} ({em_noctx / max(1, n_noctx) * 100:.1f}%)\n"
            f"  Spans ({n_sp}): Top-1 = {t1 / n_sp * 100:.2f}% ({t1}/{n_sp}) | Top-3 = {t3 / n_sp * 100:.2f}% | MRR = {mrr / n_sp:.4f}",
            flush=True,
        )


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 15,
    volumes={"/artifacts": vol},
)
def gate_wy_remote(bench_real: bool = True) -> dict[str, float]:
    """Verify exact forward/backward parity of `delta_wy` vs `delta_serial` and benchmark L4 step/s."""
    import sys
    import time
    import torch
    from torch.utils.data import DataLoader

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.config import load_configs
    from suzuri_train.losses import suzuri_v3_loss
    from suzuri_train.model import SuzuriModel, delta_serial, delta_wy
    from suzuri_train.optim import HybridMuonAdamW
    from suzuri_train.tokenizer import Tokenizer
    from suzuri_train.train import (
        RerankDatasetV3,
        _forward_packed,
        _load_jsonl_dataset,
        _to_device,
        collate_rerank_batch_v3,
    )

    def _make_masks(b: int, t: int, device: torch.device) -> list[tuple[str, torch.Tensor]]:
        masks = []
        masks.append(("all_valid", torch.ones((b, t), dtype=torch.bool, device=device)))
        masks.append(("all_pad", torch.zeros((b, t), dtype=torch.bool, device=device)))
        if t >= 2:
            m_tr = torch.ones((b, t), dtype=torch.bool, device=device)
            m_tr[:, t // 2 :] = False
            masks.append(("trailing_pad", m_tr))
        if t >= 4:
            m_in = torch.ones((b, t), dtype=torch.bool, device=device)
            m_in[:, t // 3 : (2 * t) // 3] = False
            masks.append(("interior_pad", m_in))
        return masks

    def _check_parity(
        label: str,
        device: torch.device,
        dtype: torch.dtype,
        compute_dtype: torch.dtype | None,
        use_bf16_autocast: bool,
        fwd_tol: float,
        bwd_tol: float,
        chunk_c: int = 64,
    ) -> tuple[float, float]:
        torch.manual_seed(1234)
        max_fwd = 0.0
        max_bwd = 0.0
        b, h, hd = 4, 8, 32
        for t in (1, 17, 33, 64):
            for mname, mask in _make_masks(b, t, device):
                q0 = torch.nn.functional.normalize(
                    torch.randn((b, t, h, hd), device=device, dtype=dtype), p=2, dim=-1
                )
                k0 = torch.nn.functional.normalize(
                    torch.randn((b, t, h, hd), device=device, dtype=dtype), p=2, dim=-1
                )
                v0 = torch.randn((b, t, h, hd), device=device, dtype=dtype) * 0.5
                a0 = torch.randn((b, t, h), device=device, dtype=dtype) + 1.5
                b0 = torch.sigmoid(torch.randn((b, t, h), device=device, dtype=dtype))
                g0 = torch.nn.functional.silu(
                    torch.randn((b, t, h, hd), device=device, dtype=dtype)
                )
                dy = torch.randn((b, t, h, hd), device=device, dtype=dtype)

                s_in = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, a0, b0, g0)]
                w_in = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, a0, b0, g0)]

                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16_autocast
                ):
                    ys = delta_serial(*s_in, mask)
                    yw = delta_wy(*w_in, mask, C=chunk_c, compute_dtype=compute_dtype)

                (ys.float() * dy.float()).sum().backward()
                (yw.float() * dy.float()).sum().backward()

                fd = (ys.float() - yw.float()).abs().max().item()
                max_fwd = max(max_fwd, fd)
                if fd > fwd_tol:
                    raise AssertionError(
                        f"[{label}] T={t} {mname} C={chunk_c}: fwd diff {fd:.3e} > {fwd_tol:.3e}"
                    )
                for idx, (ts, tw) in enumerate(zip(s_in, w_in)):
                    gd = (ts.grad.float() - tw.grad.float()).abs().max().item()
                    max_bwd = max(max_bwd, gd)
                    if gd > bwd_tol:
                        raise AssertionError(
                            f"[{label}] T={t} {mname} C={chunk_c} grad[{idx}]: {gd:.3e} > {bwd_tol:.3e}"
                        )
        print(
            f"[gate-wy] {label} (C={chunk_c}): PASS max_fwd={max_fwd:.3e}, max_bwd={max_bwd:.3e}",
            flush=True,
        )
        return max_fwd, max_bwd

    # 1. Exact algebra check on CPU FP64 (both single-chunk C=64 and multi-chunk C=16)
    _check_parity("cpu_fp64_1chunk", torch.device("cpu"), torch.float64, None, False, 1e-10, 1e-10, chunk_c=64)
    _check_parity("cpu_fp64_mchunk", torch.device("cpu"), torch.float64, None, False, 1e-10, 1e-10, chunk_c=16)

    # 2. GPU FP32 (TF32 off) & GPU BF16 (production)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    _check_parity("cuda_fp32_notf32", torch.device("cuda"), torch.float32, torch.float32, False, 5e-5, 2e-4, chunk_c=64)
    _check_parity("cuda_fp32_mchunk", torch.device("cuda"), torch.float32, torch.float32, False, 5e-5, 2e-4, chunk_c=32)
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    _check_parity("cuda_bf16_prod", torch.device("cuda"), torch.float32, torch.float32, True, 3e-2, 5e-2, chunk_c=64)

    out_stats: dict[str, float] = {"parity_pass": 1.0}
    if not bench_real:
        return out_stats

    # 3. Real L4 benchmark on packed batches from train_v3_distilled.jsonl
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    mcfg, tcfg = load_configs(Path("/root/configs/base.toml"))
    ds_path = Path("/artifacts/data_v3/train_v3_distilled.jsonl")
    tok_path = Path("/artifacts/models/v3/tokenizer.sztk")
    rows = _load_jsonl_dataset(ds_path, max_rows=3200)
    tok = Tokenizer.load(tok_path)
    ds = RerankDatasetV3(rows, tok, mcfg, tcfg, view_mode="train")
    loader = DataLoader(
        ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_rerank_batch_v3,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    # Pre-fetch 24 representative batches onto GPU to measure pure compute floor
    gpu_batches = []
    it = iter(loader)
    for _ in range(24):
        gpu_batches.append(_to_device(next(it), "cuda"))

    def _bench_gpu_resident(use_wy: bool, wy_c: int, label: str) -> float:
        model = SuzuriModel(mcfg).to("cuda")
        for lyr in model.fast_layers:
            lyr.use_wy = use_wy
            lyr.wy_chunk_size = wy_c
        opt = HybridMuonAdamW(model, muon_lr=tcfg.muon_lr, adamw_lr=tcfg.adamw_lr, weight_decay=tcfg.weight_decay)
        params = list(model.parameters())
        # Warmup 4 steps
        for b_idx in range(4):
            b = gpu_batches[b_idx]
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                o = _forward_packed(model, b, targets=b["targets"], teacher_logits=b["teacher_logits"])
                loss, _ = suzuri_v3_loss(o, b["targets"], b["cand_mask"], mcfg.mrl_dims, teacher_valid=b["teacher_valid"], kl_weight=0.5, hard_margin_weight=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tcfg.grad_clip)
            opt.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = 20
        for b_idx in range(4, 4 + n_steps):
            b = gpu_batches[b_idx]
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                o = _forward_packed(model, b, targets=b["targets"], teacher_logits=b["teacher_logits"])
                loss, _ = suzuri_v3_loss(o, b["targets"], b["cand_mask"], mcfg.mrl_dims, teacher_valid=b["teacher_valid"], kl_weight=0.5, hard_margin_weight=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tcfg.grad_clip)
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sps = n_steps / dt
        print(f"[bench-gpu] {label}: {sps:.2f} step/s ({dt / n_steps * 1000:.1f} ms/step)", flush=True)
        return sps

    sps_serial = _bench_gpu_resident(False, 64, "serial_loop (v3 baseline)")
    sps_wy64 = _bench_gpu_resident(True, 64, "delta_wy (C=64)")
    sps_wy32 = _bench_gpu_resident(True, 32, "delta_wy (C=32)")

    # Live DataLoader end-to-end throughput with delta_wy (C=64) + ContextKanjiIndex
    model = SuzuriModel(mcfg).to("cuda")
    opt = HybridMuonAdamW(model, muon_lr=tcfg.muon_lr, adamw_lr=tcfg.adamw_lr, weight_decay=tcfg.weight_decay)
    params = list(model.parameters())
    it = iter(loader)
    for _ in range(4):
        b = _to_device(next(it), "cuda")
        opt.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            o = _forward_packed(model, b, targets=b["targets"], teacher_logits=b["teacher_logits"])
            loss, _ = suzuri_v3_loss(o, b["targets"], b["cand_mask"], mcfg.mrl_dims, teacher_valid=b["teacher_valid"], kl_weight=0.5, hard_margin_weight=0.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, tcfg.grad_clip)
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    data_wait = 0.0
    n_live = 30
    for _ in range(n_live):
        tw0 = time.perf_counter()
        try:
            raw_b = next(it)
        except StopIteration:
            it = iter(loader)
            raw_b = next(it)
        data_wait += time.perf_counter() - tw0
        b = _to_device(raw_b, "cuda")
        opt.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            o = _forward_packed(model, b, targets=b["targets"], teacher_logits=b["teacher_logits"])
            loss, _ = suzuri_v3_loss(o, b["targets"], b["cand_mask"], mcfg.mrl_dims, teacher_valid=b["teacher_valid"], kl_weight=0.5, hard_margin_weight=0.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, tcfg.grad_clip)
        opt.step()
    torch.cuda.synchronize()
    dt_live = time.perf_counter() - t0
    sps_live = n_live / dt_live
    print(
        f"[bench-live] delta_wy(C=64) + ContextKanjiIndex: {sps_live:.2f} step/s "
        f"({dt_live / n_live * 1000:.1f} ms/step, data_wait={data_wait / n_live * 1000:.1f} ms/step, "
        f"speedup={sps_wy64 / max(sps_serial, 1e-6):.2f}x GPU)",
        flush=True,
    )
    out_stats.update(
        {
            "gpu_serial_sps": sps_serial,
            "gpu_wy64_sps": sps_wy64,
            "gpu_wy32_sps": sps_wy32,
            "live_wy64_sps": sps_live,
        }
    )
    return out_stats


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    timeout=60 * 60,
    volumes={"/artifacts": vol},
)
def build_clm_data_remote(
    target_train_tokens: int = 120_000_000,
    target_val_tokens: int = 1_500_000,
    train_name: str = "clm_train_120m.bin",
    val_name: str = "clm_val_1.5m.bin",
    rebuild: bool = False,
) -> tuple[str, str]:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import build_clm_token_shards

    data_dir = Path("/artifacts/data_v5")
    data_dir.mkdir(parents=True, exist_ok=True)
    train_bin = data_dir / train_name
    val_bin = data_dir / val_name
    tok_path = Path("/artifacts/models/v3/tokenizer.sztk")

    if train_bin.exists() and val_bin.exists() and not rebuild:
        print(f"[clm-data] Reusing existing token shards: {train_bin}, {val_bin}", flush=True)
        return str(train_bin), str(val_bin)

    build_clm_token_shards(
        tok_path=tok_path,
        out_train_bin=train_bin,
        out_val_bin=val_bin,
        target_train_tokens=target_train_tokens,
        target_val_tokens=target_val_tokens,
        num_workers=8,
    )
    vol.commit()
    return str(train_bin), str(val_bin)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 60 * 3,
    volumes={"/artifacts": vol},
)
def train_clm_pilot_remote(
    train_name: str = "clm_train_120m.bin",
    val_name: str = "clm_val_1.5m.bin",
    out_subdir: str = "v5_clm_pilot",
    total_steps: int = 3_000,
    batch_size: int = 32,
    grad_accum: int = 2,
    seq_len: int = 512,
    n_layers: int = 8,
    d_model: int = 384,
    n_heads: int = 12,
    ffn_hidden: int = 1024,
) -> dict[str, float]:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import DeltaLMConfig, run_clm_pretraining

    data_dir = Path("/artifacts/data_v5")
    train_bin = data_dir / train_name
    val_bin = data_dir / val_name
    tok_path = Path("/artifacts/models/v3/tokenizer.sztk")
    trace_path = Path("/artifacts/data_v3/ajimee_v3_traces.jsonl")
    out_dir = Path("/artifacts/models") / out_subdir

    cfg = DeltaLMConfig(
        vocab_size=16_384,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_hidden=ffn_hidden,
        conv_kernel=4,
        wy_chunk_size=64,
    )
    res = run_clm_pretraining(
        train_bin=train_bin,
        val_bin=val_bin,
        tok_path=tok_path,
        out_dir=out_dir,
        trace_path=trace_path,
        cfg=cfg,
        total_steps=total_steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        seq_len=seq_len,
        on_checkpoint=vol.commit,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=60 * 30,
    volumes={"/artifacts": vol},
)
def build_dev_20k_remote(
    target_spans: int = 20_000,
    out_name: str = "dev_20k_local.jsonl",
    rebuild: bool = False,
) -> str:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import build_dev_20k_local

    out_path = Path("/artifacts/data_v5") / out_name
    if out_path.exists() and not rebuild:
        print(f"[dev-20k] Reusing existing {out_path}", flush=True)
        return str(out_path)

    dict_dir = Path("/artifacts/skk_dicts")
    wiki_dict = dict_dir / "SKK-JISYO.wiki.clean"
    freq_path = Path("/artifacts/data_v3/freq_v3.json")
    build_dev_20k_local(
        dict_dir=dict_dir,
        out_jsonl=out_path,
        freq_table_path=freq_path,
        extra_dicts=[wiki_dict] if wiki_dict.exists() else None,
        target_spans=target_spans,
    )
    vol.commit()
    return str(out_path)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 25,
    volumes={"/artifacts": vol},
)
def g0_measure_remote(
    hydrogen_name: str = "hydrogen_bench_10k.jsonl",
    train_bin_name: str = "clm_train_120m.bin",
    teacher_model_name: str = "sbintuitions/sarashina2.2-1b",
) -> dict[str, float]:
    """G0: (1) Hydrogen 10k での教師 sarashina2.2-1b 天井計測 (左のみ/左右・全ジャンル・hard 監査)
           (2) SuzuriDeltaLM-21.7M の純 train 100-step 速度プロファイル (eager & torch.compile)"""
    import gc
    import json
    import sys
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.candidate_gen import generate_candidates
    from suzuri_train.clm import DeltaLMConfig, profile_clm_l4_100steps
    from suzuri_train.dataset_builder import load_freq_table
    from suzuri_train.fetch_dicts import load_merged_skk_dicts
    from suzuri_train.teacher_distill import score_views_batched_lcp

    summary: dict[str, float] = {}

    # --- Part 1: Teacher ceiling on Hydrogen 10k ---
    h_path = Path("/artifacts/data_v5") / hydrogen_name
    dict_dir = Path("/artifacts/skk_dicts")
    wiki_dict = dict_dir / "SKK-JISYO.wiki.clean"
    skk = load_merged_skk_dicts(dict_dir, extra_paths=[wiki_dict] if wiki_dict.exists() else None)
    freq_table = load_freq_table("/artifacts/data_v3/freq_v3.json")

    raw_rows = [json.loads(line) for line in open(h_path, "r", encoding="utf-8") if line.strip()]
    cand_cache: dict[str, list] = {}
    valid_items = []
    oov_ans = single_c = 0
    for r in raw_rows:
        rd = r["reading"]
        ans = r["answer"]
        cands = cand_cache.get(rd)
        if cands is None:
            cands = generate_candidates(skk, rd, max_candidates=48)
            cand_cache[rd] = cands
        if len(cands) < 2:
            single_c += 1
            continue
        ans_idx = next((i for i, c in enumerate(cands) if c.surface == ans), None)
        if ans_idx is None:
            oov_ans += 1
            continue
        priors = [
            2.0 * freq_table.get((rd, c.surface), c.prior_score * 0.25) + 0.5 * c.prior_score
            for c in cands
        ]
        valid_items.append(
            {
                "genre": r["genre"],
                "left": r["left"],
                "right": r["right"],
                "reading": rd,
                "answer": ans,
                "distractor": r.get("distractor", ""),
                "surfs": [c.surface for c in cands],
                "priors": priors,
                "ans_idx": ans_idx,
            }
        )

    n_total_raw = len(raw_rows)
    n_valid = len(valid_items)
    print(
        f"[G0-Hydrogen] Loaded {n_total_raw:,} rows -> valid={n_valid:,} (oov={oov_ans}, single={single_c})",
        flush=True,
    )

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(teacher_model_name, use_fast=True)
    try:
        t_model = AutoModelForCausalLM.from_pretrained(teacher_model_name, dtype=torch.bfloat16).to(device)
    except TypeError:
        t_model = AutoModelForCausalLM.from_pretrained(teacher_model_name, torch_dtype=torch.bfloat16).to(device)
    t_model.eval()

    t0 = time.perf_counter()
    views_left = [(it["left"], "", it["surfs"]) for it in valid_items]
    sc_left = score_views_batched_lcp(
        t_model, tok, views_left, device=device, prefill_batch_size=32, suf_batch_size=256, verify_first_n=4
    )
    dt_l = time.perf_counter() - t0
    print(f"[G0-Hydrogen] Teacher Left-Only scored {n_valid:,} items in {dt_l:.1f}s ({n_valid / dt_l:.1f} span/s)", flush=True)

    t1 = time.perf_counter()
    views_bi = [(it["left"], it["right"][:12], it["surfs"]) for it in valid_items]
    sc_bi = score_views_batched_lcp(
        t_model, tok, views_bi, device=device, prefill_batch_size=32, suf_batch_size=256, verify_first_n=0
    )
    dt_b = time.perf_counter() - t1
    print(f"[G0-Hydrogen] Teacher Bi-Ctx (L+R[:12]) scored {n_valid:,} items in {dt_b:.1f}s ({n_valid / dt_b:.1f} span/s)", flush=True)

    def _eval_mode(label: str, scores_list, pw: float) -> tuple[float, dict[str, tuple[int, int]]]:
        t1_c = t3_c = 0
        mrr = 0.0
        by_g: dict[str, list[int]] = {}
        hard_misses = []
        for it, sc in zip(valid_items, scores_list):
            pr = it["priors"]
            comb = [sc[k] + pw * pr[k] for k in range(len(pr))]
            order = sorted(range(len(pr)), key=lambda k: -comb[k])
            rk = order.index(it["ans_idx"]) + 1
            if rk == 1:
                t1_c += 1
            elif it["genre"] == "hard_homophones" and len(hard_misses) < 25:
                hard_misses.append((it["left"], it["reading"], it["right"], it["answer"], it["surfs"][order[0]], rk))
            if rk <= 3:
                t3_c += 1
            mrr += 1.0 / rk
            g_arr = by_g.setdefault(it["genre"], [0, 0])
            g_arr[1] += 1
            if rk == 1:
                g_arr[0] += 1
        top1 = t1_c / n_valid
        e2e = t1_c / n_total_raw
        hm_ok, hm_n = by_g.get("hard_homophones", [0, 1])
        dl_ok, dl_n = by_g.get("daily_life", [0, 1])
        bz_ok, bz_n = by_g.get("business", [0, 1])
        print(
            f"  [{label:26s}] Valid Top-1={top1 * 100:5.2f}% ({t1_c}/{n_valid}) | E2E={e2e * 100:5.2f}% | "
            f"Top-3={t3_c / n_valid * 100:5.2f}% | MRR={mrr / n_valid:.4f} | "
            f"hard={hm_ok / hm_n * 100:5.1f}% ({hm_ok}/{hm_n}) | daily={dl_ok / dl_n * 100:5.1f}% | biz={bz_ok / bz_n * 100:5.1f}%",
            flush=True,
        )
        if label == "Teacher Bi-Ctx + Prior":
            print("\n--- Hard Homophones Audit: Teacher Bi-Ctx + Prior Misses (first 25) ---", flush=True)
            for l, rd, r, ans, pred, rk in hard_misses:
                print(f"  「{l}」+[{rd}]+「{r}」 -> gold={ans}(#{rk}) / teacher={pred}", flush=True)
        return top1, {g: (v[0], v[1]) for g, v in by_g.items()}

    zeros = [[0.0] * len(it["surfs"]) for it in valid_items]
    print("\n=== G0-1: Teacher sarashina2.2-1b Ceiling on Hydrogen 10k ===", flush=True)
    _eval_mode("Prior-Only (2.0/0.5)", zeros, 1.0)
    t_l0, g_l0 = _eval_mode("Teacher Left-Only", sc_left, 0.0)
    t_l1, g_l1 = _eval_mode("Teacher Left + Prior", sc_left, 1.0)
    t_b0, g_b0 = _eval_mode("Teacher Bi-Ctx (L+R)", sc_bi, 0.0)
    t_b1, g_b1 = _eval_mode("Teacher Bi-Ctx + Prior", sc_bi, 1.0)

    summary["teacher_left_top1"] = t_l0
    summary["teacher_left_prior_top1"] = t_l1
    summary["teacher_bi_top1"] = t_b0
    summary["teacher_bi_prior_top1"] = t_b1
    summary["teacher_hard_left_prior"] = g_l1["hard_homophones"][0] / max(1, g_l1["hard_homophones"][1])
    summary["teacher_hard_bi_prior"] = g_b1["hard_homophones"][0] / max(1, g_b1["hard_homophones"][1])

    # Free teacher VRAM completely before profiling SuzuriDeltaLM
    del t_model, tok, sc_left, sc_bi
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # --- Part 2: Clean 100-step L4 throughput profile of SuzuriDeltaLM-21.7M ---
    print("\n=== G0-2: SuzuriDeltaLM-21.7M Clean 100-Step L4 Profile ===", flush=True)
    train_bin = Path("/artifacts/data_v5") / train_bin_name
    prof = profile_clm_l4_100steps(
        train_bin=train_bin,
        cfg=DeltaLMConfig(),
        batch_size=32,
        grad_accum=2,
        seq_len=512,
        warmup_steps=20,
        bench_steps=100,
        test_compile=True,
    )
    summary.update(prof)
    return summary


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def train_clm_g1_remote(
    total_steps: int = 3_663,
    out_subdir: str = "v5_g1",
    use_compile: bool = True,
) -> dict[str, float]:
    """G1: SuzuriDeltaLM-21.7M を 120M 非重複トークンで学習 (30M/60M/120M 保存) + 全ベンチ一括評価。"""
    import sys
    import torch

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import (
        DeltaLMConfig,
        SuzuriDeltaLM,
        eval_ajimee_delta_lm,
        eval_dev_skk_delta_lm,
        eval_suzuri_bench_delta_lm,
        run_clm_pretraining,
    )
    from suzuri_train.dataset_builder import load_freq_table
    from suzuri_train.fetch_dicts import load_merged_skk_dicts
    from suzuri_train.tokenizer import Tokenizer

    data_dir = Path("/artifacts/data_v5")
    train_bin = data_dir / "clm_train_120m.bin"
    val_bin = data_dir / "clm_val_1.5m.bin"
    tok_path = Path("/artifacts/models/v3/tokenizer.sztk")
    trace_path = Path("/artifacts/data_v3/ajimee_v3_traces.jsonl")
    dev20k_path = data_dir / "dev_20k_local.jsonl"
    out_dir = Path("/artifacts/models") / out_subdir

    cfg = DeltaLMConfig(
        vocab_size=16_384,
        d_model=384,
        n_layers=8,
        n_heads=12,
        ffn_hidden=1024,
        conv_kernel=4,
        wy_chunk_size=64,
    )
    res = run_clm_pretraining(
        train_bin=train_bin,
        val_bin=val_bin,
        tok_path=tok_path,
        out_dir=out_dir,
        trace_path=trace_path,
        cfg=cfg,
        total_steps=total_steps,
        batch_size=32,
        grad_accum=2,
        seq_len=512,
        use_compile=use_compile,
        milestone_tokens_m=(30, 60, 120),
        on_checkpoint=vol.commit,
    )

    # 30M -> 60M -> 120M のスケーリング曲線を 20k dev と suzuri-bench で一括計測
    tok = Tokenizer.load(tok_path)
    dict_dir = Path("/artifacts/skk_dicts")
    wiki_dict = dict_dir / "SKK-JISYO.wiki.clean"
    skk = load_merged_skk_dicts(dict_dir, extra_paths=[wiki_dict] if wiki_dict.exists() else None)
    freq_table = load_freq_table("/artifacts/data_v3/freq_v3.json")

    print("\n================ G1 SCALING CURVE (30M -> 60M -> 120M) ================", flush=True)
    eval_model = SuzuriDeltaLM(cfg).to("cuda").eval()
    for tag, fname, dev_n in [
        ("30M", "clm_30m.pt", 5000),
        ("60M", "clm_60m.pt", 5000),
        ("120M", "clm_final.pt", None),
    ]:
        p = out_dir / fname
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cuda", weights_only=False)
        eval_model.load_state_dict(ck["model"], strict=True)
        d_res = eval_dev_skk_delta_lm(
            eval_model, tok, dev20k_path, device="cuda", max_rows=dev_n, label=f"dev_{tag}"
        )
        res[f"dev_{tag}_lm"] = d_res.get("pw0.0_top1", 0.0)
        res[f"dev_{tag}_pw0.3"] = d_res.get("pw0.3_top1", 0.0)
        if tag in ("30M", "60M"):
            # Frozen AJIMEE quick check for scaling curve
            eval_ajimee_delta_lm(eval_model, tok, trace_path, device="cuda")

    print("\n================ G1 (120M) ON SUZURI-BENCH (ALL 3 SETS) ================", flush=True)
    ck120 = torch.load(out_dir / "clm_final.pt", map_location="cuda", weights_only=False)
    eval_model.load_state_dict(ck120["model"], strict=True)
    for b_label, b_name in [
        ("core_v1", "core_v1.jsonl"),
        ("hard_ctx_v1", "hard_context_v1.jsonl"),
        ("hydrogen_clean_v1", "hydrogen_clean_v1.jsonl"),
    ]:
        bp = data_dir / b_name
        if bp.exists():
            b_res = eval_suzuri_bench_delta_lm(
                eval_model, tok, skk, freq_table, bp, device="cuda", label=b_label, pw_eval=0.3
            )
            res.update(b_res)

    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 20,
    volumes={"/artifacts": vol},
)
def eval_clm_g1_remote(out_subdir: str = "v5_g1") -> dict[str, float]:
    """保存済み G1 チェックポイント (30M/60M/120M) を dev_20k + AJIMEE + suzuri-bench 全 3 セットで一括評価。"""
    import sys
    import torch

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import (
        DeltaLMConfig,
        SuzuriDeltaLM,
        eval_ajimee_delta_lm,
        eval_dev_skk_delta_lm,
        eval_suzuri_bench_delta_lm,
    )
    from suzuri_train.dataset_builder import load_freq_table
    from suzuri_train.fetch_dicts import load_merged_skk_dicts
    from suzuri_train.tokenizer import Tokenizer

    data_dir = Path("/artifacts/data_v5")
    tok_path = Path("/artifacts/models/v3/tokenizer.sztk")
    trace_path = Path("/artifacts/data_v3/ajimee_v3_traces.jsonl")
    dev20k_path = data_dir / "dev_20k_local.jsonl"
    out_dir = Path("/artifacts/models") / out_subdir

    tok = Tokenizer.load(tok_path)
    dict_dir = Path("/artifacts/skk_dicts")
    wiki_dict = dict_dir / "SKK-JISYO.wiki.clean"
    skk = load_merged_skk_dicts(dict_dir, extra_paths=[wiki_dict] if wiki_dict.exists() else None)
    freq_table = load_freq_table("/artifacts/data_v3/freq_v3.json")

    ck0 = torch.load(out_dir / "clm_final.pt", map_location="cuda", weights_only=False)
    cfg = DeltaLMConfig(**ck0["cfg"])
    eval_model = SuzuriDeltaLM(cfg).to("cuda").eval()
    res: dict[str, float] = {}

    print("\n================ G1 SCALING CURVE (30M -> 60M -> 120M) ================", flush=True)
    for tag, fname, dev_n in [
        ("30M", "clm_30m.pt", 5000),
        ("60M", "clm_60m.pt", 5000),
        ("120M", "clm_final.pt", None),
    ]:
        p = out_dir / fname
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cuda", weights_only=False)
        eval_model.load_state_dict(ck["model"], strict=True)
        d_res = eval_dev_skk_delta_lm(
            eval_model, tok, dev20k_path, device="cuda", max_rows=dev_n, label=f"dev_{tag}"
        )
        res[f"dev_{tag}_lm"] = d_res.get("pw0.0_top1", 0.0)
        res[f"dev_{tag}_pw0.3"] = d_res.get("pw0.3_top1", 0.0)
        res[f"dev_{tag}_pw1.0"] = d_res.get("pw1.0_top1", 0.0)
        if tag == "60M":
            aj60 = eval_ajimee_delta_lm(eval_model, tok, trace_path, device="cuda")
            res["ajimee_60m_ar_lm"] = aj60.get("ar_pw0.0_top1", 0.0)
            res["ajimee_60m_ar_p0.5"] = aj60.get("ar_pw0.5_top1", 0.0)

    print("\n================ G1 (120M) ON SUZURI-BENCH (ALL 3 SETS) ================", flush=True)
    eval_model.load_state_dict(ck0["model"], strict=True)
    for b_label, b_name in [
        ("core_v1", "core_v1.jsonl"),
        ("hard_ctx_v1", "hard_context_v1.jsonl"),
        ("hydrogen_clean_v1", "hydrogen_clean_v1.jsonl"),
    ]:
        bp = data_dir / b_name
        if bp.exists():
            b_res = eval_suzuri_bench_delta_lm(
                eval_model, tok, skk, freq_table, bp, device="cuda", label=b_label, pw_eval=0.3
            )
            res.update(b_res)
    return res


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=60 * 10,
    volumes={"/artifacts": vol},
)
def export_v5_remote(
    out_subdir: str = "v5_g1",
    ckpt_name: str = "clm_final.pt",
    freq_scale: float = 1.0,
    rank_scale: float = 0.25,
) -> str:
    """学習済み `SuzuriDeltaLM` を Pure-Rust INT8 (`SZNN0005`, ~22MB) + 軽量 `dict.szdc` (~1.1MB) + `parity_ref.json` に書き出す（CPU専用）。"""
    import json
    import shutil
    import sys
    import torch

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.candidate_gen import generate_candidates
    from suzuri_train.clm import DeltaLMConfig, SuzuriDeltaLM, score_views_delta_lm
    from suzuri_train.dataset_builder import load_freq_table
    from suzuri_train.export import export_delta_lm_sznn, export_freq_only_szdc
    from suzuri_train.fetch_dicts import load_merged_skk_dicts
    from suzuri_train.tokenizer import Tokenizer

    out_dir = Path("/artifacts/models") / out_subdir
    ck = torch.load(out_dir / ckpt_name, map_location="cpu", weights_only=False)
    cfg = DeltaLMConfig(**ck["cfg"])
    model = SuzuriDeltaLM(cfg).cpu().float().eval()
    model.load_state_dict(ck["model"], strict=True)

    tok_src = Path("/artifacts/models/v3/tokenizer.sztk")
    tok_dst = out_dir / "tokenizer.sztk"
    shutil.copy2(tok_src, tok_dst)
    tok = Tokenizer.load(tok_dst)

    model_file = out_dir / "model.sznn"
    export_delta_lm_sznn(
        model,
        tok.fingerprint,
        model_file,
        quantize_i8=True,
        freq_scale=freq_scale,
        rank_scale=rank_scale,
    )

    freq_table = load_freq_table("/artifacts/data_v3/freq_v3.json")
    szdc_file = out_dir / "dict.szdc"
    n_freq = export_freq_only_szdc(tok.fingerprint, cfg.d_model, szdc_file, freq_table)

    # PyTorch FP32 厳密パリティ参照 JSON 生成
    dict_dir = Path("/artifacts/skk_dicts")
    wiki_dict = dict_dir / "SKK-JISYO.wiki.clean"
    skk = load_merged_skk_dicts(dict_dir, extra_paths=[wiki_dict] if wiki_dict.exists() else None)
    cases = [
        ("ime_haku_shoes", "新しい靴を", "", [], "はく"),
        ("ime_haku_vomit", "気分が悪くて胃の中身を", "", [], "はく"),
        ("ime_sesshu", "急性中毒や、サプリメントの", "", [], "せっしゅ"),
        ("ime_tounan", "と思われる版画など、骨董品３００点が", "", [], "とうなん"),
        ("bi_hoshi", "洗濯物をベランダに", "たら雨が降ってきた。", [], "ほし"),
        ("no_ctx_haku", "", "", [], "はく"),
    ]
    records = []
    for name, left, right, glb, reading in cases:
        cands = generate_candidates(skk, reading, max_candidates=24)
        surfs = [c.surface for c in cands]
        sc = score_views_delta_lm(
            model,
            tok,
            [(left, right[:8], surfs)],
            device="cpu",
            use_bf16=False,
            max_right_chars=8,
            batch_seqs=32,
        )[0]
        rec_cands = []
        for k, c in enumerate(cands):
            rp = round(c.prior_score, 6)
            fp = freq_table.get((reading, c.surface), round(c.prior_score * 0.25, 6))
            pr = freq_scale * fp + rank_scale * rp
            rec_cands.append(
                {
                    "surface": c.surface,
                    "okuri": c.okuri,
                    "kind": c.kind,
                    "annotation": c.annotation,
                    "rank_prior": rp,
                    "freq_prior": fp,
                    "py_stage1": round(float(sc[k]), 5),
                    "py_stage1_with_prior": round(float(sc[k] + pr), 5),
                    "py_stage2_delta": 0.0,
                    "py_final": round(float(sc[k] + pr), 5),
                }
            )
        records.append(
            {
                "name": name,
                "local_left": left,
                "local_right": right,
                "global_chunks": glb,
                "reading": reading,
                "candidates": rec_cands,
            }
        )
    parity_file = out_dir / "parity_ref.json"
    with open(parity_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    vol.commit()
    print(
        f"[export-v5] Exported {model_file} ({model_file.stat().st_size / 1e6:.2f} MB), "
        f"{szdc_file} ({szdc_file.stat().st_size / 1e6:.2f} MB, {n_freq:,} freq), "
        f"{tok_dst} ({tok_dst.stat().st_size / 1e3:.1f} KB), {parity_file}",
        flush=True,
    )
    return str(out_dir)


@app.function(
    image=image,
    gpu="L4",
    cpu=6,
    memory=24576,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def train_v6_ab_remote(
    modes: str = "unary,trans",
    d_model: int = 128,
    n_read_layers: int = 2,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 2.0e-3,
    max_train_samples: int = 0,
    out_subdir: str = "v6_ab",
) -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_lattice import load_szdg, train_v6_model

    data_dir = Path("/artifacts/data_v6")
    out_dir = Path("/artifacts/models") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    v5_ckpt = Path("/artifacts/models/v5_g1/clm_final.pt")

    train_recs = load_szdg(data_dir / "v6_train.szdg", max_samples=max_train_samples if max_train_samples > 0 else None)
    val_recs = load_szdg(data_dir / "v6_val.szdg")
    dev_recs = load_szdg(data_dir / "v6_eval_dev.szdg")
    leg_recs = load_szdg(data_dir / "v6_eval_legacy_v1.szdg")
    preloaded = (train_recs, val_recs, dev_recs, leg_recs)

    results = {}
    for m in [x.strip() for x in modes.split(",") if x.strip()]:
        res = train_v6_model(
            train_path=data_dir / "v6_train.szdg",
            val_path=data_dir / "v6_val.szdg",
            dev_eval_path=data_dir / "v6_eval_dev.szdg",
            legacy_eval_path=data_dir / "v6_eval_legacy_v1.szdg",
            out_dir=out_dir,
            mode=m,
            d_model=d_model,
            n_read_layers=n_read_layers,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            init_v5_ckpt=v5_ckpt if v5_ckpt.exists() else None,
            max_train_samples=max_train_samples if max_train_samples > 0 else None,
            preloaded=preloaded,
        )
        results[m] = res
        vol.commit()
    return results


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=60 * 30,
    volumes={"/artifacts": vol},
)
def v6_step_a_remote() -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_eval_fuse import run_step_a_fusion_and_export

    res = run_step_a_fusion_and_export(
        v6_ckpt_path="/artifacts/models/v6_ab/v6_trans_best.pt",
        v5_ckpt_path="/artifacts/models/v5_g1/clm_final.pt",
        tok_path="/artifacts/models/v5_g1/tokenizer.sztk",
        dev_szdg_path="/artifacts/data_v6/v6_eval_dev.szdg",
        legacy_szdg_path="/artifacts/data_v6/v6_eval_legacy_v1.szdg",
        out_dir="/artifacts/models/v6_ab",
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def v6_1b_pilot_remote(score_train_n: int = 0) -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_reranker import run_1b_pilot

    res = run_1b_pilot(
        data_dir="/artifacts/data_v6/rerank_v6",
        v5_ckpt_path="/artifacts/models/v5_g1/clm_final.pt",
        out_dir="/artifacts/data_v6/rerank_v6",
        score_train_n=score_train_n,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def v6_rerank_train_remote(
    n_layers: int = 4,
    epochs: int = 3,
    batch_lists: int = 16,
    lr_trunk: float = 1.5e-4,
    lr_head: float = 1.5e-3,
    max_train: int = 80_000,
    teacher_1b_file: str = "",
    out_subdir: str = "v6_rerank",
) -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_reranker import train_v6_reranker

    t1b_path = None
    if teacher_1b_file:
        cand = Path("/artifacts/data_v6/rerank_v6") / teacher_1b_file
        if cand.exists():
            t1b_path = cand

    # pilot_1b_summary.json があれば最適な Ensemble 重みを自動取得
    w_1b_ens, w_v6_1b, w_len_1b = 0.5, 0.6, 0.2
    ps_path = Path("/artifacts/data_v6/rerank_v6/pilot_1b_summary.json")
    if ps_path.exists():
        import json

        ps = json.loads(ps_path.read_text(encoding="utf-8"))
        bw = ps.get("best_ens_weights_on_val300", {})
        w_1b_ens = float(bw.get("w_1b", w_1b_ens))
        w_v6_1b = float(bw.get("w_v6", w_v6_1b))
        w_len_1b = float(bw.get("w_len", w_len_1b))

    res = train_v6_reranker(
        data_dir="/artifacts/data_v6/rerank_v6",
        v5_ckpt_path="/artifacts/models/v5_g1/clm_final.pt",
        tok_path="/artifacts/models/v5_g1/tokenizer.sztk",
        out_dir=Path("/artifacts/models") / out_subdir,
        n_layers=n_layers,
        epochs=epochs,
        batch_lists=batch_lists,
        lr_trunk=lr_trunk,
        lr_head=lr_head,
        max_train=max_train,
        teacher_1b_npy=t1b_path,
        w_1b_ens=w_1b_ens,
        w_v6_1b=w_v6_1b,
        w_len_1b=w_len_1b,
        vol_commit_fn=vol.commit,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def v6_1b_score_train_remote(score_train_n: int = 40_000) -> str:
    import sys
    import numpy as np

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_reranker import load_rerank_jsonl, score_items_with_1b_teacher

    data_dir = Path("/artifacts/data_v6/rerank_v6")
    out_npy = data_dir / f"train_{score_train_n}_1b_scores.npy"
    if out_npy.exists():
        print(f"[1B-ScoreTrain] Already exists: {out_npy}", flush=True)
        return str(out_npy)
    train_items = load_rerank_jsonl(data_dir / "train_80k_k16.jsonl", max_items=score_train_n, k_limit=16)
    print(f"[1B-ScoreTrain] Scoring {len(train_items):,} train items with sarashina2.2-1b...", flush=True)
    s1b_tr = score_items_with_1b_teacher(train_items, k_limit=16, batch_seqs=128, device="cuda")
    np.save(out_npy, s1b_tr.astype(np.float16))
    vol.commit()
    print(f"[1B-ScoreTrain] Saved {out_npy} ({out_npy.stat().st_size / 1e6:.2f} MB)", flush=True)
    return str(out_npy)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def v6_sn_train_remote(
    n_layers: int = 8,
    epochs: int = 2,
    batch_lists: int = 16,
    lr_trunk: float = 5.0e-5,
    lr_head: float = 1.0e-3,
    max_train: int = 80_000,
    teacher_1b_file: str = "train_80000_1b_scores.npy",
    out_subdir: str = "v6_rerank_sn",
) -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_reranker import train_v6_reranker_selfnorm

    t1b_path = Path("/artifacts/data_v6/rerank_v6") / teacher_1b_file
    res = train_v6_reranker_selfnorm(
        data_dir="/artifacts/data_v6/rerank_v6",
        v5_ckpt_path="/artifacts/models/v5_g1/clm_final.pt",
        tok_path="/artifacts/models/v5_g1/tokenizer.sztk",
        out_dir=Path("/artifacts/models") / out_subdir,
        n_layers=n_layers,
        epochs=epochs,
        batch_lists=batch_lists,
        lr_trunk=lr_trunk,
        lr_head=lr_head,
        max_train=max_train,
        teacher_1b_npy=t1b_path if t1b_path.exists() else None,
        vol_commit_fn=vol.commit,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=24576,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def v6_exact_kd_remote(
    n_layers: int = 8,
    epochs: int = 2,
    batch_lists: int = 16,
    lr: float = 5.0e-5,
    max_train: int = 80_000,
    teacher_1b_file: str = "train_80000_1b_scores.npy",
    out_subdir: str = "v6_exact_kd",
) -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_exact_kd import train_v6_exact_kd

    t1b_path = Path("/artifacts/data_v6/rerank_v6") / teacher_1b_file
    res = train_v6_exact_kd(
        data_dir="/artifacts/data_v6/rerank_v6",
        v5_ckpt_path="/artifacts/models/v5_g1/clm_final.pt",
        tok_path="/artifacts/models/v5_g1/tokenizer.sztk",
        out_dir=Path("/artifacts/models") / out_subdir,
        n_layers=n_layers,
        epochs=epochs,
        batch_lists=batch_lists,
        lr=lr,
        max_train=max_train,
        teacher_1b_npy=t1b_path if t1b_path.exists() else None,
        vol_commit_fn=vol.commit,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=24576,
    timeout=60 * 30,
    volumes={"/artifacts": vol},
)
def v6_calib_remote(max_train: int = 40_000, lse_rows: int = 4096) -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_residual_calib import run_v6_calib_suite

    exact8_pt = Path("/artifacts/models/v6_exact_kd/v6_exact_8L_best.pt")
    res = run_v6_calib_suite(
        data_dir="/artifacts/data_v6/rerank_v6",
        v5_ckpt_path="/artifacts/models/v5_g1/clm_final.pt",
        exact8_ckpt_path=exact8_pt if exact8_pt.exists() else None,
        out_dir="/artifacts/models/v6_calib",
        max_train=max_train,
        lse_rows=lse_rows,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=60 * 45,
    volumes={"/artifacts": vol},
)
def build_clm_v6_data_remote(
    target_train_tokens: int = 300_000_000,
    target_val_tokens: int = 2_000_000,
    rebuild: bool = False,
) -> tuple[str, str]:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import build_clm_v6_everyday_shards

    data_dir = Path("/artifacts/data_v6")
    data_dir.mkdir(parents=True, exist_ok=True)
    train_bin = data_dir / "clm_train_v6_300m.bin"
    val_bin = data_dir / "clm_val_v6_2m.bin"
    tok_path = Path("/artifacts/models/v5_g1/tokenizer.sztk")

    if train_bin.exists() and val_bin.exists() and not rebuild:
        print(f"[clm-v6-data] Reusing existing shards: {train_bin}, {val_bin}", flush=True)
        return str(train_bin), str(val_bin)

    build_clm_v6_everyday_shards(
        tok_path=tok_path,
        out_train_bin=train_bin,
        out_val_bin=val_bin,
        target_train_tokens=target_train_tokens,
        target_val_tokens=target_val_tokens,
        num_workers=16,
    )
    vol.commit()
    return str(train_bin), str(val_bin)


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=24576,
    timeout=60 * 60 * 2,
    volumes={"/artifacts": vol},
)
def train_clm_v6_g2_remote(
    total_steps: int = 9_155,
    out_subdir: str = "v6_clm_g2",
    use_compile: bool = True,
) -> dict:
    """v6-CLM-G2: v5-G1 (120M tok) から一般日本語Web中心 +300M tok (計 420M tok) 継続事前学習 on L40S。"""
    import json
    import sys
    import torch

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import DeltaLMConfig, SuzuriDeltaLM, run_clm_pretraining
    from suzuri_train.export import export_delta_lm_sznn
    from suzuri_train.tokenizer import Tokenizer
    from suzuri_train.v6_exact_kd import eval_fused_metrics, score_exact_lm_lists
    from suzuri_train.v6_reranker import load_rerank_jsonl

    data_dir = Path("/artifacts/data_v6")
    train_bin = data_dir / "clm_train_v6_300m.bin"
    val_bin = data_dir / "clm_val_v6_2m.bin"
    tok_path = Path("/artifacts/models/v5_g1/tokenizer.sztk")
    init_ckpt = Path("/artifacts/models/v5_g1/clm_final.pt")
    out_dir = Path("/artifacts/models") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = DeltaLMConfig(
        vocab_size=16_384,
        d_model=384,
        n_layers=8,
        n_heads=12,
        ffn_hidden=1024,
        conv_kernel=4,
        wy_chunk_size=64,
    )

    res = run_clm_pretraining(
        train_bin=train_bin,
        val_bin=val_bin,
        tok_path=tok_path,
        out_dir=out_dir,
        trace_path=None,
        cfg=cfg,
        total_steps=total_steps,
        batch_size=64,
        grad_accum=1,
        seq_len=512,
        muon_lr=0.012,
        adamw_lr=1.8e-3,
        weight_decay=0.01,
        seed=2026,
        use_compile=use_compile,
        milestone_tokens_m=(100, 200, 300),
        on_checkpoint=vol.commit,
        init_ckpt=init_ckpt,
    )
    vol.commit()

    # Export final SZNN0005 INT8 and evaluate milestones + final on v6_lattice Stage-1 lists (LSE=4096 & EXACT 16k)
    tok = Tokenizer.load(tok_path)
    rerank_dir = Path("/artifacts/data_v6/rerank_v6")
    val_items = load_rerank_jsonl(rerank_dir / "val_k16.jsonl", max_items=2000, k_limit=16)
    dev_items = load_rerank_jsonl(rerank_dir / "dev_k32.jsonl", k_limit=16)
    leg_items = load_rerank_jsonl(rerank_dir / "legacy_k32.jsonl", k_limit=16)

    eval_hist = {}
    for name in ("clm_100m.pt", "clm_200m.pt", "clm_final.pt"):
        p = out_dir / name
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = SuzuriDeltaLM(cfg).to("cuda")
        m.load_state_dict(ck["model"])
        m.eval()
        sc_val = score_exact_lm_lists(m, val_items, max_k=16, lse_rows=4096, batch_lists=32, device="cuda")
        sc_dev = score_exact_lm_lists(m, dev_items, max_k=16, lse_rows=4096, batch_lists=32, device="cuda")
        sc_leg = score_exact_lm_lists(m, leg_items, max_k=16, lse_rows=4096, batch_lists=32, device="cuda")
        sc_dev_ex = score_exact_lm_lists(m, dev_items, max_k=16, lse_rows=16384, batch_lists=32, device="cuda")
        sc_leg_ex = score_exact_lm_lists(m, leg_items, max_k=16, lse_rows=16384, batch_lists=32, device="cuda")
        ev_v = eval_fused_metrics(val_items, sc_val, 0.45, 0.20, (8, 12, 16))
        ev_d = eval_fused_metrics(dev_items, sc_dev, 0.45, 0.20, (8, 12, 16))
        ev_l = eval_fused_metrics(leg_items, sc_leg, 0.45, 0.20, (8, 12, 16))
        ev_de = eval_fused_metrics(dev_items, sc_dev_ex, 0.45, 0.20, (8, 12, 16))
        ev_le = eval_fused_metrics(leg_items, sc_leg_ex, 0.45, 0.20, (8, 12, 16))
        print(
            f"=== [v6-CLM-G2 {name}] val@12={100*ev_v['K=12']['acc']:.2f}% ===\n"
            f"  [LSE  4096] dev@8/12/16={100*ev_d['K=8']['acc']:.2f}/{100*ev_d['K=12']['acc']:.2f}/{100*ev_d['K=16']['acc']:.2f}% "
            f"(CER {100*ev_d['K=12']['min_cer']:.2f}%) | "
            f"leg@8/12/16={100*ev_l['K=8']['acc']:.2f}/{100*ev_l['K=12']['acc']:.2f}/{100*ev_l['K=16']['acc']:.2f}% "
            f"(CER {100*ev_l['K=12']['min_cer']:.2f}%)\n"
            f"  [EXACT 16k] dev@8/12/16={100*ev_de['K=8']['acc']:.2f}/{100*ev_de['K=12']['acc']:.2f}/{100*ev_de['K=16']['acc']:.2f}% "
            f"(CER {100*ev_de['K=12']['min_cer']:.2f}%) | "
            f"leg@8/12/16={100*ev_le['K=8']['acc']:.2f}/{100*ev_le['K=12']['acc']:.2f}/{100*ev_le['K=16']['acc']:.2f}% "
            f"(CER {100*ev_le['K=12']['min_cer']:.2f}%)",
            flush=True,
        )
        eval_hist[name] = {
            "val12": round(100 * ev_v["K=12"]["acc"], 2),
            "dev_4k_8_12_16": [round(100 * ev_d[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
            "dev_4k_cer12": round(100 * ev_d["K=12"]["min_cer"], 2),
            "leg_4k_8_12_16": [round(100 * ev_l[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
            "leg_4k_cer12": round(100 * ev_l["K=12"]["min_cer"], 2),
            "dev_16k_8_12_16": [round(100 * ev_de[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
            "leg_16k_8_12_16": [round(100 * ev_le[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
        }
        if name == "clm_final.pt":
            sznn_out = out_dir / "v6_clm_g2.sznn"
            export_delta_lm_sznn(
                m,
                vocab_fingerprint=tok.fingerprint,
                path=sznn_out,
                quantize_i8=True,
                freq_scale=1.0,
                rank_scale=0.25,
                max_ctx_tokens=512,
            )
            print(f"[v6-CLM-G2] Exported {sznn_out} ({sznn_out.stat().st_size / 1e6:.2f} MB)", flush=True)

    summary = {"pretrain": res, "eval": eval_hist}
    with open(out_dir / "summary_v6_clm_g2.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    vol.commit()
    return summary


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=60 * 120,
    volumes={"/artifacts": vol},
)
def build_v7_corpus_remote(
    probe_only: bool = False,
    target_stable_tokens: int = 1_700_000_000,
    target_cooldown_tokens: int = 300_000_000,
    rebuild: bool = False,
) -> dict:
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v7_corpus import build_v7_corpus_shards, probe_v7_sources

    if probe_only:
        return probe_v7_sources(n_per_src=3)

    out_dir = Path("/artifacts/data_v7")
    stable_bin = out_dir / "clm_train_v7_stable_1700m.bin"
    cool_bin = out_dir / "clm_train_v7_cooldown_300m.bin"
    if stable_bin.exists() and cool_bin.exists() and not rebuild:
        print(f"[v7-corpus] Reusing existing 2,000M shards in {out_dir}", flush=True)
        return {"reused": True}

    res = build_v7_corpus_shards(
        tok_path="/artifacts/models/v5_g1/tokenizer.sztk",
        out_dir=out_dir,
        target_stable_tokens=target_stable_tokens,
        target_cooldown_tokens=target_cooldown_tokens,
        target_val_tokens=2_000_000,
        target_stage1_docs=500_000,
        target_holdout_sents=1_000,
        num_workers=16,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=60 * 60 * 3,
    volumes={"/artifacts": vol},
)
def train_clm_v7_g3_remote(
    stable_tokens: int = 1_700_000_000,
    cooldown_tokens: int = 300_000_000,
    batch_size: int = 128,
    out_subdir: str = "v7_clm_g3",
    use_compile: bool = True,
) -> dict:
    """v7-CLM-G3: v6-CLM-G2 (420M tok) から +2,000M tok (計 2.42B tok) WSD + z-loss + Cooldown + EMA on H100。"""
    import json
    import sys
    import torch

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import DeltaLMConfig, SuzuriDeltaLM
    from suzuri_train.export import export_delta_lm_sznn
    from suzuri_train.tokenizer import Tokenizer
    from suzuri_train.v6_exact_kd import eval_fused_metrics, score_exact_lm_lists
    from suzuri_train.v6_reranker import load_rerank_jsonl
    from suzuri_train.v7_clm import run_v7_wsd_pretraining

    data_dir = Path("/artifacts/data_v7")
    stable_bin = data_dir / "clm_train_v7_stable_1700m.bin"
    cooldown_bin = data_dir / "clm_train_v7_cooldown_300m.bin"
    val_v7_bin = data_dir / "clm_val_v7_2m.bin"
    val_v6_bin = Path("/artifacts/data_v6/clm_val_v6_2m.bin")
    tok_path = Path("/artifacts/models/v5_g1/tokenizer.sztk")
    init_pt = Path("/artifacts/models/v6_clm_g2/clm_final.pt")
    init_ckpt = init_pt if init_pt.exists() else Path("/artifacts/models/v6_clm_g2/v6_clm_g2.sznn")
    out_dir = Path("/artifacts/models") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = DeltaLMConfig(
        vocab_size=16_384,
        d_model=384,
        n_layers=8,
        n_heads=12,
        ffn_hidden=1024,
        conv_kernel=4,
        wy_chunk_size=64,
    )

    res = run_v7_wsd_pretraining(
        stable_bin=stable_bin,
        cooldown_bin=cooldown_bin,
        val_v7_bin=val_v7_bin,
        val_v6_bin=val_v6_bin if val_v6_bin.exists() else None,
        tok_path=tok_path,
        out_dir=out_dir,
        init_ckpt=init_ckpt,
        cfg=cfg,
        stable_tokens=stable_tokens,
        cooldown_tokens=cooldown_tokens,
        batch_size=batch_size,
        grad_accum=1,
        seq_len=512,
        muon_lr=0.014,
        adamw_lr=2.0e-3,
        min_lr_ratio=0.02,
        weight_decay=0.01,
        z_loss_weight=1.0e-4,
        warmup_steps=300,
        ema_window_steps=1_500,
        ema_decay=0.995,
        seed=2027,
        use_compile=use_compile,
        milestone_tokens_m=(500, 1000, 1500, 1700),
        on_checkpoint=vol.commit,
    )
    vol.commit()

    # マイルストーン & 最終 (raw / ema) を固定 v6 Stage-1 候補リスト上で即時比較 + SZNN0005 INT8 書出し
    tok = Tokenizer.load(tok_path)
    rerank_dir = Path("/artifacts/data_v6/rerank_v6")
    dev_items = load_rerank_jsonl(rerank_dir / "dev_k32.jsonl", k_limit=16) if (rerank_dir / "dev_k32.jsonl").exists() else []
    leg_items = load_rerank_jsonl(rerank_dir / "legacy_k32.jsonl", k_limit=16) if (rerank_dir / "legacy_k32.jsonl").exists() else []

    eval_hist: dict = {}
    for name in ("clm_500m.pt", "clm_1000m.pt", "clm_1500m.pt", "clm_1700m.pt", "clm_final_raw.pt", "clm_final_ema.pt"):
        p = out_dir / name
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = SuzuriDeltaLM(cfg).to("cuda")
        m.load_state_dict(ck["model"])
        m.eval()
        if dev_items and leg_items:
            sc_dev = score_exact_lm_lists(m, dev_items, max_k=16, lse_rows=4096, batch_lists=32, device="cuda")
            sc_leg = score_exact_lm_lists(m, leg_items, max_k=16, lse_rows=4096, batch_lists=32, device="cuda")
            sc_dev_ex = score_exact_lm_lists(m, dev_items, max_k=16, lse_rows=16384, batch_lists=32, device="cuda")
            sc_leg_ex = score_exact_lm_lists(m, leg_items, max_k=16, lse_rows=16384, batch_lists=32, device="cuda")
            ev_d = eval_fused_metrics(dev_items, sc_dev, 0.45, 0.20, (8, 12, 16))
            ev_l = eval_fused_metrics(leg_items, sc_leg, 0.45, 0.20, (8, 12, 16))
            ev_de = eval_fused_metrics(dev_items, sc_dev_ex, 0.45, 0.20, (8, 12, 16))
            ev_le = eval_fused_metrics(leg_items, sc_leg_ex, 0.45, 0.20, (8, 12, 16))
            print(
                f"=== [v7-CLM-G3 {name}] ===\n"
                f"  [LSE  4096] dev@8/12/16={100*ev_d['K=8']['acc']:.2f}/{100*ev_d['K=12']['acc']:.2f}/{100*ev_d['K=16']['acc']:.2f}% "
                f"(CER {100*ev_d['K=12']['min_cer']:.2f}%) | "
                f"leg@8/12/16={100*ev_l['K=8']['acc']:.2f}/{100*ev_l['K=12']['acc']:.2f}/{100*ev_l['K=16']['acc']:.2f}% "
                f"(CER {100*ev_l['K=12']['min_cer']:.2f}%)\n"
                f"  [EXACT 16k] dev@8/12/16={100*ev_de['K=8']['acc']:.2f}/{100*ev_de['K=12']['acc']:.2f}/{100*ev_de['K=16']['acc']:.2f}% "
                f"(CER {100*ev_de['K=12']['min_cer']:.2f}%) | "
                f"leg@8/12/16={100*ev_le['K=8']['acc']:.2f}/{100*ev_le['K=12']['acc']:.2f}/{100*ev_le['K=16']['acc']:.2f}% "
                f"(CER {100*ev_le['K=12']['min_cer']:.2f}%)",
                flush=True,
            )
            eval_hist[name] = {
                "dev_4k_8_12_16": [round(100 * ev_d[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
                "dev_4k_cer12": round(100 * ev_d["K=12"]["min_cer"], 2),
                "leg_4k_8_12_16": [round(100 * ev_l[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
                "leg_4k_cer12": round(100 * ev_l["K=12"]["min_cer"], 2),
                "dev_16k_8_12_16": [round(100 * ev_de[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
                "leg_16k_8_12_16": [round(100 * ev_le[f"K={k}"]["acc"], 2) for k in (8, 12, 16)],
            }

    # Export chosen clm_final.pt -> v7_clm_g3.sznn (SZNN0005 INT8)
    ck_fin = torch.load(out_dir / "clm_final.pt", map_location="cpu", weights_only=False)
    m_fin = SuzuriDeltaLM(cfg)
    m_fin.load_state_dict(ck_fin["model"])
    m_fin.eval()
    sznn_out = out_dir / "v7_clm_g3.sznn"
    export_delta_lm_sznn(
        m_fin,
        vocab_fingerprint=tok.fingerprint,
        path=sznn_out,
        quantize_i8=True,
        freq_scale=1.0,
        rank_scale=0.25,
        max_ctx_tokens=512,
    )
    print(f"[v7-CLM-G3] Exported {sznn_out} ({sznn_out.stat().st_size / 1e6:.2f} MB)", flush=True)

    summary = {"pretrain": res, "eval": eval_hist}
    with open(out_dir / "summary_v7_clm_g3.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    vol.commit()
    return summary


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=60 * 45,
    volumes={"/artifacts": vol},
)
def prep_v7_stage01_remote(rebuild: bool = False) -> dict:
    """500k 多ソース掃除済み文書から N-gram 文 / SKK gaps / 320k K2K アノテーションを一括生成。"""
    import sys

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v7_stage01_prep import prepare_v7_stage01_assets

    out_dir = Path("/artifacts/data_v7")
    k2k_out = out_dir / "v7_k2k_annotated.jsonl"
    if k2k_out.exists() and (out_dir / "SKK-JISYO.v7-extra").exists() and not rebuild:
        print(f"[v7-s01] Reusing existing Stage0/1 prep assets in {out_dir}", flush=True)
        return {"reused": True}

    res = prepare_v7_stage01_assets(
        stage1_docs_jsonl=out_dir / "v7_clean_docs_stage1.jsonl",
        base_skk_path="/artifacts/skk_dicts/merged.utf8.skk",
        out_dir=out_dir,
        target_ngram_sents=4_500_000,
        target_k2k_raw=460_000,
        max_k2k_train=320_000,
        max_k2k_val=10_000,
        concat_prob=0.30,
        no_ctx_prob=0.25,
        min_gap_count=12,
        max_gap_entries=15_000,
        num_workers=16,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=60 * 10,
    volumes={"/artifacts": vol},
)
def export_v7_ema_remote() -> str:
    """v7-CLM-G3 の clm_final_ema.pt を SZNN0005 INT8 へ書き出す（~10秒）。"""
    import sys
    import torch

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.clm import DeltaLMConfig, SuzuriDeltaLM
    from suzuri_train.export import export_delta_lm_sznn
    from suzuri_train.tokenizer import Tokenizer

    out_dir = Path("/artifacts/models/v7_clm_g3")
    tok = Tokenizer.load("/artifacts/models/v5_g1/tokenizer.sztk")
    ck = torch.load(out_dir / "clm_final_ema.pt", map_location="cpu", weights_only=False)
    cfg = DeltaLMConfig(**ck["cfg"])
    m = SuzuriDeltaLM(cfg)
    m.load_state_dict(ck["model"])
    m.eval()
    sznn_out = out_dir / "v7_clm_g3_ema.sznn"
    export_delta_lm_sznn(
        m,
        vocab_fingerprint=tok.fingerprint,
        path=sznn_out,
        quantize_i8=True,
        freq_scale=1.0,
        rank_scale=0.25,
        max_ctx_tokens=512,
    )
    vol.commit()
    return f"{sznn_out} ({sznn_out.stat().st_size / 1e6:.2f} MB)"


@app.function(
    image=image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=60 * 60 * 4,
    volumes={"/artifacts": vol},
)
def train_v7_lattice_remote(
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 2.4e-3,
    ngram_dropout: float = 0.05,
    d_model: int = 192,
    n_heads: int = 6,
    d_ff: int = 384,
    n_read_layers: int = 3,
    n_ctx_layers: int = 2,
    d_edge_hidden: int = 256,
    d_trans: int = 32,
    out_subdir: str = "v7_lattice",
) -> dict:
    """v7 Stage 1 `v7_lattice` (d=192, 3L read, 2L ctx, 5% N-gram OOV dropout, bs=128, v7-CLM-G3 EMA埋込初期化) 学習 & SZNN0006 書出し。"""
    import sys
    import torch

    vol.reload()
    sys.path.insert(0, "/root")
    from suzuri_train.v6_eval_fuse import export_v6_sznn
    from suzuri_train.v6_lattice import SuzuriV6LatticeModel, train_v6_model

    data_dir = Path("/artifacts/data_v7")
    out_dir = Path("/artifacts/models") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    init_v7_ema = Path("/artifacts/models/v7_clm_g3/clm_final_ema.pt")
    init_v7 = Path("/artifacts/models/v7_clm_g3/clm_final.pt")
    init_v6 = Path("/artifacts/models/v6_clm_g2/v6_clm_g2.sznn")
    init_emb = init_v7_ema if init_v7_ema.exists() else (init_v7 if init_v7.exists() else init_v6)

    sznn_path = out_dir / "v7_lattice.sznn"
    cfg_export = {
        "d_model": d_model,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "n_read_layers": n_read_layers,
        "n_ctx_layers": n_ctx_layers,
        "d_edge_hidden": d_edge_hidden,
        "d_trans": d_trans,
    }

    def _on_epoch_save(m, _ckpt_path):
        export_v6_sznn(m, cfg_export, sznn_path)
        print(f"[v7-lattice] Saved & committed {sznn_path} ({sznn_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        vol.commit()

    summary = train_v6_model(
        train_path=data_dir / "v7_train.szdg",
        val_path=data_dir / "v7_val.szdg",
        dev_eval_path=data_dir / "v7_eval_dev.szdg",
        legacy_eval_path=data_dir / "v7_eval_legacy_v1.szdg",
        out_dir=out_dir,
        mode="trans",
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_read_layers=n_read_layers,
        n_ctx_layers=n_ctx_layers,
        d_edge_hidden=d_edge_hidden,
        d_trans=d_trans,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=0.02,
        ngram_dropout=ngram_dropout,
        init_v5_ckpt=init_emb,
        seed=2027,
        on_epoch_save=_on_epoch_save,
    )

    ckpt = torch.load(out_dir / "v6_trans_best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = SuzuriV6LatticeModel(
        d_model=cfg["d_model"],
        n_heads=cfg.get("n_heads", n_heads),
        d_ff=cfg.get("d_ff", d_ff),
        n_read_layers=cfg["n_read_layers"],
        n_ctx_layers=cfg["n_ctx_layers"],
        d_edge_hidden=cfg["d_edge_hidden"],
        d_trans=cfg["d_trans"],
        mode="trans",
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    export_v6_sznn(model, cfg, sznn_path)
    print(f"[v7-lattice] Final exported {sznn_path} ({sznn_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    vol.commit()
    return {"summary": summary, "sznn": str(sznn_path), "mb": round(sznn_path.stat().st_size / 1e6, 2)}


@app.local_entrypoint()
def main(
    mode: str = "smoke-v3",
    config: str = "base.toml",
    steps: int = 8_000,
    max_samples: int = 150_000,
    rebuild_data: bool = False,
    rebuild_distill: bool = False,
) -> None:
    if mode == "v7-probe":
        res = build_v7_corpus_remote.remote(probe_only=True)
        print(f"V7 PROBE DONE! sources={list(res.keys())}", flush=True)
    elif mode == "v7-corpus":
        res = build_v7_corpus_remote.remote(probe_only=False, rebuild=rebuild_data)
        print(f"V7 CORPUS 2000M DONE! {res}", flush=True)
    elif mode == "v7-clm-g3":
        res = train_clm_v7_g3_remote.remote()
        print(f"V7-CLM-G3 2000M DONE! {res}", flush=True)
    elif mode == "v7-prep-s01":
        res = prep_v7_stage01_remote.remote(rebuild=rebuild_data)
        print(f"V7 STAGE0/1 PREP DONE! {res}", flush=True)
    elif mode == "v7-export-ema":
        res = export_v7_ema_remote.remote()
        print(f"V7 EMA EXPORT DONE! {res}", flush=True)
    elif mode == "v7-lattice":
        ep = 5 if steps == 8_000 else steps
        res = train_v7_lattice_remote.remote(epochs=ep)
        print(f"V7 LATTICE DONE! {res}", flush=True)
    elif mode == "v6-clm-g2":
        print("=== [V6-CLM-G2 1/2] Building 300M Everyday Japanese CLM Token Shards (16 CPU) ===", flush=True)
        build_clm_v6_data_remote.remote(target_train_tokens=300_000_000, target_val_tokens=2_000_000, rebuild=rebuild_data)
        g2_steps = 9_155 if steps == 8_000 else steps
        print(f"=== [V6-CLM-G2 2/2] Continued CLM Pretraining from v5-G1 ({g2_steps:,} steps = +300M tok on L40S) ===", flush=True)
        res = train_clm_v6_g2_remote.remote(total_steps=g2_steps)
        print(f"V6-CLM-G2 DONE! {res}", flush=True)
    elif mode == "v6-calib":
        n_tr = 40_000 if max_samples == 150_000 else max_samples
        res = v6_calib_remote.remote(max_train=n_tr, lse_rows=4096)
        print(f"V6 CALIB DONE! {res}", flush=True)
    elif mode in ("v6-exact-4l", "v6-exact-6l", "v6-exact-8l"):
        nl = int(mode.split("-")[-1].replace("l", ""))
        n_tr = 80_000 if max_samples == 150_000 else max_samples
        ep = 2 if steps == 8_000 else steps
        lr_map = {4: 2.5e-4, 6: 1.5e-4, 8: 5.0e-5}
        res = v6_exact_kd_remote.remote(
            n_layers=nl,
            epochs=ep,
            batch_lists=16,
            lr=lr_map[nl],
            max_train=n_tr,
            teacher_1b_file="train_80000_1b_scores.npy",
            out_subdir="v6_exact_kd",
        )
        print(f"V6 EXACT KD {nl}L DONE! {res}", flush=True)
    elif mode in ("v6-sn-4l", "v6-sn-6l", "v6-sn-8l"):
        nl = int(mode.split("-")[-1].replace("l", ""))
        n_tr = 80_000 if max_samples == 150_000 else max_samples
        ep = 2 if steps == 8_000 else steps
        lr_map = {4: (2.5e-4, 1.5e-3), 6: (1.5e-4, 1.2e-3), 8: (6.0e-5, 1.0e-3)}
        lr_t, lr_h = lr_map[nl]
        res = v6_sn_train_remote.remote(
            n_layers=nl,
            epochs=ep,
            batch_lists=16,
            lr_trunk=lr_t,
            lr_head=lr_h,
            max_train=n_tr,
            teacher_1b_file="train_80000_1b_scores.npy",
            out_subdir="v6_rerank_sn",
        )
        print(f"V6 SN {nl}L DONE! {res}", flush=True)
    elif mode == "v6-1b-score-train":
        n_tr = 40_000 if max_samples == 150_000 else max_samples
        out = v6_1b_score_train_remote.remote(score_train_n=n_tr)
        print(f"V6 1B SCORE TRAIN DONE! {out}", flush=True)
    elif mode == "v6-1b-pilot":
        n_tr = 0 if max_samples == 150_000 else max_samples
        res = v6_1b_pilot_remote.remote(score_train_n=n_tr)
        print(f"V6 1B PILOT DONE! {res}", flush=True)
    elif mode in ("v6-rerank-4l", "v6-rerank-5l", "v6-rerank-6l", "v6-rerank-8l"):
        nl = int(mode.split("-")[-1].replace("l", ""))
        n_tr = 80_000 if max_samples == 150_000 else max_samples
        ep = 3 if steps == 8_000 else steps
        t1b_file = "" if config == "base.toml" else config
        out_sub = "v6_rerank_1b" if t1b_file else "v6_rerank_v5"
        lr_map = {4: (2.5e-4, 1.2e-3), 5: (2.0e-4, 1.0e-3), 6: (1.5e-4, 1.0e-3), 8: (4.0e-5, 5.0e-4)}
        lr_t, lr_h = lr_map.get(nl, (1.5e-4, 1.0e-3))
        res = v6_rerank_train_remote.remote(
            n_layers=nl,
            epochs=ep,
            batch_lists=16,
            lr_trunk=lr_t,
            lr_head=lr_h,
            max_train=n_tr,
            teacher_1b_file=t1b_file,
            out_subdir=out_sub,
        )
        print(f"V6 RERANK {nl}L DONE! {res}", flush=True)
    elif mode == "v6-step-a":
        res = v6_step_a_remote.remote()
        print(f"V6 STEP A DONE! {res}", flush=True)
    elif mode == "v6-ab":
        n_tr = 0 if max_samples == 150_000 else max_samples
        res = train_v6_ab_remote.remote(
            modes="unary,trans",
            d_model=128,
            n_read_layers=2,
            epochs=6,
            batch_size=64,
            lr=2.0e-3,
            max_train_samples=n_tr,
            out_subdir="v6_ab",
        )
        print(f"V6 A/B DONE! Results: {res}", flush=True)
    elif mode == "export-v5":
        out = export_v5_remote.remote()
        print(f"Export v5 done: {out}", flush=True)
    elif mode == "g1-eval":
        res = eval_clm_g1_remote.remote()
        print(f"G1 EVAL DONE! Summary: {res}", flush=True)
    elif mode == "g1":
        g1_steps = steps if steps != 8_000 else 3_663
        print(
            f"=== [G1] Pretraining SuzuriDeltaLM-21.7M ({g1_steps:,} steps = {g1_steps * 32768 / 1e6:.1f}M unique tok, torch.compile=True) + Full Benchmarks ===",
            flush=True,
        )
        res = train_clm_g1_remote.remote(total_steps=g1_steps)
        print(f"G1 DONE! Summary: {res}", flush=True)
    elif mode == "g0":
        print("=== [G0 1/2] Building leak-free 20k local-only SKK dev set (CPU) ===", flush=True)
        dev_p = build_dev_20k_remote.remote(target_spans=20_000, rebuild=rebuild_data)
        print(f"20k dev ready: {dev_p}", flush=True)
        print("=== [G0 2/2] Measuring Teacher Hydrogen Ceiling + 100-Step L4 CLM Profile ===", flush=True)
        res = g0_measure_remote.remote()
        print(f"G0 DONE! Summary: {res}", flush=True)
    elif mode == "v5-clm-pilot":
        print("=== [V5 CLM PILOT 1/2] Building/reusing 120M Japanese token shard (CPU) ===", flush=True)
        tr_bin, va_bin = build_clm_data_remote.remote(
            target_train_tokens=120_000_000,
            target_val_tokens=1_500_000,
            rebuild=rebuild_data,
        )
        print(f"CLM token shards ready: {tr_bin}, {va_bin}", flush=True)
        pilot_steps = steps if steps != 8_000 else 3_000
        print(
            f"=== [V5 CLM PILOT 2/2] Pretraining SuzuriDeltaLM-21.7M ({pilot_steps:,} steps ~{pilot_steps * 32768 / 1e6:.0f}M tok on L4) + AJIMEE AR Eval ===",
            flush=True,
        )
        res = train_clm_pilot_remote.remote(total_steps=pilot_steps)
        print(f"V5 CLM PILOT DONE! Summary: {res}", flush=True)
    elif mode == "gate-wy":
        res = gate_wy_remote.remote(bench_real=True)
        print(f"Gate WY done: {res}", flush=True)
    elif mode == "v4a":
        print("=== [V4-A 1/2] Running delta_wy forward/backward parity gate ===", flush=True)
        gate_wy_remote.remote(bench_real=False)
        print(
            f"=== [V4-A 2/2] Training suzuri-nn v4-a ({config}, {steps:,} steps on L4 GPU, reusing distilled 150k) ===",
            flush=True,
        )
        out = train_v3_remote.remote(
            config_name=config,
            steps=steps,
            dataset_name="train_v3_distilled.jsonl",
            freq_name="freq_v3.json",
            out_subdir="v4a",
        )
        print(f"v4-a done! Artifacts in Modal Volume: {out}", flush=True)
    elif mode == "gate1-ajimee":
        gate1_ajimee_remote.remote()
    elif mode == "distill-bench":
        dist = distill_v3_remote.remote(
            in_name="smoke_v3.jsonl",
            out_name="smoke_v3_distilled_bench.jsonl",
            min_val_top1=0.55,
            rebuild=True,
        )
        print(f"Distill benchmark done: {dist}", flush=True)
    elif mode == "smoke-v3":
        smoke_samples = 4_000
        smoke_steps = 250
        print(
            f"=== [SMOKE-V3 1/3] Building 1% dataset ({smoke_samples:,} samples) ===",
            flush=True,
        )
        ds, fq = build_data_v3_remote.remote(
            max_samples=smoke_samples,
            dataset_name="smoke_v3.jsonl",
            freq_name="smoke_v3_freq.json",
            rebuild=rebuild_data,
        )
        print(f"Smoke dataset ready: {ds}, {fq}", flush=True)

        print(
            "=== [SMOKE-V3 2/3] Distilling with sarashina2.2-1b (LCP KV-cache + parity check) ===",
            flush=True,
        )
        dist = distill_v3_remote.remote(
            in_name="smoke_v3.jsonl",
            out_name="smoke_v3_distilled.jsonl",
            min_val_top1=0.55,
            rebuild=rebuild_distill,
        )
        print(f"Smoke distilled ready: {dist}", flush=True)

        print(
            f"=== [SMOKE-V3 3/3] Training {config} for {smoke_steps} steps + exporting parity_ref.json ===",
            flush=True,
        )
        out = train_v3_remote.remote(
            config_name=config,
            steps=smoke_steps,
            dataset_name="smoke_v3_distilled.jsonl",
            freq_name="smoke_v3_freq.json",
            out_subdir="smoke_v3",
        )
        print(f"SMOKE-V3 PASSED! Artifacts in Modal Volume: {out}", flush=True)

    elif mode == "v3":
        print(
            f"=== [V3 1/3] Building v3 dataset ({max_samples:,} samples + leak-free freq_table) ===",
            flush=True,
        )
        ds, fq = build_data_v3_remote.remote(
            max_samples=max_samples,
            dataset_name="train_v3.jsonl",
            freq_name="freq_v3.json",
            rebuild=rebuild_data,
        )
        print(f"Dataset ready: {ds}, {fq}", flush=True)

        print(
            "=== [V3 2/3] Distilling with sarashina2.2-1b (MIT, 2-View LCP KV-cache) ===",
            flush=True,
        )
        dist = distill_v3_remote.remote(
            in_name="train_v3.jsonl",
            out_name="train_v3_distilled.jsonl",
            min_val_top1=0.55,
            rebuild=rebuild_distill,
        )
        print(f"Distilled dataset ready: {dist}", flush=True)

        print(
            f"=== [V3 3/3] Training suzuri-nn v3 ({config}, {steps:,} steps on L4 GPU) ===",
            flush=True,
        )
        out = train_v3_remote.remote(
            config_name=config,
            steps=steps,
            dataset_name="train_v3_distilled.jsonl",
            freq_name="freq_v3.json",
            out_subdir="v3",
        )
        print(f"v3 done! Artifacts in Modal Volume: {out}", flush=True)

    elif mode == "build-data-v3":
        ds, fq = build_data_v3_remote.remote(
            max_samples=max_samples,
            dataset_name="train_v3.jsonl",
            freq_name="freq_v3.json",
            rebuild=True,
        )
        print(f"Built v3 dataset: {ds}, {fq}", flush=True)

    elif mode == "distill-v3":
        dist = distill_v3_remote.remote(
            in_name="train_v3.jsonl",
            out_name="train_v3_distilled.jsonl",
            min_val_top1=0.55,
            rebuild=rebuild_distill,
        )
        print(f"Distilled v3 dataset: {dist}", flush=True)

    elif mode == "train-v3":
        out = train_v3_remote.remote(
            config_name=config,
            steps=steps,
            dataset_name="train_v3_distilled.jsonl",
            freq_name="freq_v3.json",
            out_subdir="v3",
        )
        print(f"Trained v3 model: {out}", flush=True)

    else:
        raise ValueError(
            f"unknown mode: {mode} (use 'smoke-v3', 'v3', 'build-data-v3', 'distill-v3', or 'train-v3')"
        )
