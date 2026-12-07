use std::time::Instant;

use suzuri_nn::SuzuriEngine;
use suzuri_nn::types::{Candidate, CandidateSource, CommitEvent, ContextInput, EngineConfig, ModelConfig};

fn main() {
    for (label, cfg) in [("tiny", ModelConfig::tiny()), ("base", ModelConfig::base())] {
        let mut engine = SuzuriEngine::init_deterministic(cfg, EngineConfig::default(), 123);

        // 事前に広域チャンクを 10 個ほどリングバッファに積む（Linux で surrounding_text が無い想定）
        for chunk in [
            "LinuxのWayland環境でIMEのコンテキスト取得が不安定なケースへの対策",
            "Gated DeltaNetとPerceiver型トピックスロットを組み合わせる",
            "SKK-JISYO.Lをベースに専門用語辞書を大量に取り込む",
            "排他制御やミューテックスやスピンロックの比較検討",
        ] {
            engine.push_global_chunk(chunk);
        }

        let ctx = ContextInput {
            local_left: Some("スレッド間の"),
            local_right: None,
            global_chunks: &[], // 内部の広域リングバッファを利用
            query_reading: "はいた",
        };

        let cands = [
            Candidate::new("排他").with_annotation("他を排除すること;OS同期"),
            Candidate::new("履いた"),
            Candidate::new("吐いた"),
            Candidate::new("掃いた"),
            Candidate::new("排他制御")
                .with_annotation("IT専門用語")
                .with_source(CandidateSource::DomainDict),
        ];

        // ウォームアップ（初回は実行時キャッシュが空なので Candidate Encoder が走る）
        let _ = engine.rerank(&ctx, &cands, 1_700_000_000);

        // キャッシュヒット状態のレイテンシ計測（20 回平均）
        let iters = 20;
        let t0 = Instant::now();
        let mut last = Vec::new();
        for i in 0..iters {
            last = engine.rerank(&ctx, &cands, 1_700_000_000 + i);
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // 自動記憶の挙動チェック（未知語「排他ロック」を 4 回確定）
        for step in 0..4 {
            engine.record_commit(&CommitEvent {
                context: ctx.clone(),
                chosen_surface: "排他ロック",
                annotation: Some("カスタム用語"),
                timestamp_secs: 1_700_000_100 + step * 10,
            });
        }
        let after_mem = engine.rerank(&ctx, &cands, 1_700_000_200);

        println!("=== preset: {label} ===");
        println!(
            "estimated memory : {:.2} MB (budget: 600 MB)",
            engine.estimated_memory_bytes() as f64 / (1024.0 * 1024.0)
        );
        println!("avg rerank time  : {:.2} ms (cached candidates)", avg_ms);
        println!("top1 before mem  : {} ({:.3})", last[0].surface, last[0].total_score);
        println!(
            "top1 after mem   : {} ({:.3}, mem_bonus={:.3}, source={:?})",
            after_mem[0].surface,
            after_mem[0].total_score,
            after_mem[0].memory_bonus,
            after_mem[0].source
        );
    }
}
