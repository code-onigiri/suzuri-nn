//! 配布バイナリ（Rust 経路 + 統合 SKK 辞書）での実入力評価ベンチマーク。
//!
//! - 「胃の中身を／靴を／床を」＋`はく` の合格条件チェック（吐く・履く・掃くが候補に入り文脈で切り替わるか）
//! - 「スレッド間の／新しい靴を」＋`はいた`（排他 vs 履いた）
//! - Stage 2 ON vs Stage 2 OFF（Stage 1 単体）の比較表示

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use suzuri_nn::SuzuriEngine;
use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::types::{Candidate, ContextInput, EngineConfig};

fn main() {
    let dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts/v3"));
    let dict_path = env::args()
        .nth(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts/skk_dicts/merged.utf8.skk"));

    let t_load = Instant::now();
    let mut engine = SuzuriEngine::load(
        dir.join("model.sznn"),
        dir.join("tokenizer.sztk"),
        Some(dir.join("dict.szdc")),
        None::<&str>,
        EngineConfig::default(),
    )
    .unwrap_or_else(|e| panic!("failed to load model from {}: {e}", dir.display()));

    let dict = SkkDictStore::load_utf8(&dict_path)
        .unwrap_or_else(|e| panic!("failed to load SKK dict {}: {e}", dict_path.display()));

    println!(
        "Loaded {} + {} ({} entries) in {:.1} ms (engine mem: {:.2} MB, dict mem: {:.2} MB, cache: {})",
        dir.display(),
        dict.label,
        dict.total_entries,
        t_load.elapsed().as_secs_f64() * 1000.0,
        engine.estimated_memory_bytes() as f64 / (1024.0 * 1024.0),
        dict.estimated_memory_bytes() as f64 / (1024.0 * 1024.0),
        engine.dict_cache.static_len(),
    );

    let cases: Vec<(&str, &str, ContextInput<'_>)> = vec![
        (
            "合格テスト1: 胃の中身を + はく -> 吐く",
            "吐く",
            ContextInput {
                local_left: Some("気分が悪くて胃の中身を"),
                local_right: Some("。"),
                global_chunks: &["体調不良", "吐き気とめまい"],
                query_reading: "はく",
            },
        ),
        (
            "合格テスト2: 新しい靴を + はく -> 履く",
            "履く",
            ContextInput {
                local_left: Some("新しい靴を"),
                local_right: Some("。"),
                global_chunks: &["スニーカーを買った", "散歩に出かける"],
                query_reading: "はく",
            },
        ),
        (
            "合格テスト3: ほうきで床を + はく -> 掃く",
            "掃く",
            ContextInput {
                local_left: Some("ほうきで床を"),
                local_right: Some("。"),
                global_chunks: &["部屋の掃除", "ちりとりとほうき"],
                query_reading: "はく",
            },
        ),
        (
            "合格テスト4: 金 + はく -> 箔",
            "箔",
            ContextInput {
                local_left: Some("工芸品に金"),
                local_right: Some("を貼る"),
                global_chunks: &["金沢の伝統工芸", "漆器と装飾"],
                query_reading: "はく",
            },
        ),
        (
            "合格テスト5: スレッド間の + はいた -> 排他",
            "排他",
            ContextInput {
                local_left: Some("スレッド間の"),
                local_right: Some("制御を実装する"),
                global_chunks: &["Linuxカーネル", "ミューテックスとロック競合"],
                query_reading: "はいた",
            },
        ),
        (
            "合格テスト6: 新しい靴を + はいた -> 履いた",
            "履いた",
            ContextInput {
                local_left: Some("新しいスニーカーを"),
                local_right: Some("ので歩きやすい"),
                global_chunks: &["週末のショッピング", "散歩コース"],
                query_reading: "はいた",
            },
        ),
        (
            "合格テスト7: 忘年会(直前欠損) + かんじ -> 幹事",
            "幹事",
            ContextInput {
                local_left: None,
                local_right: None,
                global_chunks: &["飲み会の店を予約した", "出欠確認と会費の回収", "忘年会の案内"],
                query_reading: "かんじ",
            },
        ),
        (
            "合格テスト8: 難しい + かんじ -> 漢字",
            "漢字",
            ContextInput {
                local_left: Some("難しい"),
                local_right: Some("の読み方を調べる"),
                global_chunks: &["国語辞典", "部首と画数"],
                query_reading: "かんじ",
            },
        ),
    ];

    // Stage 2 OFF / ON を同じキャッシュ状態で公平比較するため全ケースを事前ウォームアップ
    for (_, _, ctx) in &cases {
        let generated = dict.generate_candidates(ctx.query_reading, 48);
        let cands: Vec<Candidate<'_>> = generated.iter().map(|g| g.as_candidate()).collect();
        let _ = engine.rerank(ctx, &cands, 1_700_000_000);
    }

    for enable_s2 in [false, true] {
        engine.config.enable_stage2 = enable_s2;
        engine.reset_local_context();
        println!(
            "\n==================== Stage2={} ====================",
            if enable_s2 { "ON" } else { "OFF (Stage1 only)" }
        );
        let mut hits_top1 = 0usize;
        let mut hits_top3 = 0usize;
        let mut recall = 0usize;

        for (label, expected, ctx) in &cases {
            let generated = dict.generate_candidates(ctx.query_reading, 48);
            let cands: Vec<Candidate<'_>> = generated.iter().map(|g| g.as_candidate()).collect();
            let in_cands = cands.iter().any(|c| c.surface == *expected);
            if in_cands {
                recall += 1;
            }
            let t0 = Instant::now();
            let scored = engine.rerank(ctx, &cands, 1_700_000_000);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            let rank = scored
                .iter()
                .position(|s| s.surface == *expected)
                .map(|r| r + 1);
            if rank == Some(1) {
                hits_top1 += 1;
            }
            if rank.is_some_and(|r| r <= 3) {
                hits_top3 += 1;
            }

            println!(
                "\n[{label}] ({ms:.2} ms, cands={}, expected_rank={:?})",
                cands.len(),
                rank
            );
            for (i, s) in scored.iter().take(5).enumerate() {
                let mark = if s.surface == *expected { " <==" } else { "" };
                println!(
                    "  #{}: {} [{:?}] total={:+.3} (s1={:+.3}, s2={:+.3}, prior={:+.3}){mark}",
                    i + 1,
                    s.surface,
                    s.kind,
                    s.total_score,
                    s.stage1_score,
                    s.stage2_delta,
                    s.prior_contrib
                );
            }
        }
        println!(
            "\nSummary (Stage2={}): Recall={}/{}, Top1={}/{}, Top3={}/{}",
            enable_s2,
            recall,
            cases.len(),
            hits_top1,
            cases.len(),
            hits_top3,
            cases.len()
        );
    }
}
