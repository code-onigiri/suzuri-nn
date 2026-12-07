//! `suzuri-nn v6` 外部辞書依存・未知語耐性・自動記憶 (`AutoMemory`)・文書内反復 (`doc_repeat`) 検証テスト。

use std::env;
use suzuri_nn::v6::{SuzuriV6Config, SuzuriV6Pipeline};

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut lattice_path = "artifacts/v6_ab/v6_lattice.sznn".to_string();
    let mut lm_path = "artifacts/v6_clm_g2/v6_clm_g2.sznn".to_string();
    let mut skk_path = "artifacts/skk_dicts/merged.utf8.skk".to_string();
    let mut ngram_path = "artifacts/v5_g1/ngram_120m.szng".to_string();
    let mut cfg = SuzuriV6Config::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--v7" => {
                lattice_path = "artifacts/v7/v7_lattice.sznn".to_string();
                lm_path = "artifacts/v7/v7_clm_g3_ema.sznn".to_string();
                skk_path = "artifacts/skk_dicts/merged_v7.utf8.skk".to_string();
                ngram_path = "artifacts/v7/ngram_v7.szng".to_string();
                cfg = SuzuriV6Config::v7_default();
                i += 1;
            }
            "--lattice" if i + 1 < args.len() => { lattice_path = args[i + 1].clone(); i += 2; }
            "--lm" if i + 1 < args.len() => { lm_path = args[i + 1].clone(); i += 2; }
            "--skk" if i + 1 < args.len() => { skk_path = args[i + 1].clone(); i += 2; }
            "--ngram" if i + 1 < args.len() => { ngram_path = args[i + 1].clone(); i += 2; }
            _ => { i += 1; }
        }
    }

    let mut pipe = SuzuriV6Pipeline::load_from_paths(
        "artifacts/v5_g1/tokenizer.sztk",
        "artifacts/v5_g1/dict.szdc",
        &lattice_path,
        &lm_path,
        &skk_path,
        &ngram_path,
        cfg,
    )
    .expect("load SuzuriV6Pipeline");

    println!("=== [1] 外部ユーザー辞書への完全未知語追加（モデル再学習ゼロ） ===");
    let before = pipe.convert("新しいIMEの", "すずりにゅーらるをつかう");
    println!("  追加前: 「新しいIMEの」+ すずりにゅーらるをつかう -> {before}");
    pipe.add_user_word("すずりにゅーらる", "硯Neural");
    let after = pipe.convert("新しいIMEの", "すずりにゅーらるをつかう");
    println!("  追加後: 「新しいIMEの」+ すずりにゅーらるをつかう -> {after}");
    assert!(
        after.contains("硯Neural"),
        "user_dict unknown word failed: {after}"
    );

    println!("\n=== [2] ユーザー辞書に架空の難読人名を追加（既存同音語に打ち勝つか） ===");
    let before_name = pipe.convert("昨日、友人の", "たかはしくんとあった");
    println!("  追加前: 「昨日、友人の」+ たかはしくんとあった -> {before_name}");
    pipe.add_user_word("たかはし", "鷹觜");
    let after_name = pipe.convert("昨日、友人の", "たかはしくんとあった");
    println!("  追加後: 「昨日、友人の」+ たかはしくんとあった -> {after_name}");
    assert!(
        after_name.contains("鷹觜"),
        "user_dict rare surname failed: {after_name}"
    );

    println!("\n=== [3] AutoMemory: ユーザー辞書未登録の未知語を 1 回確定 → 2 回目で自動 1 位化 ===");
    pipe.clear_context();
    let t0 = 1_750_000_000u64;
    let m_before = pipe.convert_n_best_at("新作ゲームの", "ぜろぐりっどをあそぶ", t0);
    println!("  確定前: 「新作ゲームの」+ ぜろぐりっどをあそぶ -> {}", m_before[0].surface);
    pipe.commit("新作ゲームの", "ぜろぐりっど", "零Grid", t0);
    let m_after = pipe.convert_n_best_at("新作ゲームの", "ぜろぐりっどをあそぶ", t0 + 10);
    println!(
        "  確定後: 「新作ゲームの」+ ぜろぐりっどをあそぶ -> {} (mem_bonus={:.2})",
        m_after[0].surface, m_after[0].memory_bonus
    );
    assert!(
        m_after[0].surface.contains("零Grid"),
        "AutoMemory unknown word commit failed: {}",
        m_after[0].surface
    );

    println!("\n=== [4] 文書内反復 (doc_repeat): 左文脈で既出の希少固有名詞を自動ブースト ===");
    pipe.clear_context();
    let dr_no_ctx = pipe.convert("", "ほくせいせんにのる");
    let dr_with_ctx = pipe.convert("三重県の北勢線はナローゲージとして有名だ。明日も", "ほくせいせんにのる");
    println!("  文脈なし: ほくせいせんにのる -> {dr_no_ctx}");
    println!("  文脈あり: ...北勢線... + ほくせいせんにのる -> {dr_with_ctx}");
    assert!(
        dr_with_ctx.contains("北勢線"),
        "doc_repeat proper noun failed: {dr_with_ctx}"
    );

    println!("\n=== [5] blame で見つかった誤発火ケースの確認 (8ガス / Aと) ===");
    pipe.clear_context();
    let fix1 = pipe.convert("", "なんかね、にわのきにはちがすをつくってて、こわくてちかづけないんだよ。");
    let fix2 = pipe.convert("", "えーとですね、かいぎのじかん、あさはやいとでんしゃがこんでるんで、すこしおそくしてほしいんですが。");
    println!("  ハチガス修正確認: {fix1}");
    println!("  エート修正確認  : {fix2}");

    println!("\nALL UNKNOWN-WORD / MEMORY / DOC-REPEAT CHECKS PASSED!");
}
