//! `suzuri-nn` 動作確認・チューニング用ローカル WebUI（SKK 統合辞書＋送り仮名自動展開・外部クレート 0）。
//!
//! 起動例:
//!   cargo run --release --example webui -- artifacts/v2 7860 artifacts/skk_dicts/merged.utf8.skk
//!   -> http://127.0.0.1:7860

use std::collections::{HashMap, HashSet};
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use suzuri_nn::SuzuriEngine;
use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::types::{
    Candidate, CandidateKind, CandidateSource, CommitEvent, ContextInput, EngineConfig, ModelConfig,
};

struct AppState {
    engine: SuzuriEngine,
    dict: SkkDictStore,
    model_label: String,
    memory_path: Option<PathBuf>,
}

fn persist_memory_atomic(st: &AppState) {
    let Some(ref path) = st.memory_path else {
        return;
    };
    let tmp = path.with_extension("szmm.tmp");
    if let Err(e) = st.engine.memory.save_to_file(&tmp) {
        eprintln!("[warn] failed to save auto memory to {}: {e}", tmp.display());
        return;
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        eprintln!("[warn] failed to rename auto memory {}: {e}", path.display());
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_700_000_000)
}

fn main() {
    let dir_arg = env::args().nth(1);
    let port: u16 = env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(7860);
    let dict_arg = env::args().nth(3);

    let t0 = Instant::now();
    let (engine, label, memory_path) = if let Some(ref dir_str) = dir_arg {
        let dir = PathBuf::from(dir_str);
        let mem_path = dir.join("user_memory.szmm");
        let eng = SuzuriEngine::load(
            dir.join("model.sznn"),
            dir.join("tokenizer.sztk"),
            Some(dir.join("dict.szdc")),
            Some(&mem_path),
            EngineConfig::default(),
        )
        .unwrap_or_else(|e| panic!("failed to load model from {}: {e}", dir.display()));
        (eng, dir.display().to_string(), Some(mem_path))
    } else {
        let default_dir = PathBuf::from("artifacts/v3");
        if default_dir.join("model.sznn").exists() {
            let mem_path = default_dir.join("user_memory.szmm");
            let eng = SuzuriEngine::load(
                default_dir.join("model.sznn"),
                default_dir.join("tokenizer.sztk"),
                Some(default_dir.join("dict.szdc")),
                Some(&mem_path),
                EngineConfig::default(),
            )
            .expect("failed to load artifacts/v3");
            (eng, "artifacts/v3".to_string(), Some(mem_path))
        } else {
            (
                SuzuriEngine::init_deterministic(ModelConfig::tiny(), EngineConfig::default(), 42),
                "deterministic-tiny (untrained)".to_string(),
                None,
            )
        }
    };

    let dict_path = dict_arg
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts/skk_dicts/merged.utf8.skk"));
    let dict = if dict_path.exists() {
        SkkDictStore::load_utf8(&dict_path)
            .unwrap_or_else(|e| panic!("failed to load SKK dict {}: {e}", dict_path.display()))
    } else {
        SkkDictStore::empty()
    };

    println!(
        "Loaded model ({label}) + SKK dict ({}, {} entries) in {:.1} ms",
        dict.label,
        dict.total_entries,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let state = Arc::new(Mutex::new(AppState {
        engine,
        dict,
        model_label: label.clone(),
        memory_path,
    }));

    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("failed to bind {addr}: {e}"));
    println!("suzuri-nn WebUI listening on http://{addr}");

    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            let _ = handle_client(stream, st);
        });
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<Mutex<AppState>>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }

    let mut body = vec![0u8; content_len.min(1024 * 1024)];
    if !body.is_empty() {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/") => send_response(&mut stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML),
        ("POST", "/api/rerank") => {
            let form = parse_form(&body_str);
            let mut st = state.lock().unwrap();
            let json = handle_rerank(&mut st, &form);
            send_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("POST", "/api/commit") => {
            let form = parse_form(&body_str);
            let mut st = state.lock().unwrap();
            handle_commit(&mut st, &form);
            persist_memory_atomic(&st);
            let json = handle_rerank(&mut st, &form);
            send_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("POST", "/api/undo") => {
            let form = parse_form(&body_str);
            let mut st = state.lock().unwrap();
            let reading = form
                .get("snap_reading")
                .or_else(|| form.get("reading"))
                .map(|s| s.trim())
                .unwrap_or("");
            let chosen = form.get("chosen_surface").map(|s| s.trim()).unwrap_or("");
            if !reading.is_empty() && !chosen.is_empty() {
                st.engine.undo_commit(reading, chosen);
                persist_memory_atomic(&st);
            }
            let json = handle_rerank(&mut st, &form);
            send_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("POST", "/api/reset-memory") => {
            let mut st = state.lock().unwrap();
            let d = st.engine.model.config.d_embed;
            let cfg = st.engine.config.clone();
            st.engine.memory =
                suzuri_nn::memory::AutoMemory::new(d, cfg.memory_half_life_secs, cfg.memory_max_entries);
            st.engine.clear_global_context();
            st.engine.reset_local_context();
            persist_memory_atomic(&st);
            let json = format!(
                "{{\"ok\":true,\"auto_memory_entries\":{}}}",
                st.engine.memory.len()
            );
            send_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        _ => send_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", "Not Found"),
    }
}

fn handle_commit(st: &mut AppState, form: &HashMap<String, String>) {
    // 候補描画時のスナップショットがあればそちらを優先使用（レースによる誤記憶防止）
    let local_left = form
        .get("snap_local_left")
        .or_else(|| form.get("local_left"))
        .map(|s| s.as_str())
        .filter(|s| !s.is_empty());
    let local_right = form
        .get("snap_local_right")
        .or_else(|| form.get("local_right"))
        .map(|s| s.as_str())
        .filter(|s| !s.is_empty());
    let reading = form
        .get("snap_reading")
        .or_else(|| form.get("reading"))
        .map(|s| s.trim())
        .unwrap_or("");
    let chosen = form.get("chosen_surface").map(|s| s.trim()).unwrap_or("");
    let ann = form
        .get("chosen_annotation")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    if chosen.is_empty() || reading.is_empty() {
        return;
    }

    let chunks_owned: Vec<String> = form
        .get("snap_global_text")
        .or_else(|| form.get("global_text"))
        .map(|s| {
            s.lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let chunk_refs: Vec<&str> = chunks_owned.iter().map(|s| s.as_str()).collect();

    let ctx = ContextInput {
        local_left,
        local_right,
        global_chunks: &chunk_refs,
        query_reading: reading,
    };
    st.engine.record_commit(&CommitEvent {
        context: ctx,
        chosen_surface: chosen,
        annotation: ann,
        timestamp_secs: now_secs(),
    });
}

fn handle_rerank(st: &mut AppState, form: &HashMap<String, String>) -> String {
    let local_left = form.get("local_left").map(|s| s.as_str()).filter(|s| !s.is_empty());
    let local_right = form.get("local_right").map(|s| s.as_str()).filter(|s| !s.is_empty());
    let reading = form.get("reading").map(|s| s.trim()).unwrap_or("");
    let use_dict = form.get("use_dict").map(|s| s != "0" && s != "false").unwrap_or(true);
    let enable_stage2 = form
        .get("enable_stage2")
        .map(|s| s != "0" && s != "false")
        .unwrap_or(true);
    let req_seq = form.get("req_seq").and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);

    st.engine.config.enable_stage2 = enable_stage2;

    let chunks_owned: Vec<String> = form
        .get("global_text")
        .map(|s| {
            s.lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let chunk_refs: Vec<&str> = chunks_owned.iter().map(|s| s.as_str()).collect();

    // 1. 共通候補生成器（SKK 送り仮名自動展開 + 音便 + 誤活用ガード）
    let mut gen_cands = if use_dict && !reading.is_empty() {
        st.dict.generate_candidates(reading, 48)
    } else {
        Vec::new()
    };
    let dict_hits = gen_cands.len();
    let mut seen: HashSet<String> = gen_cands.iter().map(|c| c.surface.clone()).collect();

    // 2. 手動追加候補（有限値 prior チェック付き）
    if let Some(raw_cands) = form.get("candidates") {
        for line in raw_cands.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut segs = trimmed.splitn(3, ';');
            let surface = segs.next().unwrap_or("").trim().to_string();
            if surface.is_empty() || !seen.insert(surface.clone()) {
                continue;
            }
            let ann = segs
                .next()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
            let prior = segs
                .next()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 2.0);
            let kind = CandidateKind::infer(&surface, None, CandidateSource::UserDict);
            gen_cands.push(suzuri_nn::candidate_gen::GeneratedCandidate {
                surface,
                okuri: None,
                reading: reading.to_string(),
                annotation: ann,
                prior_score: prior,
                source: CandidateSource::UserDict,
                kind,
            });
        }
    }

    let cands: Vec<Candidate<'_>> = gen_cands.iter().map(|g| g.as_candidate()).collect();
    let ctx = ContextInput {
        local_left,
        local_right,
        global_chunks: &chunk_refs,
        query_reading: reading,
    };

    let t0 = Instant::now();
    let scored = st.engine.rerank(&ctx, &cands, now_secs());
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let total_mem_mb = (st.engine.estimated_memory_bytes() + st.dict.estimated_memory_bytes())
        as f64
        / (1024.0 * 1024.0);

    let mut out = String::from("{");
    out.push_str(&format!(
        "\"req_seq\":{},\"model\":\"{}\",\"dict_total\":{},\"dict_hits\":{},\"latency_ms\":{:.3},\"memory_mb\":{:.2},\"auto_memory_entries\":{},\"results\":[",
        req_seq,
        json_escape(&st.model_label),
        st.dict.total_entries,
        dict_hits,
        latency_ms,
        total_mem_mb,
        st.engine.memory.len(),
    ));
    for (i, s) in scored.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let src = match s.source {
            CandidateSource::SystemDict => "SystemDict",
            CandidateSource::DomainDict => "DomainDict",
            CandidateSource::UserDict => "UserDict",
            CandidateSource::AutoMemory => "AutoMemory",
            CandidateSource::External => "External",
        };
        let kind = match s.kind {
            CandidateKind::Word => "熟語",
            CandidateKind::SingleKanji => "単漢字",
            CandidateKind::OkuriAri => "送りあり",
            CandidateKind::ProperNoun => "専門/固有",
            CandidateKind::AutoMemory => "自動記憶",
        };
        out.push_str(&format!(
            "{{\"surface\":\"{}\",\"annotation\":\"{}\",\"source\":\"{}\",\"kind\":\"{}\",\"total\":{:.4},\"s1\":{:.4},\"s2\":{:.4},\"memory\":{:.4},\"prior\":{:.4}}}",
            json_escape(&s.surface),
            json_escape(s.annotation.as_deref().unwrap_or("")),
            src,
            kind,
            safe_f32(s.total_score),
            safe_f32(s.stage1_score),
            safe_f32(s.stage2_delta),
            safe_f32(s.memory_bonus),
            safe_f32(s.prior_contrib),
        ));
    }
    out.push_str("]}");
    out
}

fn safe_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn parse_form(body: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in body.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

const INDEX_HTML: &str = r##"<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>suzuri-nn v3 Playground</title>
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --panel-2: #1f242e; --border: #2c3342;
    --text: #e6eaf2; --muted: #939eb2; --accent: #6ea8fe; --mem: #4fd1c5; --warn: #f6ad55; --okuri: #c084fc;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Noto Sans JP", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { padding: 14px 22px; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; background: var(--panel); }
  header h1 { margin: 0; font-size: 18px; }
  .stats { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; color: var(--muted); }
  .pill { background: var(--panel-2); border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; }
  .pill b { color: var(--text); }
  main { max-width: 1180px; margin: 18px auto; padding: 0 16px; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  .card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .card h2 { margin: 0; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  input[type="text"], textarea { width: 100%; background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 14px; font-family: inherit; }
  input.reading-box { font-size: 18px; font-weight: 600; border-color: var(--accent); padding: 10px 12px; }
  textarea { resize: vertical; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .presets, .actions, .toggles { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .toggle-label { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: var(--text); cursor: pointer; margin: 0; }
  button { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #0a0e14; border-color: var(--accent); font-weight: 600; }
  button.mem-btn { border-color: var(--mem); color: var(--mem); padding: 4px 10px; font-size: 12px; }
  button.mem-btn:hover { background: var(--mem); color: #091314; }
  button.danger { border-color: #e53e3e; color: #fc8181; }
  .results-scroll { display: flex; flex-direction: column; gap: 8px; max-height: 76vh; overflow-y: auto; padding-right: 4px; }
  .cand-item { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; }
  .cand-item.top1 { border-color: var(--accent); }
  .cand-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .cand-title { display: flex; align-items: baseline; gap: 7px; flex-wrap: wrap; }
  .rank { font-weight: 700; color: var(--accent); font-size: 13px; }
  .surface { font-size: 17px; font-weight: 700; }
  .ann { font-size: 12px; color: var(--muted); }
  .tag { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: #232a38; color: var(--muted); border: 1px solid var(--border); }
  .tag.kind-okuri { color: var(--okuri); border-color: var(--okuri); }
  .tag.AutoMemory { color: var(--mem); border-color: var(--mem); }
  .scores { display: flex; gap: 10px; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; flex-wrap: wrap; }
  .scores b { color: var(--text); }
  .bar-bg { height: 5px; background: #101319; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--mem)); }
  .unk-box { border-top: 1px dashed var(--border); padding-top: 12px; display: flex; flex-direction: column; gap: 8px; }
  .hint { font-size: 12px; color: var(--muted); margin: 0; }
</style>
</head>
<body>
<header>
  <h1>硯 suzuri-nn v3 Playground</h1>
  <div class="stats">
    <span class="pill">Model: <b id="st-model">-</b></span>
    <span class="pill">SKK Dict: <b id="st-dict-total">-</b></span>
    <span class="pill">Latency: <b id="st-lat">-</b> ms</span>
    <span class="pill">Total Mem: <b id="st-mem">-</b> / 600 MB</span>
    <span class="pill">AutoMemory: <b id="st-auto">-</b></span>
  </div>
</header>

<main>
  <section class="card">
    <h2>入力コンテキスト &amp; 読み（送り仮名自動展開対応）</h2>
    <div class="presets">
      <button onclick="applyPreset('haku_vomit')">胃の中身を+はく</button>
      <button onclick="applyPreset('haku_shoes')">靴を+はく</button>
      <button onclick="applyPreset('haku_sweep')">床を+はく</button>
      <button onclick="applyPreset('haku_gold')">金+はく</button>
      <button onclick="applyPreset('haita_os')">OS+はいた</button>
      <button onclick="applyPreset('haita_shoes')">靴+はいた</button>
      <button onclick="applyPreset('kanji_party')">忘年会+かんじ</button>
      <button onclick="clearLocal()">直前欠損</button>
    </div>

    <div>
      <label>入力読み（ひらがなで送り自動展開 / 明示は <code>はk</code> 等）</label>
      <input id="reading" class="reading-box" type="text" value="はく" oninput="scheduleRerank()" />
    </div>

    <div class="toggles">
      <label class="toggle-label"><input id="use_dict" type="checkbox" checked onchange="runRerank()" /> SKK辞書＋送り自動展開</label>
      <label class="toggle-label"><input id="enable_stage2" type="checkbox" checked onchange="runRerank()" /> Stage 2 有効</label>
      <label class="toggle-label"><input id="append_on_commit" type="checkbox" /> 確定時に左文脈へ追記</label>
    </div>

    <div class="row">
      <div>
        <label>直前文脈 (local_left)</label>
        <input id="local_left" type="text" value="気分が悪くて胃の中身を" oninput="scheduleRerank()" />
      </div>
      <div>
        <label>直後文脈 (local_right / 任意)</label>
        <input id="local_right" type="text" value="。" oninput="scheduleRerank()" />
      </div>
    </div>

    <div>
      <label>広域文脈 (global_chunks / 64字チャンク自動分割・順不同OK・最大4000字)</label>
      <textarea id="global_text" rows="3" oninput="scheduleRerank()">体調不良
吐き気とめまい</textarea>
    </div>

    <div>
      <label>手動追加候補（任意 / <code>表記;注釈;prior</code>）</label>
      <textarea id="candidates" rows="2" placeholder="辞書に無い候補を比較したい時だけ入力..." oninput="scheduleRerank()"></textarea>
    </div>

    <div class="actions">
      <button class="primary" onclick="runRerank()">リランク実行</button>
      <button class="danger" onclick="resetMemory()">自動記憶をリセット</button>
    </div>

    <div class="unk-box">
      <label>未知語の自動記憶テスト</label>
      <div class="row">
        <input id="unk_surface" type="text" placeholder="未知語表記 (例: suzuri-nn)" />
        <input id="unk_ann" type="text" placeholder="注釈 (任意)" />
      </div>
      <div class="actions">
        <button class="mem-btn" onclick="commitUnknown()">この未知語を確定して記憶</button>
      </div>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>リランク結果</h2>
      <span class="hint" id="hit-info">候補数: -</span>
    </div>
    <div id="results" class="results-scroll"></div>
  </section>
</main>

<script>
const PRESETS = {
  haku_vomit: { local_left: "気分が悪くて胃の中身を", local_right: "。", global_text: "体調不良\n吐き気とめまい", reading: "はく", candidates: "" },
  haku_shoes: { local_left: "新しい靴を", local_right: "。", global_text: "スニーカーを買った\n散歩に出かける", reading: "はく", candidates: "" },
  haku_sweep: { local_left: "ほうきで床を", local_right: "。", global_text: "部屋の掃除\nちりとりとほうき", reading: "はく", candidates: "" },
  haku_gold: { local_left: "工芸品に金", local_right: "を貼る", global_text: "金沢の伝統工芸\n漆器と装飾", reading: "はく", candidates: "" },
  haita_os: { local_left: "スレッド間の", local_right: "制御を実装する", global_text: "Linuxカーネル\nミューテックスとロック競合", reading: "はいた", candidates: "" },
  haita_shoes: { local_left: "新しいスニーカーを", local_right: "ので歩きやすい", global_text: "週末のショッピング\n散歩コース", reading: "はいた", candidates: "" },
  kanji_party: { local_left: "", local_right: "", global_text: "飲み会の店を予約した\n出欠確認と会費の回収\n忘年会の案内", reading: "かんじ", candidates: "" }
};

let reqSeq = 0;
let latestAppliedSeq = 0;
let debounceTimer = null;

function scheduleRerank() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runRerank, 120);
}

function applyPreset(key) {
  const p = PRESETS[key];
  for (const [k, v] of Object.entries(p)) document.getElementById(k).value = v;
  runRerank();
}

function clearLocal() {
  document.getElementById("local_left").value = "";
  document.getElementById("local_right").value = "";
  runRerank();
}

function currentSnapshot() {
  return {
    local_left: document.getElementById("local_left").value,
    local_right: document.getElementById("local_right").value,
    global_text: document.getElementById("global_text").value,
    reading: document.getElementById("reading").value,
    candidates: document.getElementById("candidates").value,
    use_dict: document.getElementById("use_dict").checked ? "1" : "0",
    enable_stage2: document.getElementById("enable_stage2").checked ? "1" : "0"
  };
}

function buildParams(snap, extra = {}) {
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(snap)) params.set(k, v);
  for (const [k, v] of Object.entries(extra)) params.set(k, v);
  return params;
}

function renderResults(data, snap) {
  if (data.req_seq && data.req_seq < latestAppliedSeq) return;
  if (data.req_seq) latestAppliedSeq = data.req_seq;

  document.getElementById("st-model").textContent = data.model;
  document.getElementById("st-dict-total").textContent = data.dict_total ? `${Number(data.dict_total).toLocaleString()}語` : "未接続";
  document.getElementById("st-lat").textContent = Number(data.latency_ms).toFixed(2);
  document.getElementById("st-mem").textContent = Number(data.memory_mb).toFixed(1);
  document.getElementById("st-auto").textContent = Number(data.auto_memory_entries).toLocaleString();
  document.getElementById("hit-info").textContent = `辞書展開: ${Number(data.dict_hits || 0)} 件 / 表示: ${(data.results || []).length} 件`;

  const el = document.getElementById("results");
  el.innerHTML = "";
  if (!data.results || data.results.length === 0) {
    el.innerHTML = '<p style="color:var(--muted)">該当候補がありません</p>';
    return;
  }
  const scores = data.results.map(r => r.total);
  const minS = Math.min(...scores), maxS = Math.max(...scores);
  const span = Math.max(maxS - minS, 0.5);

  data.results.forEach((r, idx) => {
    const pct = Math.max(8, Math.min(100, ((r.total - minS) / span) * 100));
    const card = document.createElement("div");
    card.className = "cand-item" + (idx === 0 ? " top1" : "");
    const kindCls = r.kind === "送りあり" ? "kind-okuri" : "";
    card.innerHTML = `
      <div class="cand-head">
        <div class="cand-title">
          <span class="rank">#${idx + 1}</span>
          <span class="surface"></span>
          <span class="tag ${kindCls}">${r.kind}</span>
          <span class="tag ${r.source}">${r.source}</span>
          <span class="ann"></span>
        </div>
        <div class="actions">
          <button class="mem-btn commit-btn">確定(記憶)</button>
          ${r.memory > 0.001 ? '<button class="danger undo-btn">取消</button>' : ''}
        </div>
      </div>
      <div class="scores">
        <span>Total: <b>${r.total >= 0 ? "+" : ""}${r.total.toFixed(3)}</b></span>
        <span>S1: ${r.s1 >= 0 ? "+" : ""}${r.s1.toFixed(3)}</span>
        <span>S2Δ: ${r.s2 >= 0 ? "+" : ""}${r.s2.toFixed(3)}</span>
        <span>Prior: ${r.prior >= 0 ? "+" : ""}${r.prior.toFixed(3)}</span>
        <span>Mem: ${r.memory >= 0 ? "+" : ""}${r.memory.toFixed(3)}</span>
      </div>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
    `;
    card.querySelector(".surface").textContent = r.surface;
    card.querySelector(".ann").textContent = r.annotation ? `; ${r.annotation}` : "";
    card.querySelector(".commit-btn").onclick = () => commitCandidate(r.surface, r.annotation || "", snap);
    const undoBtn = card.querySelector(".undo-btn");
    if (undoBtn) undoBtn.onclick = () => undoCandidate(r.surface, snap);
    el.appendChild(card);
  });
}

async function runRerank() {
  const mySeq = ++reqSeq;
  const snap = currentSnapshot();
  const res = await fetch("/api/rerank", { method: "POST", body: buildParams(snap, { req_seq: String(mySeq) }) });
  renderResults(await res.json(), snap);
}

async function commitCandidate(surface, annotation, snap) {
  const mySeq = ++reqSeq;
  const append = document.getElementById("append_on_commit").checked;
  if (append) {
    document.getElementById("local_left").value += surface;
  }
  const nextSnap = currentSnapshot();
  const res = await fetch("/api/commit", {
    method: "POST",
    body: buildParams(nextSnap, {
      req_seq: String(mySeq),
      chosen_surface: surface,
      chosen_annotation: annotation,
      snap_reading: snap.reading,
      snap_local_left: snap.local_left,
      snap_local_right: snap.local_right,
      snap_global_text: snap.global_text
    })
  });
  renderResults(await res.json(), nextSnap);
}

async function undoCandidate(surface, snap) {
  const mySeq = ++reqSeq;
  const nextSnap = currentSnapshot();
  const res = await fetch("/api/undo", {
    method: "POST",
    body: buildParams(nextSnap, {
      req_seq: String(mySeq),
      chosen_surface: surface,
      snap_reading: snap.reading
    })
  });
  renderResults(await res.json(), nextSnap);
}

async function commitUnknown() {
  const surf = document.getElementById("unk_surface").value.trim();
  const ann = document.getElementById("unk_ann").value.trim();
  if (!surf) return;
  await commitCandidate(surf, ann, currentSnapshot());
}

async function resetMemory() {
  await fetch("/api/reset-memory", { method: "POST" });
  runRerank();
}

runRerank();
</script>
</body>
</html>
"##;
