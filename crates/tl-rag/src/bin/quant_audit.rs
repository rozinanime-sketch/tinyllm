//! Воспроизводимый сравнительный аудит 3 вариантов языковой модели:
//! FP32 (эталон), Q4_0 (4 бита), Q3_K (3 бита k-quants).
//!
//! Все 3 модели тестируются на одних и тех же 315 вопросах regression-300.jsonl
//! в строго одинаковых условиях: одинаковые retrieved documents, промпты,
//! настройки AnswerGate и greedy-параметры.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tl_model::{Model, QuantizedModel, QuantizedSession, Session};
use tl_rag::gate::AnswerGate;
use tl_rag::index::Index;
use tl_rag::lore_eval;
use tl_rag::own::select_sources;
use tl_rag::qa::{final_answer, format_prompt, NO_ANSWER_EN, NO_ANSWER_RU};
use tl_rag::translate::Translator;
use tl_rag::{expand_query, Hit};
use tl_tensor::Rng;
use tl_tokenizer::Tokenizer;

fn get_rss_mb() -> f32 {
    if let Ok(file) = File::open("/proc/self/status") {
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            if line.starts_with("VmRSS:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(kb) = parts[1].parse::<f32>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn get_peak_rss_mb() -> f32 {
    if let Ok(file) = File::open("/proc/self/status") {
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            if line.starts_with("VmPeak:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(kb) = parts[1].parse::<f32>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn is_no_answer(answer: &str) -> bool {
    let a = answer.to_lowercase();
    a.contains("sources do not contain")
        || a.contains("not contain the answer")
        || a.contains("нет ответа")
        || a.contains("не содержат ответа")
}

fn extract_citation(answer: &str) -> Option<usize> {
    for n in 1..=6 {
        if answer.contains(&format!("[{n}]")) {
            return Some(n);
        }
    }
    None
}

fn token_f1(pred: &str, targets: &[String]) -> f32 {
    let pred_tokens: Vec<String> = pred
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect();
    if pred_tokens.is_empty() {
        return 0.0;
    }
    let mut best_f1 = 0.0f32;
    for target in targets {
        let tgt_tokens: Vec<String> = target
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect();
        if tgt_tokens.is_empty() {
            continue;
        }
        let common = pred_tokens.iter().filter(|t| tgt_tokens.contains(t)).count();
        let prec = common as f32 / pred_tokens.len() as f32;
        let recall = common as f32 / tgt_tokens.len() as f32;
        if prec + recall > 0.0 {
            let f1 = 2.0 * prec * recall / (prec + recall);
            if f1 > best_f1 {
                best_f1 = f1;
            }
        }
    }
    best_f1
}

#[allow(dead_code)]
#[derive(Clone)]
struct FrozenInput {
    id: String,
    kind: String,
    q: String,
    docs: Vec<String>,
    any: Vec<String>,
    no_answer: bool,
    seen: bool,
    lang: String,
    prompt: String,
    sources: Vec<String>,
    used: Vec<Hit>,
    refused_by_gate: bool,
}

#[derive(Serialize, Deserialize, Clone)]
struct QuestionResult {
    id: String,
    kind: String,
    lang: String,
    raw_answer: String,
    final_answer: String,
    exact_match: bool,
    token_f1: f32,
    has_citation: bool,
    citation_slot: Option<usize>,
    citation_entailment: bool,
    is_hallucination: bool,
    is_refusal: bool,
    latency_ms: f32,
    gen_tokens: usize,
    tok_per_sec: f32,
}

#[allow(dead_code)]
struct ModelEvaluationSummary {
    model_tag: String,
    exact_match_all: f32,
    exact_match_en: f32,
    exact_match_ru: f32,
    token_f1_mean: f32,
    citation_accuracy: f32,
    citation_entailment: f32,
    hallucination_rate: f32,
    refusal_precision: f32,
    refusal_recall: f32,
    mean_latency_ms: f32,
    p50_latency_ms: f32,
    p95_latency_ms: f32,
    tokens_per_sec: f32,
    peak_ram_mb: f32,
    results: Vec<QuestionResult>,
}

fn main() {
    println!("================================================================================");
    println!("       TINYLLM QUANTIZATION COMPARATIVE AUDIT: FP32 vs Q4_0 vs Q3_K             ");
    println!("================================================================================\n");

    let fp32_path = "data/models/molab/base-sft-best.tlm";
    let q4_path = "data/models/base-sft-q4.tlm";
    let q3_path = "data/models/base-sft-q3.tlm";
    let tokenizer_path = "data/models/arknights-v3-8k.bpe";
    let dataset_path = "data/eval/regression-300.jsonl";

    println!("[*] Verifying file presence and checkpoints...");
    for (name, path) in [("FP32", fp32_path), ("Q4_0", q4_path), ("Q3_K", q3_path)] {
        if !Path::new(path).exists() {
            eprintln!("[-] Error: model file '{path}' not found!");
            std::process::exit(1);
        }
        let size_mb = std::fs::metadata(path).unwrap().len() as f64 / 1024.0 / 1024.0;
        println!("  -> {name:<6} checkpoint: {path} ({size_mb:.2} MB)");
    }

    let tok = Tokenizer::load(tokenizer_path).expect("Failed to load tokenizer");
    let questions = lore_eval::load(dataset_path).expect("Failed to load regression-300.jsonl");
    println!("[*] Loaded {} questions from {}", questions.len(), dataset_path);

    // 1. Построение замороженного RAG-контекста (Frozen Retrieval)
    println!("\n>>> ЭТАП 1: ПОСТРОЕНИЕ ЕДИНОГО ЗАМОРОЖЕННОГО КОНТЕКСТА (FROZEN RAG)...");
    let mut index = Index::open("data/store").expect("open store");
    if let Some(path) = tl_rag::rerank::default_path() {
        if let Ok(rr) = tl_rag::rerank::Reranker::load(&path) {
            index.set_reranker(Some(rr));
        }
    }
    let collection = "arknights";
    let names = index.names(collection).expect("names");
    let operator_names = index.operator_names(collection).expect("operator_names");
    let gate = AnswerGate::load_default(operator_names.clone());
    let translator = Translator::load_default();

    println!("  [+] Reranker: {}", if index.has_reranker() { "active" } else { "none" });
    println!("  [+] AnswerGate: {}", gate.as_ref().map_or("none", |_| "active"));
    println!("  [+] Translator: {}", translator.as_ref().map_or("none", |_| "active"));

    let t_freeze = Instant::now();
    let mut frozen_inputs = Vec::with_capacity(questions.len());

    // Предварительный перевод всех русских вопросов пачкой (с Hybrid Intent Guard)
    let normalized_questions: Vec<String> = questions.iter().map(|q| names.normalize(&q.q)).collect();
    let translated_queries: Vec<String> = match translator.as_ref() {
        Some(t) => t.translate_many(&normalized_questions.iter().map(String::as_str).collect::<Vec<_>>()),
        None => normalized_questions.clone(),
    };

    for (i, q) in questions.iter().enumerate() {
        let norm = &normalized_questions[i];
        let searched = &translated_queries[i];
        let query = expand_query(searched);

        let model_q = match tl_rag::translate::lang_of(norm) {
            Some(lang) if translator.is_some() && searched != norm => tl_rag::qa::lang_mark(lang, searched),
            _ => norm.clone(),
        };

        let hits = index.search(collection, &query, 6).expect("search");
        let (sources, used) = select_sources(&tok, 512, 3, 100, &model_q, &query, &hits);
        let prompt = format_prompt(&sources, &model_q);

        let refused_by_gate = hits.is_empty() || gate.as_ref().map_or(false, |g| g.refuses(&query, &used));

        frozen_inputs.push(FrozenInput {
            id: q.id.clone(),
            kind: q.kind.clone(),
            q: q.q.clone(),
            docs: q.docs.clone(),
            any: q.any.clone(),
            no_answer: q.no_answer,
            seen: q.seen,
            lang: q.lang.clone(),
            prompt,
            sources,
            used,
            refused_by_gate,
        });
    }
    println!("  [+] Frozen context ready for {} questions in {:.2}s", frozen_inputs.len(), t_freeze.elapsed().as_secs_f32());

    // 2. Изолированный прогон трех моделей
    println!("\n>>> ЭТАП 2: ПРОГОН ТРЁХ МОДЕЛЕЙ (FP32 -> Q4_0 -> Q3_K)...");
    let summary_fp32 = evaluate_fp32(fp32_path, &tok, &frozen_inputs);
    let summary_q4 = evaluate_quantized("Q4_0", q4_path, &tok, &frozen_inputs);
    let summary_q3 = evaluate_quantized("Q3_K", q3_path, &tok, &frozen_inputs);

    // 3. Сохранение сырых результатов
    let results_out_path = "data/eval/quant_audit_results.jsonl";
    save_audit_jsonl(results_out_path, &summary_fp32, &summary_q4, &summary_q3, &frozen_inputs);
    println!("\n[+] Detailed per-question results saved to {results_out_path}");

    // 4. Сравнительная статистика и парный bootstrap
    println!("\n>>> ЭТАП 3: СТАТИСТИЧЕСКИЙ АНАЛИЗ И ПАРНЫЙ BOOTSTRAP (B=1000)...");
    print_comparative_table(&summary_fp32, &summary_q4, &summary_q3);
    run_paired_bootstrap(&summary_fp32, &summary_q4, &summary_q3);

    // 5. Топ-30 наиболее показательных регрессий
    println!("\n>>> ЭТАП 4: ТОП-30 НАИБОЛЕЕ ПОКАЗАТЕЛЬНЫХ РЕГРЕССИЙ...");
    print_top_30_regressions(&summary_fp32, &summary_q4, &summary_q3, &frozen_inputs);
}

fn evaluate_fp32(path: &str, tok: &Tokenizer, inputs: &[FrozenInput]) -> ModelEvaluationSummary {
    println!("\n  [*] Loading FP32 Reference Model: {path}...");
    let pre_rss = get_rss_mb();
    let t_load = Instant::now();
    let model = Model::load(path).expect("Failed to load FP32 model");
    let load_time = t_load.elapsed().as_secs_f32();
    let post_rss = get_rss_mb();
    println!("      Loaded in {load_time:.2}s | RAM: {pre_rss:.1} MB -> {post_rss:.1} MB (+{:.1} MB)", post_rss - pre_rss);

    let eot = tok.special_id("<|endoftext|>").map(|i| i as usize);
    let mut results = Vec::with_capacity(inputs.len());
    let mut latencies = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    let t_all = Instant::now();

    for (idx, item) in inputs.iter().enumerate() {
        let (raw_answer, latency_ms, gen_tokens) = if item.sources.is_empty() {
            let refusal = if item.lang == "ru" { NO_ANSWER_RU } else { NO_ANSWER_EN };
            (refusal.to_string(), 0.0f32, 0)
        } else {
            let ids: Vec<usize> = tok.encode(&item.prompt).into_iter().map(|i| i as usize).collect();
            let mut session = Session::new(&model);
            let t0 = Instant::now();
            session.feed(&ids);
            let (out_tokens, _steps) = session.generate_with_lookup(48, eot, 3, 5);
            let lat = t0.elapsed().as_secs_f32() * 1000.0;
            let out_u32: Vec<u32> = out_tokens.into_iter().map(|i| i as u32).collect();
            let ans = tok.decode(&out_u32).trim().to_string();
            (ans, lat, out_u32.len())
        };

        total_tokens += gen_tokens;
        latencies.push(latency_ms);

        let res = score_question(item, raw_answer, latency_ms, gen_tokens);
        results.push(res);

        if (idx + 1) % 50 == 0 || idx + 1 == inputs.len() {
            eprint!("\r      [FP32 progress: {}/{} ({:.0}%)] elapsed: {:.1}s...   ", idx + 1, inputs.len(), (idx + 1) as f32 / inputs.len() as f32 * 100.0, t_all.elapsed().as_secs_f32());
        }
    }
    eprintln!();

    build_summary("FP32", results, latencies, total_tokens, t_all.elapsed().as_secs_f32(), get_peak_rss_mb())
}

fn evaluate_quantized(tag: &str, path: &str, tok: &Tokenizer, inputs: &[FrozenInput]) -> ModelEvaluationSummary {
    println!("\n  [*] Loading {tag} Quantized Model: {path}...");
    let pre_rss = get_rss_mb();
    let t_load = Instant::now();
    let qmodel = QuantizedModel::load(path).expect("Failed to load Quantized model");
    let load_time = t_load.elapsed().as_secs_f32();
    let post_rss = get_rss_mb();
    println!("      Loaded in {load_time:.2}s | RAM: {pre_rss:.1} MB -> {post_rss:.1} MB (+{:.1} MB)", post_rss - pre_rss);

    let eot = tok.special_id("<|endoftext|>").map(|i| i as usize);
    let mut results = Vec::with_capacity(inputs.len());
    let mut latencies = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    let t_all = Instant::now();

    for (idx, item) in inputs.iter().enumerate() {
        let (raw_answer, latency_ms, gen_tokens) = if item.sources.is_empty() {
            let refusal = if item.lang == "ru" { NO_ANSWER_RU } else { NO_ANSWER_EN };
            (refusal.to_string(), 0.0f32, 0)
        } else {
            let ids: Vec<usize> = tok.encode(&item.prompt).into_iter().map(|i| i as usize).collect();
            let mut session = QuantizedSession::new(&qmodel);
            let t0 = Instant::now();
            session.feed(&ids);
            let (out_tokens, _steps) = session.generate_with_lookup(48, eot, 3, 5);
            let lat = t0.elapsed().as_secs_f32() * 1000.0;
            let out_u32: Vec<u32> = out_tokens.into_iter().map(|i| i as u32).collect();
            let ans = tok.decode(&out_u32).trim().to_string();
            (ans, lat, out_u32.len())
        };

        total_tokens += gen_tokens;
        latencies.push(latency_ms);

        let res = score_question(item, raw_answer, latency_ms, gen_tokens);
        results.push(res);

        if (idx + 1) % 50 == 0 || idx + 1 == inputs.len() {
            eprint!("\r      [{tag} progress: {}/{} ({:.0}%)] elapsed: {:.1}s...   ", idx + 1, inputs.len(), (idx + 1) as f32 / inputs.len() as f32 * 100.0, t_all.elapsed().as_secs_f32());
        }
    }
    eprintln!();

    build_summary(tag, results, latencies, total_tokens, t_all.elapsed().as_secs_f32(), get_peak_rss_mb())
}

fn score_question(item: &FrozenInput, raw_answer: String, latency_ms: f32, gen_tokens: usize) -> QuestionResult {
    let fin = final_answer(&raw_answer).to_string();
    let lower = fin.to_lowercase();
    let refused = is_no_answer(&fin);

    let exact_match = if item.no_answer {
        refused
    } else {
        !refused && item.any.iter().any(|k| lower.contains(&k.to_lowercase()))
    };

    let f1 = if item.no_answer {
        if refused { 1.0 } else { 0.0 }
    } else {
        token_f1(&fin, &item.any)
    };

    let citation_slot = extract_citation(&raw_answer);
    let has_citation = citation_slot.is_some();

    // Citation Entailment: содержит ли процитированный источник реальное ключевое слово
    let citation_entailment = match citation_slot {
        Some(slot) if slot >= 1 && slot <= item.sources.len() => {
            let src_text = item.sources[slot - 1].to_lowercase();
            item.any.iter().any(|k| src_text.contains(&k.to_lowercase()))
        }
        _ => false,
    };

    // Галлюцинация: модель ответила на заведомо ложный вопрос или выдала неверное поле
    let is_hallucination = (item.no_answer && !refused)
        || (!item.no_answer && !exact_match && !refused && (lower.contains("years") || lower.contains("cm") || lower.contains("female") || lower.contains("male")));

    let tok_per_sec = if latency_ms > 0.0 {
        gen_tokens as f32 / (latency_ms / 1000.0)
    } else {
        0.0
    };

    QuestionResult {
        id: item.id.clone(),
        kind: item.kind.clone(),
        lang: item.lang.clone(),
        raw_answer,
        final_answer: fin,
        exact_match,
        token_f1: f1,
        has_citation,
        citation_slot,
        citation_entailment,
        is_hallucination,
        is_refusal: refused,
        latency_ms,
        gen_tokens,
        tok_per_sec,
    }
}

fn build_summary(
    tag: &str,
    results: Vec<QuestionResult>,
    mut latencies: Vec<f32>,
    total_tokens: usize,
    total_time_sec: f32,
    peak_ram_mb: f32,
) -> ModelEvaluationSummary {
    let n = results.len();
    let mut em_all = 0;
    let mut em_en = 0;
    let mut n_en = 0;
    let mut em_ru = 0;
    let mut n_ru = 0;
    let mut f1_sum = 0.0f32;
    let mut cites = 0;
    let mut entail = 0;
    let mut hallucinations = 0;
    let mut neg_total = 0;
    let mut neg_refused = 0;
    let mut all_refused = 0;

    for r in &results {
        if r.exact_match {
            em_all += 1;
        }
        if r.lang == "en" {
            n_en += 1;
            if r.exact_match {
                em_en += 1;
            }
        } else if r.lang == "ru" {
            n_ru += 1;
            if r.exact_match {
                em_ru += 1;
            }
        }
        f1_sum += r.token_f1;
        if r.has_citation {
            cites += 1;
        }
        if r.citation_entailment {
            entail += 1;
        }
        if r.is_hallucination {
            hallucinations += 1;
        }
        if r.kind == "neg" {
            neg_total += 1;
            if r.is_refusal {
                neg_refused += 1;
            }
        }
        if r.is_refusal {
            all_refused += 1;
        }
    }

    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let non_zero_latencies: Vec<f32> = latencies.iter().copied().filter(|&x| x > 0.0).collect();
    let m = non_zero_latencies.len();
    let p50 = if m > 0 { non_zero_latencies[m / 2] } else { 0.0 };
    let p95 = if m > 0 { non_zero_latencies[(m as f32 * 0.95) as usize] } else { 0.0 };
    let mean_lat = if m > 0 { non_zero_latencies.iter().sum::<f32>() / m as f32 } else { 0.0 };

    let ref_rec = if neg_total > 0 { neg_refused as f32 / neg_total as f32 * 100.0 } else { 0.0 };
    let ref_prec = if all_refused > 0 { neg_refused as f32 / all_refused as f32 * 100.0 } else { 0.0 };
    let tok_per_sec = if total_time_sec > 0.0 { total_tokens as f32 / total_time_sec } else { 0.0 };

    ModelEvaluationSummary {
        model_tag: tag.to_string(),
        exact_match_all: em_all as f32 / n as f32 * 100.0,
        exact_match_en: if n_en > 0 { em_en as f32 / n_en as f32 * 100.0 } else { 0.0 },
        exact_match_ru: if n_ru > 0 { em_ru as f32 / n_ru as f32 * 100.0 } else { 0.0 },
        token_f1_mean: f1_sum / n as f32,
        citation_accuracy: cites as f32 / (n - neg_total) as f32 * 100.0,
        citation_entailment: entail as f32 / (n - neg_total) as f32 * 100.0,
        hallucination_rate: hallucinations as f32 / n as f32 * 100.0,
        refusal_precision: ref_prec,
        refusal_recall: ref_rec,
        mean_latency_ms: mean_lat,
        p50_latency_ms: p50,
        p95_latency_ms: p95,
        tokens_per_sec: tok_per_sec,
        peak_ram_mb: peak_ram_mb,
        results,
    }
}

fn print_comparative_table(m1: &ModelEvaluationSummary, m2: &ModelEvaluationSummary, m3: &ModelEvaluationSummary) {
    println!("--------------------------------------------------------------------------------");
    println!("            ИТОГОВАЯ СРАВНИТЕЛЬНАЯ ТАБЛИЦА МЕТРИК (N=315 ВОПРОСОВ)             ");
    println!("--------------------------------------------------------------------------------");
    println!("{:<28} | {:>14} | {:>14} | {:>14}", "МЕТРИКА", "FP32 (Base)", "Q4_0 (4-bit)", "Q3_K (3-bit)");
    println!("--------------------------------------------------------------------------------");
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Exact Match (All 315)", m1.exact_match_all, m2.exact_match_all, m3.exact_match_all);
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Exact Match (EN, 165)", m1.exact_match_en, m2.exact_match_en, m3.exact_match_en);
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Exact Match (RU, 150)", m1.exact_match_ru, m2.exact_match_ru, m3.exact_match_ru);
    println!("{:<28} | {:>14.4} | {:>14.4} | {:>14.4}", "Token-level F1", m1.token_f1_mean, m2.token_f1_mean, m3.token_f1_mean);
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Citation Accuracy (Slot)", m1.citation_accuracy, m2.citation_accuracy, m3.citation_accuracy);
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Citation Entailment (Proof)", m1.citation_entailment, m2.citation_entailment, m3.citation_entailment);
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Hallucination Rate", m1.hallucination_rate, m2.hallucination_rate, m3.hallucination_rate);
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Refusal Recall (Negatives)", m1.refusal_recall, m2.refusal_recall, m3.refusal_recall);
    println!("{:<28} | {:>13.1}% | {:>13.1}% | {:>13.1}%", "Refusal Precision", m1.refusal_precision, m2.refusal_precision, m3.refusal_precision);
    println!("--------------------------------------------------------------------------------");
    println!("{:<28} | {:>11.1} ms | {:>11.1} ms | {:>11.1} ms", "Mean Latency (non-refusal)", m1.mean_latency_ms, m2.mean_latency_ms, m3.mean_latency_ms);
    println!("{:<28} | {:>11.1} ms | {:>11.1} ms | {:>11.1} ms", "p50 Latency (Median)", m1.p50_latency_ms, m2.p50_latency_ms, m3.p50_latency_ms);
    println!("{:<28} | {:>11.1} ms | {:>11.1} ms | {:>11.1} ms", "p95 Latency", m1.p95_latency_ms, m2.p95_latency_ms, m3.p95_latency_ms);
    println!("{:<28} | {:>10.1} tok/s | {:>10.1} tok/s | {:>10.1} tok/s", "Throughput (Generation)", m1.tokens_per_sec, m2.tokens_per_sec, m3.tokens_per_sec);
    println!("{:<28} | {:>11.1} MB | {:>11.1} MB | {:>11.1} MB", "Peak RAM (RSS)", m1.peak_ram_mb, m2.peak_ram_mb, m3.peak_ram_mb);
    println!("--------------------------------------------------------------------------------\n");
}

fn run_paired_bootstrap(m1: &ModelEvaluationSummary, m2: &ModelEvaluationSummary, m3: &ModelEvaluationSummary) {
    let n = m1.results.len();
    assert_eq!(n, m2.results.len());
    assert_eq!(n, m3.results.len());

    let mut rng = Rng::new(42);
    let iterations = 1000;
    let mut delta_em_q4 = Vec::with_capacity(iterations);
    let mut delta_em_q3 = Vec::with_capacity(iterations);
    let mut delta_f1_q4 = Vec::with_capacity(iterations);
    let mut delta_f1_q3 = Vec::with_capacity(iterations);

    for _ in 0..iterations {
        let mut em1 = 0;
        let mut em2 = 0;
        let mut em3 = 0;
        let mut f1_1 = 0.0f32;
        let mut f1_2 = 0.0f32;
        let mut f1_3 = 0.0f32;

        for _ in 0..n {
            let idx = rng.gen_range(n);
            if m1.results[idx].exact_match { em1 += 1; }
            if m2.results[idx].exact_match { em2 += 1; }
            if m3.results[idx].exact_match { em3 += 1; }
            f1_1 += m1.results[idx].token_f1;
            f1_2 += m2.results[idx].token_f1;
            f1_3 += m3.results[idx].token_f1;
        }

        let p1 = em1 as f32 / n as f32 * 100.0;
        let p2 = em2 as f32 / n as f32 * 100.0;
        let p3 = em3 as f32 / n as f32 * 100.0;
        delta_em_q4.push(p2 - p1);
        delta_em_q3.push(p3 - p1);

        delta_f1_q4.push((f1_2 - f1_1) / n as f32);
        delta_f1_q3.push((f1_3 - f1_1) / n as f32);
    }

    delta_em_q4.sort_by(|a, b| a.partial_cmp(b).unwrap());
    delta_em_q3.sort_by(|a, b| a.partial_cmp(b).unwrap());
    delta_f1_q4.sort_by(|a, b| a.partial_cmp(b).unwrap());
    delta_f1_q3.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let ci_em_q4 = (delta_em_q4[25], delta_em_q4[975]);
    let ci_em_q3 = (delta_em_q3[25], delta_em_q3[975]);
    let ci_f1_q4 = (delta_f1_q4[25], delta_f1_q4[975]);
    let ci_f1_q3 = (delta_f1_q3[25], delta_f1_q3[975]);

    println!("  [+] 95% Доверительные интервалы деградации (B=1000 парных ресэмплов):");
    println!("      * Δ Exact Match (Q4_0 - FP32): {:+.2}% [95% ДИ: {:+.2}%, {:+.2}%]", m2.exact_match_all - m1.exact_match_all, ci_em_q4.0, ci_em_q4.1);
    println!("      * Δ Exact Match (Q3_K - FP32): {:+.2}% [95% ДИ: {:+.2}%, {:+.2}%]", m3.exact_match_all - m1.exact_match_all, ci_em_q3.0, ci_em_q3.1);
    println!("      * Δ Token F1 (Q4_0 - FP32):    {:+.4} [95% ДИ: {:+.4}, {:+.4}]", m2.token_f1_mean - m1.token_f1_mean, ci_f1_q4.0, ci_f1_q4.1);
    println!("      * Δ Token F1 (Q3_K - FP32):    {:+.4} [95% ДИ: {:+.4}, {:+.4}]", m3.token_f1_mean - m1.token_f1_mean, ci_f1_q3.0, ci_f1_q3.1);
}

fn print_top_30_regressions(
    m1: &ModelEvaluationSummary,
    m2: &ModelEvaluationSummary,
    m3: &ModelEvaluationSummary,
    inputs: &[FrozenInput],
) {
    let mut regressions = Vec::new();

    for i in 0..inputs.len() {
        let r1 = &m1.results[i];
        let r2 = &m2.results[i];
        let r3 = &m3.results[i];

        // Ситуации, где FP32 права, а Q4 или Q3 ошиблись
        if r1.exact_match && (!r2.exact_match || !r3.exact_match) {
            regressions.push((i, "FP32 OK, Quant Error"));
        } else if r2.exact_match && !r3.exact_match {
            regressions.push((i, "Q4 OK, Q3 Fail"));
        } else if !r1.is_hallucination && (r2.is_hallucination || r3.is_hallucination) {
            regressions.push((i, "Quant Hallucination"));
        }
    }

    println!("  [+] Всего обнаружено {} случаев расхождения между версиями.", regressions.len());
    println!("  [+] Список 30 наиболее показательных регрессий:\n");

    for (rank, &(idx, desc)) in regressions.iter().take(30).enumerate() {
        let inp = &inputs[idx];
        let r1 = &m1.results[idx];
        let r2 = &m2.results[idx];
        let r3 = &m3.results[idx];

        println!("--------------------------------------------------------------------------------");
        println!("#{:<2} [{desc}] Вопрос ID: {} ({})", rank + 1, inp.id, inp.lang);
        println!("  Q:        {}", inp.q);
        println!("  Target:   {:?}", inp.any);
        println!("  FP32:     {} (EM: {}) [cite: {:?}]", r1.final_answer, r1.exact_match, r1.citation_slot);
        println!("  Q4_0:     {} (EM: {}) [cite: {:?}]", r2.final_answer, r2.exact_match, r2.citation_slot);
        println!("  Q3_K:     {} (EM: {}) [cite: {:?}]", r3.final_answer, r3.exact_match, r3.citation_slot);
    }
    println!("--------------------------------------------------------------------------------\n");
}

fn save_audit_jsonl(
    path: &str,
    m1: &ModelEvaluationSummary,
    m2: &ModelEvaluationSummary,
    m3: &ModelEvaluationSummary,
    inputs: &[FrozenInput],
) {
    let mut w = BufWriter::new(File::create(path).expect("create file"));
    for i in 0..inputs.len() {
        let inp = &inputs[i];
        let row = serde_json::json!({
            "id": inp.id,
            "kind": inp.kind,
            "lang": inp.lang,
            "q": inp.q,
            "target": inp.any,
            "fp32": m1.results[i],
            "q4_0": m2.results[i],
            "q3_k": m3.results[i],
        });
        writeln!(w, "{}", row.to_string()).expect("write line");
    }
    w.flush().expect("flush");
}
