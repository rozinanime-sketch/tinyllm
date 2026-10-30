//! Дообучение отвечать на вопросы (SFT): примеры «источники + вопрос → ответ».
//!
//! Loss считается только по токенам ответа: вопрос и источники модель читает,
//! но учиться их предсказывать ей незачем.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use tl_model::{Model, Session};
use tl_tensor::{Rng, IGNORE};
use tl_tokenizer::Tokenizer;

use crate::data::{Batch, Batches};
use crate::Result;

/// Пример из `tl-rag make-qa` (одна строка JSONL).
#[derive(Clone, Debug)]
pub struct SftExample {
    pub kind: String,
    pub lang: String,
    /// Номер нужного источника (с 1) или 0, если ответа в источниках нет.
    pub gold: usize,
    pub prompt: String,
    pub answer: String,
}

pub fn load_jsonl(path: &str) -> Result<Vec<SftExample>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{path}:{}: {e}", i + 1))?;
        let s = |k: &str| v[k].as_str().map(String::from).ok_or_else(|| format!("{path}:{}: no '{k}'", i + 1));
        out.push(SftExample {
            kind: s("kind")?,
            lang: s("lang")?,
            gold: v["gold"].as_u64().unwrap_or(0) as usize,
            prompt: s("prompt")?,
            answer: s("answer")?,
        });
    }
    Ok(out)
}

/// Токенизированные примеры: вход и цели, где всё до ответа помечено IGNORE.
pub struct SftData {
    seqs: Vec<(Vec<usize>, Vec<usize>)>,
    pad: usize,
    /// Дополнять каждый батч до этой длины, а не до самого длинного примера в нём.
    fixed_len: Option<usize>,
    /// Сколько примеров не влезло в контекст модели и было пропущено.
    pub skipped: usize,
}

impl SftData {
    pub fn new(examples: &[SftExample], tok: &Tokenizer, max_len: usize) -> Result<SftData> {
        let eot = tok.special_id("<|endoftext|>").ok_or("tokenizer has no <|endoftext|>")? as usize;
        let mut seqs = Vec::new();
        let mut skipped = 0;
        for ex in examples {
            let prompt: Vec<usize> = tok.encode(&ex.prompt).into_iter().map(|t| t as usize).collect();
            let answer: Vec<usize> = tok.encode(&ex.answer).into_iter().map(|t| t as usize).collect();
            let full: Vec<usize> = prompt.iter().chain(&answer).copied().chain([eot]).collect();
            // вход — все токены, кроме последнего; цель в позиции j — токен j+1
            if full.len() - 1 > max_len {
                skipped += 1;
                continue;
            }
            let ids = full[..full.len() - 1].to_vec();
            let targets = (1..full.len()).map(|j| if j < prompt.len() { IGNORE } else { full[j] }).collect();
            seqs.push((ids, targets));
        }
        if seqs.is_empty() {
            return Err("no SFT example fits into the model context".into());
        }
        Ok(SftData { seqs, pad: eot, fixed_len: None, skipped })
    }

    /// Все батчи — одной длины, самого длинного примера (округлённой вверх до 16).
    /// На видеокарте это быстрее, хотя считается больше: при каждый раз новой длине пул
    /// буферов не находит готовых, видеопамять забивается буферами прошлых размеров и
    /// раз за разом освобождается целиком — шаг medium был в 1.6 раза медленнее.
    pub fn fixed_length(mut self, max_len: usize) -> SftData {
        let longest = self.seqs.iter().map(|(ids, _)| ids.len()).max().unwrap_or(1);
        self.fixed_len = Some(longest.div_ceil(16).saturating_mul(16).min(max_len));
        self
    }

    /// Длины примеров в токенах: (средняя, медиана, 90-й перцентиль, наибольшая).
    pub fn length_stats(&self) -> (f32, usize, usize, usize) {
        let mut lens: Vec<usize> = self.seqs.iter().map(|(ids, _)| ids.len()).collect();
        lens.sort_unstable();
        let mean = lens.iter().sum::<usize>() as f32 / lens.len() as f32;
        (mean, lens[lens.len() / 2], lens[lens.len() * 9 / 10], lens[lens.len() - 1])
    }

    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }
}

impl Batches for SftData {
    /// Случайные примеры, дополненные до длины самого длинного в батче (или до `fixed_len`).
    /// Дополнение стоит после примера, поэтому из-за причинной маски на него не влияет.
    fn sample(&self, batch: usize, rng: &mut Rng) -> Batch {
        let picked: Vec<&(Vec<usize>, Vec<usize>)> = (0..batch).map(|_| &self.seqs[rng.gen_range(self.seqs.len())]).collect();
        let longest = picked.iter().map(|(ids, _)| ids.len()).max().unwrap_or(1);
        let t = self.fixed_len.map_or(longest, |f| f.max(longest));
        let mut ids = Vec::with_capacity(batch * t);
        let mut targets = Vec::with_capacity(batch * t);
        for (i, tg) in picked {
            ids.extend(i.iter().copied().chain(std::iter::repeat(self.pad)).take(t));
            targets.extend(tg.iter().copied().chain(std::iter::repeat(IGNORE)).take(t));
        }
        Batch { ids, targets, batch }
    }

    fn describe(&self) -> String {
        format!("{} examples", self.seqs.len())
    }
}

// ---------------------------------------------------------------------------
// оценка по генерации
// ---------------------------------------------------------------------------

#[derive(Default, Debug)]
pub struct QaMetrics {
    pub total: usize,
    /// Ответ совпал с эталоном полностью.
    pub exact: usize,
    /// Среди примеров с ответом в источниках: сослался ровно на нужный источник.
    pub cited_right: usize,
    pub positives: usize,
    /// Среди примеров без ответа: честно сказал, что ответа нет.
    pub refused_right: usize,
    pub negatives: usize,
    /// Точные совпадения по видам вопросов: вид -> (верно, всего).
    pub by_kind: BTreeMap<String, (usize, usize)>,
    /// Несколько ошибок для просмотра: (вопрос, ожидалось, получилось).
    pub mistakes: Vec<(String, String, String)>,
}

impl QaMetrics {
    pub fn report(&self) -> String {
        let pct = |a: usize, b: usize| 100.0 * a as f32 / b.max(1) as f32;
        let mut s = format!(
            "QA on {} examples: exact {:.1}% | right source {:.1}% of {} | said \"no answer\" {:.1}% of {}\n",
            self.total,
            pct(self.exact, self.total),
            pct(self.cited_right, self.positives),
            self.positives,
            pct(self.refused_right, self.negatives),
            self.negatives
        );
        let kinds: Vec<String> = self.by_kind.iter().map(|(k, &(ok, n))| format!("{k} {:.0}%", pct(ok, n))).collect();
        let _ = writeln!(s, "by kind: {}", kinds.join(", "));
        s
    }
}

/// Номера источников, на которые ссылается ответ: «... [2]» -> {2}.
pub fn citations(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find('[') {
        rest = &rest[i + 1..];
        if let Some(j) = rest.find(']') {
            if let Ok(n) = rest[..j].parse() {
                if !out.contains(&n) {
                    out.push(n);
                }
            }
        }
    }
    out
}

/// Жадно генерирует ответ на промпт (до `<|endoftext|>` или `max_new` токенов).
/// Использует спекулятивный суффиксный поиск (Prompt Lookup) для многократного ускорения цитирования источников.
pub fn answer(model: &Model, tok: &Tokenizer, prompt: &str, max_new: usize) -> String {
    let eot = tok.special_id("<|endoftext|>").map(|id| id as usize);
    let ids: Vec<usize> = tok.encode(prompt).into_iter().map(|t| t as usize).collect();
    let mut session = Session::new(model);
    session.feed(&ids);
    let (out, _steps) = session.generate_with_lookup(max_new, eot, 3, 5);
    let out_u32: Vec<u32> = out.into_iter().map(|t| t as u32).collect();
    tok.decode(&out_u32).trim().to_string()
}

/// Сколько ответов генерировать одной пачкой на видеокарте. Кэш medium на 32 строки — около
/// 540 МБ; больше пачка уже не быстрее (100 ответов medium: по одному 44.6 с, пачкой 32 — 6.4 с).
pub const QA_BATCH: usize = 32;

/// Жадные ответы на несколько промптов, как [`answer`] у каждого. На видеокарте — пачками
/// по [`QA_BATCH`]; на процессоре по одному: там внимание пачки по всему кэшу не окупается.
pub fn answer_batch(model: &Model, tok: &Tokenizer, prompts: &[&str], max_new: usize) -> Vec<String> {
    if !model.tok_emb.weight.is_gpu() {
        let total = prompts.len();
        let t0 = std::time::Instant::now();
        let out: Vec<String> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let ans = answer(model, tok, p, max_new);
                let elapsed = t0.elapsed().as_secs_f64();
                let per = elapsed / (i + 1) as f64;
                let rem = total.saturating_sub(i + 1);
                let eta_sec = (per * rem as f64) as u64;
                eprint!(
                    "\r[eval {}/{} ({:.0}%)] elapsed {:.0}s, ETA {:02}m{:02}s...   ",
                    i + 1,
                    total,
                    (i + 1) as f32 / total as f32 * 100.0,
                    elapsed,
                    eta_sec / 60,
                    eta_sec % 60
                );
                use std::io::Write;
                let _ = std::io::stderr().flush();
                ans
            })
            .collect();
        if total > 0 {
            eprintln!();
        }
        return out;
    }
    let eot = tok.special_id("<|endoftext|>").map(|id| id as usize);
    let ids: Vec<Vec<usize>> = prompts.iter().map(|p| tok.encode(p).into_iter().map(|t| t as usize).collect()).collect();
    // промпт длиннее контекста — по одному: Session отрежет его начало, пачка так не умеет
    let fits = |i: &usize| ids[*i].len() < model.cfg.max_seq_len;
    let batched: Vec<usize> = (0..ids.len()).filter(fits).collect();
    let mut out = vec![String::new(); ids.len()];
    for chunk in batched.chunks(QA_BATCH) {
        let part: Vec<Vec<usize>> = chunk.iter().map(|&i| ids[i].clone()).collect();
        for (&i, toks) in chunk.iter().zip(model.generate_batch(&part, max_new, eot)) {
            out[i] = tok.decode(&toks.iter().map(|&t| t as u32).collect::<Vec<_>>()).trim().to_string();
        }
    }
    for i in (0..ids.len()).filter(|i| !fits(i)) {
        out[i] = answer(model, tok, prompts[i], max_new);
    }
    out
}

/// Прогоняет первые `n` примеров и считает метрики. Примеры, не влезающие в контекст, пропускаются.
pub fn eval_qa(model: &Model, tok: &Tokenizer, examples: &[SftExample], n: usize, keep_mistakes: usize) -> QaMetrics {
    let mut m = QaMetrics::default();
    // промпт плюс запас на ответ (с цитатой) должен влезть в окно, иначе начало источников
    // обрежется; у крошечных моделей запас — не больше трети окна
    let reserve = 96.min(model.cfg.max_seq_len / 3);
    let picked: Vec<&SftExample> =
        examples.iter().filter(|ex| tok.encode(&ex.prompt).len() + reserve <= model.cfg.max_seq_len).take(n).collect();
    let prompts: Vec<&str> = picked.iter().map(|ex| ex.prompt.as_str()).collect();
    let answers = answer_batch(model, tok, &prompts, 120);
    for (ex, got) in picked.into_iter().zip(answers) {
        let ok = got == ex.answer.trim();
        m.total += 1;
        m.exact += ok as usize;
        let kind = ex.kind.split(':').next().unwrap_or("").to_string();
        let e = m.by_kind.entry(if ex.gold == 0 { "no_answer".into() } else { kind }).or_default();
        e.0 += ok as usize;
        e.1 += 1;
        if ex.gold > 0 {
            m.positives += 1;
            m.cited_right += (citations(&got) == [ex.gold]) as usize;
        } else {
            m.negatives += 1;
            m.refused_right += ok as usize;
        }
        if !ok && m.mistakes.len() < keep_mistakes {
            let question = ex.prompt.rsplit("<|user|>\n").next().unwrap_or("").replace("\n<|assistant|>\n", "");
            m.mistakes.push((question.trim().to_string(), ex.answer.clone(), got));
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn citations_are_parsed() {
        assert_eq!(citations("Amiya is a Caster [2]."), vec![2]);
        assert_eq!(citations("A [1] and B [3][1], [x]"), vec![1, 3]);
        assert!(citations("no sources").is_empty());
    }
}
