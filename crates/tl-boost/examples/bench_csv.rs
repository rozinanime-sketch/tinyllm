//! Скорость и качество tl-boost на выгрузке `tl-rag train-rerank/train-gate --dump DIR`:
//! ранжировщик (LambdaRank) и классификатор «есть ли ответ» (Logistic), 300 деревьев глубины 5.
//! Запуск: cargo run --release -p tl-boost --example bench_csv [DIR=data/bench-boost]

use std::time::Instant;

use tl_boost::{train, Dataset, Objective, Params};

/// CSV: группа, метка, признаки[, оценка своей модели — у отложенных]. Возвращает данные и группы.
fn load(path: &str, with_score: bool) -> (Dataset, Vec<usize>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (mut x, mut y, mut group) = (Vec::new(), Vec::new(), Vec::new());
    let mut d = 0;
    for line in text.lines() {
        let v: Vec<f32> = line.split(',').map(|s| s.parse().unwrap()).collect();
        let feats = &v[2..v.len() - with_score as usize];
        d = feats.len();
        group.push(v[0] as usize);
        y.push(v[1]);
        x.extend_from_slice(feats);
    }
    let mut groups = Vec::new();
    for (i, &g) in group.iter().enumerate() {
        if i == 0 || g != group[i - 1] {
            groups.push(0);
        }
        *groups.last_mut().unwrap() += 1;
    }
    (Dataset { x, d, y, groups: groups.clone() }, groups)
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "data/bench-boost".into());
    let params = Params { trees: 300, depth: 5, learning_rate: 0.1, ..Default::default() };

    let (tr, _) = load(&format!("{dir}/rerank-train.csv"), false);
    let (te, groups) = load(&format!("{dir}/rerank-test.csv"), true);
    let names: Vec<String> = (0..tr.d).map(|i| format!("f{i}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let t0 = Instant::now();
    let m = train(&tr, Objective::LambdaRank, &params, &refs);
    let secs = t0.elapsed().as_secs_f64();
    let (mut top1, mut top3, mut start) = (0, 0, 0);
    for &len in &groups {
        let mut order: Vec<usize> = (start..start + len).collect();
        let s: Vec<f32> = (start..start + len).map(|i| m.predict(te.row(i))).collect();
        order.sort_by(|&a, &b| s[b - start].total_cmp(&s[a - start]).then(a.cmp(&b)));
        top1 += (te.y[order[0]] >= 2.0) as usize;
        top3 += order.iter().take(3).any(|&i| te.y[i] >= 2.0) as usize;
        start += len;
    }
    let n = groups.len() as f64;
    println!(
        "reranker: {} rows -> top-1 {:.1}%, top-3 {:.1}%, train {secs:.1}s",
        tr.n(),
        100.0 * top1 as f64 / n,
        100.0 * top3 as f64 / n
    );

    let (tr, _) = load(&format!("{dir}/gate-train.csv"), false);
    let (te, _) = load(&format!("{dir}/gate-test.csv"), true);
    let names: Vec<String> = (0..tr.d).map(|i| format!("f{i}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let t0 = Instant::now();
    let m = train(&tr, Objective::Logistic, &params, &refs);
    let secs = t0.elapsed().as_secs_f64();
    let (mut ok, mut ll) = (0, 0.0f64);
    for i in 0..te.n() {
        let p = m.probability(te.row(i)) as f64;
        ok += ((p >= 0.5) == (te.y[i] > 0.5)) as usize;
        let y = te.y[i] as f64;
        ll -= y * (p + 1e-7).ln() + (1.0 - y) * (1.0 - p + 1e-7).ln();
    }
    println!(
        "gate: {} rows -> accuracy {:.2}%, logloss {:.4}, train {secs:.1}s",
        tr.n(),
        100.0 * ok as f64 / te.n() as f64,
        ll / te.n() as f64
    );
}
