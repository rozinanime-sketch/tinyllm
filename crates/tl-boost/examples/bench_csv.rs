//! Скорость и качество tl-boost на выгрузке `tl-rag train-rerank/train-gate --dump DIR`:
//! ранжировщик (LambdaRank) и классификатор «есть ли ответ» (Logistic), 300 деревьев глубины 5.
//! Запуск: cargo run --release -p tl-boost --example bench_csv [DIR=data/bench-boost] [tune]
//! С `tune` — подбор настроек: выбор по каждой десятой группе обучающей выгрузки (отложенная
//! выборка в выборе не участвует), итог — на отложенной.

use std::time::Instant;

use tl_boost::{train, Dataset, Objective, Params};

/// CSV: группа, метка, признаки[, оценка своей модели — у отложенных]. Возвращает данные и группы.
fn load(path: &str, with_score: bool) -> (Dataset, Vec<usize>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (mut x, mut y, mut group) = (Vec::new(), Vec::new(), Vec::new());
    let mut d = 0;
    for (k, line) in text.lines().enumerate() {
        let v: Vec<f32> = line
            .split(',')
            .map(|s| {
                s.parse()
                    .unwrap_or_else(|e| panic!("{path}:{}: {s:?}: {e}", k + 1))
            })
            .collect();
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
    (
        Dataset {
            x,
            d,
            y,
            groups: groups.clone(),
        },
        groups,
    )
}

/// Каждая десятая группа — для выбора настроек, остальные — для обучения (выгрузка упорядочена
/// по видам вопросов: хвост подряд был бы непохож на отложенную выборку).
fn split_groups(d: &Dataset) -> (Dataset, Dataset) {
    let empty = || Dataset {
        x: Vec::new(),
        d: d.d,
        y: Vec::new(),
        groups: Vec::new(),
    };
    let (mut a, mut b) = (empty(), empty());
    let mut start = 0;
    for (k, &len) in d.groups.iter().enumerate() {
        let part = if k % 10 == 9 { &mut b } else { &mut a };
        part.x
            .extend_from_slice(&d.x[start * d.d..(start + len) * d.d]);
        part.y.extend_from_slice(&d.y[start..start + len]);
        part.groups.push(len);
        start += len;
    }
    (a, b)
}

/// Доля групп, где лучший по модели кандидат — с меткой 2 (top-1), и top-3.
fn rank_score(m: &tl_boost::Model, te: &Dataset) -> (f64, f64) {
    let (mut top1, mut top3, mut start) = (0, 0, 0);
    for &len in &te.groups {
        let s: Vec<f32> = (start..start + len).map(|i| m.predict(te.row(i))).collect();
        let mut order: Vec<usize> = (0..len).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
        top1 += (te.y[start + order[0]] >= 2.0) as usize;
        top3 += order.iter().take(3).any(|&i| te.y[start + i] >= 2.0) as usize;
        start += len;
    }
    let n = te.groups.len() as f64;
    (100.0 * top1 as f64 / n, 100.0 * top3 as f64 / n)
}

/// Точность и logloss классификатора.
fn clf_score(m: &tl_boost::Model, te: &Dataset) -> (f64, f64) {
    let (mut ok, mut ll) = (0, 0.0f64);
    for i in 0..te.n() {
        let p = m.probability(te.row(i)) as f64;
        ok += ((p >= 0.5) == (te.y[i] > 0.5)) as usize;
        let y = te.y[i] as f64;
        ll -= y * (p + 1e-7).ln() + (1.0 - y) * (1.0 - p + 1e-7).ln();
    }
    (100.0 * ok as f64 / te.n() as f64, ll / te.n() as f64)
}

fn tune(dir: &str) {
    // число деревьев — по срезам одной модели (Model::truncated), остальное — сеткой
    let mut grid = Vec::new();
    for depth in [6usize, 7, 8] {
        for (max_trees, lr) in [(800usize, 0.1f32), (1500, 0.05)] {
            for subsample in [1.0f32, 0.8, 0.6] {
                for colsample in [1.0f32, 0.7] {
                    for min_child_hessian in [1.0f32, 5.0] {
                        grid.push(Params {
                            trees: max_trees,
                            depth,
                            learning_rate: lr,
                            bins: 255,
                            subsample,
                            colsample,
                            min_child_hessian,
                            ..Default::default()
                        });
                    }
                }
            }
        }
    }
    let show = |p: &Params| {
        format!(
            "depth {} trees {} lr {} sub {} col {} mch {}",
            p.depth, p.trees, p.learning_rate, p.subsample, p.colsample, p.min_child_hessian
        )
    };
    for (name, obj) in [
        ("rerank", Objective::LambdaRank),
        ("gate", Objective::Logistic),
    ] {
        let (all, _) = load(&format!("{dir}/{name}-train.csv"), false);
        let (te, _) = load(&format!("{dir}/{name}-test.csv"), true);
        let (tr, val) = split_groups(&all);
        let names: Vec<String> = (0..all.d).map(|i| format!("f{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        // выбор: у ранжировщика — top-1 (при равенстве top-3), у классификатора — logloss
        let key = |m: &tl_boost::Model, set: &Dataset| match obj {
            Objective::LambdaRank => {
                let (a, b) = rank_score(m, set);
                a + b / 1000.0
            }
            Objective::Logistic => -clf_score(m, set).1,
            Objective::Regression | Objective::Huber | Objective::Multiclass | Objective::Quantile => unreachable!(),
        };
        let mut best: Option<(f64, Params)> = None;
        for p in &grid {
            let t0 = Instant::now();
            let m = train(&tr, obj, p, &refs);
            let secs = t0.elapsed().as_secs_f64();
            let (mut bk, mut bt) = (f64::MIN, 0);
            for k in (100..=p.trees).step_by(100) {
                let v = key(&m.truncated(k), &val);
                if v > bk {
                    (bk, bt) = (v, k);
                }
            }
            let p = Params {
                trees: bt,
                ..p.clone()
            };
            println!("  {name} {:<58} val {bk:.4}  ({secs:.1}s)", show(&p));
            if best.as_ref().is_none_or(|(k, _)| bk > *k) {
                best = Some((bk, p));
            }
        }
        let p = best.unwrap().1;
        // итог: лучшие настройки, обучение на всей обучающей выгрузке, проверка на отложенной
        let t0 = Instant::now();
        let m = train(&all, obj, &p, &refs);
        let secs = t0.elapsed().as_secs_f64();
        match obj {
            Objective::LambdaRank => {
                let (a, b) = rank_score(&m, &te);
                println!(
                    "{name}: best {} -> held out top-1 {a:.1}%, top-3 {b:.1}%, train {secs:.1}s",
                    show(&p)
                );
            }
            Objective::Logistic => {
                let (a, b) = clf_score(&m, &te);
                println!("{name}: best {} -> held out accuracy {a:.2}%, logloss {b:.4}, train {secs:.1}s", show(&p));
            }
            Objective::Regression | Objective::Huber | Objective::Multiclass | Objective::Quantile => unreachable!(),
        }
    }
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/bench-boost".into());
    if std::env::args().any(|a| a == "tune") {
        return tune(&dir);
    }
    let use_goss = std::env::args().any(|a| a == "goss");
    let use_mvs = std::env::args().any(|a| a == "mvs");
    let use_sym = std::env::args().any(|a| a == "sym");
    let params = Params {
        trees: 300,
        depth: 5,
        learning_rate: 0.1,
        subsample: if use_mvs { 0.3 } else { 1.0 },
        mvs: use_mvs,
        goss_top: if use_goss { 0.2 } else { 1.0 },
        goss_other: if use_goss { 0.1 } else { 1.0 },
        symmetric: use_sym,
        ..Default::default()
    };

    if !std::env::args().any(|a| a == "gate") {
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
    }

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
