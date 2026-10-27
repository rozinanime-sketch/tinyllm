//! tl-boost: градиентный бустинг на деревьях решений (как XGBoost / LightGBM / CatBoost,
//! только маленький и свой).
//!
//! Модель — сумма деревьев: каждое следующее дерево исправляет ошибку суммы предыдущих.
//! Для каждого примера берутся градиент g и вторая производная h функции потерь по текущему
//! предсказанию; дерево ищет разбиения, где сумма (g, h) делится выгоднее всего:
//!
//! ```text
//! выигрыш = G_L² / (H_L + λ) + G_R² / (H_R + λ) − G² / (H + λ),   лист = −G / (H + λ)
//! ```
//!
//! Признаки заранее раскладываются по корзинам (до 64 значений-порогов на признак), поэтому
//! поиск разбиения — проход по гистограмме корзин, а не по всем значениям.
//!
//! Цели:
//! - [`Objective::Logistic`] — да/нет (метка 0 или 1), предсказание — логит;
//! - [`Objective::LambdaRank`] — порядок внутри групп (например, фрагменты на один запрос):
//!   градиент пары «более нужный ниже менее нужного» взвешивается тем, насколько
//!   перестановка этой пары изменила бы NDCG (Burges, 2010, «From RankNet to LambdaRank
//!   to LambdaMART»).

use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    Logistic,
    LambdaRank,
}

/// Обучающие данные: `x` — n строк по `d` признаков подряд, `y` — метки,
/// `groups` — размеры групп подряд идущих строк (нужны для LambdaRank).
pub struct Dataset {
    pub x: Vec<f32>,
    pub d: usize,
    pub y: Vec<f32>,
    pub groups: Vec<usize>,
}

impl Dataset {
    pub fn n(&self) -> usize {
        self.y.len()
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.x[i * self.d..(i + 1) * self.d]
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub trees: usize,
    pub depth: usize,
    pub learning_rate: f32,
    /// L2-регуляризация листа (λ в формулах выше).
    pub lambda: f32,
    /// Минимальная сумма h в каждой половине разбиения: не дробить на почти пустые листья.
    pub min_child_hessian: f32,
    pub bins: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params { trees: 200, depth: 5, learning_rate: 0.1, lambda: 1.0, min_child_hessian: 1.0, bins: 64 }
    }
}

#[derive(Clone, Debug)]
enum Node {
    /// x[feature] <= threshold → left, иначе right.
    Split { feature: usize, threshold: f32, left: usize, right: usize },
    Leaf(f32),
}

#[derive(Clone, Debug)]
struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn predict(&self, row: &[f32]) -> f32 {
        let mut i = 0;
        loop {
            match self.nodes[i] {
                Node::Leaf(v) => return v,
                Node::Split { feature, threshold, left, right } => i = if row[feature] <= threshold { left } else { right },
            }
        }
    }
}

pub struct Model {
    pub objective: Objective,
    pub feature_names: Vec<String>,
    base: f32,
    trees: Vec<Tree>,
    /// Суммарный выигрыш разбиений по каждому признаку — его «важность».
    pub gain: Vec<f64>,
}

impl Model {
    /// Сырое предсказание: логит для Logistic, оценка для LambdaRank.
    pub fn predict(&self, row: &[f32]) -> f32 {
        self.base + self.trees.iter().map(|t| t.predict(row)).sum::<f32>()
    }

    /// Вероятность для Logistic.
    pub fn probability(&self, row: &[f32]) -> f32 {
        sigmoid(self.predict(row))
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Признаки по убыванию важности: (имя, доля суммарного выигрыша).
    pub fn importance(&self) -> Vec<(String, f64)> {
        let total: f64 = self.gain.iter().sum::<f64>().max(1e-12);
        let mut v: Vec<(String, f64)> =
            self.feature_names.iter().zip(&self.gain).map(|(n, g)| (n.clone(), g / total)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    pub fn save(&self) -> String {
        let mut s = String::from("tl-boost 1\n");
        let obj = match self.objective {
            Objective::Logistic => "logistic",
            Objective::LambdaRank => "lambdarank",
        };
        writeln!(s, "objective {obj}").unwrap();
        writeln!(s, "features {}", self.feature_names.join("\t")).unwrap();
        writeln!(s, "gain {}", self.gain.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
        writeln!(s, "base {}", self.base).unwrap();
        for t in &self.trees {
            let nodes: Vec<String> = t
                .nodes
                .iter()
                .map(|n| match n {
                    Node::Leaf(v) => format!("L{v}"),
                    Node::Split { feature, threshold, left, right } => format!("S{feature},{threshold},{left},{right}"),
                })
                .collect();
            writeln!(s, "tree {}", nodes.join(" ")).unwrap();
        }
        s
    }

    pub fn load(text: &str) -> Result<Model, String> {
        let mut lines = text.lines();
        if lines.next() != Some("tl-boost 1") {
            return Err("not a tl-boost model".into());
        }
        let mut field = |name: &str| -> Result<String, String> {
            let l = lines.next().ok_or(format!("missing {name}"))?;
            l.strip_prefix(&format!("{name} ")).or_else(|| (l == name).then_some("")).map(String::from).ok_or(format!("expected {name}"))
        };
        let objective = match field("objective")?.as_str() {
            "logistic" => Objective::Logistic,
            "lambdarank" => Objective::LambdaRank,
            o => return Err(format!("unknown objective {o}")),
        };
        let feature_names: Vec<String> = field("features")?.split('\t').filter(|s| !s.is_empty()).map(String::from).collect();
        let gain = field("gain")?.split_whitespace().map(|g| g.parse().map_err(|_| "bad gain")).collect::<Result<_, _>>()?;
        let base = field("base")?.parse().map_err(|_| "bad base")?;
        let bad = |l: &str| format!("bad node in {l}");
        let mut trees = Vec::new();
        for l in lines.filter(|l| !l.is_empty()) {
            let body = l.strip_prefix("tree ").ok_or_else(|| bad(l))?;
            let mut nodes = Vec::new();
            for tok in body.split_whitespace() {
                nodes.push(if let Some(v) = tok.strip_prefix('L') {
                    Node::Leaf(v.parse().map_err(|_| bad(l))?)
                } else {
                    let p: Vec<&str> = tok.strip_prefix('S').ok_or_else(|| bad(l))?.split(',').collect();
                    if p.len() != 4 {
                        return Err(bad(l));
                    }
                    Node::Split {
                        feature: p[0].parse().map_err(|_| bad(l))?,
                        threshold: p[1].parse().map_err(|_| bad(l))?,
                        left: p[2].parse().map_err(|_| bad(l))?,
                        right: p[3].parse().map_err(|_| bad(l))?,
                    }
                });
            }
            trees.push(Tree { nodes });
        }
        Ok(Model { objective, feature_names, base, trees, gain })
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Пороги корзин признака: значения ≤ edges[0] — корзина 0, и т. д.; последняя — всё выше.
fn bin_edges(values: &mut Vec<f32>, bins: usize) -> Vec<f32> {
    values.sort_by(f32::total_cmp);
    values.dedup();
    if values.len() <= 1 {
        return Vec::new();
    }
    if values.len() <= bins {
        return values.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    }
    let mut edges: Vec<f32> = (1..bins).map(|i| values[i * values.len() / bins]).collect();
    edges.dedup();
    edges
}

fn bin_of(edges: &[f32], v: f32) -> u8 {
    edges.partition_point(|&e| e < v) as u8
}

/// Градиенты LambdaRank (со знаком «плюс — предсказание надо уменьшить», как у Logistic).
fn lambdarank_grads(scores: &[f32], y: &[f32], groups: &[usize], g: &mut [f32], h: &mut [f32]) {
    let mut start = 0;
    for &len in groups {
        let (s, l) = (&scores[start..start + len], &y[start..start + len]);
        // место каждого примера в текущем порядке по убыванию оценки
        let mut order: Vec<usize> = (0..len).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let mut rank = vec![0usize; len];
        for (r, &i) in order.iter().enumerate() {
            rank[i] = r;
        }
        let gain = |v: f32| 2f32.powf(v) - 1.0;
        let disc = |r: usize| 1.0 / ((r + 2) as f32).log2();
        let mut ideal: Vec<f32> = l.to_vec();
        ideal.sort_by(|a, b| b.total_cmp(a));
        let idcg: f32 = ideal.iter().enumerate().map(|(r, &v)| gain(v) * disc(r)).sum();
        if idcg > 0.0 {
            for i in 0..len {
                for j in 0..len {
                    if l[i] <= l[j] {
                        continue;
                    }
                    // i нужнее j: хотим s_i > s_j
                    let delta = ((gain(l[i]) - gain(l[j])) * (disc(rank[i]) - disc(rank[j]))).abs() / idcg;
                    let rho = sigmoid(-(s[i] - s[j]));
                    g[start + i] -= rho * delta;
                    g[start + j] += rho * delta;
                    let w = (rho * (1.0 - rho) * delta).max(1e-6);
                    h[start + i] += w;
                    h[start + j] += w;
                }
            }
        }
        start += len;
    }
}

/// Обучает модель. `feature_names` — для важности и сохранения.
pub fn train(data: &Dataset, objective: Objective, params: &Params, feature_names: &[&str]) -> Model {
    let (n, d) = (data.n(), data.d);
    assert_eq!(data.x.len(), n * d, "x must hold n × d values");
    assert_eq!(feature_names.len(), d, "one name per feature");
    if objective == Objective::LambdaRank {
        assert_eq!(data.groups.iter().sum::<usize>(), n, "group sizes must add up to n");
    }

    // корзины: x_bin[i * d + f] — номер корзины признака f у примера i
    let edges: Vec<Vec<f32>> = (0..d)
        .map(|f| bin_edges(&mut (0..n).map(|i| data.x[i * d + f]).collect(), params.bins.min(255)))
        .collect();
    let x_bin: Vec<u8> = (0..n * d).map(|k| bin_of(&edges[k % d], data.x[k])).collect();
    let n_bins: Vec<usize> = edges.iter().map(|e| e.len() + 1).collect();

    let base = match objective {
        Objective::Logistic => {
            let p = (data.y.iter().sum::<f32>() / n.max(1) as f32).clamp(1e-4, 1.0 - 1e-4);
            (p / (1.0 - p)).ln()
        }
        Objective::LambdaRank => 0.0,
    };
    let mut pred = vec![base; n];
    let (mut g, mut h) = (vec![0f32; n], vec![0f32; n]);
    let mut trees = Vec::with_capacity(params.trees);
    let mut gain_by_feature = vec![0f64; d];

    for _ in 0..params.trees {
        match objective {
            Objective::Logistic => {
                for i in 0..n {
                    let p = sigmoid(pred[i]);
                    g[i] = p - data.y[i];
                    h[i] = (p * (1.0 - p)).max(1e-6);
                }
            }
            Objective::LambdaRank => {
                g.fill(0.0);
                h.fill(0.0);
                lambdarank_grads(&pred, &data.y, &data.groups, &mut g, &mut h);
            }
        }
        let tree = grow(&x_bin, d, &n_bins, &edges, &g, &h, params, &mut gain_by_feature);
        for (i, p) in pred.iter_mut().enumerate() {
            *p += tree.predict(data.row(i));
        }
        trees.push(tree);
    }
    Model {
        objective,
        feature_names: feature_names.iter().map(|s| s.to_string()).collect(),
        base,
        trees,
        gain: gain_by_feature,
    }
}

/// Одно дерево по уровням: у каждого узла — свои примеры и гистограммы (g, h) по корзинам.
#[allow(clippy::too_many_arguments)]
fn grow(
    x_bin: &[u8],
    d: usize,
    n_bins: &[usize],
    edges: &[Vec<f32>],
    g: &[f32],
    h: &[f32],
    p: &Params,
    gain_by_feature: &mut [f64],
) -> Tree {
    let leaf = |idx: &[usize]| {
        let (gs, hs): (f64, f64) = idx.iter().fold((0.0, 0.0), |(a, b), &i| (a + g[i] as f64, b + h[i] as f64));
        (-gs / (hs + p.lambda as f64)) as f32 * p.learning_rate
    };
    let mut nodes = vec![Node::Leaf(0.0)];
    // (номер узла, его примеры)
    let mut frontier: Vec<(usize, Vec<usize>)> = vec![(0, (0..g.len()).collect())];
    for _ in 0..p.depth {
        let mut next = Vec::new();
        for (node, idx) in frontier {
            match best_split(x_bin, d, n_bins, g, h, &idx, p) {
                Some((f, bin, gain)) => {
                    gain_by_feature[f] += gain;
                    let (l, r): (Vec<usize>, Vec<usize>) = idx.iter().partition(|&&i| x_bin[i * d + f] as usize <= bin);
                    let (li, ri) = (nodes.len(), nodes.len() + 1);
                    nodes.push(Node::Leaf(leaf(&l)));
                    nodes.push(Node::Leaf(leaf(&r)));
                    nodes[node] = Node::Split { feature: f, threshold: edges[f][bin], left: li, right: ri };
                    next.push((li, l));
                    next.push((ri, r));
                }
                None => nodes[node] = Node::Leaf(leaf(&idx)),
            }
        }
        frontier = next;
    }
    for (node, idx) in frontier {
        nodes[node] = Node::Leaf(leaf(&idx));
    }
    Tree { nodes }
}

/// Лучшее разбиение узла: (признак, последняя корзина левой части, выигрыш).
fn best_split(
    x_bin: &[u8],
    d: usize,
    n_bins: &[usize],
    g: &[f32],
    h: &[f32],
    idx: &[usize],
    p: &Params,
) -> Option<(usize, usize, f64)> {
    let lambda = p.lambda as f64;
    let (gt, ht): (f64, f64) = idx.iter().fold((0.0, 0.0), |(a, b), &i| (a + g[i] as f64, b + h[i] as f64));
    let parent = gt * gt / (ht + lambda);
    let mut best: Option<(usize, usize, f64)> = None;
    for f in 0..d {
        if n_bins[f] < 2 {
            continue;
        }
        let mut hist = vec![(0f64, 0f64); n_bins[f]];
        for &i in idx {
            let b = &mut hist[x_bin[i * d + f] as usize];
            b.0 += g[i] as f64;
            b.1 += h[i] as f64;
        }
        let (mut gl, mut hl) = (0f64, 0f64);
        for (bin, &(bg, bh)) in hist.iter().enumerate().take(n_bins[f] - 1) {
            gl += bg;
            hl += bh;
            let (gr, hr) = (gt - gl, ht - hl);
            if hl < p.min_child_hessian as f64 || hr < p.min_child_hessian as f64 {
                continue;
            }
            let gain = gl * gl / (hl + lambda) + gr * gr / (hr + lambda) - parent;
            if gain > 1e-9 && best.is_none_or(|(_, _, b)| gain > b) {
                best = Some((f, bin, gain));
            }
        }
    }
    best
}

/// NDCG@k по группам (метки — степени нужности, 0 — не нужен).
pub fn ndcg_at(scores: &[f32], y: &[f32], groups: &[usize], k: usize) -> f32 {
    let (mut total, mut counted, mut start) = (0.0, 0, 0);
    for &len in groups {
        let (s, l) = (&scores[start..start + len], &y[start..start + len]);
        let mut order: Vec<usize> = (0..len).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let mut ideal = l.to_vec();
        ideal.sort_by(|a, b| b.total_cmp(a));
        let dcg = |vals: &mut dyn Iterator<Item = f32>| -> f32 {
            vals.take(k).enumerate().map(|(r, v)| (2f32.powf(v) - 1.0) / ((r + 2) as f32).log2()).sum()
        };
        let idcg = dcg(&mut ideal.iter().copied());
        if idcg > 0.0 {
            total += dcg(&mut order.iter().map(|&i| l[i])) / idcg;
            counted += 1;
        }
        start += len;
    }
    if counted == 0 {
        0.0
    } else {
        total / counted as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_split_between_values() {
        assert_eq!(bin_edges(&mut vec![3.0, 1.0, 2.0, 1.0], 64), vec![1.5, 2.5]);
        assert_eq!(bin_of(&[1.5, 2.5], 1.0), 0);
        assert_eq!(bin_of(&[1.5, 2.5], 2.0), 1);
        assert_eq!(bin_of(&[1.5, 2.5], 9.0), 2);
        assert!(bin_edges(&mut vec![5.0; 10], 64).is_empty());
    }
}
