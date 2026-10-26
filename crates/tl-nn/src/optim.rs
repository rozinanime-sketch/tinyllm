//! Оптимизатор AdamW, отсечение градиентов и расписание learning rate.

use tl_tensor::Tensor;

#[derive(Clone, Debug)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    /// Типичные значения для небольших GPT.
    fn default() -> Self {
        AdamWConfig {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
        }
    }
}

/// Adam с «отвязанным» затуханием весов (Loshchilov & Hutter, 2019).
///
/// Затухание применяется только к параметрам с двумя и более измерениями
/// (матрицы Linear и Embedding). Смещения и параметры LayerNorm не затухают.
pub struct AdamW {
    pub cfg: AdamWConfig,
    params: Vec<Tensor>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: i32,
}

impl AdamW {
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> AdamW {
        let m = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        AdamW { cfg, params, m, v, t: 0 }
    }

    pub fn params(&self) -> &[Tensor] {
        &self.params
    }

    /// Номер сделанного шага (0 до первого вызова `step`).
    pub fn step_count(&self) -> i32 {
        self.t
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.cfg.lr = lr;
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    /// Один шаг по накопленным градиентам. Параметры без градиента пропускаются.
    pub fn step(&mut self) {
        self.t += 1;
        let c = &self.cfg;
        let bc1 = 1.0 - c.beta1.powi(self.t);
        let bc2 = 1.0 - c.beta2.powi(self.t);
        for ((p, m), v) in self.params.iter().zip(&mut self.m).zip(&mut self.v) {
            let decay = if p.ndim() >= 2 { c.weight_decay } else { 0.0 };
            p.update(|w, g| {
                for i in 0..w.len() {
                    m[i] = c.beta1 * m[i] + (1.0 - c.beta1) * g[i];
                    v[i] = c.beta2 * v[i] + (1.0 - c.beta2) * g[i] * g[i];
                    let m_hat = m[i] / bc1;
                    let v_hat = v[i] / bc2;
                    w[i] -= c.lr * (m_hat / (v_hat.sqrt() + c.eps) + decay * w[i]);
                }
            });
        }
    }
}

/// Если общая L2-норма градиентов больше `max_norm`, уменьшает их до `max_norm`.
/// Возвращает норму до отсечения: её полезно печатать в логах обучения.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let mut sq = 0.0f64;
    for p in params {
        if let Some(g) = p.grad() {
            sq += g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
        }
    }
    let norm = sq.sqrt() as f32;
    if norm > max_norm {
        let s = max_norm / (norm + 1e-6);
        for p in params {
            p.scale_grad(s);
        }
    }
    norm
}

/// Learning rate на шаге `step`: линейный разогрев за `warmup` шагов,
/// затем косинусное снижение от `max_lr` до `min_lr` к шагу `total`.
pub fn cosine_lr(step: usize, warmup: usize, total: usize, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup {
        return max_lr * (step + 1) as f32 / warmup as f32;
    }
    if step >= total {
        return min_lr;
    }
    let progress = (step - warmup) as f32 / (total - warmup).max(1) as f32;
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    min_lr + (max_lr - min_lr) * cos
}
