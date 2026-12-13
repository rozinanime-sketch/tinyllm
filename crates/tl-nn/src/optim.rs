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
    /// Моменты — тоже тензоры: у параметра на видеокарте они живут там же.
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    t: i32,
}

impl AdamW {
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> AdamW {
        let m = params.iter().map(|p| Tensor::zeros(p.shape())).collect();
        let v = params.iter().map(|p| Tensor::zeros(p.shape())).collect();
        AdamW { cfg, params, m, v, t: 0 }
    }

    pub fn params(&self) -> &[Tensor] {
        &self.params
    }

    /// Номер сделанного шага (0 до первого вызова `step`).
    pub fn step_count(&self) -> i32 {
        self.t
    }

    /// Моменты первого и второго порядка — для сохранения состояния обучения.
    pub fn moments(&self) -> (&[Tensor], &[Tensor]) {
        (&self.m, &self.v)
    }

    /// Восстанавливает моменты и счётчик шага из сохранённого состояния.
    /// Формы сверяются с параметрами: несовпадение — ошибка, а не молчаливая порча обучения.
    pub fn set_state(&mut self, t: i32, m: &[Vec<f32>], v: &[Vec<f32>]) -> Result<(), String> {
        if m.len() != self.m.len() || v.len() != self.v.len() {
            return Err(format!(
                "состояние оптимизатора для {} тензоров, у модели {}",
                m.len(),
                self.m.len()
            ));
        }
        for (i, ((mi, vi), (sm, sv))) in self.m.iter().zip(&self.v).zip(m.iter().zip(v)).enumerate() {
            if sm.len() != mi.numel() || sv.len() != vi.numel() {
                return Err(format!(
                    "момент {i}: {} значений, у параметра {}",
                    sm.len(),
                    mi.numel()
                ));
            }
            mi.set_data(sm.clone());
            vi.set_data(sv.clone());
        }
        self.t = t;
        Ok(())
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
        for ((p, m), v) in self.params.iter().zip(&self.m).zip(&self.v) {
            let decay = if p.ndim() >= 2 { c.weight_decay } else { 0.0 };
            p.adamw_step(m, v, c.lr, c.beta1, c.beta2, c.eps, decay, self.t);
        }
    }
}

/// Если общая L2-норма градиентов больше `max_norm`, уменьшает их до `max_norm`.
/// Возвращает норму до отсечения: её полезно печатать в логах обучения.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let sq = Tensor::grad_sq_sum_all(params);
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
