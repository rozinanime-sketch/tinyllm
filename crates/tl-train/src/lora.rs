//! LoRA (Low-Rank Adaptation): эффективная донастройка моделей (PEFT).
//!
//! Вместо обновления гигантской матрицы весов $W \in \mathbb{R}^{d_{out} \times d_{in}}$
//! веса базовой модели замораживаются ($W$ не требует градиентов), а адаптация
//! аппроксимируется факторизованным произведением двух низкоранговых матриц:
//!
//! $$W' = W + \frac{\alpha}{r} (B \times A)$$
//!
//! где $A \in \mathbb{R}^{r \times d_{in}}$ инициализируется нормальным распределением,
//! а $B \in \mathbb{R}^{d_{out} \times r}$ — нулями. В начале обучения $B \times A = 0$,
//! то есть поведение модели полностью идентично базовой.
//!
//! После завершения обучения веса адаптера могут быть слиты (merge) обратно в $W$,
//! обеспечивая нулевой оверхед по памяти и скорости при инференсе.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

use tl_model::Model;
use tl_tensor::{Rng, Tensor};

/// Конфигурация низкоранговой адаптации (LoRA).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraConfig {
    /// Ранг факторизации (обычно 4, 8, 16, 32).
    pub r: usize,
    /// Масштабирующий множитель $\alpha$.
    pub alpha: f32,
    /// Имена целевых модулей для внедрения адаптеров (например, `["attn.wq", "attn.wv"]`).
    pub target_modules: Vec<String>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        LoraConfig {
            r: 8,
            alpha: 16.0,
            target_modules: vec![
                "attn.wq".to_string(),
                "attn.wv".to_string(),
                "ffn.w1".to_string(),
                "ffn.w2".to_string(),
            ],
        }
    }
}

/// Пара адаптерных матриц $A$ и $B$ для конкретного линейного слоя.
pub struct LoraLayer {
    pub name: String,
    pub r: usize,
    pub alpha: f32,
    pub d_in: usize,
    pub d_out: usize,
    /// Матрица $A \in \mathbb{R}^{r \times d_{in}}$
    pub a: Tensor,
    /// Матрица $B \in \mathbb{R}^{d_{out} \times r}$
    pub b: Tensor,
}

impl LoraLayer {
    /// Создает новый LoRA слой. $A$ инициализируется со стандартным отклонением $1/\sqrt{r}$,
    /// $B$ инициализируется нулями.
    pub fn new(name: String, d_in: usize, d_out: usize, r: usize, alpha: f32, rng: &mut Rng) -> Self {
        let r = r.max(1);
        let std = 1.0 / (r as f32).sqrt();
        let a = Tensor::randn(&[r, d_in], std, rng).into_param();
        let b = Tensor::zeros(&[d_out, r]).into_param();
        LoraLayer {
            name,
            r,
            alpha,
            d_in,
            d_out,
            a,
            b,
        }
    }

    /// Масштабирующий коэффициент $\frac{\alpha}{r}$.
    pub fn scale(&self) -> f32 {
        self.alpha / (self.r as f32).max(1.0)
    }

    /// Применяет адаптацию к входному тензору $x$: $\Delta y = \frac{\alpha}{r} (x \cdot A^T) \cdot B^T$.
    pub fn forward_delta(&self, x: &Tensor) -> Tensor {
        // x: [..., d_in]
        // x @ A^T -> [..., r]
        let x_a = x.matmul_t(&self.a);
        // (x @ A^T) @ B^T -> [..., d_out]
        let delta = x_a.matmul_t(&self.b);
        delta.mul_scalar(self.scale())
    }

    /// Возвращает обучаемые параметры адаптера (только $A$ и $B$).
    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }

    /// Вычисляет матрицу дельты весов $\Delta W = \frac{\alpha}{r} (A^T \cdot B^T) = \frac{\alpha}{r} (B \cdot A)^T \in \mathbb{R}^{d_{in} \times d_{out}}$.
    pub fn weight_delta(&self) -> Tensor {
        self.b.matmul(&self.a).transpose().mul_scalar(self.scale())
    }
}

/// Набор адаптеров LoRA для модели.
pub struct LoraAdapter {
    pub config: LoraConfig,
    pub layers: HashMap<String, LoraLayer>,
}

impl LoraAdapter {
    /// Создает набор LoRA адаптеров для заданной конфигурации модели.
    pub fn new(model: &Model, config: LoraConfig, rng: &mut Rng) -> Self {
        let mut layers = HashMap::new();
        let d = model.cfg.d_model;
        let d_ff = model.cfg.d_ff;
        let d_kv = model.cfg.actual_n_kv_heads() * model.cfg.head_dim();
        let (r, alpha) = (config.r, config.alpha);

        for i in 0..model.blocks.len() {
            for target in &config.target_modules {
                let name = format!("layers.{i}.{target}");
                let (d_in, d_out) = match target.as_str() {
                    "attn.wq" => (d, d),
                    "attn.wk" | "attn.wv" => (d, d_kv),
                    "attn.wo" => (d, d),
                    "ffn.w1" | "ffn.w3" => (d, d_ff),
                    "ffn.w2" => (d_ff, d),
                    _ => (d, d),
                };
                let layer = LoraLayer::new(name.clone(), d_in, d_out, r, alpha, rng);
                layers.insert(name, layer);
            }
        }

        LoraAdapter { config, layers }
    }

    /// Возвращает все обучаемые параметры LoRA.
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut ps = Vec::new();
        for layer in self.layers.values() {
            ps.extend(layer.parameters());
        }
        ps
    }

    /// Сливает веса LoRA напрямую в веса базовой модели: $W \leftarrow W + \frac{\alpha}{r} (B \cdot A)$.
    /// После слияния базовая модель работает с нулевыми накладными расходами.
    pub fn merge_into_model(&self, model: &mut Model) {
        let named_params = model.named_parameters();
        let param_map: HashMap<String, Tensor> = named_params.into_iter().collect();

        for (name, layer) in &self.layers {
            // Преобразуем имя вида "layers.0.attn.wq" в имя параметра модели "blocks.0.attn.wq"
            let model_param_name = if let Some(rest) = name.strip_prefix("layers.") {
                let parts: Vec<&str> = rest.splitn(2, '.').collect();
                if parts.len() == 2 {
                    format!("blocks.{}.{}", parts[0], parts[1])
                } else {
                    continue;
                }
            } else {
                continue;
            };

            if let Some(target_t) = param_map.get(&model_param_name) {
                let delta = layer.weight_delta();
                assert_eq!(target_t.shape(), delta.shape(), "shape mismatch merging LoRA for {name}");
                let updated = target_t.add(&delta);
                target_t.set_data(updated.to_vec());
            }
        }
        model.invalidate_model_id();
    }

    /// Сохраняет веса LoRA адаптера в бинарный файл .lora.
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(b"TLORA1")?;
        w.write_all(&(self.config.r as u32).to_le_bytes())?;
        w.write_all(&self.config.alpha.to_le_bytes())?;
        w.write_all(&(self.layers.len() as u32).to_le_bytes())?;

        for (name, layer) in &self.layers {
            let name_bytes = name.as_bytes();
            w.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
            w.write_all(name_bytes)?;
            w.write_all(&(layer.d_in as u32).to_le_bytes())?;
            w.write_all(&(layer.d_out as u32).to_le_bytes())?;

            let a_data = layer.a.to_vec();
            for &x in &a_data {
                w.write_all(&x.to_le_bytes())?;
            }
            let b_data = layer.b.to_vec();
            for &x in &b_data {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        w.flush()
    }

    /// Загружает веса LoRA адаптера из бинарного файла .lora.
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)?;
        if &magic != b"TLORA1" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid TLORA header"));
        }

        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let rank = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let alpha = f32::from_le_bytes(b4);
        r.read_exact(&mut b4)?;
        let num_layers = u32::from_le_bytes(b4) as usize;

        let mut layers = HashMap::new();
        let mut target_set = std::collections::HashSet::new();

        for _ in 0..num_layers {
            r.read_exact(&mut b4)?;
            let name_len = u32::from_le_bytes(b4) as usize;
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf)?;
            let name = String::from_utf8(name_buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

            if let Some(target) = name.split('.').nth(2) {
                target_set.insert(target.to_string());
            }

            r.read_exact(&mut b4)?;
            let d_in = u32::from_le_bytes(b4) as usize;
            r.read_exact(&mut b4)?;
            let d_out = u32::from_le_bytes(b4) as usize;

            let mut a_data = vec![0.0f32; rank * d_in];
            for x in &mut a_data {
                r.read_exact(&mut b4)?;
                *x = f32::from_le_bytes(b4);
            }
            let mut b_data = vec![0.0f32; d_out * rank];
            for x in &mut b_data {
                r.read_exact(&mut b4)?;
                *x = f32::from_le_bytes(b4);
            }

            let a = Tensor::from_vec(a_data, &[rank, d_in]).into_param();
            let b = Tensor::from_vec(b_data, &[d_out, rank]).into_param();

            layers.insert(
                name.clone(),
                LoraLayer {
                    name,
                    r: rank,
                    alpha,
                    d_in,
                    d_out,
                    a,
                    b,
                },
            );
        }

        let mut target_modules: Vec<String> = target_set.into_iter().collect();
        target_modules.sort();

        Ok(LoraAdapter {
            config: LoraConfig {
                r: rank,
                alpha,
                target_modules,
            },
            layers,
        })
    }
}
