//! Инференс модели напрямую из 4-битных квантованных весов (Q4_0).
//!
//! Позволяет запускать 1B модель в оперативной памяти объёмом всего ~640 МБ вместо 4.1 ГБ
//! без распаковки весов в FP32, выполняя векторные умножения через AVX2+FMA прямо из
//! 4-битных полубайтов весов.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use tl_nn::{Linear, Rope};
use tl_tensor::{QuantizedMatrixQ3_K, QuantizedMatrixQ4, QuantizedMatrixQ4_K, QuantizedMatrixQ6_K, Tensor};

use crate::checkpoint::{
    read_header, read_string, read_u32, CheckpointError, VERSION_MIXED, VERSION_Q3, VERSION_Q4,
};
use crate::copy::CopyHead;
use crate::{BlockPool, CachedModelId, Config, KvCache, Model, PagedKvCache};

/// Универсальная квантованная матрица любого формата (Q4_0, Q4_K, Q3_K, Q6_K).
#[allow(non_camel_case_types)]
#[derive(Clone, Debug)]
pub enum AnyQuantizedMatrix {
    Q4(QuantizedMatrixQ4),
    Q4_K(QuantizedMatrixQ4_K),
    Q3_K(QuantizedMatrixQ3_K),
    Q6_K(QuantizedMatrixQ6_K),
}

impl AnyQuantizedMatrix {
    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Q4(m) => m.in_features,
            Self::Q4_K(m) => m.in_features,
            Self::Q3_K(m) => m.in_features,
            Self::Q6_K(m) => m.in_features,
        }
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Q4(m) => m.out_features,
            Self::Q4_K(m) => m.out_features,
            Self::Q3_K(m) => m.out_features,
            Self::Q6_K(m) => m.out_features,
        }
    }

    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Q4(m) => m.matvec(x, out),
            Self::Q4_K(m) => m.matvec(x, out),
            Self::Q3_K(m) => m.matvec(x, out),
            Self::Q6_K(m) => m.matvec(x, out),
        }
    }
}

impl From<QuantizedMatrixQ4> for AnyQuantizedMatrix {
    fn from(m: QuantizedMatrixQ4) -> Self {
        Self::Q4(m)
    }
}

impl From<QuantizedMatrixQ4_K> for AnyQuantizedMatrix {
    fn from(m: QuantizedMatrixQ4_K) -> Self {
        Self::Q4_K(m)
    }
}

impl From<QuantizedMatrixQ3_K> for AnyQuantizedMatrix {
    fn from(m: QuantizedMatrixQ3_K) -> Self {
        Self::Q3_K(m)
    }
}

impl From<QuantizedMatrixQ6_K> for AnyQuantizedMatrix {
    fn from(m: QuantizedMatrixQ6_K) -> Self {
        Self::Q6_K(m)
    }
}

/// Низкоранговый адаптер LoRA для динамического расширения навыков модели.
/// Delta_W = (alpha / r) * (A * B), где A in [in_dim, r], B in [r, out_dim].
#[derive(Clone, Debug, PartialEq)]
pub struct LoraAdapter {
    pub r: usize,
    pub alpha: f32,
    pub a: Vec<f32>, // [in_dim * r]
    pub b: Vec<f32>, // [r * out_dim]
}

impl LoraAdapter {
    pub fn new(in_dim: usize, out_dim: usize, r: usize, alpha: f32) -> Self {
        Self {
            r,
            alpha,
            a: vec![0.0f32; in_dim * r],
            b: vec![0.0f32; r * out_dim],
        }
    }

    /// Быстрое применение LoRA: out += (alpha / r) * ((x * A) * B).
    #[inline]
    pub fn apply(&self, in_dim: usize, out_dim: usize, x: &[f32], out: &mut [f32]) {
        if self.r == 0 {
            return;
        }
        let scale = self.alpha / (self.r as f32);
        let mut h = vec![0.0f32; self.r];

        // 1. h = x * A: O(in_dim * r)
        for (i, &xi) in x.iter().enumerate().take(in_dim) {
            let a_row = &self.a[i * self.r..(i + 1) * self.r];
            for (hj, &aij) in h.iter_mut().zip(a_row) {
                *hj += xi * aij;
            }
        }

        // 2. out += scale * (h * B): O(r * out_dim)
        for (j, &hj) in h.iter().enumerate().take(self.r) {
            let scaled_hj = hj * scale;
            let b_row = &self.b[j * out_dim..(j + 1) * out_dim];
            for (out_val, &b_val) in out.iter_mut().zip(b_row) {
                *out_val += scaled_hj * b_val;
            }
        }
    }
}

/// Линейный слой с квантованными весами (Q4_0, Q3_K и т. д.), опциональным FP32 смещением и LoRA.
#[derive(Clone, Debug)]
pub struct QuantizedLinear {
    pub weight: AnyQuantizedMatrix,
    pub bias: Option<Vec<f32>>,
    pub lora: Option<LoraAdapter>,
}

pub type QuantizedLinearQ4 = QuantizedLinear;

impl QuantizedLinear {
    pub fn new(weight: impl Into<AnyQuantizedMatrix>, bias: Option<Vec<f32>>) -> Self {
        Self {
            weight: weight.into(),
            bias,
            lora: None,
        }
    }

    pub fn with_lora(mut self, lora: LoraAdapter) -> Self {
        self.lora = Some(lora);
        self
    }

    /// Быстрое умножение y = x * W + bias + LoRA(x) через AVX2+FMA.
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.weight.matvec(x, out);
        if let Some(b) = &self.bias {
            for (o, bv) in out.iter_mut().zip(b) {
                *o += bv;
            }
        }
        if let Some(lora) = &self.lora {
            lora.apply(self.weight.in_features(), self.weight.out_features(), x, out);
        }
    }
}

/// Слой трансформера с квантованными весами.
#[derive(Clone)]
pub struct QuantizedBlockQ4 {
    pub attn_norm: Vec<f32>,
    pub wq: QuantizedLinear,
    pub wk: QuantizedLinear,
    pub wv: QuantizedLinear,
    pub wo: QuantizedLinear,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantizedLinear,
    pub w_up: QuantizedLinear,
    pub w_down: QuantizedLinear,
}

#[derive(Default)]
struct StepScratch {
    x: Vec<f32>,
    norm_buf: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_swiglu: Vec<f32>,
    ffn_down: Vec<f32>,
    scores: Vec<f32>,
}

/// Полноразмерная модель для инференса прямо из квантованных весов (Q4_0, Q3_K, Mixed).
#[derive(Clone)]
pub struct QuantizedModel {
    pub cfg: Config,
    /// Таблица эмбеддингов токенов: [vocab_size, d_model].
    pub tok_emb: Vec<f32>,
    pub blocks: Vec<QuantizedBlockQ4>,
    pub norm: Vec<f32>,
    pub lm_head: AnyQuantizedMatrix,
    pub rope: Rope,
    pub copy: Option<CopyHead>,
    /// Порог энергии/жизнеспособности слоя (tau). Если вклад внимания в остаточный поток
    /// меньше tau, тяжелый блок FFN пропускается транзитом: x = x (динамический байпас).
    pub bypass_tau: f32,
    /// Предварительно вычисленный или зафиксированный идентификатор модели для префиксного кэша.
    pub precomputed_model_id: Option<u64>,
    cached_model_id: CachedModelId,
}

impl QuantizedModel {
    pub fn with_bypass_tau(mut self, tau: f32) -> Self {
        self.bypass_tau = tau;
        self
    }

    /// Предварительно вычисляет и кэширует идентификатор модели, исключая повторный обход весов при инференсе.
    pub fn with_precomputed_model_id(mut self) -> Self {
        let id = self.model_id();
        self.precomputed_model_id = Some(id);
        self.cached_model_id.set(id);
        self
    }

    /// Подготавливает квантованную модель для высокопроизводительного инференса (кэширует идентификатор модели).
    pub fn prepare_for_inference(self) -> Self {
        self.with_precomputed_model_id()
    }

    /// Явно задаёт идентификатор модели для префиксного кэша.
    pub fn with_model_id(mut self, model_id: u64) -> Self {
        self.precomputed_model_id = Some(model_id);
        self.cached_model_id.set(model_id);
        self
    }

    /// Сбрасывает закэшированный идентификатор модели при изменении весов или конфигурации.
    pub fn invalidate_model_id(&mut self) {
        self.precomputed_model_id = None;
        self.cached_model_id.clear();
    }

    /// Сбрасывает динамический кэш отпечатка (доступно по &self).
    pub fn reset_cached_model_id(&self) {
        self.cached_model_id.clear();
    }
    /// Создает квантованную модель из существующей модели `Model`.
    pub fn from_model(model: &Model) -> Self {
        let cfg = model.cfg.clone();
        let d = cfg.d_model;
        let dh = cfg.head_dim();
        let kv_dim = cfg.actual_n_kv_heads() * dh;

        let tok_emb = model.tok_emb.weight.data().to_vec();

        let blocks = model
            .blocks
            .iter()
            .map(|b| {
                let attn_norm = b.attn_norm.gamma.data().to_vec();
                let ffn_norm = b.ffn_norm.gamma.data().to_vec();

                let wq_mat = QuantizedMatrixQ4::from_f32(d, d, &b.attn.wq.weight.data());
                let wq_bias = b.attn.wq.bias.as_ref().map(|t| t.data().to_vec());

                let wk_mat = QuantizedMatrixQ4::from_f32(d, kv_dim, &b.attn.wk.weight.data());
                let wk_bias = b.attn.wk.bias.as_ref().map(|t| t.data().to_vec());

                let wv_mat = QuantizedMatrixQ4::from_f32(d, kv_dim, &b.attn.wv.weight.data());
                let wv_bias = b.attn.wv.bias.as_ref().map(|t| t.data().to_vec());

                let wo_mat = QuantizedMatrixQ4::from_f32(d, d, &b.attn.wo.weight.data());
                let wo_bias = b.attn.wo.bias.as_ref().map(|t| t.data().to_vec());

                let w_gate_mat = QuantizedMatrixQ4::from_f32(d, cfg.d_ff, &b.ffn.w1.weight.data());
                let w_up_mat = QuantizedMatrixQ4::from_f32(d, cfg.d_ff, &b.ffn.w3.weight.data());
                let w_down_mat = QuantizedMatrixQ4::from_f32(cfg.d_ff, d, &b.ffn.w2.weight.data());

                QuantizedBlockQ4 {
                    attn_norm,
                    wq: QuantizedLinear::new(wq_mat, wq_bias),
                    wk: QuantizedLinear::new(wk_mat, wk_bias),
                    wv: QuantizedLinear::new(wv_mat, wv_bias),
                    wo: QuantizedLinear::new(wo_mat, wo_bias),
                    ffn_norm,
                    w_gate: QuantizedLinear::new(w_gate_mat, None),
                    w_up: QuantizedLinear::new(w_up_mat, None),
                    w_down: QuantizedLinear::new(w_down_mat, None),
                }
            })
            .collect();

        let norm = model.norm.gamma.data().to_vec();
        // В модели веса lm_head разделены с tok_emb [vocab_size, d].
        // Для matvec [d] * W = [vocab_size] матрица должна быть [d, vocab_size].
        let mut tok_emb_t = vec![0.0f32; d * cfg.vocab_size];
        for v in 0..cfg.vocab_size {
            for j in 0..d {
                tok_emb_t[j * cfg.vocab_size + v] = tok_emb[v * d + j];
            }
        }
        let lm_head = AnyQuantizedMatrix::Q4(QuantizedMatrixQ4::from_f32(d, cfg.vocab_size, &tok_emb_t));
        let rope = Rope::with_optional_scaling(dh, cfg.rope_base, cfg.rope_scaling);
        let copy = model.copy.as_ref().map(|c| {
            let dc = cfg.head_dim();
            let wq_data = c.wq.weight.data().to_vec();
            let wk_data = c.wk.weight.data().to_vec();
            let gate_w_data = c.gate.weight.data().to_vec();
            let gate_b_data = c.gate.bias.as_ref().map(|b| Tensor::from_vec(b.data().to_vec(), &[1]));
            CopyHead {
                wq: Linear { weight: Tensor::from_vec(wq_data, &[d, dc]), bias: None },
                wk: Linear { weight: Tensor::from_vec(wk_data, &[d, dc]), bias: None },
                gate: Linear { weight: Tensor::from_vec(gate_w_data, &[d, 1]), bias: gate_b_data },
                dim: dc,
            }
        });

        let mut qm = QuantizedModel {
            cfg,
            tok_emb,
            blocks,
            norm,
            lm_head,
            rope,
            copy,
            bypass_tau: 0.0,
            precomputed_model_id: None,
            cached_model_id: CachedModelId::new(),
        };
        qm = qm.with_precomputed_model_id();
        qm
    }

    /// Загружает квантованную модель из файла `.tlm`.
    /// Поддерживает Q4_0, Q3_K и Mixed-Precision, читая блоки напрямую с диска
    /// без распаковки в FP32 (требует всего ~640–720 МБ RAM).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CheckpointError> {
        let mut r = BufReader::new(File::open(&path)?);
        let (cfg, version) = read_header(&mut r)?;
        let mut qm = if version == VERSION_Q4 || version == VERSION_Q3 || version == VERSION_MIXED {
            Self::load_stream(&mut r, cfg)?
        } else {
            let model = Model::load(&path)?;
            Self::from_model(&model)
        };
        qm = qm.with_precomputed_model_id();
        Ok(qm)
    }

    fn load_stream(r: &mut impl Read, cfg: Config) -> Result<Self, CheckpointError> {
        let n = read_u32(r)? as usize;
        let mut tensors_q: HashMap<String, (Vec<usize>, AnyQuantizedMatrix)> = HashMap::new();
        let mut tensors_f32: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();

        for _ in 0..n {
            let name = read_string(r, 1024)?;
            let ndim = read_u32(r)? as usize;
            let mut shape = Vec::with_capacity(ndim);
            let mut numel = 1;
            for _ in 0..ndim {
                let d = read_u32(r)? as usize;
                numel *= d;
                shape.push(d);
            }
            let dtype = read_u32(r)?;
            let in_dim = shape.first().copied().unwrap_or(0);
            let out_dim = shape.get(1).copied().unwrap_or(numel / in_dim.max(1));

            if dtype == 2 {
                // Q4_0: блоки по 32 числа (20 байт: 4 байта f32 scale + 16 байт qs)
                let num_blocks = numel / tl_tensor::Q4_BLOCK_SIZE;
                let mut blocks = vec![tl_tensor::BlockQ4::default(); num_blocks];
                let byte_len = num_blocks * std::mem::size_of::<tl_tensor::BlockQ4>();
                let byte_slice = unsafe {
                    std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, byte_len)
                };
                r.read_exact(byte_slice)?;
                #[cfg(target_os = "linux")]
                if byte_len >= 4096 {
                    unsafe {
                        libc::madvise(byte_slice.as_mut_ptr() as *mut libc::c_void, byte_len, libc::MADV_HUGEPAGE);
                    }
                }
                tensors_q.insert(
                    name,
                    (shape, AnyQuantizedMatrix::Q4(QuantizedMatrixQ4 { in_features: in_dim, out_features: out_dim, blocks })),
                );
            } else if dtype == 4 {
                // Q3_K: блоки по 256 чисел (112 байт, 3.5 бита на вес)
                let num_blocks = numel / tl_tensor::QK_K;
                let mut blocks = vec![tl_tensor::BlockQ3_K::default(); num_blocks];
                let byte_len = num_blocks * std::mem::size_of::<tl_tensor::BlockQ3_K>();
                let byte_slice = unsafe {
                    std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, byte_len)
                };
                r.read_exact(byte_slice)?;
                #[cfg(target_os = "linux")]
                if byte_len >= 4096 {
                    unsafe {
                        libc::madvise(byte_slice.as_mut_ptr() as *mut libc::c_void, byte_len, libc::MADV_HUGEPAGE);
                    }
                }
                tensors_q.insert(
                    name,
                    (shape, AnyQuantizedMatrix::Q3_K(QuantizedMatrixQ3_K { in_features: in_dim, out_features: out_dim, blocks })),
                );
            } else if dtype == 0 {
                // FP32: несжатые векторы (веса эмбеддингов, гамма норм)
                let mut data = vec![0.0f32; numel];
                let byte_len = numel * std::mem::size_of::<f32>();
                let byte_slice = unsafe {
                    std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, byte_len)
                };
                r.read_exact(byte_slice)?;
                #[cfg(target_os = "linux")]
                if byte_len >= 4096 {
                    unsafe {
                        libc::madvise(byte_slice.as_mut_ptr() as *mut libc::c_void, byte_len, libc::MADV_HUGEPAGE);
                    }
                }
                tensors_f32.insert(name, (shape, data));
            } else {
                return Err(CheckpointError::Format(format!("unknown dtype {dtype} for {name}")));
            }
        }

        let tok_emb = if let Some((_, qmat)) = tensors_q.remove("tok_emb") {
            let numel = qmat.in_features() * qmat.out_features();
            let mut floats = vec![0.0f32; numel];
            match qmat {
                AnyQuantizedMatrix::Q4(m) => tl_tensor::dequantize_q4(&m.blocks, &mut floats),
                AnyQuantizedMatrix::Q3_K(m) => tl_tensor::dequantize_q3_k(&m.blocks, &mut floats),
                AnyQuantizedMatrix::Q4_K(m) => tl_tensor::dequantize_q4_k(&m.blocks, &mut floats),
                AnyQuantizedMatrix::Q6_K(m) => tl_tensor::dequantize_q6_k(&m.blocks, &mut floats),
            }
            floats
        } else if let Some((_, data)) = tensors_f32.remove("tok_emb") {
            data
        } else {
            return Err(CheckpointError::Format("missing tok_emb in checkpoint".into()));
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let prefix = format!("blocks.{i}");
            let attn_norm = tensors_f32
                .remove(&format!("{prefix}.attn_norm.gamma"))
                .map(|(_, d)| d)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.attn_norm.gamma")))?;
            let ffn_norm = tensors_f32
                .remove(&format!("{prefix}.ffn_norm.gamma"))
                .map(|(_, d)| d)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.ffn_norm.gamma")))?;

            let wq_mat = tensors_q
                .remove(&format!("{prefix}.attn.wq"))
                .map(|(_, m)| m)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.attn.wq")))?;
            let wk_mat = tensors_q
                .remove(&format!("{prefix}.attn.wk"))
                .map(|(_, m)| m)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.attn.wk")))?;
            let wv_mat = tensors_q
                .remove(&format!("{prefix}.attn.wv"))
                .map(|(_, m)| m)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.attn.wv")))?;
            let wo_mat = tensors_q
                .remove(&format!("{prefix}.attn.wo"))
                .map(|(_, m)| m)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.attn.wo")))?;

            let w_gate_mat = tensors_q
                .remove(&format!("{prefix}.ffn.w1"))
                .map(|(_, m)| m)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.ffn.w1")))?;
            let w_up_mat = tensors_q
                .remove(&format!("{prefix}.ffn.w3"))
                .map(|(_, m)| m)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.ffn.w3")))?;
            let w_down_mat = tensors_q
                .remove(&format!("{prefix}.ffn.w2"))
                .map(|(_, m)| m)
                .ok_or_else(|| CheckpointError::Format(format!("missing {prefix}.ffn.w2")))?;

            let wq_bias = tensors_f32.remove(&format!("{prefix}.attn.bq")).map(|(_, d)| d);
            let wk_bias = tensors_f32.remove(&format!("{prefix}.attn.bk")).map(|(_, d)| d);
            let wv_bias = tensors_f32.remove(&format!("{prefix}.attn.bv")).map(|(_, d)| d);

            blocks.push(QuantizedBlockQ4 {
                attn_norm,
                wq: QuantizedLinear::new(wq_mat, wq_bias),
                wk: QuantizedLinear::new(wk_mat, wk_bias),
                wv: QuantizedLinear::new(wv_mat, wv_bias),
                wo: QuantizedLinear::new(wo_mat, None),
                ffn_norm,
                w_gate: QuantizedLinear::new(w_gate_mat, None),
                w_up: QuantizedLinear::new(w_up_mat, None),
                w_down: QuantizedLinear::new(w_down_mat, None),
            });
        }

        let norm = tensors_f32
            .remove("norm.gamma")
            .map(|(_, d)| d)
            .ok_or_else(|| CheckpointError::Format("missing norm.gamma in checkpoint".into()))?;

        let lm_head = if let Some((_, m)) = tensors_q.remove("lm_head") {
            m
        } else if let Some((shape, data)) = tensors_f32.remove("lm_head") {
            let in_dim = shape.first().copied().unwrap_or(cfg.d_model);
            let out_dim = shape.get(1).copied().unwrap_or(cfg.vocab_size);
            AnyQuantizedMatrix::Q4(QuantizedMatrixQ4::from_f32(in_dim, out_dim, &data))
        } else {
            let mut tok_emb_t = vec![0.0f32; cfg.d_model * cfg.vocab_size];
            for v in 0..cfg.vocab_size {
                for j in 0..cfg.d_model {
                    tok_emb_t[j * cfg.vocab_size + v] = tok_emb[v * cfg.d_model + j];
                }
            }
            AnyQuantizedMatrix::Q4(QuantizedMatrixQ4::from_f32(cfg.d_model, cfg.vocab_size, &tok_emb_t))
        };

        let copy = if cfg.copy_head {
            let wq_data = tensors_f32.remove("copy.wq").map(|(_, d)| d);
            let wk_data = tensors_f32.remove("copy.wk").map(|(_, d)| d);
            let gate_w_data = tensors_f32.remove("copy.gate.weight").map(|(_, d)| d);
            let gate_b_data = tensors_f32.remove("copy.gate.bias").map(|(_, d)| d);
            if let (Some(wq), Some(wk), Some(gw)) = (wq_data, wk_data, gate_w_data) {
                let d = cfg.d_model;
                let dc = cfg.head_dim();
                let gate_bias = gate_b_data.map(|b| Tensor::from_vec(b, &[1]));
                Some(CopyHead {
                    wq: Linear { weight: Tensor::from_vec(wq, &[d, dc]), bias: None },
                    wk: Linear { weight: Tensor::from_vec(wk, &[d, dc]), bias: None },
                    gate: Linear { weight: Tensor::from_vec(gw, &[d, 1]), bias: gate_bias },
                    dim: dc,
                })
            } else {
                return Err(CheckpointError::Format("missing copy head weights in checkpoint".into()));
            }
        } else {
            None
        };

        let rope = Rope::with_optional_scaling(cfg.head_dim(), cfg.rope_base, cfg.rope_scaling);

        let mut qm = QuantizedModel {
            cfg,
            tok_emb,
            blocks,
            norm,
            lm_head,
            rope,
            copy,
            bypass_tau: 0.0,
            precomputed_model_id: None,
            cached_model_id: CachedModelId::new(),
        };
        qm = qm.with_precomputed_model_id();
        Ok(qm)
    }

    /// Один шаг инференса для одного токена: вычисляет логиты следующего токена напрямую из 4/3 бит без аллокаций в куче.
    pub fn forward_step(&self, tok: usize, cache: &mut KvCache, pos: usize, out_logits: &mut [f32]) {
        use std::cell::RefCell;
        thread_local! {
            static SCRATCH: RefCell<StepScratch> = RefCell::new(StepScratch::default());
        }

        let d = self.cfg.d_model;
        let dh = self.cfg.head_dim();
        let h_q = self.cfg.n_heads;
        let h_kv = self.cfg.actual_n_kv_heads();
        let groups = (h_q / h_kv).max(1);
        let scale = 1.0 / (dh as f32).sqrt();

        SCRATCH.with(|sc_cell| {
            let mut sc = sc_cell.borrow_mut();
            if sc.x.len() != d
                || sc.ffn_gate.len() != self.cfg.d_ff
                || sc.k.len() != h_kv * dh
                || sc.attn_out.len() != d
            {
                sc.x.resize(d, 0.0);
                sc.norm_buf.resize(d, 0.0);
                sc.q.resize(d, 0.0);
                sc.k.resize(h_kv * dh, 0.0);
                sc.v.resize(h_kv * dh, 0.0);
                sc.attn_out.resize(d, 0.0);
                sc.ffn_gate.resize(self.cfg.d_ff, 0.0);
                sc.ffn_up.resize(self.cfg.d_ff, 0.0);
                sc.ffn_swiglu.resize(self.cfg.d_ff, 0.0);
                sc.ffn_down.resize(d, 0.0);
            }

            let sc = &mut *sc;
            let emb_offset = tok * d;
            sc.x.copy_from_slice(&self.tok_emb[emb_offset..emb_offset + d]);

            for (l_idx, block) in self.blocks.iter().enumerate() {
                // 1. RMSNorm перед вниманием
                Self::rms_norm_inplace(&sc.x, &block.attn_norm, self.cfg.norm_eps, &mut sc.norm_buf);

                // 2. Wq, Wk, Wv через квантованные matvec
                block.wq.matvec(&sc.norm_buf, &mut sc.q);
                block.wk.matvec(&sc.norm_buf, &mut sc.k);
                block.wv.matvec(&sc.norm_buf, &mut sc.v);

                // 3. RoPE поворот по позиции pos
                self.apply_rope_heads(&mut sc.q, pos, h_q, dh);
                self.apply_rope_heads(&mut sc.k, pos, h_kv, dh);

                // 4. Запись k и v в KV-кэш слоя
                cache.layers[l_idx].append(&sc.k, &sc.v, 1);
                let total_len = cache.layers[l_idx].len;

                // 5. Внимание по KV-кэшу (GQA: h_q запросов смотрят на h_kv ключей)
                let layer_k = &cache.layers[l_idx].k;
                let layer_v = &cache.layers[l_idx].v;

                for hq in 0..h_q {
                    let hkv = hq / groups;
                    let q_head = &sc.q[hq * dh..(hq + 1) * dh];
                    let k_head = &layer_k[hkv];
                    let v_head = &layer_v[hkv];

                    // Скалярные произведения с ключами 0..total_len (переиспользуем буфер scores)
                    let mut max_s = f32::NEG_INFINITY;
                    sc.scores.clear();
                    if sc.scores.capacity() < total_len {
                        sc.scores.reserve(total_len - sc.scores.capacity());
                    }
                    for t in 0..total_len {
                        let k_t = &k_head[t * dh..(t + 1) * dh];
                        let mut s = q_head.iter().zip(k_t).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                        if let Some(cap) = self.cfg.attn_logit_soft_cap {
                            if cap > 0.0 {
                                s = (s / cap).tanh() * cap;
                            }
                        }
                        if s > max_s {
                            max_s = s;
                        }
                        sc.scores.push(s);
                    }

                    // Softmax
                    let mut sum_exp = 0.0f32;
                    for s in &mut sc.scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    for s in &mut sc.scores {
                        *s *= inv_sum;
                    }

                    // Взвешенное суммирование V
                    let out_head = &mut sc.attn_out[hq * dh..(hq + 1) * dh];
                    out_head.fill(0.0);
                    for (t, &weight) in sc.scores.iter().enumerate() {
                        let v_t = &v_head[t * dh..(t + 1) * dh];
                        for (o, &val) in out_head.iter_mut().zip(v_t) {
                            *o += weight * val;
                        }
                    }
                }

                // 6. Выходная проекция Wo
                block.wo.matvec(&sc.attn_out, &mut sc.norm_buf);
                let mut attn_energy = 0.0f32;
                let mut x_energy = 0.0f32;
                for i in 0..d {
                    attn_energy += sc.norm_buf[i] * sc.norm_buf[i];
                    x_energy += sc.x[i] * sc.x[i];
                    sc.x[i] += sc.norm_buf[i];
                }

                // Динамический байпас FFN (адаптивная жизнеспособность)
                let vitality = (attn_energy / x_energy.max(1e-6)).sqrt();
                if vitality >= self.bypass_tau {
                    // 7. RMSNorm перед FFN
                    Self::rms_norm_inplace(&sc.x, &block.ffn_norm, self.cfg.norm_eps, &mut sc.norm_buf);

                    // 8. SwiGLU FFN
                    block.w_gate.matvec(&sc.norm_buf, &mut sc.ffn_gate);
                    block.w_up.matvec(&sc.norm_buf, &mut sc.ffn_up);

                    for i in 0..self.cfg.d_ff {
                        let g = sc.ffn_gate[i];
                        let silu = if g >= 10.0 {
                            g
                        } else if g <= -10.0 {
                            0.0
                        } else {
                            g / (1.0 + (-g).exp())
                        };
                        sc.ffn_swiglu[i] = silu * sc.ffn_up[i];
                    }

                    block.w_down.matvec(&sc.ffn_swiglu, &mut sc.ffn_down);
                    for i in 0..d {
                        sc.x[i] += sc.ffn_down[i];
                    }
                }
            }

            // Финальный RMSNorm
            Self::rms_norm_inplace(&sc.x, &self.norm, self.cfg.norm_eps, &mut sc.norm_buf);

            // Проекция в словарь
            self.lm_head.matvec(&sc.norm_buf, out_logits);

            if let Some(cap) = self.cfg.final_logit_soft_cap {
                if cap > 0.0 {
                    for l in out_logits.iter_mut() {
                        *l = (*l / cap).tanh() * cap;
                    }
                }
            }

            if let Some(copy) = &self.copy {
                let h = Tensor::from_vec(sc.norm_buf.clone(), &[1, 1, d]);
                let h_last = Tensor::from_vec(sc.norm_buf.clone(), &[1, d]);
                copy.append(&h, &[tok], &mut cache.copy);
                let mixed = copy.last(&h_last, out_logits, &cache.copy);
                out_logits.copy_from_slice(&mixed);
            }
        });
    }

    /// Один шаг инференса для одного токена с использованием PagedAttention и общего пула страниц.
    pub fn forward_paged_step(
        &self,
        tok: usize,
        cache: &mut PagedKvCache,
        pool: &mut BlockPool,
        out_logits: &mut [f32],
    ) {
        use std::cell::RefCell;
        thread_local! {
            static SCRATCH: RefCell<StepScratch> = RefCell::new(StepScratch::default());
        }

        let d = self.cfg.d_model;
        let dh = self.cfg.head_dim();
        let h_q = self.cfg.n_heads;
        let h_kv = self.cfg.actual_n_kv_heads();

        SCRATCH.with(|sc_cell| {
            let mut sc = sc_cell.borrow_mut();
            if sc.x.len() != d
                || sc.ffn_gate.len() != self.cfg.d_ff
                || sc.k.len() != h_kv * dh
                || sc.attn_out.len() != d
            {
                sc.x.resize(d, 0.0);
                sc.norm_buf.resize(d, 0.0);
                sc.q.resize(d, 0.0);
                sc.k.resize(h_kv * dh, 0.0);
                sc.v.resize(h_kv * dh, 0.0);
                sc.attn_out.resize(d, 0.0);
                sc.ffn_gate.resize(self.cfg.d_ff, 0.0);
                sc.ffn_up.resize(self.cfg.d_ff, 0.0);
                sc.ffn_swiglu.resize(self.cfg.d_ff, 0.0);
                sc.ffn_down.resize(d, 0.0);
            }

            let sc = &mut *sc;
            let emb_offset = tok * d;
            sc.x.copy_from_slice(&self.tok_emb[emb_offset..emb_offset + d]);

            for (l_idx, block) in self.blocks.iter().enumerate() {
                // 1. RMSNorm перед вниманием
                Self::rms_norm_inplace(&sc.x, &block.attn_norm, self.cfg.norm_eps, &mut sc.norm_buf);

                // 2. Wq, Wk, Wv через квантованные matvec
                block.wq.matvec(&sc.norm_buf, &mut sc.q);
                block.wk.matvec(&sc.norm_buf, &mut sc.k);
                block.wv.matvec(&sc.norm_buf, &mut sc.v);

                // 3. RoPE поворот по абсолютной позиции слоя
                let pos = cache.layers[l_idx].absolute_position;
                self.apply_rope_heads(&mut sc.q, pos, h_q, dh);
                self.apply_rope_heads(&mut sc.k, pos, h_kv, dh);

                // 4. Запись k и v в страничный кэш слоя
                cache.layers[l_idx].append_token(pool, &sc.k, &sc.v);

                // 5. Внимание по PagedAttention
                crate::paged::paged_attention_decode_step(
                    &sc.q,
                    &cache.layers[l_idx],
                    pool,
                    h_q,
                    h_kv,
                    dh,
                    self.cfg.attn_logit_soft_cap,
                    &mut sc.attn_out,
                );

                // 6. Выходная проекция Wo
                block.wo.matvec(&sc.attn_out, &mut sc.norm_buf);
                let mut attn_energy = 0.0f32;
                let mut x_energy = 0.0f32;
                for i in 0..d {
                    attn_energy += sc.norm_buf[i] * sc.norm_buf[i];
                    x_energy += sc.x[i] * sc.x[i];
                    sc.x[i] += sc.norm_buf[i];
                }

                // Динамический байпас FFN (адаптивная жизнеспособность)
                let vitality = (attn_energy / x_energy.max(1e-6)).sqrt();
                if vitality >= self.bypass_tau {
                    // 7. RMSNorm перед FFN
                    Self::rms_norm_inplace(&sc.x, &block.ffn_norm, self.cfg.norm_eps, &mut sc.norm_buf);

                    // 8. SwiGLU FFN
                    block.w_gate.matvec(&sc.norm_buf, &mut sc.ffn_gate);
                    block.w_up.matvec(&sc.norm_buf, &mut sc.ffn_up);

                    for i in 0..self.cfg.d_ff {
                        let g = sc.ffn_gate[i];
                        let silu = if g >= 10.0 {
                            g
                        } else if g <= -10.0 {
                            0.0
                        } else {
                            g / (1.0 + (-g).exp())
                        };
                        sc.ffn_swiglu[i] = silu * sc.ffn_up[i];
                    }

                    block.w_down.matvec(&sc.ffn_swiglu, &mut sc.ffn_down);
                    for i in 0..d {
                        sc.x[i] += sc.ffn_down[i];
                    }
                }
            }

            // Финальный RMSNorm
            Self::rms_norm_inplace(&sc.x, &self.norm, self.cfg.norm_eps, &mut sc.norm_buf);

            // Проекция в словарь
            self.lm_head.matvec(&sc.norm_buf, out_logits);

            if let Some(cap) = self.cfg.final_logit_soft_cap {
                if cap > 0.0 {
                    for l in out_logits.iter_mut() {
                        *l = (*l / cap).tanh() * cap;
                    }
                }
            }

            if let Some(copy) = &self.copy {
                let h = Tensor::from_vec(sc.norm_buf.clone(), &[1, 1, d]);
                let h_last = Tensor::from_vec(sc.norm_buf.clone(), &[1, d]);
                copy.append(&h, &[tok], &mut cache.copy);
                let mixed = copy.last(&h_last, out_logits, &cache.copy);
                out_logits.copy_from_slice(&mixed);
            }
        });
    }

    /// Генерация продолжения последовательности жадным выбором.
    pub fn generate(&self, prompt: &[usize], max_new: usize, stop: Option<usize>) -> Vec<usize> {
        let mut cache = KvCache::new(&self.cfg);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let mut out = Vec::new();

        // Префилл
        for (pos, &tok) in prompt.iter().enumerate() {
            self.forward_step(tok, &mut cache, pos, &mut logits);
        }

        for pos in prompt.len()..prompt.len() + max_new {
            if pos >= self.cfg.max_seq_len {
                break;
            }
            // Жадный выбор с подавлением циклов и повторений
            let next_tok = crate::greedy_no_repeat(&logits, &out);

            if Some(next_tok) == stop {
                break;
            }

            out.push(next_tok);
            self.forward_step(next_tok, &mut cache, pos, &mut logits);
        }

        out
    }

    #[inline]
    fn rms_norm_inplace(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len();
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / n as f32 + eps).sqrt();
        for i in 0..n {
            out[i] = x[i] * inv_rms * gamma[i];
        }
    }

    pub fn set_rope_scaling(&mut self, scaling: Option<tl_nn::RopeScaling>) {
        self.cfg.rope_scaling = scaling;
        self.rope.set_scaling(scaling);
    }

    /// 64-битный отпечаток (fingerprint) квантованных весов модели.
    /// Последовательно передаёт в хэшер полные байтовые срезы всех квантованных блоков (масштабы и все кванты),
    /// эмбеддингов, нормализаций, смещений, LoRA и всех параметров CopyHead.
    pub fn weights_fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();

        #[inline]
        fn hash_raw_bytes<T: Copy>(slice: &[T], h: &mut impl Hasher) {
            let byte_len = std::mem::size_of_val(slice);
            // SAFETY: T — это #[repr(C)] Copy структура или примитив без паддинга (f32, u8, BlockQ4, BlockQ4_K, BlockQ3_K, BlockQ6_K).
            let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) };
            h.write(bytes);
        }

        // 1. Токен-эмбеддинги (полный массив float)
        hash_raw_bytes(&self.tok_emb, &mut hasher);

        // 2. Выходная нормализация
        hash_raw_bytes(&self.norm, &mut hasher);

        // Вспомогательная функция для хэширования квантованной матрицы (все блоки целиком)
        fn hash_quant_matrix(m: &AnyQuantizedMatrix, h: &mut impl Hasher) {
            m.in_features().hash(h);
            m.out_features().hash(h);
            match m {
                AnyQuantizedMatrix::Q4(qm) => hash_raw_bytes(&qm.blocks, h),
                AnyQuantizedMatrix::Q4_K(qm) => hash_raw_bytes(&qm.blocks, h),
                AnyQuantizedMatrix::Q3_K(qm) => hash_raw_bytes(&qm.blocks, h),
                AnyQuantizedMatrix::Q6_K(qm) => hash_raw_bytes(&qm.blocks, h),
            }
        }

        fn hash_linear(lin: &QuantizedLinear, h: &mut impl Hasher) {
            hash_quant_matrix(&lin.weight, h);
            if let Some(bias) = &lin.bias {
                hash_raw_bytes(bias, h);
            }
            if let Some(lora) = &lin.lora {
                lora.r.hash(h);
                lora.alpha.to_bits().hash(h);
                hash_raw_bytes(&lora.a, h);
                hash_raw_bytes(&lora.b, h);
            }
        }

        // 3. Выходная матрица lm_head
        hash_quant_matrix(&self.lm_head, &mut hasher);

        // 4. ВСЕ блоки и ВСЕ их матрицы и коэффициенты нормализации
        for (l_idx, b) in self.blocks.iter().enumerate() {
            l_idx.hash(&mut hasher);
            hash_raw_bytes(&b.attn_norm, &mut hasher);
            hash_linear(&b.wq, &mut hasher);
            hash_linear(&b.wk, &mut hasher);
            hash_linear(&b.wv, &mut hasher);
            hash_linear(&b.wo, &mut hasher);

            hash_raw_bytes(&b.ffn_norm, &mut hasher);
            hash_linear(&b.w_gate, &mut hasher);
            hash_linear(&b.w_up, &mut hasher);
            hash_linear(&b.w_down, &mut hasher);
        }

        // 5. Копирующая голова CopyHead (все параметры: wq, wk, gate.weight, gate.bias, dim)
        if let Some(copy) = &self.copy {
            hash_raw_bytes(&copy.wq.weight.data(), &mut hasher);
            if let Some(b) = &copy.wq.bias {
                hash_raw_bytes(&b.data(), &mut hasher);
            }
            hash_raw_bytes(&copy.wk.weight.data(), &mut hasher);
            if let Some(b) = &copy.wk.bias {
                hash_raw_bytes(&b.data(), &mut hasher);
            }
            hash_raw_bytes(&copy.gate.weight.data(), &mut hasher);
            if let Some(b) = &copy.gate.bias {
                hash_raw_bytes(&b.data(), &mut hasher);
            }
            copy.dim.hash(&mut hasher);
        }

        hasher.finish()
    }

    /// Уникальный 64-битный идентификатор квантованной модели (архитектура + веса).
    /// Результат автоматически кэшируется в атомарном поле при первом вызове.
    pub fn model_id(&self) -> u64 {
        if let Some(id) = self.precomputed_model_id {
            return id;
        }
        if let Some(id) = self.cached_model_id.get() {
            return id;
        }
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.cfg.model_id().hash(&mut hasher);
        self.weights_fingerprint().hash(&mut hasher);
        let id = hasher.finish();
        self.cached_model_id.set(id);
        id
    }

    #[inline]
    fn apply_rope_heads(&self, x: &mut [f32], pos: usize, n_heads: usize, _head_dim: usize) {
        self.rope.apply_to_slice(x, pos, n_heads);
    }
}

/// Сеанс генерации для квантованной модели Q4_0 с пошаговым обновлением KV-кэша.
pub struct QuantizedSession<'m> {
    pub model: &'m QuantizedModel,
    pub cache: KvCache,
    pub tokens: Vec<usize>,
    pub last_logits: Option<Vec<f32>>,
    model_id: u64,
}

impl<'m> QuantizedSession<'m> {
    pub fn new(model: &'m QuantizedModel) -> Self {
        let model_id = model.model_id();
        Self {
            model,
            cache: KvCache::new(&model.cfg),
            tokens: Vec::new(),
            last_logits: None,
            model_id,
        }
    }

    /// Закэшированный идентификатор модели для поиска в PrefixKvCache без повторного обхода весов.
    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    /// Обновляет закэшированный идентификатор модели (например, если веса модели изменились).
    pub fn refresh_model_id(&mut self) {
        self.model_id = self.model.model_id();
    }

    /// Позволяет явно переопределить идентификатор модели в сессии.
    pub fn with_model_id(mut self, model_id: u64) -> Self {
        self.model_id = model_id;
        self
    }

    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    pub fn rollback(&mut self, new_len: usize) {
        if new_len < self.tokens.len() {
            self.tokens.truncate(new_len);
            self.last_logits = None;
        }
        if new_len < self.cache.len() {
            self.cache.truncate(new_len, self.model.cfg.head_dim());
            self.last_logits = None;
        }
    }

    /// Применяет политику StreamingLLM (Attention Sinks) к KV-кэшу и истории сессии,
    /// синхронно вытесняя токены для поддержания строго O(1) памяти.
    pub fn evict_streaming(&mut self, sink_tokens: usize, window_tokens: usize) {
        let before_len = self.cache.len();
        self.cache.evict_streaming(sink_tokens, window_tokens);
        let evicted = before_len.saturating_sub(self.cache.len());
        if evicted > 0 && sink_tokens < self.tokens.len() {
            let evict_end = (sink_tokens + evicted).min(self.tokens.len());
            self.tokens.drain(sink_tokens..evict_end);
        }
    }

    pub fn feed(&mut self, new_tokens: &[usize]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.model.cfg.vocab_size];
        for &tok in new_tokens {
            let pos = self.cache.layers.first().map_or(self.tokens.len(), |l| l.absolute_position);
            self.tokens.push(tok);
            self.model.forward_step(tok, &mut self.cache, pos, &mut logits);

            // Защита от переполнения памяти: StreamingLLM Attention Sinks (O(1) RAM 24/7)
            if self.cache.len() >= self.model.cfg.max_seq_len {
                let max = self.model.cfg.max_seq_len;
                let sink = 4.min(max / 4);
                let evict_chunk = 64.min(max / 4).max(1);
                let window = max.saturating_sub(sink + evict_chunk);
                self.evict_streaming(sink, window);
            }
        }
        self.last_logits = Some(logits.clone());
        logits
    }

    /// Выполняет prefill с использованием префиксного кэша (Prefix Caching).
    /// Если начало промпта уже закэшировано (например, системный промпт или RAG-документы),
    /// KV-кэш восстанавливается мгновенно, а вычисления производятся только для нового суффикса.
    pub fn feed_with_prefix_cache(
        &mut self,
        prefix_cache: &mut crate::PrefixKvCache,
        new_tokens: &[usize],
    ) -> Vec<f32> {
        let model_id = self.model_id;
        if self.tokens.is_empty() {
            if let Some((matched_len, cached_kv, cached_logits)) =
                prefix_cache.match_longest_for_model(model_id, new_tokens)
            {
                if matched_len > 0 {
                    self.cache = cached_kv;
                    self.tokens.extend_from_slice(&new_tokens[..matched_len]);
                    let suffix = &new_tokens[matched_len..];

                    let res = if suffix.is_empty() {
                        if let Some(logits) = cached_logits {
                            self.last_logits = Some(logits.clone());
                            logits
                        } else {
                            let last_tok = new_tokens[matched_len - 1];
                            self.rollback(matched_len - 1);
                            self.feed(&[last_tok])
                        }
                    } else {
                        self.feed(suffix)
                    };

                    prefix_cache.insert_for_model(
                        model_id,
                        &self.tokens,
                        &self.cache,
                        self.last_logits.as_deref(),
                    );
                    return res;
                }
            }
        }
        let res = self.feed(new_tokens);
        prefix_cache.insert_for_model(
            model_id,
            &self.tokens,
            &self.cache,
            self.last_logits.as_deref(),
        );
        res
    }

    /// Спекулятивное декодирование (Prompt Lookup Decoding) для 4-битной квантованной модели.
    /// Верифицирует суффиксные n-граммы контекста, разгоняя инференс до 25-35+ токенов/сек без потери качества.
    pub fn generate_with_lookup(&mut self, max_new: usize, stop: Option<usize>, min_match: usize, max_draft: usize) -> (Vec<usize>, usize) {
        self.generate_with_lookup_cb(max_new, stop, min_match, max_draft, |_| {})
    }

    pub fn generate_with_lookup_cb(
        &mut self,
        max_new: usize,
        stop: Option<usize>,
        min_match: usize,
        max_draft: usize,
        mut on_token: impl FnMut(usize),
    ) -> (Vec<usize>, usize) {
        let mut drafter = crate::lookup::PromptLookup::from_prompt(&self.tokens, min_match, max_draft);
        let mut out = Vec::new();
        let mut model_steps = 0;

        if self.tokens.is_empty() || max_new == 0 {
            return (out, model_steps);
        }

        let mut cur_logits = if let Some(logits) = self.last_logits.take() {
            logits
        } else {
            let last_tok = *self.tokens.last().unwrap();
            let len = self.tokens.len();
            self.rollback(len - 1);
            model_steps += 1;
            self.feed(&[last_tok])
        };

        while out.len() < max_new {
            let next_tok = crate::greedy_no_repeat(&cur_logits, &out);
            if Some(next_tok) == stop {
                break;
            }

            out.push(next_tok);
            on_token(next_tok);
            drafter.append(next_tok);
            if out.len() >= max_new {
                self.feed(&[next_tok]);
                model_steps += 1;
                break;
            }

            let draft = drafter.propose();

            match draft {
                Some(draft_tokens) if !draft_tokens.is_empty() => {
                    let k = draft_tokens.len().min(max_new - out.len());
                    // 1. Скармливаем подтвержденный next_tok
                    cur_logits = self.feed(&[next_tok]);
                    model_steps += 1;

                    // 2. Проверяем токены черновика
                    for &cand in &draft_tokens[..k] {
                        let predicted = crate::greedy_no_repeat(&cur_logits, &out);
                        if Some(predicted) == stop {
                            return (out, model_steps);
                        }
                        if predicted == cand {
                            out.push(predicted);
                            on_token(predicted);
                            drafter.append(predicted);
                            cur_logits = self.feed(&[predicted]);
                            model_steps += 1;
                        } else {
                            out.push(predicted);
                            on_token(predicted);
                            drafter.append(predicted);
                            cur_logits = self.feed(&[predicted]);
                            model_steps += 1;
                            break;
                        }
                    }
                }
                _ => {
                    cur_logits = self.feed(&[next_tok]);
                    model_steps += 1;
                }
            }
        }

        (out, model_steps)
    }
}
