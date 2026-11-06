//! Слои: Linear, LayerNorm, Embedding. Все собраны из операций tl-tensor,
//! поэтому обратный проход получается автоматически.

use tl_tensor::{Rng, Tensor};

/// Стандартное отклонение начальных весов, как в GPT-2.
const INIT_STD: f32 = 0.02;

/// Всё, у чего есть обучаемые параметры.
///
/// `forward` в трейт не входит: Linear принимает тензор, а Embedding — индексы токенов.
pub trait Module {
    fn parameters(&self) -> Vec<Tensor>;

    /// Общее число обучаемых чисел.
    fn num_params(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }
}

// ---------------------------------------------------------------------------
// Linear
// ---------------------------------------------------------------------------

/// Полносвязный слой: y = x · W + b. Веса хранятся как [in, out].
#[derive(Clone, Debug)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Слой со смещением и весами N(0, 0.02²).
    pub fn new(input: usize, output: usize, rng: &mut Rng) -> Linear {
        Linear::with_init(input, output, true, INIT_STD, rng)
    }

    /// Полный контроль: есть ли смещение и какой разброс у начальных весов.
    pub fn with_init(input: usize, output: usize, bias: bool, std: f32, rng: &mut Rng) -> Linear {
        Linear {
            weight: Tensor::randn(&[input, output], std, rng).into_param(),
            bias: bias.then(|| Tensor::zeros(&[output]).into_param()),
        }
    }

    /// Вход [.., in] -> выход [.., out].
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let y = x.matmul(&self.weight);
        match &self.bias {
            Some(b) => &y + b,
            None => y,
        }
    }
}

impl Module for Linear {
    fn parameters(&self) -> Vec<Tensor> {
        let mut ps = vec![self.weight.clone()];
        ps.extend(self.bias.clone());
        ps
    }
}

// ---------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------

/// Нормализация по последнему измерению: (x - mean) / sqrt(var + eps) * gamma + beta.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub gamma: Tensor,
    pub beta: Tensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(dim: usize) -> LayerNorm {
        LayerNorm {
            gamma: Tensor::ones(&[dim]).into_param(),
            beta: Tensor::zeros(&[dim]).into_param(),
            eps: 1e-5,
        }
    }

    /// Вход и выход [.., dim].
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let mean = x.mean_last();
        let centered = x - &mean;
        let var = (&centered * &centered).mean_last();
        let inv_std = var.add_scalar(self.eps).powf(-0.5);
        &(&(&centered * &inv_std) * &self.gamma) + &self.beta
    }
}

impl Module for LayerNorm {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

/// Нормализация как в Llama: x / sqrt(mean(x²) + eps) * gamma.
/// В отличие от LayerNorm, не вычитает среднее и не имеет beta.
#[derive(Clone, Debug)]
pub struct RMSNorm {
    pub gamma: Tensor,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f32) -> RMSNorm {
        RMSNorm { gamma: Tensor::ones(&[dim]).into_param(), eps }
    }

    /// Вход и выход [.., dim]. Одна операция ([`Tensor::rms_norm`]) вместо шести.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.rms_norm(&self.gamma, self.eps)
    }
}

impl Module for RMSNorm {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.gamma.clone()]
    }
}

// ---------------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------------

/// MLP-блок Llama: w2( silu(x·w1) ⊙ (x·w3) ). Без смещений.
///
/// «Ворота» x·w3 решают, какая часть активации silu(x·w1) проходит дальше.
#[derive(Clone, Debug)]
pub struct SwiGLU {
    pub w1: Linear,
    pub w3: Linear,
    pub w2: Linear,
}

impl SwiGLU {
    /// `out_std` — разброс начальных весов выходной проекции w2
    /// (в глубоких сетях её уменьшают, чтобы residual-поток не разрастался).
    pub fn new(dim: usize, hidden: usize, out_std: f32, rng: &mut Rng) -> SwiGLU {
        SwiGLU {
            w1: Linear::with_init(dim, hidden, false, INIT_STD, rng),
            w3: Linear::with_init(dim, hidden, false, INIT_STD, rng),
            w2: Linear::with_init(hidden, dim, false, out_std, rng),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        // silu(x·w1) ⊙ (x·w3) одной операцией: silu не хранится отдельно для обратного прохода
        self.w2.forward(&self.w1.forward(x).silu_mul(&self.w3.forward(x)))
    }
}

impl Module for SwiGLU {
    fn parameters(&self) -> Vec<Tensor> {
        [&self.w1, &self.w3, &self.w2].iter().flat_map(|l| l.parameters()).collect()
    }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

/// Таблица векторов: id токена -> строка весов [dim].
#[derive(Clone, Debug)]
pub struct Embedding {
    pub weight: Tensor,
}

impl Embedding {
    pub fn new(vocab: usize, dim: usize, rng: &mut Rng) -> Embedding {
        Embedding {
            weight: Tensor::randn(&[vocab, dim], INIT_STD, rng).into_param(),
        }
    }

    /// `ids` длины N -> [N, dim]. Нужную форму (например, [B, T, dim]) задаёт вызывающий через reshape.
    pub fn forward(&self, ids: &[usize]) -> Tensor {
        self.weight.embedding(ids)
    }
}

impl Module for Embedding {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
}
