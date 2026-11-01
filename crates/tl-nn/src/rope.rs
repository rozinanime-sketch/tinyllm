//! Rotary Position Embedding (RoPE), как в Llama, с поддержкой динамического масштабирования контекста (YaRN и Linear).
//!
//! Вместо того чтобы прибавлять к токену вектор позиции, RoPE поворачивает
//! векторы запросов и ключей на угол, зависящий от позиции. Тогда скалярное
//! произведение q·k зависит только от расстояния между токенами, а не от их
//! абсолютных позиций.
//!
//! Вектор длины D делится на половины [x1, x2]; i-я пара (x1[i], x2[i])
//! поворачивается на угол pos · base^(-2i/D):
//!     out = x · cos + rotate_half(x) · sin,  где rotate_half([x1, x2]) = [-x2, x1].
//! Считается одной операцией [`Tensor::rope`] (раньше — умножением на матрицу поворота [D, D]).

use tl_tensor::Tensor;

/// Метод масштабирования позиционных частот RoPE для расширения контекста.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RopeScaling {
    /// Линейное растяжение позиций: freq' = freq / factor.
    Linear { factor: f32 },
    /// YaRN (Yet another RoPE extensioN): гладкая частотная интерполяция с сохранением
    /// высокого разрешения для ближних токенов и температурным масштабированием mscale.
    Yarn {
        factor: f32,
        original_max_seq_len: usize,
        beta_fast: f32,
        beta_slow: f32,
        mscale: f32,
    },
}

impl RopeScaling {
    /// Линейное масштабирование с заданным коэффициентом растяжения.
    pub fn linear(factor: f32) -> Self {
        assert!(factor > 0.0, "RoPE linear scaling factor must be positive");
        RopeScaling::Linear { factor }
    }

    /// YaRN масштабирование со стандартными параметрами (beta_fast=32, beta_slow=1).
    pub fn yarn(factor: f32, original_max_seq_len: usize) -> Self {
        assert!(factor > 0.0, "RoPE YaRN factor must be positive");
        assert!(original_max_seq_len > 0, "RoPE YaRN original_max_seq_len must be positive");
        let mscale = if factor > 1.0 {
            0.1 * factor.ln() + 1.0
        } else {
            1.0
        };
        RopeScaling::Yarn {
            factor,
            original_max_seq_len,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale,
        }
    }

    /// YaRN масштабирование с явными параметрами частотных границ и mscale.
    pub fn yarn_with_params(
        factor: f32,
        original_max_seq_len: usize,
        beta_fast: f32,
        beta_slow: f32,
        mscale: f32,
    ) -> Self {
        RopeScaling::Yarn {
            factor,
            original_max_seq_len,
            beta_fast,
            beta_slow,
            mscale,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    pub head_dim: usize,
    pub base: f32,
    pub scaling: Option<RopeScaling>,
    /// Таблица предрассчитанных тригонометрических коэффициентов (LUT cos/sin).
    lut: Vec<(f32, f32)>,
    max_cached_pos: usize,
}

impl Rope {
    fn build_lut(head_dim: usize, base: f32, scaling: Option<RopeScaling>, max_pos: usize) -> Vec<(f32, f32)> {
        let (d, h) = (head_dim, head_dim / 2);
        let mut lut = Vec::with_capacity(max_pos * h);
        for pos in 0..max_pos {
            for j in 0..h {
                let i = (j % h) as f32;
                let freq = base.powf(-2.0 * i / d as f32);
                let (eff_freq, mscale) = match scaling {
                    None => (freq, 1.0),
                    Some(RopeScaling::Linear { factor }) => (freq / factor, 1.0),
                    Some(RopeScaling::Yarn {
                        factor,
                        original_max_seq_len,
                        beta_fast,
                        beta_slow,
                        mscale,
                    }) => {
                        let r = (original_max_seq_len as f32) * freq / (2.0 * std::f32::consts::PI);
                        let gamma = if r >= beta_fast {
                            1.0
                        } else if r <= beta_slow {
                            0.0
                        } else {
                            (r - beta_slow) / (beta_fast - beta_slow)
                        };
                        ((1.0 - gamma) * (freq / factor) + gamma * freq, mscale)
                    }
                };
                let angle = pos as f32 * eff_freq;
                lut.push((mscale * angle.cos(), mscale * angle.sin()));
            }
        }
        lut
    }

    pub fn new(head_dim: usize, base: f32) -> Rope {
        assert!(head_dim.is_multiple_of(2), "RoPE needs an even head dimension, got {head_dim}");
        let max_cached_pos = 2048;
        let lut = Self::build_lut(head_dim, base, None, max_cached_pos);
        Rope {
            head_dim,
            base,
            scaling: None,
            lut,
            max_cached_pos,
        }
    }

    pub fn with_scaling(head_dim: usize, base: f32, scaling: RopeScaling) -> Rope {
        assert!(head_dim.is_multiple_of(2), "RoPE needs an even head dimension, got {head_dim}");
        let max_cached_pos = 2048;
        let lut = Self::build_lut(head_dim, base, Some(scaling), max_cached_pos);
        Rope {
            head_dim,
            base,
            scaling: Some(scaling),
            lut,
            max_cached_pos,
        }
    }

    pub fn set_scaling(&mut self, scaling: Option<RopeScaling>) {
        self.scaling = scaling;
        self.lut = Self::build_lut(self.head_dim, self.base, self.scaling, self.max_cached_pos);
    }

    /// Вычисляет эффективную частоту и температурный множитель mscale для j-го измерения (0..head_dim/2).
    pub fn freq_and_mscale(&self, j: usize) -> (f32, f32) {
        let (d, h) = (self.head_dim, self.head_dim / 2);
        let i = (j % h) as f32;
        let freq = self.base.powf(-2.0 * i / d as f32);
        match self.scaling {
            None => (freq, 1.0),
            Some(RopeScaling::Linear { factor }) => (freq / factor, 1.0),
            Some(RopeScaling::Yarn {
                factor,
                original_max_seq_len,
                beta_fast,
                beta_slow,
                mscale,
            }) => {
                let r = (original_max_seq_len as f32) * freq / (2.0 * std::f32::consts::PI);
                let gamma = if r >= beta_fast {
                    1.0
                } else if r <= beta_slow {
                    0.0
                } else {
                    (r - beta_slow) / (beta_fast - beta_slow)
                };
                let eff_freq = (1.0 - gamma) * (freq / factor) + gamma * freq;
                (eff_freq, mscale)
            }
        }
    }

    /// cos и sin углов позиции `pos` (D чисел каждый) — дописываются в `cos`, `sin`.
    fn push_angles(&self, pos: usize, cos: &mut Vec<f32>, sin: &mut Vec<f32>) {
        let (d, h) = (self.head_dim, self.head_dim / 2);
        // обе половины вектора используют одни и те же частоты
        for j in 0..d {
            let (freq, mscale) = self.freq_and_mscale(j % h);
            let angle = pos as f32 * freq;
            cos.push(mscale * angle.cos());
            sin.push(mscale * angle.sin());
        }
    }

    /// Поворачивает срез `x` формы `[n_heads, head_dim]` in-place для одной позиции `pos`.
    /// Использует предварительно рассчитанную таблицу LUT для исключения вызовов sin/cos в цикле.
    pub fn apply_to_slice(&self, x: &mut [f32], pos: usize, n_heads: usize) {
        let (d, h) = (self.head_dim, self.head_dim / 2);
        assert_eq!(
            x.len(),
            n_heads * d,
            "RoPE apply_to_slice: length mismatch (got {}, expected {})",
            x.len(),
            n_heads * d
        );
        if pos < self.max_cached_pos {
            let offset = pos * h;
            for j in 0..h {
                let (c, s) = self.lut[offset + j];
                for head in 0..n_heads {
                    let off = head * d;
                    let v0 = x[off + j];
                    let v1 = x[off + j + h];
                    x[off + j] = v0 * c - v1 * s;
                    x[off + j + h] = v0 * s + v1 * c;
                }
            }
        } else {
            for j in 0..h {
                let (freq, mscale) = self.freq_and_mscale(j);
                let angle = pos as f32 * freq;
                let c = mscale * angle.cos();
                let s = mscale * angle.sin();
                for head in 0..n_heads {
                    let off = head * d;
                    let v0 = x[off + j];
                    let v1 = x[off + j + h];
                    x[off + j] = v0 * c - v1 * s;
                    x[off + j + h] = v0 * s + v1 * c;
                }
            }
        }
    }

    /// Таблицы cos и sin формы [T, D] для позиций start..start+T.
    pub fn tables(&self, start: usize, t: usize) -> (Tensor, Tensor) {
        let d = self.head_dim;
        let mut cos = Vec::with_capacity(t * d);
        let mut sin = Vec::with_capacity(t * d);
        for pos in start..start + t {
            self.push_angles(pos, &mut cos, &mut sin);
        }
        (Tensor::from_vec(cos, &[t, d]), Tensor::from_vec(sin, &[t, d]))
    }

    /// `x` [B, T, H, D] (выход проекции, разрезанный на головы) -> повёрнутый [B, H, T, D],
    /// позиции 0..T: перестановка голов и поворот одной операцией ([`Tensor::rope_heads`]).
    pub fn apply_heads(&self, x: &Tensor) -> Tensor {
        assert!(x.ndim() == 4 && x.shape()[3] == self.head_dim, "RoPE apply_heads: bad input shape {:?}", x.shape());
        let (cos, sin) = self.tables(0, x.shape()[1]);
        x.rope_heads(&cos, &sin)
    }

    /// Поворачивает `x` формы [B, H, 1, D], где у каждой строки пачки своя позиция
    /// `positions[b]` (генерация пачкой: последовательности разной длины).
    pub fn apply_at(&self, x: &Tensor, positions: &[usize]) -> Tensor {
        let s = x.shape();
        assert!(s.len() == 4 && s[2] == 1 && s[3] == self.head_dim, "RoPE apply_at: bad input shape {s:?}");
        assert_eq!(s[0], positions.len(), "RoPE apply_at: one position per batch row");
        let (h, d) = (s[1], self.head_dim);
        let mut cos = Vec::with_capacity(x.numel());
        let mut sin = Vec::with_capacity(x.numel());
        for &pos in positions {
            let (mut c, mut sn) = (Vec::with_capacity(d), Vec::with_capacity(d));
            self.push_angles(pos, &mut c, &mut sn);
            for _ in 0..h {
                cos.extend_from_slice(&c);
                sin.extend_from_slice(&sn);
            }
        }
        let (cos, sin) = (Tensor::from_vec(cos, s), Tensor::from_vec(sin, s));
        x.rope(&cos, &sin)
    }

    /// Поворачивает `x` формы [.., T, D]; первая позиция по оси T имеет номер `start`.
    pub fn apply(&self, x: &Tensor, start: usize) -> Tensor {
        let nd = x.ndim();
        assert!(nd >= 2 && x.shape()[nd - 1] == self.head_dim, "RoPE: bad input shape {:?}", x.shape());
        let (cos, sin) = self.tables(start, x.shape()[nd - 2]);
        x.rope(&cos, &sin)
    }
}
