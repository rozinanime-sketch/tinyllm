//! Rotary Position Embedding (RoPE), как в Llama.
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

pub struct Rope {
    pub head_dim: usize,
    pub base: f32,
}

impl Rope {
    pub fn new(head_dim: usize, base: f32) -> Rope {
        assert!(head_dim.is_multiple_of(2), "RoPE needs an even head dimension, got {head_dim}");
        Rope { head_dim, base }
    }

    /// cos и sin углов позиции `pos` (D чисел каждый) — дописываются в `cos`, `sin`.
    fn push_angles(&self, pos: usize, cos: &mut Vec<f32>, sin: &mut Vec<f32>) {
        let (d, h) = (self.head_dim, self.head_dim / 2);
        // обе половины вектора используют одни и те же частоты
        for j in 0..d {
            let freq = self.base.powf(-2.0 * (j % h) as f32 / d as f32);
            let angle = pos as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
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
