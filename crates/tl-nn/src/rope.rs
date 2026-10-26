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

use tl_tensor::Tensor;

pub struct Rope {
    pub head_dim: usize,
    pub base: f32,
    /// Матрица [D, D], для которой x · rot = rotate_half(x). Так поворот
    /// получается из уже имеющегося matmul без отдельной операции.
    rot: Tensor,
}

impl Rope {
    pub fn new(head_dim: usize, base: f32) -> Rope {
        assert!(head_dim % 2 == 0, "RoPE needs an even head dimension, got {head_dim}");
        let h = head_dim / 2;
        let mut rot = vec![0.0f32; head_dim * head_dim];
        for j in 0..h {
            rot[(j + h) * head_dim + j] = -1.0; // out[j]     = -x[j + h]
            rot[j * head_dim + j + h] = 1.0; //    out[j + h] =  x[j]
        }
        Rope { head_dim, base, rot: Tensor::from_vec(rot, &[head_dim, head_dim]) }
    }

    /// Таблицы cos и sin формы [T, D] для позиций start..start+T.
    pub fn tables(&self, start: usize, t: usize) -> (Tensor, Tensor) {
        let (d, h) = (self.head_dim, self.head_dim / 2);
        let mut cos = Vec::with_capacity(t * d);
        let mut sin = Vec::with_capacity(t * d);
        for pos in start..start + t {
            // обе половины вектора используют одни и те же частоты
            for j in 0..d {
                let freq = self.base.powf(-2.0 * (j % h) as f32 / d as f32);
                let angle = pos as f32 * freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        (Tensor::from_vec(cos, &[t, d]), Tensor::from_vec(sin, &[t, d]))
    }

    /// Поворачивает `x` формы [.., T, D]; первая позиция по оси T имеет номер `start`.
    pub fn apply(&self, x: &Tensor, start: usize) -> Tensor {
        let nd = x.ndim();
        assert!(nd >= 2 && x.shape()[nd - 1] == self.head_dim, "RoPE: bad input shape {:?}", x.shape());
        let (cos, sin) = self.tables(start, x.shape()[nd - 2]);
        &(x * &cos) + &(&x.matmul(&self.rot) * &sin)
    }
}
