//! tl-nn: слои нейросети и оптимизатор поверх tl-tensor.
//!
//! ```
//! use tl_nn::{AdamW, AdamWConfig, Linear, Module};
//! use tl_tensor::{Rng, Tensor};
//!
//! let mut rng = Rng::new(0);
//! let layer = Linear::new(3, 2, &mut rng);
//! let mut opt = AdamW::new(layer.parameters(), AdamWConfig::default());
//!
//! let x = Tensor::ones(&[4, 3]);
//! let loss = layer.forward(&x).powf(2.0).mean();
//! opt.zero_grad();
//! loss.backward();
//! opt.step();
//! ```

mod layers;
mod optim;
mod rope;

pub use layers::{Embedding, LayerNorm, Linear, Module, RMSNorm, SwiGLU};
pub use optim::{clip_grad_norm, cosine_lr, AdamW, AdamWConfig};
pub use rope::{Rope, RopeScaling};
