//! tl-tensor: тензоры и автоград на чистом Rust, без внешних зависимостей.
//!
//! ```
//! use tl_tensor::Tensor;
//! let x = Tensor::param(vec![2.0, 3.0], &[2]);
//! let y = (&x * &x).sum(); // y = x0² + x1²
//! y.backward();
//! assert_eq!(x.grad().unwrap(), vec![4.0, 6.0]);
//! ```

mod gemm;
pub mod gpu;
mod ops;
pub use ops::IGNORE;
mod par;
mod profile;
pub mod quant;
mod rng;
mod shape;
mod tensor;

pub use gemm::{gemm, num_threads};
pub use profile::profile_report;
pub use quant::{dequantize_q8, quantize_q8, vec_dot_q8, BlockQ8, QuantizedMatrixQ8, Q8_BLOCK_SIZE};
pub use rng::Rng;
pub use shape::{broadcast_shape, numel};
pub use tensor::{graph_memory, no_grad, Tensor};
