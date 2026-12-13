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
pub mod pool;
mod profile;
pub mod quant;
mod rng;
mod shape;
mod strassen;
mod tensor;

pub use gemm::{gemm, num_threads};
pub use pool::ThreadPool;
pub use profile::profile_report;
pub use quant::{
    dequantize_q3_k, dequantize_q4, dequantize_q4_k, dequantize_q6_k, dequantize_q8, quantize_q3_k, quantize_q4,
    quantize_q4_k, quantize_q6_k, quantize_q8, vec_dot_q3_k, vec_dot_q4, vec_dot_q4_q8, vec_dot_q4_k, vec_dot_q6_k, vec_dot_q8,
    BlockQ3_K, BlockQ4, BlockQ4_K, BlockQ6_K, BlockQ8, QuantizedMatrixQ3_K, QuantizedMatrixQ4, QuantizedMatrixQ4_K,
    QuantizedMatrixQ6_K, QuantizedMatrixQ8, Q4_BLOCK_SIZE, Q8_BLOCK_SIZE, QK_K,
};
pub use rng::Rng;
pub use shape::{broadcast_shape, numel};
pub use strassen::gemm_strassen;
pub use tensor::{graph_memory, no_grad, Tensor};
