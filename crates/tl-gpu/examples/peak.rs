//! Потолок видеокарты по умножениям-сложениям: с чем сравнивать ядро gemm.
//! Шейдер компилируется системным glslc при запуске примера.
//! Запуск: cargo run --release -p tl-gpu --example peak

use std::process::Command;

fn main() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/shaders");
    let spv = std::env::temp_dir().join("tl-gpu-peak.spv");
    let ok = Command::new("glslc").args(["-O", "--target-env=vulkan1.1", "-o"]).arg(&spv).arg(dir.join("peak.comp")).status();
    assert!(ok.is_ok_and(|s| s.success()), "glslc failed");
    let gpu = tl_gpu::Gpu::new().expect("no GPU");
    let kernel = gpu.kernel(&std::fs::read(&spv).unwrap(), 1, 1).unwrap();
    let (groups, iters) = (4096u32, 4096u32);
    let out = gpu.alloc(groups as usize * 256);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut b = gpu.batch();
        b.run(&kernel, &[&out], &[iters], [groups, 1, 1]);
        best = best.min(b.submit());
    }
    let flops = 2.0 * 8.0 * iters as f64 * groups as f64 * 256.0;
    println!("{}: {:.0} GFLOPS ({:.1} мс)", gpu.name(), flops / best * 1e-9, best * 1e3);
}
