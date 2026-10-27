//! Перебор параметров ядра gemm (плитка на поток TM×TN, шаг BK, чтение по 4)
//! на размерах шага модели small. Шейдер компилируется glslc при запуске.
//! Запуск: cargo run --release -p tl-gpu --example sweep_gemm

use std::process::Command;
use std::time::Instant;

use tl_gpu::Gpu;

fn compile(defines: &[String]) -> Vec<u8> {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/gemm.comp");
    let spv = std::env::temp_dir().join("tl-gpu-sweep.spv");
    let ok = Command::new("glslc").args(["-O", "--target-env=vulkan1.1"]).args(defines).arg("-o").arg(&spv).arg(src).status();
    assert!(ok.is_ok_and(|s| s.success()), "glslc failed: {defines:?}");
    std::fs::read(spv).unwrap()
}

fn main() {
    let gpu = Gpu::new().expect("no GPU");
    let t = 2048;
    let shapes = [
        ("qkv", 1, t, 256, 768, false, true),
        ("ffn↓", 1, t, 704, 256, false, true),
        ("логиты", 1, t, 256, 4096, false, true),
        ("град.лог", 1, 4096, t, 256, true, false),
        ("QKᵀ", 16, 512, 64, 512, false, true),
    ];
    let bufs: Vec<_> = (0..3).map(|_| gpu.alloc(t * 4096)).collect();
    let warm = gpu.kernel(&compile(&[]), 3, 7).unwrap();
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < 1.0 {
        let mut b = gpu.batch();
        b.run(&warm, &[&bufs[0], &bufs[1], &bufs[2]], &[512, 256, 512, 2, 0, 0, 0], [8, 8, 1]);
        b.submit();
    }
    print!("{:<16}", "TM TN BK v4");
    for s in &shapes {
        print!("{:>10}", s.0);
    }
    println!("   GF/s в сумме");
    for (tm, tn, bk) in [(4, 4, 16), (8, 8, 8), (8, 8, 16), (8, 8, 32), (8, 4, 16), (4, 8, 16)] {
        for v4 in [false, true] {
            let mut defs = vec![format!("-DTM={tm}"), format!("-DTN={tn}"), format!("-DBK={bk}")];
            if v4 {
                defs.push("-DVEC4".into());
            }
            // VEC4: каждый поток грузит целые четвёрки — BK·BM должно делиться на 1024
            if v4 && (bk * 16 * tm % 1024 != 0 || bk * 16 * tn % 1024 != 0) {
                continue;
            }
            let k = gpu.kernel(&compile(&defs), 3, 7).unwrap();
            print!("{:<16}", format!("{tm} {tn} {bk} {}", if v4 { "+" } else { "" }));
            let (mut flops, mut secs) = (0.0, 0.0);
            for &(_, batch, m, kk, n, at, bt) in &shapes {
                let flags = at as u32 | (bt as u32) << 1;
                let push = [m as u32, kk as u32, n as u32, flags, (m * kk) as u32, (kk * n) as u32, (m * n) as u32];
                let groups = [n.div_ceil(16 * tn) as u32, m.div_ceil(16 * tm) as u32, batch as u32];
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let mut b = gpu.batch();
                    for _ in 0..20 {
                        b.run(&k, &[&bufs[0], &bufs[1], &bufs[2]], &push, groups);
                    }
                    best = best.min(b.submit() / 20.0);
                }
                print!("{:>10.3}", best * 1e3);
                flops += 2.0 * (batch * m * kk * n) as f64;
                secs += best;
            }
            println!("   {:.0}", flops / secs * 1e-9);
        }
    }
}
