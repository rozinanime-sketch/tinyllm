//! Компилирует шейдеры из `shaders/*.comp` в SPIR-V системным `glslc` (пакет shaderc),
//! а ядра CUDA (`cuda/kernels.cu`) — в PTX `nvcc`, если он есть (иначе бэкенда CUDA нет).
//! В готовую программу попадают только байты SPIR-V и текст PTX; сами компиляторы при работе
//! не нужны (PTX под конкретную видеокарту доводит драйвер).

use std::path::{Path, PathBuf};
use std::process::Command;

/// Дополнительные сборки одного шейдера с другими параметрами: (имя .spv, исходник, -D…).
const VARIANTS: &[(&str, &str, &[&str])] = &[
    ("gemm128", "gemm.comp", &["-DTM=8", "-DTN=8"]),
    ("gemm128v4", "gemm.comp", &["-DTM=8", "-DTN=8", "-DVEC4"]),
    ("gemm128h", "gemm.comp", &["-DTM=8", "-DTN=8", "-DVEC4", "-DHALF", "-DBK=32"]),
    // узкие плитки fp16 для внимания: у результата одно измерение — 64 (размер головы),
    // плитка 128×128 считала бы половину впустую
    ("gemm128x64h", "gemm.comp", &["-DTM=8", "-DTN=4", "-DVEC4", "-DHALF", "-DBK=32"]),
    ("gemm64x128h", "gemm.comp", &["-DTM=4", "-DTN=8", "-DVEC4", "-DHALF", "-DBK=32"]),
];

fn compile(src: &Path, spv: &Path, defines: &[&str]) {
    let status = Command::new("glslc")
        .args(["-O", "--target-env=vulkan1.1"])
        .args(defines)
        .arg("-o")
        .arg(spv)
        .arg(src)
        .status()
        .unwrap_or_else(|e| panic!("glslc not found ({e}): install shaderc to build tl-gpu"));
    assert!(status.success(), "glslc failed on {}", src.display());
}

/// `nvcc`: из `NVCC`, `PATH`, `/opt/cuda` (Arch) или `/usr/local/cuda` (Ubuntu, Kaggle).
fn nvcc() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("NVCC") {
        return Some(p.into());
    }
    let found = |p: &Path| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    ["nvcc", "/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"].iter().map(PathBuf::from).find(|p| found(p))
}

/// PTX для compute_60 (Pascal: P100) и новее — драйвер доводит его под свою видеокарту.
/// CUDA 13 убрала карты старше Turing: тогда compute_75 (GTX 1650, T4 и новее).
fn compile_cuda(out: &Path) {
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-env-changed=NVCC");
    let ptx = out.join("kernels.ptx");
    let Some(nvcc) = nvcc() else {
        std::fs::write(&ptx, "").unwrap();
        return;
    };
    let built = ["compute_60", "compute_75"].iter().any(|arch| {
        Command::new(&nvcc)
            .args(["-ptx", "-O3", &format!("-arch={arch}"), "-o"])
            .arg(&ptx)
            .arg("cuda/kernels.cu")
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap_or_else(|e| panic!("{}: {e}", nvcc.display()))
            .success()
    });
    if !built {
        // ещё раз, с выводом ошибок компилятора
        Command::new(&nvcc).args(["-ptx", "-arch=compute_75", "-o"]).arg(&ptx).arg("cuda/kernels.cu").status().ok();
        panic!("nvcc failed on cuda/kernels.cu");
    }
}

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    compile_cuda(&out);
    println!("cargo:rerun-if-changed=shaders");
    for entry in std::fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "comp") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        compile(&path, &out.join(path.file_stem().unwrap()).with_extension("spv"), &[]);
    }
    for (name, src, defines) in VARIANTS {
        compile(&Path::new("shaders").join(src), &out.join(name).with_extension("spv"), defines);
    }
}
