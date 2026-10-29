//! Компилирует шейдеры из `shaders/*.comp` в SPIR-V системным `glslc` (пакет shaderc),
//! а ядра CUDA (`cuda/kernels.cu`) — `nvcc` в fatbin, если он есть (иначе бэкенда CUDA нет).
//! В готовую программу попадают только байты SPIR-V и fatbin; сами компиляторы при работе
//! не нужны.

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

/// Машинный код под эти поколения (`TL_CUDA_ARCHS`, через запятую): 75 — Turing (GTX 1650, T4),
/// 120 — Blackwell (RTX Pro 6000). Его драйвер берёт как есть, без компиляции: PTX от `nvcc`
/// новее драйвера тот не принимает («Unsupported .version»). Те, что этот `nvcc` не знает, пропускаются.
const CUDA_ARCHS: &str = "75,120";

/// fatbin: машинный код под [`CUDA_ARCHS`] и PTX compute_75 для остальных карт (его доводит
/// драйвер). Не ниже 75: умножению нужны тензорные ядра (WMMA, sm_70+), а CUDA 13 и не умеет
/// старше Turing.
fn compile_cuda(out: &Path) {
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=TL_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=NVCC_PREPEND_FLAGS");
    let fatbin = out.join("kernels.fatbin");
    let Some(nvcc) = nvcc() else {
        std::fs::write(&fatbin, "").unwrap();
        return;
    };
    let known = Command::new(&nvcc).arg("--list-gpu-code").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let archs = std::env::var("TL_CUDA_ARCHS").unwrap_or_else(|_| CUDA_ARCHS.to_string());
    let mut args: Vec<String> = vec!["-fatbin".into(), "-O3".into()];

    // Локальные заголовки ядра (включая <nv/target> для полной совместимости с CUDA 13)
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let inc = PathBuf::from(manifest).join("cuda").join("include");
        if inc.exists() {
            args.push(format!("-I{}", inc.display()));
        }
    }
    args.push("-Icuda/include".into());

    // Поддержка NVCC_PREPEND_FLAGS (пути к CCCL / nv/target для CUDA 13)
    if let Ok(flags) = std::env::var("NVCC_PREPEND_FLAGS") {
        for flag in flags.split_whitespace() {
            args.push(flag.to_string());
        }
    }

    // Автопоиск include/cccl рядом с nvcc (CUDA 13 pip пакеты nvidia)
    if let Some(parent) = nvcc.parent().and_then(|p| p.parent()) {
        let cccl = parent.join("include").join("cccl");
        if cccl.exists() && !args.iter().any(|a| a.contains("cccl")) {
            args.push(format!("-I{}", cccl.display()));
        }
        let inc = parent.join("include");
        if inc.exists() && !args.iter().any(|a| a == &format!("-I{}", inc.display())) {
            args.push(format!("-I{}", inc.display()));
        }
        // Проверка sibling пакетов (cuda_cccl/include, etc.)
        if let Some(nvidia_dir) = parent.parent() {
            let cccl_sibling = nvidia_dir.join("cuda_cccl").join("include");
            if cccl_sibling.exists() && !args.iter().any(|a| a.contains("cuda_cccl")) {
                args.push(format!("-I{}", cccl_sibling.display()));
            }
        }
    }

    for a in archs.split(',').map(str::trim).filter(|a| known.split_whitespace().any(|k| k == format!("sm_{a}"))) {
        args.push(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    args.push("-gencode=arch=compute_75,code=compute_75".into());
    let status = Command::new(&nvcc)
        .args(&args)
        .arg("-o")
        .arg(&fatbin)
        .arg("cuda/kernels.cu")
        .status()
        .unwrap_or_else(|e| panic!("{}: {e}", nvcc.display()));
    assert!(status.success(), "nvcc failed on cuda/kernels.cu");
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
