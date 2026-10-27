//! Компилирует шейдеры из `shaders/*.comp` в SPIR-V системным `glslc` (пакет shaderc).
//! В готовую программу попадают только байты SPIR-V; сам glslc при работе не нужен.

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

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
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
