//! Компилирует шейдеры из `shaders/*.comp` в SPIR-V системным `glslc` (пакет shaderc).
//! В готовую программу попадают только байты SPIR-V; сам glslc при работе не нужен.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=shaders");
    for entry in std::fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "comp") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let spv = out.join(path.file_stem().unwrap()).with_extension("spv");
        let status = Command::new("glslc")
            .args(["-O", "--target-env=vulkan1.1", "-o"])
            .arg(&spv)
            .arg(&path)
            .status()
            .unwrap_or_else(|e| panic!("glslc not found ({e}): install shaderc to build tl-gpu"));
        assert!(status.success(), "glslc failed on {}", path.display());
    }
}
