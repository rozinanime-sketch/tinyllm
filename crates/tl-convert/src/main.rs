use std::env;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

use tl_convert::{parse_safetensors, safetensors_to_tlm, tlm_to_safetensors_as, SafeTensorDType};

const USAGE: &str = "\
tl-convert: HuggingFace SafeTensors <-> tinyllm (.tlm) weight converter

USAGE:
  tl-convert tlm-to-safetensors <model.tlm> <model.safetensors> [--bf16]
  tl-convert safetensors-to-tlm <model.safetensors> <model.tlm> [--config <preset|config.json>]
  tl-convert inspect <model.safetensors>

Presets: debug, small, medium, base, large/500m, xl/1b, xxl/1.5b
";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "tlm-to-safetensors" => {
            if args.len() < 3 {
                eprintln!("error: missing arguments\n{USAGE}");
                return ExitCode::FAILURE;
            }
            let tlm_path = Path::new(&args[1]);
            let sf_path = Path::new(&args[2]);
            let dtype = if args.iter().skip(3).any(|a| a == "--bf16") {
                SafeTensorDType::Bf16
            } else {
                SafeTensorDType::F32
            };
            println!("Converting '{:?}' to SafeTensors '{:?}' ({})...", tlm_path, sf_path, dtype.tag());
            if let Err(e) = tlm_to_safetensors_as(tlm_path, sf_path, dtype) {
                eprintln!("conversion failed: {e}");
                return ExitCode::FAILURE;
            }
            println!("Done! Successfully exported to SafeTensors ({}).", dtype.tag());
            ExitCode::SUCCESS
        }
        "safetensors-to-tlm" => {
            if args.len() < 3 {
                eprintln!("error: missing arguments\n{USAGE}");
                return ExitCode::FAILURE;
            }
            let sf_path = Path::new(&args[1]);
            let tlm_path = Path::new(&args[2]);
            let mut config_spec: Option<String> = None;

            let mut i = 3;
            while i < args.len() {
                if args[i] == "--config" && i + 1 < args.len() {
                    config_spec = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!("unknown argument: {}", args[i]);
                    return ExitCode::FAILURE;
                }
            }

            println!("Converting SafeTensors '{:?}' to .tlm '{:?}'...", sf_path, tlm_path);
            if let Err(e) = safetensors_to_tlm(sf_path, config_spec.as_deref(), tlm_path) {
                eprintln!("conversion failed: {e}");
                return ExitCode::FAILURE;
            }
            println!("Done! Successfully imported into .tlm model.");
            ExitCode::SUCCESS
        }
        "inspect" => {
            if args.len() < 2 {
                eprintln!("error: missing SafeTensors path\n{USAGE}");
                return ExitCode::FAILURE;
            }
            let sf_path = Path::new(&args[1]);
            let mut file = match File::open(sf_path) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("cannot open file: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut bytes = Vec::new();
            if let Err(e) = file.read_to_end(&mut bytes) {
                eprintln!("cannot read file: {e}");
                return ExitCode::FAILURE;
            }
            match parse_safetensors(&bytes) {
                Ok(tensors) => {
                    println!("SafeTensors file contains {} tensors:", tensors.len());
                    let mut names: Vec<_> = tensors.keys().collect();
                    names.sort();
                    for name in names {
                        let (shape, data) = &tensors[name];
                        println!("  - {name}: shape {:?}, {} elements", shape, data.len());
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("failed to parse SafeTensors: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        cmd => {
            eprintln!("unknown command '{cmd}'\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
