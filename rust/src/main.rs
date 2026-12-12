use std::env;
use std::path::PathBuf;
use std::process::{self, Command};

use magatama::ffi::{parse_ctx_len, CudaBackend};
use magatama::mgtm::{dtype_name, location_name, verify_file};
use magatama::sha256::hex_encode;

fn usage() {
    eprintln!("Magatama (勾玉) CLI v0.1.0 - Low-VRAM sm_61+ / dp4a Inference Engine");
    eprintln!("Usage:");
    eprintln!("  magatama run [--infer-bin <path>] [--model <model.mgtm>] [--tokenizer <tokenizer.json>] [infer options...]");
    eprintln!("  magatama verify <model.mgtm> [--fast]");
    eprintln!("  magatama inspect <model.mgtm>");
    eprintln!("  magatama bench [--lib <magatama_cuda.dll>] [--device <N>] [--quant q2|q3|q4] [--batch 1|2|4|8|16] [--ctx 4k|64k|256k] [--iters 100]");
}

fn default_infer_bin_path() -> PathBuf {
    let bin_name = if cfg!(windows) {
        "magatama_infer.exe"
    } else {
        "magatama_infer"
    };
    if let Ok(env_path) = env::var("MAGATAMA_INFER_BIN") {
        if !env_path.trim().is_empty() {
            return PathBuf::from(env_path);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join(bin_name);
            if beside.exists() {
                return beside;
            }
            let build_rel = dir.join("..").join("..").join("..").join("build").join(bin_name);
            if build_rel.exists() {
                return build_rel;
            }
        }
    }
    let cwd_build = PathBuf::from("build").join(bin_name);
    if cwd_build.exists() {
        return cwd_build;
    }
    PathBuf::from(bin_name)
}

fn parse_run_opts(args: &[String]) -> Result<(Option<PathBuf>, Vec<String>), String> {
    let mut infer_bin: Option<PathBuf> = None;
    let mut pass_args: Vec<String> = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--infer-bin" {
            if i + 1 >= args.len() {
                return Err("Missing value for --infer-bin".into());
            }
            infer_bin = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            pass_args.push(args[i].clone());
            i += 1;
        }
    }
    Ok((infer_bin, pass_args))
}

fn run_infer(args: &[String]) {
    let (explicit_bin, pass_args) = match parse_run_opts(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Error: {e}");
            usage();
            process::exit(2);
        }
    };
    let bin = explicit_bin.unwrap_or_else(default_infer_bin_path);
    match Command::new(&bin).args(&pass_args).status() {
        Ok(status) => {
            process::exit(status.code().unwrap_or(1));
        }
        Err(e) => {
            eprintln!(
                "FAIL: could not launch inference runner '{}': {e}\n  Build it with .\\build.ps1 or specify --infer-bin <path> / MAGATAMA_INFER_BIN.",
                bin.display()
            );
            process::exit(1);
        }
    }
}

fn default_lib_path() -> PathBuf {
    let lib_name = if cfg!(windows) {
        "magatama_cuda.dll"
    } else {
        "libmagatama_cuda.so"
    };
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join(lib_name);
            if beside.exists() {
                return beside;
            }
            // Check sibling build/ relative to workspace root if running from target/{debug,release}
            let build_rel = dir.join("..").join("..").join("..").join("build").join(lib_name);
            if build_rel.exists() {
                return build_rel;
            }
        }
    }
    PathBuf::from("build").join(lib_name)
}

#[derive(Debug, PartialEq)]
struct BenchOpts {
    lib_path: PathBuf,
    device: i32,
    fmt: i32,
    batch: i32,
    ctx_len: i32,
    iters: i32,
}

fn parse_bench_opts(args: &[String]) -> Result<BenchOpts, String> {
    let mut opts = BenchOpts {
        lib_path: default_lib_path(),
        device: 0,
        fmt: 4,
        batch: 16,
        ctx_len: 262_144,
        iters: 100,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            if *idx + 1 >= args.len() {
                return Err(format!("Missing value for {name}"));
            }
            *idx += 1;
            Ok(args[*idx].clone())
        };
        match flag {
            "--lib" => {
                opts.lib_path = PathBuf::from(next_val(&mut i, "--lib")?);
            }
            "--device" => {
                let v = next_val(&mut i, "--device")?;
                let d: i32 = v
                    .parse()
                    .map_err(|_| format!("Invalid --device: {v} (expected non-negative integer)"))?;
                if d < 0 {
                    return Err(format!("Invalid --device: {d} (must be >= 0)"));
                }
                opts.device = d;
            }
            "--quant" => {
                let v = next_val(&mut i, "--quant")?;
                opts.fmt = match v.to_ascii_lowercase().as_str() {
                    "q2" | "q2_dp4a" | "2" => 2,
                    "q3" | "q3_dp4a" | "3" => 3,
                    "q4" | "q4_dp4a" | "4" => 4,
                    other => return Err(format!("Invalid --quant: {other} (expected q2|q3|q4)")),
                };
            }
            "--batch" => {
                let v = next_val(&mut i, "--batch")?;
                let b: i32 = v
                    .parse()
                    .map_err(|_| format!("Invalid --batch: {v} (expected 1|2|4|8|16)"))?;
                if !matches!(b, 1 | 2 | 4 | 8 | 16) {
                    return Err(format!("Invalid --batch: {b} (expected 1|2|4|8|16)"));
                }
                opts.batch = b;
            }
            "--ctx" | "--max-ctx" => {
                let v = next_val(&mut i, flag)?;
                opts.ctx_len = parse_ctx_len(&v)?;
            }
            "--iters" => {
                let v = next_val(&mut i, "--iters")?;
                let it: i32 = v
                    .parse()
                    .map_err(|_| format!("Invalid --iters: {v} (expected positive integer)"))?;
                if it <= 0 {
                    return Err(format!("Invalid --iters: {it} (must be > 0)"));
                }
                opts.iters = it;
            }
            other => {
                return Err(format!("Unknown argument for bench: {other}"));
            }
        }
        i += 1;
    }
    Ok(opts)
}

fn parse_path_opts(args: &[String], allow_fast: bool) -> Result<(PathBuf, bool), String> {
    let mut path: Option<PathBuf> = None;
    let mut fast = false;
    for a in args {
        if a == "--fast" {
            if !allow_fast {
                return Err("Unknown flag --fast for inspect".into());
            }
            fast = true;
        } else if a.starts_with('-') {
            return Err(format!("Unknown flag: {a}"));
        } else if path.is_some() {
            return Err(format!("Unexpected extra positional argument: {a}"));
        } else {
            path = Some(PathBuf::from(a));
        }
    }
    let p = path.ok_or_else(|| "Missing required <model.mgtm> path".to_string())?;
    Ok((p, fast))
}

fn run_bench(args: &[String]) {
    let opts = match parse_bench_opts(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("Error: {e}");
            usage();
            process::exit(2);
        }
    };

    let backend = match CudaBackend::load(&opts.lib_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
    };
    let info = match backend.device_info(opts.device) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
    };
    let res = match backend.run_bench(opts.device, opts.fmt, opts.batch, 12288, 4096, opts.ctx_len, opts.iters) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
    };

    let fmt_name = match opts.fmt {
        2 => "Q2_DP4A",
        3 => "Q3_DP4A",
        _ => "Q4_DP4A",
    };
    println!(
        "GPU: {} (sm_{}{}, {} SMs, VRAM {:.0}/{:.0} MiB free/total)",
        info.name_str(),
        info.sm_major,
        info.sm_minor,
        info.multi_processor_count,
        info.free_vram_bytes as f64 / 1_048_576.0,
        info.total_vram_bytes as f64 / 1_048_576.0,
    );
    println!(
        "GEMM {} M={} (N=12288,K=4096) | {:.4} ms ({:.4} ms/tok) | {:.1} GB/s | {:.3} TOPS | width_diff={:.1e} ({})",
        fmt_name,
        opts.batch,
        res.ms_per_iter,
        res.ms_per_token,
        res.effective_bw_gbps,
        res.tops,
        res.max_width_diff,
        if res.max_width_diff == 0.0 { "BIT-EXACT" } else { "DIFF" },
    );
    println!(
        "CTX={} | Projected KV4 total={:.1} MiB (VRAM={:.1} MiB, HostPinned={:.1} MiB, mode={}) | PCIe DMA={:.2} GB/s ({:.2} ms/FullAttn-layer prefetch)",
        res.ctx_len,
        res.kv4_total_bytes as f64 / 1_048_576.0,
        res.kv4_vram_bytes as f64 / 1_048_576.0,
        res.kv4_host_pinned_bytes as f64 / 1_048_576.0,
        if res.tiered_kv_active != 0 { "TIERED-DMA" } else { "100%-VRAM" },
        res.kv_dma_gbps,
        res.kv_prefetch_ms_per_layer,
    );
}

fn main() {
    let args: Vec<String> = env::args_os()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    if args.len() < 2 {
        usage();
        process::exit(2);
    }

    match args[1].as_str() {
        "run" | "infer" => run_infer(&args[2..]),
        "bench" => run_bench(&args[2..]),
        "-h" | "--help" | "help" => {
            usage();
        }
        "verify" | "inspect" => {
            let is_verify = args[1] == "verify";
            let (path, fast) = match parse_path_opts(&args[2..], is_verify) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("Error: {e}");
                    usage();
                    process::exit(2);
                }
            };
            let full = is_verify && !fast;
            match verify_file(&path, full) {
                Ok(rep) => {
                    println!(
                        "PASS [{}] {} | tensors={} | VRAM={:.2} MiB ({:.3} GiB) | Host={:.2} MiB ({:.3} GiB) | Total={:.3} GiB",
                        if rep.full_verified { "FULL-SHA256" } else { "FAST-META" },
                        path.display(),
                        rep.header.tensor_count,
                        rep.header.vram_data_size as f64 / 1_048_576.0,
                        rep.header.vram_data_size as f64 / 1_073_741_824.0,
                        rep.header.host_data_size as f64 / 1_048_576.0,
                        rep.header.host_data_size as f64 / 1_073_741_824.0,
                        rep.header.file_size as f64 / 1_073_741_824.0,
                    );
                    println!("  file_sha256: {}", hex_encode(&rep.header.file_sha256));
                    if !is_verify {
                        let mut flag_names = Vec::new();
                        let fl = rep.header.flags;
                        if fl & (1 << 0) != 0 { flag_names.push("HAS_MTP"); }
                        if fl & (1 << 1) != 0 { flag_names.push("HAS_HOST_EMBED"); }
                        if fl & (1 << 2) != 0 { flag_names.push("VISION_EXCLUDED"); }
                        if fl & (1 << 3) != 0 { flag_names.push("HAS_TENSOR_SHA256"); }
                        if fl & (1 << 4) != 0 { flag_names.push("GSQ_RCO_CALIBRATED"); }
                        let rco_count = rep.tensors.iter().filter(|t| (t.tensor_flags & (1 << 2)) != 0).count();
                        println!(
                            "  flags: 0x{:08x} [{}] (rco_applied_tensors={})",
                            fl,
                            if flag_names.is_empty() { "NONE".to_string() } else { flag_names.join("|") },
                            rco_count
                        );
                        println!("  metadata: {}", rep.metadata_json);
                        for t in &rep.tensors {
                            let nd = (t.ndim as usize).min(4);
                            println!(
                                "  - {:48} {:8} {:11} shape={:?} bytes={}",
                                t.name,
                                dtype_name(t.dtype),
                                location_name(t.location),
                                &t.shape[..nd],
                                t.data_bytes
                            );
                        }
                    }
                }
                Err(e) => {
                    eprintln!("FAIL {}: {e}", path.display());
                    process::exit(1);
                }
            }
        }
        _ => {
            usage();
            process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn test_strict_bench_opts() {
        let ok = parse_bench_opts(&svec(&["--device", "1", "--quant", "q3", "--batch", "8", "--iters", "50"])).unwrap();
        assert_eq!(ok.device, 1);
        assert_eq!(ok.fmt, 3);
        assert_eq!(ok.batch, 8);
        assert_eq!(ok.iters, 50);

        assert!(parse_bench_opts(&svec(&["--device", "-1"])).is_err());
        assert!(parse_bench_opts(&svec(&["--batch", "3"])).is_err());
        assert!(parse_bench_opts(&svec(&["--batch", "abc"])).is_err());
        assert!(parse_bench_opts(&svec(&["--iters", "0"])).is_err());
        assert!(parse_bench_opts(&svec(&["--quat", "q4"])).is_err());
        assert!(parse_bench_opts(&svec(&["--batch"])).is_err());
    }

    #[test]
    fn test_parse_run_opts() {
        let (bin, pass) = parse_run_opts(&svec(&[
            "--infer-bin", "custom/magatama_infer.exe",
            "--model", "a.mgtm",
            "--device", "0",
            "--chat",
        ])).unwrap();
        assert_eq!(bin, Some(PathBuf::from("custom/magatama_infer.exe")));
        assert_eq!(pass, svec(&["--model", "a.mgtm", "--device", "0", "--chat"]));

        let (bin2, pass2) = parse_run_opts(&svec(&["--help"])).unwrap();
        assert_eq!(bin2, None);
        assert_eq!(pass2, svec(&["--help"]));
        assert!(parse_run_opts(&svec(&["--infer-bin"])).is_err());
    }

    #[test]
    fn test_verify_fast_any_position() {
        let (p1, f1) = parse_path_opts(&svec(&["--fast", "model.mgtm"]), true).unwrap();
        let (p2, f2) = parse_path_opts(&svec(&["model.mgtm", "--fast"]), true).unwrap();
        assert_eq!(p1, PathBuf::from("model.mgtm"));
        assert_eq!(p2, PathBuf::from("model.mgtm"));
        assert!(f1 && f2);
        assert!(parse_path_opts(&svec(&["a.mgtm", "b.mgtm"]), true).is_err());
        assert!(parse_path_opts(&svec(&["--unknown", "a.mgtm"]), true).is_err());
    }
}
