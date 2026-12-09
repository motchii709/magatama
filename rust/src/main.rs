use std::env;
use std::path::{Path, PathBuf};
use std::process;

use magatama::ffi::{parse_ctx_len, CudaBackend};
use magatama::mgtm::{dtype_name, location_name, verify_file};
use magatama::sha256::hex_encode;

fn usage() {
    eprintln!("Magatama (勾玉) CLI v0.1.0 - Low-VRAM sm_61+ / dp4a Inference Engine");
    eprintln!("Usage:");
    eprintln!("  magatama verify <model.mgtm> [--fast]");
    eprintln!("  magatama inspect <model.mgtm>");
    eprintln!("  magatama bench [--lib <magatama_cuda.dll>] [--quant q2|q3|q4] [--batch 1|2|4|8|16] [--ctx 4k|64k|256k] [--iters 100]");
}

fn run_bench(args: &[String]) {
    let mut lib_path = PathBuf::from(if cfg!(windows) {
        "build\\magatama_cuda.dll"
    } else {
        "build/libmagatama_cuda.so"
    });
    let mut fmt: i32 = 4;
    let mut batch: i32 = 16;
    let mut ctx_len: i32 = 262_144; // 256K default for benchmarks (user-selectable 512..=262144)
    let mut iters: i32 = 100;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lib" if i + 1 < args.len() => {
                i += 1;
                lib_path = PathBuf::from(&args[i]);
            }
            "--quant" if i + 1 < args.len() => {
                i += 1;
                fmt = match args[i].to_ascii_lowercase().as_str() {
                    "q2" | "q2_dp4a" | "2" => 2,
                    "q3" | "q3_dp4a" | "3" => 3,
                    "q4" | "q4_dp4a" | "4" => 4,
                    other => {
                        eprintln!("Invalid --quant: {other}");
                        process::exit(2);
                    }
                };
            }
            "--batch" if i + 1 < args.len() => {
                i += 1;
                batch = args[i].parse().unwrap_or(16);
            }
            "--ctx" | "--max-ctx" if i + 1 < args.len() => {
                i += 1;
                ctx_len = match parse_ctx_len(&args[i]) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("{e}");
                        process::exit(2);
                    }
                };
            }
            "--iters" if i + 1 < args.len() => {
                i += 1;
                iters = args[i].parse().unwrap_or(100);
            }
            _ => {}
        }
        i += 1;
    }

    let backend = match CudaBackend::load(&lib_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
    };
    let info = match backend.device_info(0) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
    };
    let res = match backend.run_bench(0, fmt, batch, 12288, 4096, ctx_len, iters) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
    };

    let fmt_name = match fmt {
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
        batch,
        res.ms_per_iter,
        res.ms_per_token,
        res.effective_bw_gbps,
        res.tops,
        res.max_width_diff,
        if res.max_width_diff == 0.0 { "BIT-EXACT" } else { "DIFF" },
    );
    println!(
        "CTX={} | KV4 total={:.1} MiB (VRAM={:.1} MiB, HostPinned={:.1} MiB, mode={}) | PCIe DMA={:.2} GB/s ({:.2} ms/FullAttn-layer prefetch)",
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
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(2);
    }

    match args[1].as_str() {
        "bench" => run_bench(&args[2..]),
        "verify" | "inspect" => {
            if args.len() < 3 {
                usage();
                process::exit(2);
            }
            let path = Path::new(&args[2]);
            let fast = args.iter().any(|a| a == "--fast");
            let full = args[1] == "verify" && !fast;
            match verify_file(path, full) {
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
                    if args[1] == "inspect" {
                        println!("  metadata: {}", rep.metadata_json);
                        for t in &rep.tensors {
                            println!(
                                "  - {:48} {:8} {:11} shape={:?} bytes={}",
                                t.name,
                                dtype_name(t.dtype),
                                location_name(t.location),
                                &t.shape[..t.ndim as usize],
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
