use std::env;
use std::path::Path;
use std::process;

use magatama::mgtm::{dtype_name, location_name, verify_file};
use magatama::sha256::hex_encode;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: magatama verify <model.mgtm> [--fast] | inspect <model.mgtm>");
        process::exit(2);
    }
    let cmd = args[1].as_str();
    let path = Path::new(&args[2]);
    let fast = args.iter().any(|a| a == "--fast");

    match cmd {
        "verify" | "inspect" => {
            let full = cmd == "verify" && !fast;
            match verify_file(path, full) {
                Ok(rep) => {
                    println!(
                        "PASS [{}] {} | tensors={} | VRAM={:.2} MiB ({:.3} GiB) | Host={:.2} MiB ({:.3} GiB) | Total={:.3} GiB",
                        if rep.full_verified { "FULL-SHA256" } else { "FAST-META" },
                        path.display(),
                        rep.header.tensor_count,
                        rep.header.vram_data_size as f64 / (1024.0 * 1024.0),
                        rep.header.vram_data_size as f64 / (1024.0 * 1024.0 * 1024.0),
                        rep.header.host_data_size as f64 / (1024.0 * 1024.0),
                        rep.header.host_data_size as f64 / (1024.0 * 1024.0 * 1024.0),
                        rep.header.file_size as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                    println!("  file_sha256: {}", hex_encode(&rep.header.file_sha256));
                    if cmd == "inspect" {
                        println!("  metadata: {}", rep.metadata_json);
                        for t in rep.tensors.iter().take(20) {
                            println!(
                                "  - {:56} {:8} {:11} shape={:?} bytes={}",
                                t.name, dtype_name(t.dtype), location_name(t.location),
                                &t.shape[..t.ndim as usize], t.data_bytes
                            );
                        }
                        if rep.tensors.len() > 20 {
                            println!("  ... ({} more tensors)", rep.tensors.len() - 20);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("FAIL {}: {e}", path.display());
                    process::exit(1);
                }
            }
        }
        _ => process::exit(2),
    }
}
