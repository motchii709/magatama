//! Zero-dependency C99 ABI dynamic loader (`LoadLibraryA` / `dlopen`) for `magatama_cuda.dll` / `libmagatama_cuda.so`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MgtmDeviceInfo {
    pub name: [c_char; 128],
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multi_processor_count: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
}

impl Default for MgtmDeviceInfo {
    fn default() -> Self {
        Self {
            name: [0; 128],
            sm_major: 0,
            sm_minor: 0,
            multi_processor_count: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
        }
    }
}

impl MgtmDeviceInfo {
    pub fn name_str(&self) -> String {
        unsafe { CStr::from_ptr(self.name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct MgtmBenchResult {
    pub ms_per_iter: f64,
    pub ms_per_token: f64,
    pub effective_bw_gbps: f64,
    pub tops: f64,
    pub max_width_diff: f32,
    pub kv4_total_bytes: u64,
    pub kv4_vram_bytes: u64,
    pub kv4_host_pinned_bytes: u64,
    pub kv_dma_gbps: f64,
    pub kv_prefetch_ms_per_layer: f64,
    pub ctx_len: i32,
    pub tiered_kv_active: i32,
}

type FnGetDeviceInfo = unsafe extern "C" fn(i32, *mut MgtmDeviceInfo) -> i32;
type FnRunBench =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, i32, *mut MgtmBenchResult) -> i32;

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

pub struct CudaBackend {
    handle: *mut c_void,
    fn_device_info: FnGetDeviceInfo,
    fn_run_bench: FnRunBench,
}

impl CudaBackend {
    pub fn load(path: &Path) -> Result<Self, String> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "invalid library path".to_string())?;
        #[cfg(windows)]
        let handle = unsafe { LoadLibraryA(c_path.as_ptr()) };
        #[cfg(unix)]
        let handle = unsafe { dlopen(c_path.as_ptr(), 2 /* RTLD_NOW */) };
        if handle.is_null() {
            return Err(format!("failed to load backend library: {}", path.display()));
        }
        unsafe {
            let p_info = Self::sym(handle, "magatama_get_device_info")?;
            let p_bench = Self::sym(handle, "magatama_run_bench")?;
            Ok(Self {
                handle,
                fn_device_info: std::mem::transmute::<*mut c_void, FnGetDeviceInfo>(p_info),
                fn_run_bench: std::mem::transmute::<*mut c_void, FnRunBench>(p_bench),
            })
        }
    }

    unsafe fn sym(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let c_name = CString::new(name).map_err(|_| "invalid symbol".to_string())?;
        #[cfg(windows)]
        let ptr = GetProcAddress(handle, c_name.as_ptr());
        #[cfg(unix)]
        let ptr = dlsym(handle, c_name.as_ptr());
        if ptr.is_null() {
            return Err(format!("symbol not found: {name}"));
        }
        Ok(ptr)
    }

    pub fn device_info(&self, device_id: i32) -> Result<MgtmDeviceInfo, String> {
        let mut info = MgtmDeviceInfo::default();
        let rc = unsafe { (self.fn_device_info)(device_id, &mut info) };
        if rc != 0 {
            return Err(format!("magatama_get_device_info failed (rc={rc})"));
        }
        Ok(info)
    }

    pub fn run_bench(
        &self,
        device_id: i32,
        fmt: i32,
        m: i32,
        n: i32,
        k: i32,
        ctx_len: i32,
        iters: i32,
    ) -> Result<MgtmBenchResult, String> {
        let mut res = MgtmBenchResult::default();
        let rc = unsafe { (self.fn_run_bench)(device_id, fmt, m, n, k, ctx_len, iters, &mut res) };
        if rc != 0 {
            return Err(format!("magatama_run_bench failed (rc={rc})"));
        }
        Ok(res)
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            #[cfg(windows)]
            unsafe {
                FreeLibrary(self.handle);
            }
            #[cfg(unix)]
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

pub fn parse_ctx_len(raw: &str) -> Result<i32, String> {
    let s = raw.trim().to_ascii_lowercase();
    let v: u64 = if let Some(prefix) = s.strip_suffix('k') {
        prefix
            .parse::<u64>()
            .map_err(|_| format!("invalid --ctx: {raw}"))?
            .checked_mul(1024)
            .ok_or_else(|| "ctx overflow".to_string())?
    } else {
        s.parse::<u64>().map_err(|_| format!("invalid --ctx: {raw}"))?
    };
    if !(512..=262_144).contains(&v) {
        return Err(format!("--ctx must be in 512..=262144 (got {v})"));
    }
    Ok(v as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_parse_ctx_len_shorthand_and_bounds() {
        assert_eq!(parse_ctx_len("4k").unwrap(), 4096);
        assert_eq!(parse_ctx_len("64K").unwrap(), 65536);
        assert_eq!(parse_ctx_len("256k").unwrap(), 262144);
        assert_eq!(parse_ctx_len("8192").unwrap(), 8192);
        assert!(parse_ctx_len("128").is_err());
        assert!(parse_ctx_len("512k").is_err());
    }
}
