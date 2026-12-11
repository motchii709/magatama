use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;

pub const EXPECTED_CUDA_ABI_VERSION: i32 = 1;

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
    /// Safe bounded NUL-terminated string extraction (Issue #63: zero OOB scan).
    pub fn name_str(&self) -> String {
        let bytes: [u8; 128] = std::array::from_fn(|i| self.name[i] as u8);
        match CStr::from_bytes_until_nul(&bytes) {
            Ok(cstr) => cstr.to_string_lossy().into_owned(),
            Err(_) => String::from_utf8_lossy(&bytes).into_owned(),
        }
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

type FnGetAbiVersion = unsafe extern "C" fn() -> i32;
type FnGetStructSizes = unsafe extern "C" fn(*mut usize, *mut usize);
type FnGetDeviceInfo = unsafe extern "C" fn(i32, *mut MgtmDeviceInfo) -> i32;
type FnRunBench =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, i32, *mut MgtmBenchResult) -> i32;

#[cfg(windows)]
extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

unsafe fn unload_handle(handle: *mut c_void) {
    if !handle.is_null() {
        #[cfg(windows)]
        {
            FreeLibrary(handle);
        }
        #[cfg(unix)]
        {
            dlclose(handle);
        }
    }
}

/// RAII guard so any symbol-lookup or ABI failure frees the OS library handle (Issue #63).
struct LibGuard(*mut c_void);

impl Drop for LibGuard {
    fn drop(&mut self) {
        unsafe { unload_handle(self.0) };
    }
}

pub struct CudaBackend {
    handle: *mut c_void,
    fn_device_info: FnGetDeviceInfo,
    fn_run_bench: FnRunBench,
}

impl CudaBackend {
    pub fn load(path: &Path) -> Result<Self, String> {
        #[cfg(windows)]
        let handle = {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            unsafe { LoadLibraryW(wide.as_ptr()) }
        };
        #[cfg(unix)]
        let handle = {
            use std::os::unix::ffi::OsStrExt;
            let c_path = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| "invalid library path (contains interior NUL)".to_string())?;
            unsafe { dlopen(c_path.as_ptr(), 2 /* RTLD_NOW */) }
        };
        if handle.is_null() {
            return Err(format!("failed to load backend library: {}", path.display()));
        }

        let guard = LibGuard(handle);
        unsafe {
            // ABI version & struct-size handshake before transmuting struct-taking functions (Issue #63)
            let p_abi = Self::sym(handle, "magatama_get_abi_version")?;
            let fn_abi = std::mem::transmute::<*mut c_void, FnGetAbiVersion>(p_abi);
            let abi = fn_abi();
            if abi != EXPECTED_CUDA_ABI_VERSION {
                return Err(format!(
                    "ABI version mismatch: library reports v{abi}, expected v{EXPECTED_CUDA_ABI_VERSION}"
                ));
            }
            let p_sizes = Self::sym(handle, "magatama_get_struct_sizes")?;
            let fn_sizes = std::mem::transmute::<*mut c_void, FnGetStructSizes>(p_sizes);
            let mut dev_sz: usize = 0;
            let mut bench_sz: usize = 0;
            fn_sizes(&mut dev_sz, &mut bench_sz);
            let rust_dev_sz = std::mem::size_of::<MgtmDeviceInfo>();
            let rust_bench_sz = std::mem::size_of::<MgtmBenchResult>();
            if dev_sz != rust_dev_sz || bench_sz != rust_bench_sz {
                return Err(format!(
                    "ABI struct size mismatch: lib=({dev_sz}, {bench_sz}) rust=({rust_dev_sz}, {rust_bench_sz})"
                ));
            }

            let p_info = Self::sym(handle, "magatama_get_device_info")?;
            let p_bench = Self::sym(handle, "magatama_run_bench")?;
            let raw = guard.0;
            std::mem::forget(guard);
            Ok(Self {
                handle: raw,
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

    #[allow(clippy::too_many_arguments)]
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
        unsafe { unload_handle(self.handle) };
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
        s.parse::<u64>()
            .map_err(|_| format!("invalid --ctx: {raw}"))?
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

    #[test]
    fn test_device_info_name_without_nul_does_not_oob() {
        let info = MgtmDeviceInfo {
            name: [b'A' as c_char; 128],
            ..Default::default()
        };
        let s = info.name_str();
        assert_eq!(s.len(), 128);
        assert!(s.chars().all(|c| c == 'A'));
    }
}
