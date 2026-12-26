//! Minimal Linux FFI declarations (zero external crates).

use std::ffi::{c_char, c_int, c_void};

pub const RTLD_LAZY: c_int = 0x00001;
pub const RTLD_LOCAL: c_int = 0x00000;
pub const LOCK_EX: c_int = 2;
pub const LOCK_NB: c_int = 4;
pub const LOCK_UN: c_int = 8;
pub const CLOCK_MONOTONIC: c_int = 1;

#[repr(C)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

unsafe extern "C" {
    pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub fn dlclose(handle: *mut c_void) -> c_int;
    pub fn flock(fd: c_int, operation: c_int) -> c_int;
    pub fn getpid() -> c_int;
    pub fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
}

/// Returns the current process ID as `u32`.
pub fn current_pid() -> u32 {
    // SAFETY: `getpid()` has no preconditions and never fails on Linux.
    unsafe { getpid() as u32 }
}

/// Returns current `CLOCK_MONOTONIC` time in microseconds (matching `/dev/kmsg` timestamps).
pub fn monotonic_us() -> Option<u64> {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid aligned `Timespec` for `clock_gettime`.
    if unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) } == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0
    {
        Some((ts.tv_sec as u64).saturating_mul(1_000_000) + (ts.tv_nsec as u64) / 1_000)
    } else {
        None
    }
}

/// Returns the current Linux kernel boot UUID from `/proc/sys/kernel/random/boot_id`.
pub fn read_boot_id() -> Option<String> {
    let raw = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}
