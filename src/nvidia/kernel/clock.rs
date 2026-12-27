//! Exact Linux580 OS_TIMER services. This does not provide RM thread deadlines
//! or GPU timer access, and therefore does not itself implement timeout::Io.
unsafe extern "C" {
    fn nv_rs_clock_monotonic_ns() -> u64;
    fn nv_rs_clock_tick_resolution_ns() -> u64;
    fn nv_rs_clock_system_time(seconds: *mut u32, microseconds: *mut u32);
}
pub struct LinuxClock;
impl LinuxClock {
    pub fn system_time(&mut self) -> nv_rs_core::gpu::timer::init::SystemTime {
        let mut result = nv_rs_core::gpu::timer::init::SystemTime {
            seconds: 0,
            microseconds: 0,
        };
        // SAFETY: Both output pointers point to valid, aligned stack `u32` fields in `result`,
        // and `nv_rs_clock_system_time` writes them via `ktime_get_real_ts64` before returning.
        unsafe { nv_rs_clock_system_time(&mut result.seconds, &mut result.microseconds) };
        result
    }
    pub fn monotonic_ns(&mut self) -> u64 {
        // SAFETY: `nv_rs_clock_monotonic_ns` calls `ktime_get_ns()` with no pointer arguments or
        // lock preconditions.
        unsafe { nv_rs_clock_monotonic_ns() }
    }
    pub fn tick_resolution_ns(&mut self) -> u64 {
        // SAFETY: `nv_rs_clock_tick_resolution_ns` computes jiffy tick resolution from kernel
        // constants with no pointer arguments or lock preconditions.
        unsafe { nv_rs_clock_tick_resolution_ns() }
    }
}
