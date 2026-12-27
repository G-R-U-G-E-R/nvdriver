//! Real Linux primitives composed with the original delay/scheduling policy.
use crate::clock::LinuxClock;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    host_time,
    thread_timeout::{self, Node},
};
unsafe extern "C" {
    fn nv_rs_os_context() -> u32;
    fn nv_rs_os_busy_ms(ms: u32);
    fn nv_rs_os_busy_us(us: u32);
    fn nv_rs_os_schedule_tick();
    fn nv_rs_os_illegal_yield();
}
pub struct LinuxScheduling;
impl host_time::Io for LinuxScheduling {
    fn context(&mut self) -> Result<u32, NvStatus> {
        // SAFETY: `nv_rs_os_context` queries Linux execution context flags with no pointer arguments.
        Ok(unsafe { nv_rs_os_context() })
    }
    fn busy_ms(&mut self, ms: u32) -> Result<(), NvStatus> {
        // SAFETY: `nv_rs_os_busy_ms` is a C kernel delay wrapper with no pointer arguments.
        unsafe { nv_rs_os_busy_ms(ms) };
        Ok(())
    }
    fn busy_us(&mut self, us: u32) -> Result<(), NvStatus> {
        // SAFETY: `nv_rs_os_busy_us` is a C kernel delay wrapper with no pointer arguments.
        unsafe { nv_rs_os_busy_us(us) };
        Ok(())
    }
    fn schedule_tick(&mut self) -> Result<(), NvStatus> {
        // SAFETY: `nv_rs_os_schedule_tick` is a C kernel yield/schedule wrapper invoked under
        // `host_time`'s context check with no pointer arguments.
        unsafe { nv_rs_os_schedule_tick() };
        Ok(())
    }
    fn illegal_yield_diagnostic(&mut self) -> Result<(), NvStatus> {
        // SAFETY: `nv_rs_os_illegal_yield` is a C diagnostic wrapper with no pointer arguments.
        unsafe { nv_rs_os_illegal_yield() };
        Ok(())
    }
}
impl LinuxScheduling {
    pub fn delay_us(&mut self, us: u32) -> Result<NvStatus, NvStatus> {
        host_time::delay_us(self, us)
    }
    pub fn delay_ns_wrapper(&mut self, ns: u32) -> Result<NvStatus, NvStatus> {
        host_time::delay_ns_wrapper(self, ns)
    }
    pub fn schedule_cpu(&mut self) -> Result<NvStatus, NvStatus> {
        host_time::schedule(self)
    }
}
/// Diagnostics and original configured assertion behavior must come from the
/// actual RM owner. No success/no-log defaults stand in for an absent service.
pub trait Diagnostics {
    fn print_node(&mut self, node: &Node) -> Result<(), NvStatus>;
    fn configured_timeout(&mut self, ms: u64) -> Result<(), NvStatus>;
    fn assert_timeout(&mut self) -> Result<(), NvStatus>;
    fn log_yield(&mut self) -> Result<(), NvStatus>;
}
pub struct ThreadServices<D: Diagnostics> {
    pub diagnostics: D,
    clock: LinuxClock,
    scheduler: LinuxScheduling,
}
impl<D: Diagnostics> ThreadServices<D> {
    pub fn new(diagnostics: D) -> Self {
        Self {
            diagnostics,
            clock: LinuxClock,
            scheduler: LinuxScheduling,
        }
    }
}
impl<D: Diagnostics> thread_timeout::Services for ThreadServices<D> {
    fn monotonic_ns(&mut self) -> Result<u64, NvStatus> {
        Ok(self.clock.monotonic_ns())
    }
    fn delay_us(&mut self, us: u32) -> Result<(), NvStatus> {
        // Original node-check ignores the executed OS delay return status.
        // Unavailable primitives remain outer errors and are never execution.
        let _executed_status = self.scheduler.delay_us(us)?;
        Ok(())
    }
    fn print_node(&mut self, node: &Node) -> Result<(), NvStatus> {
        self.diagnostics.print_node(node)
    }
    fn log_configured_timeout(&mut self, ms: u64) -> Result<(), NvStatus> {
        self.diagnostics.configured_timeout(ms)
    }
    fn assert_timeout(&mut self) -> Result<(), NvStatus> {
        self.diagnostics.assert_timeout()
    }
    fn schedule_cpu(&mut self) -> Result<NvStatus, NvStatus> {
        self.scheduler.schedule_cpu()
    }
    fn log_yield(&mut self) -> Result<(), NvStatus> {
        self.diagnostics.log_yield()
    }
}
