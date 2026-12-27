//! Actual locked Linux MMIO and OS wall-clock provider for selected timer init.
//! No initialized timer object or readiness is fabricated by this adapter.
use super::{
    clock::LinuxClock,
    gpu::{GpuLease, LockedGpuRegisters},
    pci::{IrqRegisters, LinuxPci},
};
use core::num::NonZeroU32;
use nv_rs_abi::NvStatus;
use nv_rs_core::fifo::deadline;
use nv_rs_core::gpu::{
    bringup::ExecutedStatus,
    registers::RegisterIo,
    timer::{
        self as ptimer, alarm,
        init::{self, Diagnostic, SystemTime},
        interrupt,
    },
    RuntimeVariant,
};

/// Actual GPU and timer software fields for the selected direct BAR route.
/// Retain their owner and exclude changes across use, including power/reset.
pub(crate) struct DeadlineFields {
    pub parent_present: bool,
    pub connected_915: bool,
    pub blocked_917: u8,
    pub lost_or_disabled_918: u16,
    pub blocked_926: u8,
    pub access_state_908: u32,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum DeadlineDiagnostic {
    UnstableLow(u32),
    Alarm(alarm::Diagnostic),
}

pub(crate) struct DeadlineState {
    time: ptimer::State,
    alarm: alarm::State,
    recovery_required: bool,
}

impl DeadlineState {
    pub(crate) fn from_timer(time: ptimer::State) -> Self {
        Self {
            time,
            alarm: alarm::State::from_owner(),
            recovery_required: false,
        }
    }

    /// Caller retains this state until the real timer recovery is completed.
    pub(crate) fn recovery_required(&self) -> bool {
        self.recovery_required
    }

    pub(crate) fn time_state(&self) -> &ptimer::State {
        &self.time
    }
}

const RECOVERY_REQUIRED: NvStatus = NvStatus(0x55);
const READ_LIMIT: NvStatus = NvStatus(0x65);

struct TimeIo<'a> {
    registers: IrqRegisters<'a>,
    diagnostic: &'a mut dyn FnMut(DeadlineDiagnostic),
    recovery_required: &'a mut bool,
}

impl RegisterIo for TimeIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.registers.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
}

impl ptimer::Io for TimeIo<'_> {
    fn bad_low_diagnostic(&mut self, low: u32) {
        (self.diagnostic)(DeadlineDiagnostic::UnstableLow(low));
    }

    fn unstable_low_diagnostic(&mut self, low: u32) {
        self.bad_low_diagnostic(low);
    }

    fn state_init_locked(&mut self, _: &mut ptimer::State) -> Result<ExecutedStatus, NvStatus> {
        *self.recovery_required = true;
        Err(RECOVERY_REQUIRED)
    }

    fn state_load(&mut self, _: &mut ptimer::State, _: u32) -> Result<ExecutedStatus, NvStatus> {
        Err(RECOVERY_REQUIRED)
    }
}

struct DeadlineIo<'a> {
    io: TimeIo<'a>,
    fields: &'a DeadlineFields,
    time: &'a mut ptimer::State,
    register_read_limit: NonZeroU32,
}

impl alarm::Io for DeadlineIo<'_> {
    // FIFO rearm selects the two HAL leaves directly. The general timer
    // scheduler requires an independent live timer-policy provider.
    fn disabled_24c(&mut self) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn countdown_248(&mut self) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_access_state_908(&mut self) -> Result<u32, NvStatus> {
        Ok(self.fields.access_state_908)
    }
    fn write_timer(&mut self, offset: u32, value: u32, _: u64) -> Result<(), NvStatus> {
        self.io.write32(offset, value)
    }
    fn read_time_flags0(&mut self) -> Result<alarm::TimeRead, NvStatus> {
        let fields = self.fields;
        let status = if !fields.parent_present
            || fields.blocked_917 != 0
            || fields.lost_or_disabled_918 != 0
            || fields.blocked_926 != 0
        {
            NvStatus(0x10)
        } else if !fields.connected_915 {
            NvStatus(0xf)
        } else {
            NvStatus::OK
        };
        let value = if status == NvStatus::OK {
            ptimer::read_time_ns(&mut self.io, self.time, self.register_read_limit)
                .map_err(|error| match error {
                    ptimer::Error::Unavailable(status) => status,
                    ptimer::Error::SafetyLimit => READ_LIMIT,
                })?
                .original_value()
        } else {
            u64::MAX
        };
        Ok(alarm::TimeRead {
            value,
            status: ExecutedStatus::completed(status),
        })
    }
    fn alarm_pending_flags0(&mut self) -> Result<u8, NvStatus> {
        interrupt::pending(&mut self.io, interrupt::Kind::Alarm).map(u8::from)
    }
    fn diagnostic(&mut self, event: alarm::Diagnostic) -> Result<(), NvStatus> {
        (self.io.diagnostic)(DeadlineDiagnostic::Alarm(event));
        Ok(())
    }
}

/// BAR0-backed sampling and programming for the physical GV100 deadline path.
pub(crate) struct DeadlineTimer<'a> {
    io: DeadlineIo<'a>,
    alarm: &'a mut alarm::State,
}

impl<'a> DeadlineTimer<'a> {
    /// # Safety
    /// This is the actual admitted physical GV100 PF legacy timer. The FIFO
    /// owner serializes sampling/programming, and holds D0, BAR0 and stable
    /// live policy throughout use. The original OS register route and thread
    /// policy must admit direct BAR access. Diagnostics run with IRQs disabled
    /// and must neither sleep nor reenter the FIFO or timer locks.
    pub(crate) unsafe fn new(
        pci: &'a LinuxPci,
        state: &'a mut DeadlineState,
        fields: &'a DeadlineFields,
        register_read_limit: NonZeroU32,
        diagnostic: &'a mut dyn FnMut(DeadlineDiagnostic),
    ) -> Result<Self, NvStatus> {
        // SAFETY: Caller upholds the `# Safety` contract above (admitted direct BAR route and live
        // policy/state for this GV100 PF while `DeadlineTimer` is used).
        unsafe {
            if state.time.runtime != RuntimeVariant::PfMonolithic {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            Ok(Self {
                io: DeadlineIo {
                    io: TimeIo {
                        registers: pci.irq_registers(),
                        diagnostic,
                        recovery_required: &mut state.recovery_required,
                    },
                    fields,
                    time: &mut state.time,
                    register_read_limit,
                },
                alarm: &mut state.alarm,
            })
        }
    }

    fn check_state(&self) -> Result<(), NvStatus> {
        if let Some(status) = self.alarm.unavailable() {
            return Err(status);
        }
        if *self.io.io.recovery_required {
            return Err(RECOVERY_REQUIRED);
        }
        Ok(())
    }
}

impl deadline::Timer for DeadlineTimer<'_> {
    fn sample(&mut self) -> Result<u64, NvStatus> {
        use alarm::Io;
        self.check_state()?;
        // The original FIFO caller consumes the output even on executed errors.
        self.io.read_time_flags0().map(|sample| sample.value)
    }
    fn program(&mut self, program: deadline::Program) -> Result<(), NvStatus> {
        self.check_state()?;
        match program {
            deadline::Program::Alarm(value) => {
                alarm::program_alarm(&mut self.io, self.alarm, value, 0)?;
            }
            // The selected _nv059655rm ignores the alternate-mode argument.
            deadline::Program::Countdown { delta, .. } => {
                alarm::program_countdown(&mut self.io, self.alarm, delta, 0)?;
            }
        }
        // Both child statuses are discarded by the original rearm wrapper.
        Ok(())
    }
}

/// Service the legacy callback interrupt on an admitted physical GV100 PF.
///
/// # Safety
/// The caller must retain the live D0/BAR lease, exclude teardown, and supply
/// the selected legacy timer mode and its IRQ-safe callback for this GPU.
/// The mode and callback registration must stay valid across the call.
/// Other paths modifying PTIMER interrupt state must share the timer lock.
pub(crate) unsafe fn service_interrupt<F: FnOnce()>(
    pci: &super::pci::LinuxPci,
    kind: interrupt::Kind,
    callback: Option<F>,
) -> Result<bool, NvStatus> {
    // SAFETY: Caller upholds the `# Safety` contract above (live D0/BAR lease, teardown excluded,
    // and timer lock serialization for `pci.irq_registers()`).
    unsafe { interrupt::service_legacy(&mut pci.irq_registers(), kind, callback) }
}

/// Service PTIMER when the live legacy FIFO deadline callback is registered.
/// Some records the outcome of an acknowledged interrupt's callback,
/// including callback failure. The outer error is a transport failure.
///
/// # Safety
/// The caller satisfies `service_interrupt` and pins this FIFO, clock mode
/// and thread state to the same admitted PCI owner until dispatch returns.
pub(crate) unsafe fn service_fifo_interrupt(
    pci: &super::pci::LinuxPci,
    kind: interrupt::Kind,
    fifo: &mut impl deadline::Owner,
    mode: deadline::Mode,
) -> Result<Option<Result<(), NvStatus>>, NvStatus> {
    // SAFETY: Caller upholds the `# Safety` contract above, satisfying `service_interrupt`'s
    // preconditions while `fifo` and `mode` remain pinned to `pci`.
    unsafe {
        let mut expiry = None;
        service_interrupt(
            pci,
            kind,
            Some(|| expiry = Some(deadline::service(fifo, mode))),
        )?;
        Ok(expiry)
    }
}

pub trait Diagnostics {
    fn timer_control_diagnostic(&mut self, event: Diagnostic) -> Result<(), NvStatus>;
}
pub struct InitBackend<D: Diagnostics> {
    clock: LinuxClock,
    diagnostics: D,
    // Last field: diagnostic destruction must finish before the final GPU/
    // module pin is released. Diagnostics execute/drop under this same lock
    // and must not recursively acquire it.
    registers: LockedGpuRegisters,
}
impl<D: Diagnostics> InitBackend<D> {
    /// The kind comes from this same locked timer's actual +248 policy.
    pub fn callback_interrupt_pending(
        &mut self,
        kind: nv_rs_core::gpu::timer::interrupt::Kind,
    ) -> Result<bool, NvStatus> {
        nv_rs_core::gpu::timer::interrupt::pending(self, kind)
    }
    /// Restore only the selected enable bit and actual timer+251d marker.
    /// Scheduling and the rest of StateLoad remain separate required work.
    pub fn enable_callback_interrupt(
        &mut self,
        state: &mut nv_rs_core::gpu::timer::interrupt::State,
        kind: nv_rs_core::gpu::timer::interrupt::Kind,
    ) -> Result<nv_rs_core::gpu::bringup::ExecutedStatus, NvStatus> {
        nv_rs_core::gpu::timer::interrupt::enable(self, state, kind)
    }
    /// # Safety
    /// Same actual selected GV100 physical PF, initialized access routing and
    /// policy locks as GpuLease::lock_register_io. Boot identity does not prove
    /// PF/runtime eligibility. The original register interfaces for all used
    /// offsets must resolve to this PCI BAR; an actual display-owned or
    /// multi-GPU register route requires its own retained provider. Keep this
    /// guard on its acquisition task.
    pub unsafe fn acquire(
        gpu: &GpuLease,
        runtime: RuntimeVariant,
        diagnostics: D,
    ) -> Result<Self, i32> {
        // SAFETY: Caller upholds the `# Safety` contract above (same preconditions as
        // `GpuLease::lock_register_io`), and GV100 PF identity is checked before locking.
        unsafe {
            if runtime != RuntimeVariant::PfMonolithic || gpu.identity()? != (0x14, 0) {
                return Err(-95);
            }
            Ok(Self {
                registers: gpu.lock_register_io()?,
                clock: LinuxClock,
                diagnostics,
            })
        }
    }
}
impl<D: Diagnostics> RegisterIo for InitBackend<D> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.registers.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
}
impl<D: Diagnostics> init::Io for InitBackend<D> {
    fn system_time(&mut self) -> Result<SystemTime, NvStatus> {
        Ok(self.clock.system_time())
    }
    fn diagnostic(&mut self, event: Diagnostic) -> Result<(), NvStatus> {
        self.diagnostics.timer_control_diagnostic(event)
    }
}
