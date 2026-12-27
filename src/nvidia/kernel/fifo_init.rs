//! Owned kernel bridge for recovered GV100 FIFO initialization leaves.
//! Capacity and completed leaf writes are not initialized-engine capabilities.
use crate::{
    fifo_ids::{self, FifoNamespace},
    gpu::{GpuLease, LockedGpuRegisters},
    pci::LinuxPci,
};
use core::num::NonZeroU32;
use nv_rs_abi::NvStatus;
use nv_rs_core::fifo::init::{self, Capacity, InterruptMasks, RegisterOverride, Scheduling};
use nv_rs_core::fifo::preempt;
use nv_rs_core::fifo::{switch, timeslice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Gpu(i32),
    ForeignGpu,
    Executed(NvStatus),
    UnsupportedCapacity,
}
/// Actual selected BIF+318 body, selected BAR0 config-shadow reads and BAR0
/// store under the existing operation guard. No raw PCI access escapes.
///
/// # Safety
/// pci is the genuine driver-owned lease for gpu. Actual selected GV100 PF
/// constructor/StateLoad and controller ownership remains held by the caller;
/// this leaf does not admit a device/channel or replace engine initialization.
pub unsafe fn initialize_bif_fifo(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    pci: *mut core::ffi::c_void,
) -> Result<(), Error> {
    validate(gpu, operation)?;
    if !gpu.matches_pci(pci) {
        return Err(Error::ForeignGpu);
    }
    init::initialize_bif_fifo_shadow(operation).map_err(Error::Executed)
}
/// Actual one-time CHID/TSG count discovery tied to the retained GPU owner.
/// No fabricated count is accepted by the namespace factory below.
pub struct DiscoveredCapacity {
    gpu: GpuLease,
    capacity: Capacity,
}
impl DiscoveredCapacity {
    /// # Safety
    /// The factory has selected actual GV100 monolithic PF KernelFifo/OBJFIFO
    /// shared CHRAM (005912/005970 runtime2/chip35). BAR0 is accessible under
    /// this borrowed operation guard, and registry_override is the actual
    /// completed RmNumFifos lookup, not guessed absence. This must be the one
    /// uncached CHID-manager count calculation before namespace publication.
    /// Chip identity alone proves none of those runtime prerequisites.
    pub unsafe fn discover(
        gpu: &GpuLease,
        operation: &mut LockedGpuRegisters,
        registry_override: Option<u32>,
    ) -> Result<Self, Error> {
        validate(gpu, operation)?;
        let capacity =
            init::read_capacity(operation, registry_override).map_err(Error::Executed)?;
        // Existing first-native ID owner represents at most2048 channels. Do
        // not clamp a larger actual count or substitute the Nouveau4096 count.
        if capacity.channels > 2048 {
            return Err(Error::UnsupportedCapacity);
        }
        Ok(Self {
            gpu: gpu.try_clone().map_err(Error::Gpu)?,
            capacity,
        })
    }
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }
    pub fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        self.gpu.same_owner(gpu)
    }
    /// # Safety
    /// Exactly one namespace is installed for this actual initialized FIFO.
    /// All driver-internal/native channels reserve IDs in it before use; there
    /// are no independently allocated live channels/TSGs. The external owner
    /// must close this self-pinning child before releasing its driver base ref.
    /// Caller must release the borrowed discovery operation guard first.
    pub unsafe fn into_namespace(self) -> Result<FifoNamespace, fifo_ids::CreationFailure> {
        // SAFETY: Caller upholds the `# Safety` contract above (single namespace for this
        // initialized FIFO, no borrowed discovery operation guard held).
        unsafe { FifoNamespace::attach_gv100(self.gpu, self.capacity.groups as u16) }
    }
}
fn validate(gpu: &GpuLease, operation: &LockedGpuRegisters) -> Result<(), Error> {
    if !operation.matches_gpu(gpu) {
        return Err(Error::ForeignGpu);
    }
    if gpu.identity().map_err(Error::Gpu)? != (0x14, 0) {
        return Err(Error::Gpu(-95));
    }
    Ok(())
}

/// # Safety
/// The actual selected GV100 PF runlist and timeout are caller-owned. Pin
/// D0 and BAR0, serialize command issue and polling against reset/removal,
/// and admit direct BAR routing. Any recovery provider must be IRQ-safe and
/// reuse this register route. Use the same request, services and owner when
/// polling after an issue-only call or a bounded Pending result.
pub(crate) unsafe fn preempt_runlist(
    gpu: &GpuLease,
    pci: &LinuxPci,
    request: &mut preempt::Request,
    policy: &preempt::Policy,
    services: &mut dyn preempt::Services,
    poll_limit: Option<NonZeroU32>,
) -> Result<preempt::Wait, NvStatus> {
    // SAFETY: Caller upholds the `# Safety` contract above (D0/BAR0 pinned, serialized against
    // reset/removal, direct BAR routing admitted), and `gpu.matches_pci` is verified before access.
    unsafe {
        if gpu.identity() != Ok((0x14, 0)) || !gpu.matches_pci(pci.token()) {
            return Err(NvStatus(0x40));
        }
        let mut registers = pci.irq_registers();
        match request.phase() {
            preempt::Phase::New => {
                let issued = request.issue(&mut registers, policy, services)?;
                if issued.status() != NvStatus::OK {
                    return Ok(preempt::Wait::Complete(issued));
                }
            }
            preempt::Phase::Issued => {}
            _ => return Err(NvStatus(0x40)),
        }
        match poll_limit {
            Some(limit) => request.wait(&mut registers, services, limit),
            None => Ok(preempt::Wait::Pending),
        }
    }
}

/// # Safety
/// Only the actual GV100 PF TSG and the serialized admitted direct BAR route
/// may enter here. Keep its lock when required by GPU policy, its member and
/// fallback storage, runlist, D0 lease and IRQ-safe operations live. A Rearm
/// result transfers control to the rearm callback after unlocking the group.
pub(crate) unsafe fn expire_group(
    gpu: &GpuLease,
    pci: &LinuxPci,
    ops: &mut dyn switch::Operations,
    group: &mut switch::Group,
    members: &mut [timeslice::Member],
    fallback: &mut timeslice::Member,
) -> Result<switch::Outcome, NvStatus> {
    // SAFETY: Caller upholds the `# Safety` contract above (serialized admitted direct BAR route
    // with live D0 lease and TSG state), and `gpu.matches_pci` is verified before access.
    unsafe {
        if gpu.identity() != Ok((0x14, 0)) || !gpu.matches_pci(pci.token()) {
            return Err(NvStatus(0x40));
        }
        switch::expire(&mut pci.irq_registers(), ops, group, members, fallback)
    }
}
/// Actual selected028025 register children +660/1d0/128. This does not execute
/// the global interrupt-tree reset helpers or establish controller readiness.
///
/// # Safety
/// Actual selected PF runtime plus exclusive reset ownership and initialized
/// interrupt-controller/removal synchronization are retained by the caller.
/// Masks are027874's actual GPU911/93b policy; pbdmas is actual KernelFifo+288
/// metadata; overrides borrows the genuine owned GPU6a38/6a40 table. Hardware
/// IRQ consumers and producers remain masked/stopped as required by that owner.
/// No default empty table, count2 or physical-GPU profile is inferred here.
/// A failed write may have reached hardware: caller must retain the reset graph
/// and recover before exposing any channel. Guard is reused, never reacquired.
pub unsafe fn reset_register_children(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    masks: InterruptMasks,
    pbdmas: u8,
    overrides: &[RegisterOverride],
) -> Result<(), Error> {
    validate(gpu, operation)?;
    init::initialize_interrupts(operation, masks).map_err(Error::Executed)?;
    init::initialize_pbdma_interrupts(operation, pbdmas).map_err(Error::Executed)?;
    init::apply_register_overrides(operation, overrides).map_err(Error::Executed)
}
/// # Safety
/// Enclosing028308 reset/runlist/interrupt-controller stages are complete and
/// held by the caller, on this exact selected GPU; actual PBDMA count and
/// constructor timeout fields supplied. This is only the concrete +640/508/518
/// tail, not completion of the whole FIFO StateLoad or GR/TSG initialization.
pub unsafe fn load_timeout_tail(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    pbdmas: u8,
    timeout: u32,
    flag_7c7: bool,
) -> Result<(), Error> {
    validate(gpu, operation)?;
    init::initialize_timeouts(operation, pbdmas, timeout, flag_7c7).map_err(Error::Executed)
}
/// # Safety
/// Scheduling owns the actual engine-list and runlist stop/wait/resume graph.
/// Its methods must reuse this operation guard or equivalent already-held
/// serialization; they may not recursively acquire the GPU operation mutex.
/// The graph must remain retained on either scheduling or MMIO failure.
pub unsafe fn set_timeslice(
    gpu: &GpuLease,
    operation: &mut LockedGpuRegisters,
    scheduling: &mut impl Scheduling,
    enabled: bool,
    count: u32,
) -> Result<(), Error> {
    validate(gpu, operation)?;
    init::set_timeslice(operation, scheduling, enabled, count).map_err(Error::Executed)
}
