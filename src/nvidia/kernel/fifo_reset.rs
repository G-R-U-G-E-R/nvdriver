//! Retained selected MC-domain4 reset owner. Completion is scoped to this
//! original reset path, never a FIFO/GR/channel admission capability.
use crate::gpu::{GpuLease, LockedGpuRegisters};
use core::mem::ManuallyDrop;
use nv_rs_abi::NvStatus;
use nv_rs_core::fifo::reset::{self, Phase, State};

/// # Safety
/// Owner retains the actual selected MC/BIF/KernelBif/Bus/controller graph and
/// real OS/TMR services for this exact GPU. It exclusively owns Bus668 and
/// GPU96c mutations for the operation; matches_gpu checks storage identity.
/// Its Drop/close cannot release producers or DMA referenced by a pending
/// reset. Successful close means those references are genuinely retired.
/// Delay/metadata/diagnostic methods execute the real corresponding services,
/// without reacquiring the GPU operation lock supplied to the reset.
pub unsafe trait Dependencies: reset::Services {
    fn matches_gpu(&self, gpu: &GpuLease) -> bool;
    fn bus_interrupt_mask(&self) -> u32;
    fn close(&mut self) -> Result<(), NvStatus>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    State,
    ForeignGpu,
    Gpu(i32),
    Executed(NvStatus),
}
pub struct Failure<D: Dependencies> {
    pub error: Error,
    pub owner: Domain4<D>,
}
pub struct Domain4<D: Dependencies> {
    dependencies: Option<ManuallyDrop<D>>,
    state: State,
    // Last; explicit close drops dependency module code before releasing pin.
    gpu: Option<ManuallyDrop<GpuLease>>,
}
impl<D: Dependencies> Domain4<D> {
    /// # Safety
    /// Actual factory selected GV100 PF MC130043609, BIF608/610 and Bus220;
    /// dependencies owns the real initialized interrupt/controller services.
    /// No inference from chip tuple or caller readiness boolean is sufficient.
    #[allow(clippy::result_large_err)] // retain every controller/module owner
    pub unsafe fn new(gpu: GpuLease, dependencies: D) -> Result<Self, Failure<D>> {
        let owner = Self {
            state: State::new(dependencies.bus_interrupt_mask()),
            dependencies: Some(ManuallyDrop::new(dependencies)),
            gpu: Some(ManuallyDrop::new(gpu)),
        };
        let result = owner.validate_owner();
        match result {
            Ok(()) => Ok(owner),
            Err(error) => Err(Failure { error, owner }),
        }
    }
    fn validate_owner(&self) -> Result<(), Error> {
        let gpu = self.gpu.as_ref().ok_or(Error::State)?;
        if gpu.identity().map_err(Error::Gpu)? != (0x14, 0) {
            return Err(Error::Gpu(-95));
        }
        if !self
            .dependencies
            .as_ref()
            .ok_or(Error::State)?
            .matches_gpu(gpu)
        {
            return Err(Error::ForeignGpu);
        }
        Ok(())
    }
    pub fn state(&self) -> State {
        self.state
    }
    /// # Safety
    /// Exclusive actual engine-reset authority: no active channel, DMA producer,
    /// concurrent PCI-command writer or IRQ consumer may race this reset.
    /// Caller owns the actual shutdown/interrupt synchronization protocol. The
    /// borrowed same-GPU operation guard is reused throughout; errors retain
    /// this complete graph and prohibit automatic restart or ordinary close.
    pub unsafe fn execute(&mut self, operation: &mut LockedGpuRegisters) -> Result<(), Error> {
        self.validate_owner()?;
        if !operation.matches_gpu(self.gpu.as_ref().ok_or(Error::State)?) {
            return Err(Error::ForeignGpu);
        }
        reset::run(
            operation,
            &mut **self.dependencies.as_mut().ok_or(Error::State)?,
            &mut self.state,
        )
        .map_err(Error::Executed)
    }
    /// Explicit failure recovery; not original success or permission to submit.
    ///
    /// # Safety
    /// Actual engines, all producers, IRQ/deferred work and address translation
    /// have been quiesced and the parent controller authorizes restoration of
    /// saved PMC/PCI DWORDs. No raw stale value may be replayed after device
    /// replacement or removal. On any failed store retain this owner for retry.
    pub unsafe fn restore_after_quiescence(
        &mut self,
        operation: &mut LockedGpuRegisters,
    ) -> Result<(), Error> {
        self.validate_owner()?;
        if self.state.phase != Phase::Failed {
            return Err(Error::State);
        }
        if !operation.matches_gpu(self.gpu.as_ref().ok_or(Error::State)?) {
            return Err(Error::ForeignGpu);
        }
        if let Some(pmc) = self.state.saved_pmc {
            operation.write(0x200, pmc).map_err(Error::Gpu)?;
        }
        if let Some(command) = self.state.saved_command {
            operation.write(0x88004, command).map_err(Error::Gpu)?;
        }
        if self.state.fifo_enabled.is_some() {
            self.dependencies
                .as_mut()
                .ok_or(Error::State)?
                .set_fifo_enabled(true);
            self.state.fifo_enabled = Some(true);
        }
        self.state.phase = Phase::Recovered;
        Ok(())
    }
    /// No GPU operation mutex may be held by caller. Failed reset cannot release
    /// its graph until explicit real quiescence/recovery above has succeeded.
    pub fn close(&mut self) -> Result<(), Error> {
        if self.gpu.is_none() {
            return Ok(());
        }
        if !matches!(
            self.state.phase,
            Phase::New | Phase::Complete | Phase::Recovered
        ) {
            return Err(Error::State);
        }
        self.dependencies
            .as_mut()
            .ok_or(Error::State)?
            .close()
            .map_err(Error::Executed)?;
        if let Some(mut dependencies) = self.dependencies.take() {
            // SAFETY: `dependencies.close()` succeeded above and `Option::take()` moved ownership
            // exclusively to this local, so dropping it once cannot alias or double-drop.
            unsafe {
                ManuallyDrop::drop(&mut dependencies);
            }
        }
        if let Some(mut gpu) = self.gpu.take() {
            // SAFETY: `dependencies` has already been closed and dropped above, and `Option::take()`
            // moved `gpu` exclusively to this local, so dropping it once cannot alias or double-drop.
            unsafe {
                ManuallyDrop::drop(&mut gpu);
            }
        }
        Ok(())
    }
}
