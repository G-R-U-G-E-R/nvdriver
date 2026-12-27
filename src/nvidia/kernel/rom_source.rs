//! Source-prefix policy on an actually owned GPU, before acquiring an image.
use crate::gpu::GpuLease;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{registers::RegisterIo, rom_source, RuntimeVariant};
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Unavailable(i32),
    Factory(NvStatus),
    Stage(rom_source::Error),
    /// State already committed before removal was observed; caller retains it.
    Removed {
        error: i32,
        queried: u8,
    },
}
/// # Safety
/// runtime and state belong to the actual owning VBIOS factory. The optional
/// display facts come from that same owned object graph, and its interface is
/// the actual Display3d38+50 register route, retained/synchronized through this
/// call. The GPU operation guard drains removal; producer quiescence and display
/// internal synchronization remain required. This selects no winning image.
pub unsafe fn initialize<D: RegisterIo>(
    owner: &GpuLease,
    runtime: RuntimeVariant,
    state: &mut rom_source::State,
    display: Option<rom_source::Display<'_, D>>,
) -> Result<u8, Error> {
    // SAFETY: Caller upholds the `# Safety` contract above (`owner` is a valid `GpuLease` and
    // calling context does not recursively hold the GPU register lock).
    unsafe {
        let mut boot = owner.lock_register_io().map_err(Error::Unavailable)?;
        let (architecture, implementation) = owner.identity().map_err(Error::Unavailable)?;
        let selection = rom_source::Selection::select(architecture, implementation, runtime)
            .map_err(Error::Factory)?;
        let queried =
            rom_source::initialize(selection, state, &mut boot, display).map_err(Error::Stage)?;
        if let Err(error) = owner.identity() {
            return Err(Error::Removed { error, queried });
        }
        Ok(queried)
    }
}
