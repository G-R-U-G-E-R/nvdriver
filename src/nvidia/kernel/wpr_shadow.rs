//! Actual standalone native-GPU CPU-shadow configuration and owned VRAM access.
//! This does not require a proprietary/PF heap image. Explicit registry policy0,
//! an admitted unique framebuffer owner, the same operation guard and real
//! constructed WPR request metadata are required. No physical admission here.
use crate::{
    gpu::{GpuLease, LockedGpuRegisters},
    vram::{self, CpuMapping, Descriptor, VramOwner},
};
use core::{
    ffi::{c_char, c_void},
    mem::ManuallyDrop,
    num::NonZeroU64,
    ptr::NonNull,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    acr_image::{ServiceError, VramIo},
    wpr_shadow::{CpuCopyIo, Region, RequestInfo},
};
unsafe extern "C" {
    fn nv_rs_registry_open(out: *mut *mut c_void) -> i32;
    fn nv_rs_registry_read(
        context: *mut c_void,
        key: *const c_char,
        status: *mut u32,
        value: *mut u32,
    ) -> i32;
    fn nv_rs_registry_close(context: *mut c_void) -> i32;
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    State,
    ForeignOwner,
    Bounds,
    Kernel(i32),
    RegistryFallbackRequired(NvStatus),
    CopyEngineRequired(u32),
    Vram(ServiceError<vram::Error>),
}
pub struct PolicyFailure {
    pub error: Error,
    pub retained: NativeCpuPolicy,
}
/// Owns the actual Linux module-option registry snapshot and a live GPU lease.
/// Invalid-context close preserves both; Drop then intentionally retains them.
pub struct NativeCpuPolicy {
    gpu: Option<ManuallyDrop<GpuLease>>,
    context: Option<NonNull<c_void>>,
    configured: Option<u32>,
}
impl NativeCpuPolicy {
    pub fn read(gpu: GpuLease) -> Result<Self, PolicyFailure> {
        let mut owner = Self {
            gpu: Some(ManuallyDrop::new(gpu)),
            context: None,
            configured: None,
        };
        let result = owner.initialize();
        match result {
            Ok(()) => Ok(owner),
            Err(error) => {
                let _ = owner.close();
                Err(PolicyFailure {
                    error,
                    retained: owner,
                })
            }
        }
    }
    fn initialize(&mut self) -> Result<(), Error> {
        self.gpu()?.identity().map_err(Error::Kernel)?;
        let mut context = core::ptr::null_mut();
        // SAFETY: `&mut context` is a valid aligned out-pointer; `nv_rs_registry_open`
        // initializes it with an owned registry snapshot handle on returning 0.
        let code = unsafe { nv_rs_registry_open(&mut context) };
        if code != 0 {
            return Err(Error::Kernel(code));
        }
        self.context = Some(NonNull::new(context).ok_or(Error::Kernel(-14))?);
        let mut status = 0x40;
        let mut value = 0;
        // SAFETY: `context` is the live handle just opened above, the key is a static
        // NUL-terminated C string literal, and `&mut status`/`&mut value` are valid out-pointers.
        let code = unsafe {
            nv_rs_registry_read(
                context,
                c"RMAcrUseCeForShadowCopy".as_ptr(),
                &mut status,
                &mut value,
            )
        };
        if code != 0 {
            return Err(Error::Kernel(code));
        }
        if status != 0 {
            return Err(Error::RegistryFallbackRequired(NvStatus(status)));
        }
        if value as u8 != 0 {
            return Err(Error::CopyEngineRequired(value));
        }
        self.configured = Some(value);
        Ok(())
    }
    fn gpu(&self) -> Result<&GpuLease, Error> {
        Ok(self.gpu.as_ref().ok_or(Error::State)?)
    }
    pub fn value(&self) -> Result<u32, Error> {
        self.configured.ok_or(Error::State)
    }
    fn validate(&self, vram: &VramOwner, guard: &LockedGpuRegisters) -> Result<(), Error> {
        self.value()?;
        let gpu = self.gpu()?;
        gpu.identity().map_err(Error::Kernel)?;
        if !vram.matches_gpu(gpu) || !guard.matches_gpu(gpu) {
            return Err(Error::ForeignOwner);
        }
        Ok(())
    }
    pub fn close(&mut self) -> Result<(), Error> {
        if let Some(context) = self.context {
            // SAFETY: `context` is the live registry handle owned by `self.context`;
            // it is cleared immediately on `code == 0` so it is closed at most once.
            let code = unsafe { nv_rs_registry_close(context.as_ptr()) };
            if code != 0 {
                return Err(Error::Kernel(code));
            }
            self.context = None;
        }
        self.configured = None;
        if let Some(mut gpu) = self.gpu.take() {
            // SAFETY: `gpu` was moved out via `take()` after closing the registry handle
            // and is dropped at most once.
            unsafe { ManuallyDrop::drop(&mut gpu) }
        }
        Ok(())
    }
}
impl Drop for NativeCpuPolicy {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
/// Required actual constructed WPR request list/suballocations. The selected
/// core016932 helper is available for its implementation. There is no empty or
/// success implementation installed when engine firmware placement is missing.
pub trait RequestProvider {
    fn lookup(
        &mut self,
        vram: &VramOwner,
        regions: &[Option<Region<Descriptor>>; 2],
    ) -> Result<RequestInfo, ServiceError<Error>>;
}
pub struct Buffer {
    pointer: Option<NonNull<u8>>,
    bytes: usize,
}
pub struct SingleGroup {
    gpu: GpuLease,
    visited: bool,
}

/// Borrows the operation guard instead of taking the same GPU mutex again.
/// Every VRAM/mapping token stays owned by the core Gather transaction.
pub struct SingleDeviceIo<'a, 'b, 'c, 'd> {
    policy: &'a NativeCpuPolicy,
    vram: &'b mut VramOwner,
    guard: &'c mut LockedGpuRegisters,
    requests: &'d mut dyn RequestProvider,
}
impl<'a, 'b, 'c, 'd> SingleDeviceIo<'a, 'b, 'c, 'd> {
    /// # Safety
    /// This admitted initialization scope has exactly one actual GPU and no SLI,
    /// remote/P2P framebuffer writers or shared-context targets. Memory-controller
    /// initialization, old-writer/console quiescence and unique heap admission
    /// must already satisfy VramOwner's contract. No fact is inferred from BOOT.
    pub unsafe fn new_single_device(
        policy: &'a NativeCpuPolicy,
        vram: &'b mut VramOwner,
        guard: &'c mut LockedGpuRegisters,
        requests: &'d mut dyn RequestProvider,
    ) -> Result<Self, Error> {
        policy.validate(vram, guard)?;
        Ok(Self {
            policy,
            vram,
            guard,
            requests,
        })
    }
    /// Release only after all hardware users are drained; VramOwner enforces
    /// actual mapping/GPU pins and retains failed tokens.
    pub fn release_descriptor(&mut self, allocation: &mut Descriptor) -> Result<(), Error> {
        self.vram.release(allocation).map_err(Error::Vram)
    }
    fn check(&self) -> Result<(), Error> {
        self.policy.validate(self.vram, self.guard)
    }
}
impl CpuCopyIo for SingleDeviceIo<'_, '_, '_, '_> {
    type Allocation = Descriptor;
    type Mapping = CpuMapping;
    type Buffer = Buffer;
    type Group = SingleGroup;
    type Gpu = GpuLease;
    type Unavailable = Error;
    fn parent_identity(&self) -> Option<NonZeroU64> {
        None
    } // native affinity uses actual leases, not PF namespaces
    fn bytes(&self, allocation: &Descriptor) -> Result<u64, Error> {
        self.check()?;
        let range = self
            .vram
            .physical_range(allocation)
            .map_err(|e| Error::Vram(ServiceError::Unavailable(e)))?;
        Ok(range.end - range.start)
    }
    fn physical_at(&mut self, allocation: &Descriptor, offset: u64) -> Result<u64, Error> {
        self.check()?;
        let range = self
            .vram
            .physical_range(allocation)
            .map_err(|e| Error::Vram(ServiceError::Unavailable(e)))?;
        if offset >= range.end - range.start {
            return Err(Error::Bounds);
        }
        range.start.checked_add(offset).ok_or(Error::Bounds)
    }
    fn allocate_buffer(&mut self, bytes: u32) -> Result<Option<Buffer>, Error> {
        self.check()?;
        if bytes == 0 {
            return Err(Error::Bounds);
        }
        // SAFETY: `bytes` is non-zero; `nv_rs_clock_store_alloc` returns either null or a
        // freshly allocated zeroed `bytes`-byte kernel buffer owned by the returned `Buffer`.
        let pointer = NonNull::new(unsafe { nv_rs_clock_store_alloc(bytes as usize) }.cast());
        Ok(pointer.map(|p| Buffer {
            pointer: Some(p),
            bytes: bytes as usize,
        }))
    }
    fn release_buffer(&mut self, buffer: &mut Buffer) -> Result<(), Error> {
        if let Some(pointer) = buffer.pointer {
            // SAFETY: `pointer` was allocated by `nv_rs_clock_store_alloc` in `allocate_buffer`,
            // `&mut Buffer` guarantees no active slice borrows exist, and `buffer.pointer` is
            // cleared on `code == 0` so it is freed at most once.
            let code = unsafe { nv_rs_clock_store_free(pointer.as_ptr().cast()) };
            if code != 0 {
                return Err(Error::Kernel(code));
            }
            buffer.pointer = None;
            buffer.bytes = 0;
        }
        Ok(())
    }
    fn begin_group(&mut self) -> Result<SingleGroup, Error> {
        self.check()?;
        Ok(SingleGroup {
            gpu: self.policy.gpu()?.try_clone().map_err(Error::Kernel)?,
            visited: false,
        })
    }
    fn next_gpu(&mut self, group: &mut SingleGroup) -> Result<Option<GpuLease>, Error> {
        self.check()?;
        if !group.gpu.same_owner(self.policy.gpu()?) {
            return Err(Error::ForeignOwner);
        }
        if group.visited {
            return Ok(None);
        }
        group.visited = true;
        Ok(Some(group.gpu.try_clone().map_err(Error::Kernel)?))
    }
    fn should_copy(&mut self, group: &mut SingleGroup, gpu: &GpuLease) -> Result<bool, Error> {
        self.check()?;
        if !group.gpu.same_owner(self.policy.gpu()?) || !gpu.same_owner(&group.gpu) {
            return Err(Error::ForeignOwner);
        }
        Ok(true)
    }
    fn end_group(&mut self, group: &mut SingleGroup) -> Result<(), Error> {
        if !group.gpu.same_owner(self.policy.gpu()?) {
            return Err(Error::ForeignOwner);
        }
        Ok(())
    }
    fn map(
        &mut self,
        gpu: &GpuLease,
        allocation: &mut Descriptor,
    ) -> Result<Option<CpuMapping>, Error> {
        self.check()?;
        if !gpu.same_owner(self.policy.gpu()?) {
            return Err(Error::ForeignOwner);
        }
        match self.vram.map_cpu(allocation) {
            Ok(mapping) => Ok(Some(mapping)),
            Err(ServiceError::Executed(_)) => Ok(None),
            Err(e) => Err(Error::Vram(e)),
        }
    }
    fn read(
        &mut self,
        mapping: &mut CpuMapping,
        buffer: &mut Buffer,
        bytes: u32,
    ) -> Result<(), Error> {
        self.check()?;
        if bytes as usize > buffer.bytes {
            return Err(Error::Bounds);
        }
        let pointer = buffer.pointer.ok_or(Error::State)?;
        let destination =
            // SAFETY: `pointer` is a live zeroed `buffer.bytes`-byte allocation from
            // `nv_rs_clock_store_alloc`, `bytes as usize <= buffer.bytes` was checked above,
            // and `&mut Buffer` guarantees exclusive access.
            unsafe { core::slice::from_raw_parts_mut(pointer.as_ptr(), bytes as usize) };
        self.vram
            .read_with_operation(mapping, destination, self.guard)
            .map_err(Error::Vram)
    }
    fn write(
        &mut self,
        mapping: &mut CpuMapping,
        buffer: &Buffer,
        bytes: u32,
    ) -> Result<(), Error> {
        self.check()?;
        if bytes as usize > buffer.bytes {
            return Err(Error::Bounds);
        }
        let pointer = buffer.pointer.ok_or(Error::State)?;
        // SAFETY: `pointer` is a live zeroed `buffer.bytes`-byte allocation from
        // `nv_rs_clock_store_alloc`, `bytes as usize <= buffer.bytes` was checked above,
        // and `&Buffer` prevents concurrent mutation while the slice is borrowed.
        let source = unsafe { core::slice::from_raw_parts(pointer.as_ptr(), bytes as usize) };
        self.vram
            .copy_with_operation(mapping, source, self.guard)
            .map_err(Error::Vram)
    }
    fn unmap(
        &mut self,
        allocation: &mut Descriptor,
        mapping: &mut CpuMapping,
        flags: u32,
    ) -> Result<(), Error> {
        self.vram
            .unmap_cpu(allocation, mapping, flags)
            .map_err(Error::Vram)
    }
    fn request_info(
        &mut self,
        regions: &[Option<Region<Descriptor>>; 2],
    ) -> Result<RequestInfo, ServiceError<Error>> {
        self.requests.lookup(self.vram, regions)
    }
}
#[cfg(feature = "codegen_audit")]
mod audit {
    use super::*;
    use nv_rs_core::gpu::wpr_shadow;
    #[unsafe(no_mangle)]
    pub static NV_RS_AUDIT_NATIVE_WPR_POLICY_READ: fn(
        GpuLease,
    )
        -> Result<NativeCpuPolicy, PolicyFailure> = NativeCpuPolicy::read;
    #[unsafe(no_mangle)]
    pub static NV_RS_AUDIT_NATIVE_WPR_POLICY_CLOSE: fn(&mut NativeCpuPolicy) -> Result<(), Error> =
        NativeCpuPolicy::close;
    #[unsafe(no_mangle)]
    pub static NV_RS_AUDIT_NATIVE_WPR_GATHER: fn(
        &mut wpr_shadow::Gather<SingleDeviceIo<'_, '_, '_, '_>>,
        &mut [u8; 0x78],
        wpr_shadow::Limits,
    ) -> Result<
        wpr_shadow::Receipt,
        wpr_shadow::Error<Error>,
    > = gather;
    fn gather<'a, 'b, 'c, 'd>(
        session: &mut wpr_shadow::Gather<SingleDeviceIo<'a, 'b, 'c, 'd>>,
        output: &mut [u8; 0x78],
        limits: wpr_shadow::Limits,
    ) -> Result<wpr_shadow::Receipt, wpr_shadow::Error<Error>> {
        session.run_cpu_shadow(output, limits)
    }
}
