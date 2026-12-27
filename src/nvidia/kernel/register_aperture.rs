//! Retained CPU register-aperture object, no GPU back-reference lease or MMIO.
use core::{
    ffi::c_void,
    num::{NonZeroU32, NonZeroU64},
    ptr::NonNull,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::register_aperture::PrimaryImage;
unsafe extern "C" {
    fn nv_rs_clock_store_process_context() -> bool;
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
}
pub(super) enum CreateError {
    Backend(i32),
    Executed(NvStatus),
}
pub(super) struct RegisterAperture {
    pointer: Option<NonNull<u8>>,
    logical: NonZeroU64,
}
impl RegisterAperture {
    pub(super) fn primary(
        logical: NonZeroU64,
        gpu: NonZeroU64,
        mapping: NonZeroU64,
        length: NonZeroU32,
    ) -> Result<Self, CreateError> {
        // SAFETY: `nv_rs_clock_store_process_context` checks kernel context flags with no pointer
        // arguments or lock preconditions.
        if !unsafe { nv_rs_clock_store_process_context() } {
            return Err(CreateError::Backend(-11));
        }
        let plan = PrimaryImage::new(logical, gpu, mapping, length)
            .map_err(|_| CreateError::Backend(-22))?;
        // SAFETY: Process context was verified above; `nv_rs_clock_store_alloc(0x88)` returns
        // either null or a uniquely owned zero-initialized `kvzalloc` allocation of 0x88 bytes.
        let pointer = NonNull::new(unsafe { nv_rs_clock_store_alloc(0x88) }.cast::<u8>())
            .ok_or(CreateError::Executed(NvStatus(0x51)))?;
        plan.write(|offset, value| {
            // SAFETY: `PrimaryImage::write` emits 8-byte-stepped offsets in `0..0x88`
            // (`offset + 8 <= 0x88`), within the exclusively owned 0x88-byte allocation above.
            unsafe {
                pointer
                    .as_ptr()
                    .add(offset)
                    .cast::<u64>()
                    .write_unaligned(value);
            }
        });
        Ok(Self {
            pointer: Some(pointer),
            logical,
        })
    }
    pub(super) fn logical_base(&self) -> NonZeroU64 {
        self.logical
    }
    pub(super) fn close(&mut self) -> Result<(), i32> {
        if let Some(pointer) = self.pointer {
            // SAFETY: `pointer` was returned by `nv_rs_clock_store_alloc` and is freed at most
            // once; `nv_rs_clock_store_free` refuses non-process context without freeing, and
            // `self.pointer` is cleared immediately on success.
            let error = unsafe { nv_rs_clock_store_free(pointer.as_ptr().cast()) };
            if error != 0 {
                return Err(error);
            }
            self.pointer = None;
        }
        Ok(())
    }
}
impl Drop for RegisterAperture {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
