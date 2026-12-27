//! Shared immutable CPU GpuArch owner and actual keyed Rust architecture cache.
//! Exclusive registry borrowing replaces the original GPUMGR child-list mutex;
//! the parent must retain/serialize that registry through all GPU attachments.
use core::{
    ffi::c_void,
    mem::{self, ManuallyDrop},
    num::NonZeroU64,
    ptr::NonNull,
    sync::atomic::{fence, AtomicU32, Ordering},
};
use nv_rs_core::gpu::{
    gpu_arch::{Architecture, Key},
    legacy_hal::LegacyHal,
};
unsafe extern "C" {
    fn nv_rs_clock_store_process_context() -> bool;
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
}
struct Inner {
    references: AtomicU32,
    base: NonZeroU64,
    key: Key,
    image: [u8; 0x98],
    hal: LegacyHal,
}
pub struct GpuArchOwner {
    inner: Option<NonNull<Inner>>,
}
// Only immutable canonical bytes and an atomic reference count are shared.
// No callback, parent GPU borrow, native function pointer or module pin exists.
unsafe impl Send for GpuArchOwner {}
unsafe impl Sync for GpuArchOwner {}
impl GpuArchOwner {
    fn create(base: NonZeroU64, key: Key) -> Result<Self, i32> {
        // SAFETY: `nv_rs_clock_store_process_context` is a read-only kernel context check
        // with no pointer arguments or preconditions.
        if !unsafe { nv_rs_clock_store_process_context() } {
            return Err(-11);
        }
        let image = Architecture::prepare_image(base, key).map_err(|_| -95)?;
        let hal = LegacyHal::gv100(
            NonZeroU64::new(base.get().checked_add(0x100).ok_or(-75)?).ok_or(-75)?,
        )
        .map_err(|_| -95)?;
        let pointer = NonNull::new(
            // SAFETY: Process context was verified above; `nv_rs_clock_store_alloc` returns
            // either null or a zeroed `size_of::<Inner>()` kernel allocation suitable for `Inner`.
            unsafe { nv_rs_clock_store_alloc(mem::size_of::<Inner>()) }.cast::<Inner>(),
        )
        .ok_or(-12)?;
        // SAFETY: `pointer` is a freshly allocated, exclusively owned `Inner` buffer from
        // `nv_rs_clock_store_alloc`. Every field is initialized via raw field pointers before
        // any `&Inner` reference is formed, and `image.write` writes only within the 0x98-byte
        // `image` array via unaligned 8-byte stores.
        unsafe {
            // Initialize each final field directly. No reference to uninitialized
            // Inner/image is formed, no padding is read, and no large aggregate
            // temporary is copied into the allocation.
            let raw = pointer.as_ptr();
            core::ptr::addr_of_mut!((*raw).references).write(AtomicU32::new(1));
            core::ptr::addr_of_mut!((*raw).base).write(base);
            core::ptr::addr_of_mut!((*raw).key).write(key);
            core::ptr::addr_of_mut!((*raw).hal).write(hal);
            let bytes = core::ptr::addr_of_mut!((*raw).image).cast::<u8>();
            image.write(|offset, word| {
                bytes
                    .add(offset)
                    .cast::<u64>()
                    .write_unaligned(u64::from_ne_bytes(word));
            });
        }
        Ok(Self {
            inner: Some(pointer),
        })
    }
    fn inner(&self) -> Result<&Inner, i32> {
        // SAFETY: While `self.inner` is `Some`, this `GpuArchOwner` holds a live reference
        // count on the fully initialized, immutable `Inner` allocation.
        Ok(unsafe { self.inner.ok_or(-19)?.as_ref() })
    }
    pub fn try_clone(&self) -> Result<Self, i32> {
        let inner = self.inner()?;
        inner
            .references
            .try_update(Ordering::Acquire, Ordering::Relaxed, |n| {
                if n > 0 {
                    n.checked_add(1)
                } else {
                    None
                }
            })
            .map_err(|_| -75)?;
        Ok(Self { inner: self.inner })
    }
    pub fn logical_base(&self) -> Result<NonZeroU64, i32> {
        Ok(self.inner()?.base)
    }
    pub fn key(&self) -> Result<Key, i32> {
        Ok(self.inner()?.key)
    }
    pub fn with_legacy_hal<R>(&self, read: impl FnOnce(&LegacyHal) -> R) -> Result<R, i32> {
        Ok(read(&self.inner()?.hal))
    }
    pub fn method_value(&self, offset: u16) -> Result<u64, nv_rs_abi::NvStatus> {
        self.inner().map_err(|_| nv_rs_abi::NvStatus(0x40))?;
        Architecture::selected_method_value(offset)
    }
    pub fn with_image<R>(&self, read: impl FnOnce(&[u8; 0x98]) -> R) -> Result<R, i32> {
        Ok(read(&self.inner()?.image))
    }
    pub fn close(&mut self) -> Result<(), i32> {
        let Some(pointer) = self.inner else {
            return Ok(());
        };
        // SAFETY: `nv_rs_clock_store_process_context` is a read-only kernel context check
        // with no pointer arguments or preconditions.
        if !unsafe { nv_rs_clock_store_process_context() } {
            return Err(-11);
        }
        // SAFETY: `self.inner` holds a live reference count on the initialized `Inner`
        // allocation, so `pointer` remains valid through the atomic decrement below.
        let inner = unsafe { pointer.as_ref() };
        let previous = inner.references.fetch_sub(1, Ordering::Release);
        if previous == 1 {
            fence(Ordering::Acquire);
            // SAFETY: The acquire fence synchronizes with all prior releases, `previous == 1`
            // proves this is the final reference, process context was checked above, and
            // `pointer` came from `nv_rs_clock_store_alloc`. If freeing fails, the refcount is
            // restored to 1 and `self.inner` is retained.
            let error = unsafe { nv_rs_clock_store_free(pointer.as_ptr().cast()) };
            if error != 0 {
                inner.references.store(1, Ordering::Release);
                return Err(error);
            }
        }
        self.inner = None;
        Ok(())
    }
}
impl Drop for GpuArchOwner {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub struct ArchitectureRegistry<const N: usize> {
    namespace: NonZeroU64,
    slots: [Option<GpuArchOwner>; N],
    closed: bool,
}
impl<const N: usize> ArchitectureRegistry<N> {
    /// The module manager must not drop its cache base while a per-device
    /// constructor or graph still retains an architecture child.
    pub fn has_external_references(&self) -> Result<bool, i32> {
        for owner in self.slots.iter().flatten() {
            if owner.inner()?.references.load(Ordering::Acquire) != 1 {
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub const fn new(namespace: NonZeroU64) -> Self {
        Self {
            namespace,
            slots: [const { None }; N],
            closed: false,
        }
    }
    /// Exact031399 keyed lookup/create. Caller supplies the independently
    /// decoded normal-PCI factors and holds the actual parent registry lock.
    pub fn get_or_create(&mut self, key: Key) -> Result<GpuArchOwner, i32> {
        if self.closed {
            return Err(-19);
        }
        for owner in self.slots.iter().flatten() {
            if owner.key()? == key {
                return owner.try_clone();
            }
        }
        let index = self.slots.iter().position(Option::is_none).ok_or(-28)?;
        let base = self
            .namespace
            .get()
            .checked_add((index as u64).checked_mul(0x1000).ok_or(-75)?)
            .and_then(NonZeroU64::new)
            .ok_or(-75)?;
        let mut owner = ManuallyDrop::new(GpuArchOwner::create(base, key)?);
        let result = owner.try_clone();
        match result {
            Ok(reference) => {
                // SAFETY: `owner` is moved out of `ManuallyDrop` exactly once into the empty
                // slot and is never accessed or dropped again in this function.
                self.slots[index] = Some(unsafe { ManuallyDrop::take(&mut owner) });
                Ok(reference)
            }
            Err(error) => {
                // SAFETY: `owner` was not stored in `self.slots` and is dropped exactly once
                // on this error path before returning.
                unsafe { ManuallyDrop::drop(&mut owner) };
                Err(error)
            }
        }
    }
    pub fn close(&mut self) -> Result<(), i32> {
        self.closed = true;
        for slot in &mut self.slots {
            if let Some(owner) = slot {
                owner.close()?;
                *slot = None;
            }
        }
        Ok(())
    }
}
