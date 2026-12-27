//! Real heap-owned per-FIFO native channel/TSG namespace. IDs have a separate
//! opaque epoch from GPU identity, RM Device groups and GPU-instance numbers.
use crate::{gpu::GpuLease, pci::LinuxPci, timer};
use core::{
    cell::UnsafeCell,
    ffi::c_void,
    mem::{self, ManuallyDrop},
    ptr::{self, NonNull},
    sync::atomic::{AtomicU32, Ordering},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    fifo::{
        deadline::{self, Queue},
        ids::{self, Registry, Reservation},
    },
    gpu::timer::interrupt,
};
unsafe extern "C" {
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(p: *mut c_void) -> i32;
    fn nv_rs_clock_store_process_context() -> bool;
    fn nv_rs_pci_fifo_irq_lock(pci: *mut c_void) -> usize;
    fn nv_rs_pci_fifo_irq_unlock(pci: *mut c_void, flags: usize);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Gpu(i32),
    Context,
    Allocation,
    Busy,
    Closed,
    Ids(ids::Error),
    Deadline(deadline::Error),
    Published,
    Unpublished,
}
struct Stored {
    gpu: ManuallyDrop<GpuLease>,
    references: AtomicU32,
    ids: UnsafeCell<Registry>,
    deadlines: UnsafeCell<Queue>,
}
struct Lock<'a> {
    gpu: &'a GpuLease,
    flags: usize,
}
impl Drop for Lock<'_> {
    fn drop(&mut self) {
        // SAFETY: `Lock` is only constructed by `lock()` after `nv_rs_pci_fifo_irq_lock`
        // succeeded for `self.gpu.pci_token()`, returning `self.flags`; `self.gpu` remains live
        // for the borrow lifetime `'a` so unlocking restores IRQ state on the matching device.
        unsafe { nv_rs_pci_fifo_irq_unlock(self.gpu.pci_token(), self.flags) }
    }
}
fn lock(stored: &Stored) -> Lock<'_> {
    let gpu = &stored.gpu;
    Lock {
        gpu,
        // SAFETY: `stored.gpu` holds a live `GpuLease` for the entire lifetime of `Stored`,
        // so `gpu.pci_token()` is a valid live PCI device token for `nv_rs_pci_fifo_irq_lock`.
        flags: unsafe { nv_rs_pci_fifo_irq_lock(gpu.pci_token()) },
    }
}
pub struct FifoNamespace {
    pointer: Option<NonNull<Stored>>,
}
pub struct CreationFailure {
    pub error: Error,
    pub owner: Option<FifoNamespace>,
    pub gpu: Option<GpuLease>,
}
/// Drop rolls back only an unpublished reservation. After mark_gpu_visible the
/// complete reference is retained until explicit quiescence release; forgotten
/// cleanup deliberately blocks namespace close/module unload rather than reuse.
pub struct ChannelIds {
    pointer: NonNull<Stored>,
    token: Option<Reservation>,
    published: bool,
}
struct DeadlineOwner<'a, T, D> {
    stored: &'a Stored,
    timer: &'a mut T,
    expire: D,
}

impl<T: deadline::Timer, D: FnMut(u16) -> Result<(), NvStatus>> deadline::Owner
    for DeadlineOwner<'_, T, D>
{
    type Timer = T;

    fn with_lock<R>(&mut self, operation: impl FnOnce(&mut Queue, &mut T) -> R) -> R {
        let _lock = lock(self.stored);
        // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, serializing all access to
        // `self.stored.deadlines` for the duration of `operation`.
        operation(unsafe { &mut *self.stored.deadlines.get() }, self.timer)
    }

    fn expire(&mut self, group: u16) -> Result<(), NvStatus> {
        (self.expire)(group)
    }
}

impl FifoNamespace {
    /// # Safety
    /// This is the unique namespace attached to the actual selected GV100 PF
    /// FIFO owner (005970/971/972, runtime2/chip23). No second namespace for that
    /// FIFO may coexist. It must start before any internal/native channel is
    /// allocated; every such reservation uses this same owner. Never overlay
    /// an empty namespace on live hardware IDs from another allocator/driver.
    /// This lease-owning namespace belongs to the external
    /// initialized group/session graph. A parent storing it inside KernelGpu
    /// must explicitly close it before releasing its own driver base, avoiding
    /// a self-pinning cycle. groups is its actual selected group capacity, not the
    /// RM GPU-instance count, hardware ceiling, or guessed channel capacity.
    pub unsafe fn attach_gv100(gpu: GpuLease, groups: u16) -> Result<Self, CreationFailure> {
        // SAFETY: Process context is verified before calling `nv_rs_clock_store_alloc`, which
        // returns zeroed `kvzalloc` storage; `ids::Registry` and `deadline::Queue` are plain
        // integer/array types whose all-zero representation is valid (`Registry::EMPTY` /
        // `Queue::EMPTY`); `gpu` and `references` are initialized via raw pointers before
        // forming exclusive `&mut` references to `ids` and `deadlines` on this unpublished
        // allocation.
        unsafe {
            if !nv_rs_clock_store_process_context() {
                return Err(CreationFailure {
                    error: Error::Context,
                    owner: None,
                    gpu: Some(gpu),
                });
            }
            if gpu.identity() != Ok((0x14, 0)) {
                return Err(CreationFailure {
                    error: Error::Gpu(-19),
                    owner: None,
                    gpu: Some(gpu),
                });
            }
            if groups == 0 || groups > 4096 {
                return Err(CreationFailure {
                    error: Error::Ids(ids::Error::Argument),
                    owner: None,
                    gpu: Some(gpu),
                });
            }
            let pointer = match NonNull::new(
                nv_rs_clock_store_alloc(mem::size_of::<Stored>()).cast::<Stored>(),
            ) {
                Some(pointer) => pointer,
                None => {
                    return Err(CreationFailure {
                        error: Error::Allocation,
                        owner: None,
                        gpu: Some(gpu),
                    })
                }
            };
            let raw = pointer.as_ptr();
            // kvzalloc provides the two inert integer-only owners in place.
            ptr::addr_of_mut!((*raw).gpu).write(ManuallyDrop::new(gpu));
            ptr::addr_of_mut!((*raw).references).write(AtomicU32::new(1));
            let mut owner = Self {
                pointer: Some(pointer),
            };
            let initialized = (&mut *(*raw).ids.get())
                .initialize(groups)
                .map_err(Error::Ids)
                .and_then(|()| {
                    (&mut *(*raw).deadlines.get())
                        .initialize(groups)
                        .map_err(Error::Deadline)
                });
            if let Err(error) = initialized {
                let _ = owner.close();
                return Err(CreationFailure {
                    error,
                    owner: Some(owner),
                    gpu: None,
                });
            }
            Ok(owner)
        }
    }
    pub fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        self.pointer.is_some_and(|p| {
            // SAFETY: While `self.pointer` is `Some`, `FifoNamespace` owns a live reference
            // count on the initialized `Stored` allocation and `gpu` is immutable until `close`.
            unsafe { p.as_ref().gpu.same_owner(gpu) }
        })
    }
    /// Reserves a native channel/TSG ID pair from this namespace.
    ///
    /// Must be called from sleepable process context without holding any spinlock,
    /// RCU read-side lock, or the GPU operation mutex on the current task (required by
    /// `GpuLease::lock_register_io`, which is acquired solely to serialize against GPU
    /// removal without issuing BAR0 register accesses).
    pub fn reserve_native_pair(&self) -> Result<ChannelIds, Error> {
        // SAFETY: `nv_rs_clock_store_process_context` is a read-only kernel context check
        // with no pointer arguments or preconditions.
        if !unsafe { nv_rs_clock_store_process_context() } {
            return Err(Error::Context);
        }
        let pointer = self.pointer.ok_or(Error::Closed)?;
        // SAFETY: While `self.pointer` is `Some`, `FifoNamespace` owns a live reference count
        // on the initialized `Stored` allocation (`close` requires `&mut self`).
        let stored = unsafe { pointer.as_ref() };
        stored.gpu.identity().map_err(Error::Gpu)?;
        // SAFETY: Process context was checked above, no BAR0 MMIO reads/writes are issued
        // through `_operation`, `_operation` is dropped on this task before returning, and no
        // removal-held registry lock is acquired while holding it (only the leaf FIFO IRQ
        // spinlock). Callers must not hold a spinlock, RCU read-side lock, or the GPU
        // operation mutex when calling `reserve_native_pair`.
        let _operation = unsafe { stored.gpu.lock_register_io() }.map_err(Error::Gpu)?;
        let _lock = lock(stored);
        let refs = stored.references.load(Ordering::Relaxed);
        if refs == u32::MAX {
            return Err(Error::Busy);
        }
        // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, serializing all mutable access
        // to `stored.ids`.
        let token = unsafe { &mut *stored.ids.get() }
            .reserve_pair()
            .map_err(Error::Ids)?;
        stored.references.fetch_add(1, Ordering::Relaxed);
        Ok(ChannelIds {
            pointer,
            token: Some(token),
            published: false,
        })
    }
    pub fn live_count(&self) -> Result<usize, Error> {
        // SAFETY: While `self.pointer` is `Some`, `FifoNamespace` owns a live reference count
        // on the initialized `Stored` allocation.
        let stored = unsafe { self.pointer.ok_or(Error::Closed)?.as_ref() };
        let _lock = lock(stored);
        // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, synchronizing shared reads of
        // `stored.ids`.
        Ok(unsafe { &*stored.ids.get() }.live_count())
    }
    /// # Safety
    /// Timer is the actual clock and programming provider for this FIFO. It
    /// may access pinned D0 registers and must be safe with local IRQs disabled.
    pub unsafe fn rearm_deadlines(
        &self,
        timer: &mut impl deadline::Timer,
        mode: deadline::Mode,
    ) -> Result<(), NvStatus> {
        // SAFETY: While `self.pointer` is `Some`, `Stored` is live and initialized; `_lock`
        // holds the FIFO IRQ spinlock synchronizing shared access to `stored.deadlines`, and
        // caller's `# Safety` contract guarantees `timer` is IRQ-safe for this FIFO.
        unsafe {
            let stored = self.pointer.ok_or(NvStatus(0x40))?.as_ref();
            let _lock = lock(stored);
            deadline::rearm_locked(&*stored.deadlines.get(), timer, mode)
        }
    }

    /// # Safety
    /// Same admitted GV100 PF FIFO and thread context as the original callback.
    /// Retain the D0/BAR and namespace through service. Sample/program must
    /// be IRQ-safe under the FIFO lock and must not reacquire it. Expiry must
    /// pin the actual TSG during dispatch. The caller synchronizes all IRQs
    /// and callbacks with teardown and ID reuse.
    pub unsafe fn service_deadline_irq<T: deadline::Timer>(
        &self,
        pci: &LinuxPci,
        kind: interrupt::Kind,
        timer: &mut T,
        mode: deadline::Mode,
        expire: impl FnMut(u16) -> Result<(), NvStatus>,
    ) -> Result<Option<Result<(), NvStatus>>, NvStatus> {
        // SAFETY: While `self.pointer` is `Some`, `Stored` is live and initialized; `matches_pci`
        // verifies `pci` matches this namespace's GPU, and caller's `# Safety` contract
        // satisfies `timer::service_fifo_interrupt`'s IRQ and teardown preconditions.
        unsafe {
            let stored = self.pointer.ok_or(NvStatus(0x40))?.as_ref();
            if !stored.gpu.matches_pci(pci.token()) {
                return Err(NvStatus(0x40));
            }
            let mut owner = DeadlineOwner {
                stored,
                timer,
                expire,
            };
            timer::service_fifo_interrupt(pci, kind, &mut owner, mode)
        }
    }

    pub fn close(&mut self) -> Result<(), Error> {
        let Some(pointer) = self.pointer else {
            return Ok(());
        };
        // SAFETY: `nv_rs_clock_store_process_context` is a read-only kernel context check
        // with no pointer arguments or preconditions.
        if !unsafe { nv_rs_clock_store_process_context() } {
            return Err(Error::Context);
        }
        // SAFETY: While `self.pointer` is `Some`, `Stored` is live and initialized.
        let stored = unsafe { pointer.as_ref() };
        {
            let _lock = lock(stored);
            if stored.references.load(Ordering::Acquire) != 1
                // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, synchronizing shared reads
                // of `stored.ids`.
                || unsafe { &*stored.ids.get() }.live_count() != 0
                // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, synchronizing shared reads
                // of `stored.deadlines`.
                || unsafe { &*stored.deadlines.get() }.head().is_some()
            {
                return Err(Error::Busy);
            }
        }
        // No external reservation remains, and &mut self excludes admission.
        // Preserve GPU pin if the actual CPU allocator cannot free in context.
        // SAFETY: `references == 1` (observed with Acquire under `_lock`, which has now been
        // dropped) and `&mut self` prove no other reference to `Stored` exists; `gpu` is moved
        // out once and restored below if `nv_rs_clock_store_free` fails.
        let gpu = unsafe { ManuallyDrop::take(&mut (*pointer.as_ptr()).gpu) };
        // SAFETY: Process context was checked above, no other reference to `Stored` exists,
        // `gpu` has been taken out, and `pointer` was allocated by `nv_rs_clock_store_alloc`.
        let error = unsafe { nv_rs_clock_store_free(pointer.as_ptr().cast()) };
        if error != 0 {
            // SAFETY: `nv_rs_clock_store_free` returned an error without freeing `pointer`, so
            // `Stored` remains valid and `gpu` is written back in place for a later retry.
            unsafe {
                ptr::addr_of_mut!((*pointer.as_ptr()).gpu).write(ManuallyDrop::new(gpu));
            }
            return Err(Error::Context);
        }
        self.pointer = None;
        drop(gpu);
        Ok(())
    }
}
impl ChannelIds {
    /// Refresh the queued key for this reserved TSG. A caller that updates the
    /// hardware timer must rearm after the insertion interval is unlocked.
    pub fn schedule_deadline(&mut self, now: u64, interval: u32) -> Result<(), Error> {
        let group = self.group()?;
        if !self.published {
            return Err(Error::Unpublished);
        }
        // SAFETY: `self.group()?` verified `self.token.is_some()`, meaning this `ChannelIds`
        // holds a live reference count on `Stored` (preventing `FifoNamespace::close`).
        let stored = unsafe { self.pointer.as_ref() };
        self.cancel_deadline()?;
        let _lock = lock(stored);
        // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, serializing all mutable access
        // to `stored.deadlines`.
        unsafe { &mut *stored.deadlines.get() }
            .schedule(group, now, interval)
            .map_err(Error::Deadline)
    }

    pub fn cancel_deadline(&mut self) -> Result<bool, Error> {
        let group = self.group()?;
        // SAFETY: `self.group()?` verified `self.token.is_some()`, so this `ChannelIds` holds
        // a live reference count on `Stored`.
        let stored = unsafe { self.pointer.as_ref() };
        let _lock = lock(stored);
        // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, serializing all mutable access
        // to `stored.deadlines`.
        unsafe { &mut *stored.deadlines.get() }
            .cancel(group)
            .map_err(Error::Deadline)
    }

    pub fn channel(&self) -> Result<u16, Error> {
        self.token
            .as_ref()
            .map(Reservation::channel)
            .ok_or(Error::Closed)
    }
    pub fn group(&self) -> Result<u16, Error> {
        self.token
            .as_ref()
            .map(Reservation::group)
            .ok_or(Error::Closed)
    }
    pub fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        // SAFETY: When `self.token.is_some()`, this `ChannelIds` holds a live reference count
        // on `Stored`, keeping `Stored` and its immutable `gpu` field valid.
        self.token.is_some() && unsafe { self.pointer.as_ref().gpu.same_owner(gpu) }
    }
    /// Call before the FIRST possibly-visible hardware store, including one
    /// which may return an error after reaching the device. This is monotonic.
    pub fn mark_gpu_visible(&mut self) -> Result<(), Error> {
        if self.token.is_none() {
            return Err(Error::Closed);
        }
        self.published = true;
        Ok(())
    }
    pub fn rollback_unpublished(&mut self) -> Result<(), Error> {
        if self.published {
            return Err(Error::Published);
        }
        self.release()
    }
    /// # Safety
    /// Every GPU/runlist/context/TLB reference and work handed off by the
    /// expiry callback has been drained. An inline expiry still executing
    /// prevents ID release even after its deadline is removed.
    pub unsafe fn release_after_gpu_quiescence(&mut self) -> Result<(), Error> {
        self.release()
    }
    fn release(&mut self) -> Result<(), Error> {
        // SAFETY: `nv_rs_clock_store_process_context` is a read-only kernel context check
        // with no pointer arguments or preconditions.
        if !unsafe { nv_rs_clock_store_process_context() } {
            return Err(Error::Context);
        }
        let Some(token) = self.token.as_ref() else {
            return Ok(());
        };
        // SAFETY: `self.token` is `Some`, so this `ChannelIds` holds a live reference count
        // on `Stored` (decremented only at the end of `release` after `self.token` is taken).
        let stored = unsafe { self.pointer.as_ref() };
        let _lock = lock(stored);
        // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, serializing all mutable access
        // to `stored.deadlines`.
        let deadlines = unsafe { &mut *stored.deadlines.get() };
        if deadlines
            .expiry_in_flight(token.group())
            .map_err(Error::Deadline)?
        {
            return Err(Error::Busy);
        }
        deadlines.cancel(token.group()).map_err(Error::Deadline)?;
        let token = self.token.take().ok_or(Error::Closed)?;
        // SAFETY: `_lock` holds this GPU's FIFO IRQ spinlock, serializing all mutable access
        // to `stored.ids` (disjoint from `stored.deadlines`).
        if let Err((error, token)) = unsafe { &mut *stored.ids.get() }.release_pair(token) {
            self.token = Some(token);
            return Err(Error::Ids(error));
        }
        let old = stored.references.fetch_sub(1, Ordering::Release);
        debug_assert!(old >= 2);
        Ok(())
    }
}
impl Drop for ChannelIds {
    fn drop(&mut self) {
        if !self.published {
            let _ = self.release();
        }
    }
}
// FifoNamespace intentionally has no automatic free: omitted/failed close must
// retain kvzalloc storage and its ManuallyDrop GPU/module lease for recovery.
