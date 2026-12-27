//! Module-owned software identities and shared SYS/cache parents, not a GPU
//! initialization provider. Real C process mutex serializes all access.
//! Lock order: GPU operation -> manager. A callback must not acquire a GPU
//! operation lock, enter this manager recursively, or retain a borrowed field.
use crate::{
    pf_software::ArchitectureRegistry, system_os::SystemOs, system_platform::SystemPlatform,
};
use core::{
    cell::UnsafeCell,
    ffi::c_void,
    mem::{self, MaybeUninit},
    num::NonZeroU64,
    ptr::{self, NonNull},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};
use nv_rs_core::{
    gpu::{instances::Instances, timeout::GpuId},
    hypervisor::{HypervisorDetection, HypervisorType},
};
const SYS_OS: u64 = 0x1_0000_0000;
const PLATFORM: u64 = 0x1_0010_0000;
const ARCHITECTURES: u64 = 0x1_0100_0000; //32*0x1000 entries, including HAL+0x100
const DEVICE_START: u64 = 0x2_0000_0000;
pub const DEVICE_BLOCK: u64 = 0x40000;
const INSTANCES: u8 = 1;
const ARCH: u8 = 2;
const OS: u8 = 4;
const PFM: u8 = 8;
unsafe extern "C" {
    fn nv_rs_software_manager_lock() -> i32;
    fn nv_rs_software_manager_unlock();
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
}
struct Counters {
    device: AtomicU64,
    timeout: AtomicU64,
}
impl Counters {
    const fn new() -> Self {
        Self {
            device: AtomicU64::new(DEVICE_START),
            timeout: AtomicU64::new(1),
        }
    }
    fn reserve_device_range(&self) -> Result<NonZeroU64, i32> {
        let base = self
            .device
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                if n < DEVICE_START || n & (DEVICE_BLOCK - 1) != 0 {
                    return None;
                }
                n.checked_add(DEVICE_BLOCK)
            })
            .map_err(|_| -75)?;
        NonZeroU64::new(base).ok_or(-75)
    }
    fn allocate_timeout_key(&self) -> Result<GpuId, i32> {
        // A u64 exhausted sentinel retains u32::MAX+1 without integer wrap or
        // resetting to zero. Failed attempts and shutdown never recycle keys.
        let value = self
            .timeout
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                if n == 0 || n > u64::from(u32::MAX) {
                    None
                } else {
                    n.checked_add(1)
                }
            })
            .map_err(|_| -75)?;
        Ok(GpuId(u32::try_from(value).map_err(|_| -75)?))
    }
}
static COUNTERS: Counters = Counters::new();
static PASSTHRU_CAPABLE: AtomicBool = AtomicBool::new(false);

/// Returns whether the initialized software manager detected an HVM host with
/// passthrough capability (`false` before `initialize_detected` or after `shutdown`).
pub(crate) fn passthru_capable() -> bool {
    PASSTHRU_CAPABLE.load(Ordering::Acquire)
}
/// Fully initialized only inside with(). No GpuLease is stored here, avoiding
/// a driver/module ownership cycle. Children own immutable reference tokens.
pub struct Manager {
    pub(crate) instances: Instances,
    pub(crate) architectures: ArchitectureRegistry<32>,
    pub(crate) system_os: SystemOs,
    pub(crate) platform: SystemPlatform,
    pub(crate) hypervisor_type: HypervisorType,
    pub(crate) passthru_capable: bool,
}
impl Manager {
    /// Private logical identity block, not a CPU pointer, DMA or GPU VA. All
    /// factory offsets must remain inside this permanently reserved0x40000.
    pub fn reserve_device_range(&mut self) -> Result<NonZeroU64, i32> {
        COUNTERS.reserve_device_range()
    }
    pub fn allocate_timeout_key(&mut self) -> Result<GpuId, i32> {
        COUNTERS.allocate_timeout_key()
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Initializing,
    Ready,
    Closing,
}
struct Stored {
    manager: MaybeUninit<Manager>,
    fields: u8,
    phase: Phase,
}
struct Global(UnsafeCell<Option<NonNull<Stored>>>);
// Access exclusively under the actual C sleepable module-lifetime mutex. The
// global contains no published Rust references and does not free while locked
// callbacks hold a borrow. Lock admission also rejects atomic/IRQ contexts.
unsafe impl Sync for Global {}
static GLOBAL: Global = Global(UnsafeCell::new(None));
pub(crate) struct Lock;
impl Lock {
    pub(crate) fn acquire() -> Result<Self, i32> {
        // SAFETY: `nv_rs_software_manager_lock` acquires the global sleepable C mutex and
        // rejects atomic/IRQ contexts with a non-zero error code.
        let status = unsafe { nv_rs_software_manager_lock() };
        if status != 0 {
            Err(status)
        } else {
            Ok(Self)
        }
    }
}
impl Drop for Lock {
    fn drop(&mut self) {
        // SAFETY: `Lock` is constructed only after `nv_rs_software_manager_lock` succeeds and
        // is dropped once on the acquiring task to release the matching mutex.
        unsafe { nv_rs_software_manager_unlock() };
    }
}
fn nonzero(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).expect("constant nonzero namespace")
}
/// Before PCI registration. Retry resumes retained partial construction; it
/// never discards existing children or reinitializes an already published owner.
pub fn initialize(hypervisor_type: HypervisorType) -> Result<(), i32> {
    initialize_detected(HypervisorDetection::from_kind(hypervisor_type))
}

/// Before PCI registration, recording both detected hypervisor type and passthrough capability.
pub fn initialize_detected(detection: HypervisorDetection) -> Result<(), i32> {
    let _lock = Lock::acquire()?;
    // SAFETY: `_lock` holds the exclusive C module-lifetime mutex protecting `GLOBAL`;
    // `nv_rs_clock_store_alloc` returns aligned storage for `Stored` or null (checked via
    // `NonNull::new`), each `Manager` field is initialized via raw writes tracked by
    // `(*raw).fields` before `Phase::Ready` is published, and `Instances::prepare` writes
    // only valid offsets within `(*manager).instances`.
    unsafe {
        let slot = &mut *GLOBAL.0.get();
        let pointer = if let Some(pointer) = *slot {
            pointer
        } else {
            let pointer =
                NonNull::new(nv_rs_clock_store_alloc(mem::size_of::<Stored>()).cast::<Stored>())
                    .ok_or(-12)?;
            ptr::addr_of_mut!((*pointer.as_ptr()).fields).write(0);
            ptr::addr_of_mut!((*pointer.as_ptr()).phase).write(Phase::Initializing);
            *slot = Some(pointer);
            pointer
        };
        let raw = pointer.as_ptr();
        if (*raw).phase == Phase::Ready {
            return Ok(());
        }
        if (*raw).phase == Phase::Closing {
            return Err(-16);
        }
        let manager = ptr::addr_of_mut!((*raw).manager).cast::<Manager>();
        if (*raw).fields & INSTANCES == 0 {
            let output = ptr::addr_of_mut!((*manager).instances).cast::<u8>();
            Instances::prepare()
                .map_err(|_| -75)?
                .write(|offset, value, width| match width {
                    8 => output.add(offset).cast::<u64>().write_unaligned(value),
                    4 => output
                        .add(offset)
                        .cast::<u32>()
                        .write_unaligned(value as u32),
                    _ => unreachable!(),
                });
            (*raw).fields |= INSTANCES;
        }
        if (*raw).fields & ARCH == 0 {
            ptr::addr_of_mut!((*manager).architectures)
                .write(ArchitectureRegistry::new(nonzero(ARCHITECTURES)));
            (*raw).fields |= ARCH;
        }
        if (*raw).fields & OS == 0 {
            ptr::addr_of_mut!((*manager).system_os).write(SystemOs::construct(nonzero(SYS_OS))?);
            (*raw).fields |= OS;
        }
        if (*raw).fields & PFM == 0 {
            ptr::addr_of_mut!((*manager).platform)
                .write(SystemPlatform::construct(nonzero(PLATFORM))?);
            (*raw).fields |= PFM;
        }
        ptr::addr_of_mut!((*manager).hypervisor_type).write(detection.kind);
        ptr::addr_of_mut!((*manager).passthru_capable).write(detection.allows_passthru());
        (*raw).phase = Phase::Ready;
        PASSTHRU_CAPABLE.store(detection.allows_passthru(), Ordering::Release);
        Ok(())
    }
}
/// Short scoped access only. R may contain owned reservations/reference tokens,
/// never references into Manager. Callback must obey operation->manager order.
/// A failed partial shutdown rejects new access; drain already-owned references
/// outside this closure and retry shutdown. Live/pending instances prevent
/// teardown before entering that closing phase, preserving cleanup access.
pub fn with<R>(callback: impl FnOnce(&mut Manager) -> Result<R, i32>) -> Result<R, i32> {
    let _lock = Lock::acquire()?;
    // SAFETY: `_lock` holds the exclusive C module-lifetime mutex; `Phase::Ready` ensures all
    // fields of `Manager` are initialized and no concurrent borrow or teardown can race `callback`.
    unsafe {
        let pointer = (*GLOBAL.0.get()).ok_or(-19)?;
        if pointer.as_ref().phase != Phase::Ready {
            return Err(-19);
        }
        callback(&mut *(*pointer.as_ptr()).manager.as_mut_ptr())
    }
}
/// After PCI unregister AND GPU-owner workqueue drain. Retains every initialized
/// child on failure. Parent must not unload module code until this succeeds.
pub fn shutdown() -> Result<(), i32> {
    let _lock = Lock::acquire()?;
    // SAFETY: `_lock` holds the exclusive C module-lifetime mutex; live/pending instances and
    // external architecture references are rejected before transitioning to `Phase::Closing`,
    // each field bit in `(*raw).fields` is closed and dropped in place at most once, and
    // `nv_rs_clock_store_free` frees the `Stored` allocation before clearing `*slot`.
    unsafe {
        let slot = &mut *GLOBAL.0.get();
        let Some(pointer) = *slot else {
            return Ok(());
        };
        let raw = pointer.as_ptr();
        let manager = ptr::addr_of_mut!((*raw).manager).cast::<Manager>();
        if (*raw).fields & INSTANCES != 0
            && ((*manager).instances.live_count() != 0 || (*manager).instances.pending_count() != 0)
        {
            return Err(-16);
        }
        // Reject before any teardown mutation: a constructor may retain an
        // architecture credential even before it commits a live GPU instance.
        if (*raw).fields & ARCH != 0 && (*manager).architectures.has_external_references()? {
            return Err(-16);
        }
        (*raw).phase = Phase::Closing;
        PASSTHRU_CAPABLE.store(false, Ordering::Release);
        if (*raw).fields & PFM != 0 {
            (*manager).platform.close()?;
            ptr::drop_in_place(ptr::addr_of_mut!((*manager).platform));
            (*raw).fields &= !PFM;
        }
        if (*raw).fields & OS != 0 {
            (*manager).system_os.close()?;
            ptr::drop_in_place(ptr::addr_of_mut!((*manager).system_os));
            (*raw).fields &= !OS;
        }
        if (*raw).fields & ARCH != 0 {
            (*manager).architectures.close()?;
            ptr::drop_in_place(ptr::addr_of_mut!((*manager).architectures));
            (*raw).fields &= !ARCH;
        }
        if (*raw).fields & INSTANCES != 0 {
            ptr::drop_in_place(ptr::addr_of_mut!((*manager).instances));
            (*raw).fields &= !INSTANCES;
        }
        let status = nv_rs_clock_store_free(raw.cast());
        if status != 0 {
            return Err(status);
        }
        *slot = None;
        Ok(())
    }
}
#[cfg(test)]
mod boundary_tests {
    use super::*;
    #[test]
    fn private_identity_counters_exhaust_without_wrap_reuse_or_namespace_overlap() {
        let counters = Counters::new();
        assert_eq!(counters.reserve_device_range().unwrap().get(), DEVICE_START);
        assert_eq!(
            counters.reserve_device_range().unwrap().get(),
            DEVICE_START + DEVICE_BLOCK
        );
        assert_eq!(counters.allocate_timeout_key(), Ok(GpuId(1)));
        counters
            .timeout
            .store(u64::from(u32::MAX), Ordering::Relaxed);
        assert_eq!(counters.allocate_timeout_key(), Ok(GpuId(u32::MAX)));
        assert_eq!(counters.allocate_timeout_key(), Err(-75));
        assert_eq!(counters.allocate_timeout_key(), Err(-75));
        assert_eq!(
            counters.timeout.load(Ordering::Relaxed),
            u64::from(u32::MAX) + 1
        );
        counters
            .device
            .store(u64::MAX & !(DEVICE_BLOCK - 1), Ordering::Relaxed);
        assert_eq!(counters.reserve_device_range(), Err(-75));
        assert_eq!(counters.reserve_device_range(), Err(-75));
        assert!(ARCHITECTURES + 32 * 0x1000 < DEVICE_START);
        assert!(SYS_OS + 0x200 < PLATFORM && PLATFORM + 0x384 < ARCHITECTURES);
    }
}
