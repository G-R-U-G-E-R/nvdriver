//! Actual supplied-image source acquisition with retained GPU/CPU ownership.
use crate::{gpu::GpuLease, rom::OwnedCandidate, rom_cache::LinuxRomStorage};
use core::ffi::c_void;
use nv_rs_abi::NvStatus;
unsafe extern "C" {
    fn nv_rs_rom_acpi_read(
        pci: *mut c_void,
        offset: u32,
        bytes: u32,
        destination: *mut c_void,
        status: *mut u32,
    ) -> i32;
}

/// Outcome of a single ACPI `_ROM` chunk read via [`read_acpi_rom_chunk`].
#[allow(dead_code)] // unused in `tests/rom-fw-mock` which includes `rom_acquire.rs` directly
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AcpiRomReadError {
    /// Transport or PCI device error (`rc != 0`, e.g. `-ENODEV` on removal).
    Transport(i32),
    /// ACPI `_ROM` returned a non-zero `NvStatus` (`0xffff` `NV_ERR_GENERIC` for
    /// short reads / `_ROM` evaluation failures / malformed output per stock
    /// `_nv049576rm`, `0x1f` missing handle / invalid argument, `0x3d` invalid
    /// pointer, `0x56` unsupported or atomic context).
    Status(u32),
}

/// Shared wrapper over `nv_rs_rom_acpi_read` (single `extern "C"` declaration).
///
/// # Safety
/// `pci` must be a valid `nv_rs_pci` token owned by the caller (or null, which
/// `nv_rs_rom_acpi_read` rejects with `-ENODEV`).
#[allow(dead_code)] // unused in `tests/rom-fw-mock` which includes `rom_acquire.rs` directly
pub(crate) unsafe fn read_acpi_rom_chunk(
    pci: *mut c_void,
    offset: u32,
    dst: &mut [u8],
) -> Result<(), AcpiRomReadError> {
    let len = u32::try_from(dst.len()).map_err(|_| AcpiRomReadError::Transport(-22))?;
    if len > 4096 {
        return Err(AcpiRomReadError::Status(0x1f));
    }
    let mut status = 0xffffu32;
    // SAFETY: caller upholds `pci` ownership and `dst` is writable for `len` bytes.
    let rc = unsafe { nv_rs_rom_acpi_read(pci, offset, len, dst.as_mut_ptr().cast(), &mut status) };
    if rc != 0 {
        return Err(AcpiRomReadError::Transport(rc));
    }
    if status != 0 {
        return Err(AcpiRomReadError::Status(status));
    }
    Ok(())
}
struct Acpi<'a> {
    gpu: &'a GpuLease,
    pci: *mut c_void,
}
impl nv_rs_core::gpu::rom_acpi::Read for Acpi<'_> {
    fn read(&mut self, offset: u32, destination: &mut [u8]) -> Result<NvStatus, NvStatus> {
        self.gpu.identity().map_err(|_| NvStatus(0xffff))?;
        let mut status = 0xffff;
        // SAFETY: `self.pci` was verified via `self.gpu.matches_pci(pci)` under `resume_acpi`'s
        // operation lock, `destination` is writable for `destination.len()` bytes (checked to fit
        // in `u32`), and `&mut status` is a valid aligned stack pointer.
        let error = unsafe {
            nv_rs_rom_acpi_read(
                self.pci,
                offset,
                destination.len().try_into().map_err(|_| NvStatus(0x1f))?,
                destination.as_mut_ptr().cast(),
                &mut status,
            )
        };
        if error != 0 {
            return Err(NvStatus(0xffff));
        }
        Ok(NvStatus(status))
    }
}
use nv_rs_core::gpu::{
    registers::RegisterIo, rom_acquire, rom_dcb_factory::Gv100PfFactory, rom_source, RuntimeVariant,
};
#[must_use = "retain the candidate and owning GPU while resolving the reported next source"]
pub struct Attempt {
    // Temporary storage must drop before its module-owning GPU token.
    core: rom_acquire::Attempt<LinuxRomStorage>,
    gpu: GpuLease,
    runtime: RuntimeVariant,
}
#[must_use = "a selected source still requires complete tail/cache/FW construction"]
pub struct Candidate {
    temporary: rom_acquire::Temporary<LinuxRomStorage>,
    gpu: GpuLease,
}
/// Existing supplied-source API name remains a compatible alias.
pub type SuppliedCandidate = Candidate;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unavailable(i32),
    Factory(NvStatus),
    Removed(i32),
    Stage(rom_acquire::Error),
}
pub struct Failure {
    pub error: Error,
    pub owner: Option<Attempt>,
}
impl Attempt {
    /// # Safety
    /// Sourcepolicy/PMU presence/existing-image facts, runtime and metadata are
    /// from this GPU's actual serialized owning source factory. Display's
    /// object/child/interface route is owned and synchronized through this call.
    /// The supplied bytes are the actual constructor input (not a later source
    /// substituted ahead of registry/platform priority). No winner is inferred
    /// from a raw snapshot. Full tail and consumers remain separate obligations.
    #[allow(clippy::too_many_arguments, clippy::result_large_err)]
    pub unsafe fn supplied<const N: usize, D: RegisterIo>(
        owner: &GpuLease,
        runtime: RuntimeVariant,
        policy: rom_acquire::Policy,
        state: &mut rom_acquire::State<N>,
        provided: Option<&[u8]>,
        display: Option<rom_source::Display<'_, D>>,
    ) -> Result<Self, Failure> {
        // SAFETY: `gpu.lock_register_io()` serializes this GPU's operation mutex in sleepable
        // non-recursive context and drops `boot` before returning; caller upholds `supplied`'s
        // safety contract for the source factory, runtime, policy, state, and display inputs.
        unsafe {
            let gpu = owner.try_clone().map_err(|error| Failure {
                error: Error::Unavailable(error),
                owner: None,
            })?;
            let mut boot = gpu.lock_register_io().map_err(|error| Failure {
                error: Error::Unavailable(error),
                owner: None,
            })?;
            let (architecture, implementation) = gpu.identity().map_err(|error| Failure {
                error: Error::Unavailable(error),
                owner: None,
            })?;
            let binding = rom_source::Selection::select(architecture, implementation, runtime)
                .map_err(|status| Failure {
                    error: Error::Factory(status),
                    owner: None,
                })?;
            let factory = Gv100PfFactory::select(architecture, implementation, runtime).map_err(
                |status| Failure {
                    error: Error::Factory(status),
                    owner: None,
                },
            )?;
            let core = rom_acquire::supplied(
                binding,
                factory,
                policy,
                state,
                provided,
                LinuxRomStorage,
                &mut boot,
                display,
            );
            let available = gpu.identity();
            drop(boot);
            let attempt = Self { core, gpu, runtime };
            if let Err(error) = available {
                return Err(Failure {
                    error: Error::Removed(error),
                    owner: Some(attempt),
                });
            }
            Ok(attempt)
        }
    }
    pub fn decision(&self) -> rom_acquire::Decision {
        self.core.decision()
    }
    pub fn observed(&self) -> rom_acquire::Observed {
        self.core.observed()
    }
    pub fn temporary_bytes(&self) -> Result<Option<&[u8]>, i32> {
        self.gpu.identity()?;
        Ok(self.core.temporary().and_then(|t| t.bytes()))
    }
    /// # Safety
    /// state is this attempt's actual retained constructor state; cache is the
    /// serialized live global image owner, retained through the entire copy.
    /// owner_key is this GPU's actual+d70 identifier, never an untrusted handle.
    pub unsafe fn resume_cache<const N: usize>(
        &mut self,
        state: &mut rom_acquire::State<N>,
        cache: &nv_rs_core::gpu::rom_cache::Cache<LinuxRomStorage>,
        owner_key: u64,
    ) -> Result<rom_acquire::Decision, Error> {
        // SAFETY: `self.gpu.lock_register_io()` acquires this GPU's sleepable operation mutex
        // non-recursively and drops `_operation` on return; caller upholds `resume_cache`'s
        // safety contract for `state`, `cache`, and `owner_key`.
        unsafe {
            let _operation = self.gpu.lock_register_io().map_err(Error::Unavailable)?;
            let result = self
                .core
                .resume_cache(state, cache, owner_key)
                .map_err(Error::Stage)?;
            self.gpu.identity().map_err(Error::Removed)?;
            Ok(result)
        }
    }
    /// # Safety
    /// The actual same-GPU source factory owns GPIO20f0 selected006045/057325,
    /// VBIOS168=060195 and KernelBif1e90 selected005901/039154. gpu921 is the
    /// actual bypass byte; these facts cannot be inferred from boot identity.
    /// State is this attempt's retained constructor state. Physical byte tails
    /// and ranges beyond the recovered512KiB aperture remain unsupported.
    pub unsafe fn resume_prom<const N: usize>(
        &mut self,
        state: &mut rom_acquire::State<N>,
        gpu921: bool,
    ) -> Result<rom_acquire::Decision, Error> {
        // SAFETY: `self.gpu.lock_register_io()` acquires this GPU's sleepable operation mutex
        // non-recursively and drops `io` on return; caller upholds `resume_prom`'s safety
        // contract for `state`, `gpu921`, and same-GPU source factory prerequisites.
        unsafe {
            // Reject wrong source priority before taking an operation or reading.
            if self.core.decision() != rom_acquire::Decision::Need(rom_acquire::Next::Prom) {
                return Err(Error::Stage(rom_acquire::Error::InvalidContinuation));
            }
            let mut io = self.gpu.lock_register_io().map_err(Error::Unavailable)?;
            let (architecture, implementation) = self.gpu.identity().map_err(Error::Unavailable)?;
            let selection = nv_rs_core::gpu::rom::PromSelection::select(
                architecture,
                implementation,
                self.runtime,
            )
            .map_err(Error::Factory)?;
            let result = self
                .core
                .resume_prom(state, selection, gpu921, &mut io)
                .map_err(Error::Stage)?;
            self.gpu.identity().map_err(Error::Removed)?;
            Ok(result)
        }
    }
    /// # Safety
    /// State/timeout session and services belong to this GPU's actual source
    /// factory and GPU1e08 defaults; PCI is its owned Linux lease. ACPI handle
    /// follows the device lifetime under this operation guard. No registry key
    /// or boot identity supplies the unresolved source/runtime policy facts.
    pub unsafe fn resume_acpi<const N: usize, T: nv_rs_core::gpu::timeout::Io>(
        &mut self,
        pci: *mut c_void,
        state: &mut rom_acquire::State<N>,
        session: &mut nv_rs_core::gpu::timeout::Session,
        time: &mut T,
    ) -> Result<rom_acquire::Decision, Error> {
        // SAFETY: `self.gpu.matches_pci(pci)` checks that `pci` matches this GPU lease,
        // `self.gpu.lock_register_io()` serializes this GPU's sleepable operation mutex
        // non-recursively and drops `_operation` on return, and caller upholds `resume_acpi`'s
        // safety contract for `pci`, `state`, `session`, and `time`.
        unsafe {
            if !matches!(
                self.core.decision(),
                rom_acquire::Decision::Need(rom_acquire::Next::Acpi { .. })
            ) {
                return Err(Error::Stage(rom_acquire::Error::InvalidContinuation));
            }
            if !self.gpu.matches_pci(pci) {
                return Err(Error::Unavailable(-18));
            }
            let _operation = self.gpu.lock_register_io().map_err(Error::Unavailable)?;
            let mut reader = Acpi {
                gpu: &self.gpu,
                pci,
            };
            let result = self
                .core
                .resume_acpi(state, &mut reader, session, time)
                .map_err(Error::Stage)?;
            self.gpu.identity().map_err(Error::Removed)?;
            Ok(result)
        }
    }
    #[allow(clippy::result_large_err)] // caller must retain the entire failed source owner
    pub fn into_selected(self) -> Result<Candidate, Self> {
        let Self { core, gpu, runtime } = self;
        match core.into_selected() {
            Ok(selected) => Ok(Candidate {
                temporary: selected.into_temporary(),
                gpu,
            }),
            Err(core) => Err(Self { core, gpu, runtime }),
        }
    }
}
impl Candidate {
    pub fn bytes(&self) -> Result<&[u8], i32> {
        self.gpu.identity()?;
        self.temporary.bytes().ok_or(-5)
    }
    pub fn capacity(&self) -> usize {
        self.temporary.capacity()
    }
    pub const fn source_id(&self) -> u8 {
        self.temporary.source_id()
    }
}
unsafe impl OwnedCandidate for Candidate {
    fn clone_lifetime(&self) -> Result<GpuLease, i32> {
        self.gpu.try_clone()
    }
    fn bytes(&self) -> Result<&[u8], i32> {
        self.bytes()
    }
    fn with_tail_candidate<T>(
        &mut self,
        apply: impl FnOnce(&mut [u8], &mut usize) -> T,
    ) -> Result<T, i32> {
        self.gpu.identity()?;
        self.temporary.with_backing(apply).ok_or(-5)
    }
}

// Retained source storage/GPU ownership must not be discarded to shrink errors.
const _: () = assert!(core::mem::size_of::<Failure>() <= 256);

#[cfg(all(test, feature = "host"))]
pub(crate) mod acpi_chunk_tests {
    use super::{read_acpi_rom_chunk, AcpiRomReadError};
    use core::ffi::c_void;
    use core::marker::PhantomData;

    unsafe extern "C" {
        fn nv_rs_test_rom_acpi_set(rc: i32, status: u32, fill: u8);
        fn nv_rs_test_rom_acpi_set_image(image: *const u8, image_len: usize);
        fn nv_rs_test_rom_acpi_reset();
        fn nv_rs_test_rom_acpi_stats(
            calls: *mut u32,
            last_offset: *mut u32,
            last_bytes: *mut u32,
            last_pci: *mut *mut c_void,
        );
    }

    pub(crate) struct ResetGuard {
        // `!Send` + `!Sync`: must be dropped on the originating thread whose
        // `_Thread_local` fixture state in `tests/kernel-unit/ffi.c` it resets.
        _not_send_sync: PhantomData<*const ()>,
    }

    impl ResetGuard {
        pub(crate) fn new() -> Self {
            Self {
                _not_send_sync: PhantomData,
            }
        }
    }

    impl Drop for ResetGuard {
        fn drop(&mut self) {
            // SAFETY: `!Send + !Sync` ensures drop executes on the originating thread,
            // resetting that thread's `_Thread_local` mock state in `tests/kernel-unit/ffi.c`.
            unsafe { nv_rs_test_rom_acpi_reset() };
        }
    }

    pub(crate) struct AcpiImageGuard {
        // Owns the heap-allocated image buffer at a stable address; explicit `Drop`
        // clears the originating thread's `_Thread_local` pointer BEFORE `_owned` drops.
        _owned: std::boxed::Box<[u8]>,
        _not_send_sync: PhantomData<*const ()>,
    }

    impl AcpiImageGuard {
        pub(crate) fn install(image: &[u8]) -> Self {
            let owned: std::boxed::Box<[u8]> = image.into();
            // SAFETY: `owned` has a stable heap address for the lifetime of `Self`;
            // `!Send + !Sync` guarantees `Drop` runs on this same thread and clears
            // `_Thread_local` state in `tests/kernel-unit/ffi.c` before `_owned` frees.
            unsafe { nv_rs_test_rom_acpi_set_image(owned.as_ptr(), owned.len()) };
            Self {
                _owned: owned,
                _not_send_sync: PhantomData,
            }
        }
    }

    impl Drop for AcpiImageGuard {
        fn drop(&mut self) {
            // SAFETY: runs before `_owned` is dropped on the originating thread (`!Send + !Sync`),
            // clearing the `_Thread_local` pointer in `tests/kernel-unit/ffi.c`.
            unsafe { nv_rs_test_rom_acpi_reset() };
        }
    }

    fn stats() -> (u32, u32, u32, *mut c_void) {
        let mut calls = 0u32;
        let mut last_offset = 0u32;
        let mut last_bytes = 0u32;
        let mut last_pci = core::ptr::null_mut();
        // SAFETY: all four out-pointers are valid stack locals for the duration of the call.
        unsafe {
            nv_rs_test_rom_acpi_stats(&mut calls, &mut last_offset, &mut last_bytes, &mut last_pci);
        }
        (calls, last_offset, last_bytes, last_pci)
    }

    #[test]
    fn read_acpi_rom_chunk_succeeds_and_forwards_parameters() {
        let _guard = ResetGuard::new();
        let fake_pci = 0x1234usize as *mut c_void;
        // SAFETY: configures this thread's `_Thread_local` host C fixture before calling wrapper.
        unsafe { nv_rs_test_rom_acpi_set(0, 0, 0x40) };

        let mut small = [0u8; 16];
        // SAFETY: host test fixture treats `fake_pci` as an opaque token; `small` is writable.
        let res = unsafe { read_acpi_rom_chunk(fake_pci, 0x1000, &mut small) };
        assert_eq!(res, Ok(()));
        assert_eq!(stats(), (1, 0x1000, 16, fake_pci));
        for (i, b) in small.iter().enumerate() {
            assert_eq!(*b, 0x40u8.wrapping_add(i as u8));
        }

        // Exact 4096-byte boundary must be admitted and copied cleanly.
        // SAFETY: reconfigures host C fixture for the 4 KiB boundary case.
        unsafe { nv_rs_test_rom_acpi_set(0, 0, 0xa5) };
        let mut full = [0u8; 4096];
        // SAFETY: `full` is a writable 4096-byte buffer; host fixture never dereferences `fake_pci`.
        let res_full = unsafe { read_acpi_rom_chunk(fake_pci, 0x2000, &mut full) };
        assert_eq!(res_full, Ok(()));
        assert_eq!(stats(), (1, 0x2000, 4096, fake_pci));
        assert_eq!(full[0], 0xa5);
        assert_eq!(full[4095], 0xa5u8.wrapping_add(255));
    }

    #[test]
    fn read_acpi_rom_chunk_classifies_transport_failures_and_firmware_statuses() {
        let _guard = ResetGuard::new();
        let mut buf = [0u8; 64];

        // Transport errors (`rc != 0`) take precedence even when firmware status is 0 or nonzero.
        for (rc, status) in [(-19i32, 0u32), (-5, 0xffff), (-22, 0x56)] {
            // SAFETY: configures host C fixture return code and status.
            unsafe { nv_rs_test_rom_acpi_set(rc, status, 0) };
            // SAFETY: `buf` is writable; host fixture returns `rc` without dereferencing null.
            let err = unsafe { read_acpi_rom_chunk(core::ptr::null_mut(), 0, &mut buf) };
            assert_eq!(err, Err(AcpiRomReadError::Transport(rc)));
            assert_eq!(stats().0, 1);
        }

        // Zero transport return with nonzero `NvStatus` maps to `AcpiRomReadError::Status`.
        for status in [0xffffu32, 0x1f, 0x3d, 0x56] {
            // SAFETY: configures host C fixture return code 0 and firmware status `status`.
            unsafe { nv_rs_test_rom_acpi_set(0, status, 0) };
            // SAFETY: `buf` is writable; host fixture writes `status` and returns 0.
            let err = unsafe { read_acpi_rom_chunk(core::ptr::null_mut(), 0x200, &mut buf) };
            assert_eq!(err, Err(AcpiRomReadError::Status(status)));
            assert_eq!(stats().0, 1);
        }
    }

    #[test]
    fn read_acpi_rom_chunk_rejects_oversized_requests_before_ffi() {
        let _guard = ResetGuard::new();
        // SAFETY: configures host C fixture so any unexpected FFI call would increment `calls`.
        unsafe { nv_rs_test_rom_acpi_set(0, 0, 0x11) };

        let mut oversized = [0u8; 4097];
        // SAFETY: `oversized` is writable; wrapper rejects `> 4096` before invoking C FFI.
        let err = unsafe { read_acpi_rom_chunk(core::ptr::null_mut(), 0, &mut oversized) };
        assert_eq!(err, Err(AcpiRomReadError::Status(0x1f)));
        assert_eq!(stats().0, 0, "oversized request must not invoke C FFI");
    }
}
