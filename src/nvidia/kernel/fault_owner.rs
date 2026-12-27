//! Same-GPU/module-retained selected GV100 fault-buffer factory.
//! Preparation is real DMA allocation, not fault-producer or IRQ activation.
use crate::{
    dma::LinuxDma,
    fault_ring::{self, FaultRegisters, LinuxFaultRing},
    gpu::GpuLease,
};
use core::{
    ffi::c_void,
    mem::{self, ManuallyDrop, MaybeUninit},
    ptr::{self, NonNull},
};
unsafe extern "C" {
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_clock_store_process_context() -> bool;
}
struct Storage<R> {
    ring: MaybeUninit<LinuxFaultRing<R>>,
    initialized: bool,
    closed: bool,
    registers: Option<ManuallyDrop<R>>,
}
use nv_rs_abi::NvStatus;
use nv_rs_core::mmu::{
    fault_ring::{Backing, Packet},
    fault_setup::{DefaultSize, SizePolicy},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Gpu(i32),
    ForeignDevice,
    Unsupported,
    Backing(fault_ring::Error),
    Memory(i32),
    State,
    Setup(nv_rs_core::mmu::fault_setup::Error),
}
/// Pins the GPU storage, PCI cleanup dependency and module before constructing
/// DMA state. No Drop frees backing or releases this lease: explicit close must
/// succeed first. Losing an unclosed owner deliberately retains all resources.
pub struct FaultOwner<R> {
    gpu: Option<ManuallyDrop<GpuLease>>,
    backing: Option<NonNull<Storage<R>>>,
    default_size: Option<DefaultSize>,
}
impl<R> FaultOwner<R> {
    /// # Safety
    /// `pci` is the same live driver-owned PCI lease as `gpu`, and caller holds
    /// the real process-context GPU operation/removal/configuration serialization.
    /// This module is executing in a context allowing final GpuLease release.
    /// `gpu` transfers ownership (use try_clone if the caller needs its lease).
    /// No original-driver-owned device is admitted. DMA-mask negotiation must
    /// agree with all existing DMA contexts on this PCI lease.
    /// Every error returns the owner, including the original GPU/module lease;
    /// call close_unpublished to release it after partial DMA cleanup succeeds.
    #[allow(clippy::result_large_err)] // no allocator; retain partial DMA + lease
    pub unsafe fn prepare(
        gpu: GpuLease,
        pci: *mut c_void,
        bits: u32,
        entries: u32,
    ) -> Result<Self, (Error, Self)> {
        // SAFETY: Caller upholds `prepare`'s `# Safety` contract (live owned `pci` lease,
        // process-context serialization, active module context, compatible DMA mask), forwarded
        // to `prepare_backing`.
        unsafe {
            let mut owner = Self {
                gpu: Some(ManuallyDrop::new(gpu)),
                backing: None,
                default_size: None,
            };
            match owner.prepare_backing(pci, bits, entries) {
                Ok(()) => Ok(owner),
                Err(error) => Err((error, owner)),
            }
        }
    }
    /// Discover original040937's actual default capacity under the real GPU
    /// operation lock, then allocate precisely that many entries. A BAR2 mapping
    /// is still required before fault-base programming; DMA address is not BAR2 VA.
    /// # Safety
    /// All prepare ownership/context conditions apply. Caller verifies the actual
    /// physical PF monolithic, non-GSP-client route; boot identity does not prove
    /// that runtime selection. The fault producer is disabled, no live buffer
    /// is being replaced, and policy
    /// derives from the actual original platform/GPU flags. The register sequence
    /// must be valid for the GPU's initialization, mapping, and IRQ state. Must
    /// run in sleepable process context with no spinlock or RCU read-side section
    /// held and consistent registry/operation/PCI lock order; the operation lock
    /// must not already be held on this task because this method acquires it
    /// through GpuLease.
    #[allow(clippy::result_large_err)] // retains register progress + DMA/GPU owner
    pub unsafe fn prepare_default(
        gpu: GpuLease,
        pci: *mut c_void,
        bits: u32,
        policy: SizePolicy,
    ) -> Result<Self, (Error, Self)> {
        // SAFETY: Caller upholds `prepare_default`'s `# Safety` contract (monolithic PF route,
        // live owned `pci` lease, valid register sequence for the GPU's initialization/mapping/IRQ
        // state, active module and sleepable process context with no spinlock/RCU read-side
        // section or recursive operation lock, consistent lock order), forwarded to
        // `discover_and_prepare`.
        unsafe {
            let mut owner = Self {
                gpu: Some(ManuallyDrop::new(gpu)),
                backing: None,
                default_size: None,
            };
            let result = owner.discover_and_prepare(pci, bits, policy);
            match result {
                Ok(()) => Ok(owner),
                Err(error) => Err((error, owner)),
            }
        }
    }
    unsafe fn discover_and_prepare(
        &mut self,
        pci: *mut c_void,
        bits: u32,
        policy: SizePolicy,
    ) -> Result<(), Error> {
        // SAFETY: Called only from `prepare_default` whose `# Safety` contract guarantees
        // `lock_register_io` and `prepare_backing` preconditions; `registers` is dropped on this
        // task before returning.
        unsafe {
            self.validate_device(pci)?;
            let state = DefaultSize::new(policy, nv_rs_core::gpu::RuntimeVariant::PfMonolithic)
                .map_err(Error::Setup)?;
            self.default_size = Some(state);
            let gpu = self.gpu.as_ref().ok_or(Error::State)?;
            let mut registers = gpu.lock_register_io().map_err(Error::Gpu)?;
            let entries = self
                .default_size
                .as_mut()
                .ok_or(Error::State)?
                .issue(&mut registers)
                .map_err(Error::Setup)?;
            // Keep operation/removal serialization through allocation as well: no
            // other setup may change the capacity between observation and backing.
            let result = self.prepare_backing(pci, bits, entries);
            drop(registers);
            result
        }
    }
    pub fn default_size_progress(&self) -> Option<&DefaultSize> {
        self.default_size.as_ref()
    }
    fn validate_device(&self, pci: *mut c_void) -> Result<(), Error> {
        let gpu = self.gpu.as_ref().ok_or(Error::State)?;
        if !gpu.matches_pci(pci) {
            return Err(Error::ForeignDevice);
        }
        if gpu.identity().map_err(Error::Gpu)? != (0x14, 0) {
            return Err(Error::Unsupported);
        }
        Ok(())
    }
    unsafe fn prepare_backing(
        &mut self,
        pci: *mut c_void,
        bits: u32,
        entries: u32,
    ) -> Result<(), Error> {
        // SAFETY: Called only from `prepare`/`prepare_default` with verified `gpu.matches_pci(pci)`;
        // process context and `Storage<R>` alignment are verified before `nv_rs_clock_store_alloc`,
        // every header field is initialized via raw writes before `prepare_in_place`, and `raw` is
        // uniquely owned by `self.backing`.
        unsafe {
            self.validate_device(pci)?;
            if !nv_rs_clock_store_process_context() {
                return Err(Error::Memory(-11));
            }
            // The shared C allocator guarantees pointer-size alignment. A future
            // over-aligned register owner needs a genuinely aligned allocator.
            if mem::align_of::<Storage<R>>() > mem::align_of::<usize>() {
                return Err(Error::Memory(-22));
            }
            let pointer = NonNull::new(
                nv_rs_clock_store_alloc(mem::size_of::<Storage<R>>()).cast::<Storage<R>>(),
            )
            .ok_or(Error::Memory(-12))?;
            let raw = pointer.as_ptr();
            ptr::addr_of_mut!((*raw).initialized).write(false);
            ptr::addr_of_mut!((*raw).closed).write(false);
            ptr::addr_of_mut!((*raw).registers).write(None);
            self.backing = Some(pointer);
            let backend = LinuxDma::from_owned_pci(pci, bits)
                .map_err(|e| Error::Backing(fault_ring::Error::Dma(e)))?;
            // prepare_in_place establishes a valid ring before every fallible DMA
            // operation. This stable storage avoids large compiler-generated owner
            // copies and remains retained through partial failure and cleanup retry.
            (*raw).initialized = true;
            LinuxFaultRing::<R>::prepare_in_place(
                ptr::addr_of_mut!((*raw).ring).cast(),
                backend,
                entries,
            )
            .map_err(Error::Backing)?;
            // If removal began during allocation, expose no successful prepared owner.
            // The complete backing/lease stays in the returned failure for cleanup.
            self.available()?;
            Ok(())
        }
    }
    pub(super) fn gpu_reference(&self) -> Result<GpuLease, Error> {
        self.available()?;
        self.gpu
            .as_ref()
            .ok_or(Error::State)?
            .try_clone()
            .map_err(Error::Gpu)
    }
    fn available(&self) -> Result<(), Error> {
        self.gpu
            .as_ref()
            .ok_or(Error::State)?
            .identity()
            .map_err(Error::Gpu)?;
        Ok(())
    }
    /// # Safety
    /// Same selected register/access policy, active module, sleepable process
    /// context (no spinlock or RCU read-side section), task-local Drop, and
    /// lock-ordering requirements as `GpuLease::lock_register_io`.
    /// This new BAR2 owner is exclusive and the operation lock is not held yet.
    pub(super) unsafe fn bar2_registers(&self) -> Result<crate::gpu::LockedGpuRegisters, Error> {
        // SAFETY: Caller upholds `bar2_registers`'s `# Safety` contract, which forwards every
        // `GpuLease::lock_register_io` precondition.
        unsafe {
            self.unpublished_extent()?;
            self.gpu
                .as_ref()
                .ok_or(Error::State)?
                .lock_register_io()
                .map_err(Error::Gpu)
        }
    }
    pub(super) fn flush_bar2_cpu_writes(&mut self) -> Result<(), Error> {
        self.available()?;
        self.backing_mut()
            .ok_or(Error::State)?
            .flush_unpublished_cpu_writes()
            .map_err(Error::Backing)
    }
    pub(super) fn unpublished_logical_bytes(&self) -> Result<u64, Error> {
        self.unpublished_extent()?;
        Ok(self.backing_ref().ok_or(Error::State)?.logical_bytes())
    }
    pub(super) fn unpublished_extent(&self) -> Result<(u64, u64), Error> {
        self.available()?;
        self.backing_ref()
            .ok_or(Error::State)?
            .unpublished_extent()
            .map_err(Error::Backing)
    }
    /// # Safety
    /// The enclosing BAR2 candidate retains this owner until this newly owned
    /// context closes, and serializes its allocation/removal policy as in prepare.
    pub(super) unsafe fn bar2_table_backend(
        &self,
        pci: *mut c_void,
        bits: u32,
    ) -> Result<LinuxDma, Error> {
        // SAFETY: `self.validate_device(pci)` verifies `pci` matches the live `gpu` lease and
        // caller upholds `bar2_table_backend`'s `# Safety` lifetime/serialization contract.
        unsafe {
            self.validate_device(pci)?;
            self.unpublished_extent()?;
            LinuxDma::from_owned_pci(pci, bits)
                .map_err(|e| Error::Backing(fault_ring::Error::Dma(e)))
        }
    }
    pub fn dma_address(&self) -> Result<u64, Error> {
        self.available()?;
        self.backing_ref()
            .ok_or(Error::State)?
            .dma_address()
            .map_err(Error::Backing)
    }
    /// # Safety
    /// All LinuxFaultRing::activate hardware/protocol/IRQ/serialization conditions
    /// apply. The supplied register authority belongs to this exact GPU. This
    /// wrapper's GPU lease does not replace the operation lock, register ownership
    /// or interrupt-source lifetime. Activation cannot race removal.
    pub unsafe fn activate(&mut self, registers: R) -> Result<(), (Error, R)> {
        // SAFETY: Caller upholds `activate`'s `# Safety` contract, which forwards all
        // `LinuxFaultRing::activate` hardware, IRQ, and serialization invariants.
        unsafe {
            if let Err(error) = self.available() {
                return Err((error, registers));
            }
            let Some(backing) = self.backing_mut() else {
                return Err((Error::State, registers));
            };
            backing
                .activate(registers)
                .map_err(|(e, r)| (Error::Backing(e), r))
        }
    }
    /// Only for an owner whose backing has never been activated. No live GPU or
    /// IRQ quiescence is inferred. A partial failure keeps GPU/module lease held.
    pub fn close_unpublished(&mut self) -> Result<(), Error> {
        if self.gpu.is_none() {
            return Err(Error::State);
        }
        if let Some(mut pointer) = self.backing {
            // SAFETY: `pointer` is uniquely owned by `self.backing` and `&mut self` ensures
            // exclusive access to the initialized `Storage<R>` header.
            let storage = unsafe { pointer.as_mut() };
            if storage.registers.is_some() {
                return Err(Error::State);
            }
            if storage.initialized && !storage.closed {
                // SAFETY: `storage.initialized && !storage.closed` guarantees `storage.ring` was
                // initialized by `prepare_in_place` and has not yet been closed.
                unsafe { storage.ring.assume_init_mut() }
                    .close_unpublished()
                    .map_err(Error::Backing)?;
                storage.closed = true;
            }
        }
        self.release_storage()?;
        self.release_gpu();
        Ok(())
    }
    /// # Safety
    /// Prove producer disable, removal of hardware references and completion of
    /// all DMA writes, plus IRQ/thread/deferred synchronization as required by
    /// LinuxFaultRing::close_after_quiescence. Removal flags do not prove this.
    /// Caller retains copied/failed packets from Ring::into_retained_parts.
    /// Final lease release executes in a live module context. Failed cleanup
    /// retains backing/register owner/GPU lease and may be explicitly retried.
    pub unsafe fn close_after_quiescence(&mut self) -> Result<Option<R>, Error> {
        // SAFETY: `self.backing` is uniquely owned and `&mut self` grants exclusive access;
        // `storage.ring` is initialized when `storage.initialized && !storage.closed`, and caller
        // upholds `close_after_quiescence`'s `# Safety` quiescence and module-context contract.
        unsafe {
            if self.gpu.is_none() {
                return Err(Error::State);
            }
            if let Some(mut pointer) = self.backing {
                let storage = pointer.as_mut();
                if storage.initialized && !storage.closed {
                    let registers = storage
                        .ring
                        .assume_init_mut()
                        .close_after_quiescence()
                        .map_err(Error::Backing)?;
                    storage.registers = registers.map(ManuallyDrop::new);
                    storage.closed = true;
                }
            }
            let registers = self.release_storage()?;
            self.release_gpu();
            Ok(registers)
        }
    }
    fn backing_ref(&self) -> Option<&LinuxFaultRing<R>> {
        // SAFETY: `self.backing` is uniquely owned by `self` and lives for `&self`.
        let storage = unsafe { self.backing?.as_ref() };
        if !storage.initialized || storage.closed {
            return None;
        }
        // SAFETY: `storage.initialized && !storage.closed` guarantees `storage.ring` is live.
        Some(unsafe { storage.ring.assume_init_ref() })
    }
    fn backing_mut(&mut self) -> Option<&mut LinuxFaultRing<R>> {
        let mut pointer = self.backing?;
        // SAFETY: `self.backing` is uniquely owned by `self` and `&mut self` grants exclusivity.
        let storage = unsafe { pointer.as_mut() };
        if !storage.initialized || storage.closed {
            return None;
        }
        // SAFETY: `storage.initialized && !storage.closed` guarantees `storage.ring` is live.
        Some(unsafe { storage.ring.assume_init_mut() })
    }
    fn release_storage(&mut self) -> Result<Option<R>, Error> {
        let Some(mut pointer) = self.backing else {
            return Ok(None);
        };
        // SAFETY: Pure context-query C helper with no pointer preconditions.
        if !unsafe { nv_rs_clock_store_process_context() } {
            return Err(Error::Memory(-11));
        }
        // SAFETY: `pointer` is uniquely owned by `self.backing` and `&mut self` grants exclusivity.
        let storage = unsafe { pointer.as_mut() };
        if storage.initialized && !storage.closed {
            return Err(Error::State);
        }
        let registers = storage.registers.take();
        // SAFETY: Process context was checked above, `pointer` came from `nv_rs_clock_store_alloc`,
        // `storage.ring` is closed (or uninitialized), and `self.backing` is cleared on success.
        let code = unsafe { nv_rs_clock_store_free(pointer.as_ptr().cast()) };
        if code != 0 {
            storage.registers = registers;
            return Err(Error::Memory(code));
        }
        self.backing = None;
        Ok(registers.map(ManuallyDrop::into_inner))
    }
    fn release_gpu(&mut self) {
        if let Some(gpu) = self.gpu.take() {
            drop(ManuallyDrop::into_inner(gpu));
        }
    }
    fn live_backing(&mut self) -> Result<&mut LinuxFaultRing<R>, NvStatus> {
        self.available().map_err(|_| NvStatus(0x40))?;
        self.backing_mut().ok_or(NvStatus(0x40))
    }
}
impl<R: FaultRegisters> Backing for FaultOwner<R> {
    fn entries(&self) -> u32 {
        self.backing_ref().map_or(0, Backing::entries)
    }
    fn clear_nonreplayable_interrupt(&mut self) -> Result<(), NvStatus> {
        self.live_backing()?.clear_nonreplayable_interrupt()
    }
    fn header(&mut self, index: u32) -> Result<u32, NvStatus> {
        self.live_backing()?.header(index)
    }
    fn acquire_payload(&mut self, index: u32) -> Result<(), NvStatus> {
        self.live_backing()?.acquire_payload(index)
    }
    fn packet(&mut self, index: u32) -> Result<Packet, NvStatus> {
        self.live_backing()?.packet(index)
    }
    fn clear_packet(&mut self, index: u32) -> Result<(), NvStatus> {
        self.live_backing()?.clear_packet(index)
    }
    fn release_writes(&mut self) -> Result<(), NvStatus> {
        self.live_backing()?.release_writes()
    }
    fn publish_get(&mut self, index: u32) -> Result<(), NvStatus> {
        self.live_backing()?.publish_get(index)
    }
}
