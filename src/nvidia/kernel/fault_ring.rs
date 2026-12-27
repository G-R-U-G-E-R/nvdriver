//! Selected GV100 coherent non-replayable fault-buffer backing.
//! This prepares real Linux DMA memory; it does not program the fault-buffer
//! registers, register an IRQ, or prove completion of channel recovery.
use crate::dma::LinuxDma;
use core::mem::ManuallyDrop;
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, BackendError, Backing as DmaBacking, DeviceMapping},
    mmu::fault_ring::{Backing, Packet},
};

const INVALID_STATE: NvStatus = NvStatus(0x40);

/// The actual IRQ-source owner and register-access authority. No acknowledgement
/// or GET publication has a success default. It must retain GPU/module authority
/// until explicitly returned by close_after_quiescence. Calls run in serialized
/// process/threaded-IRQ context, never the hardirq top half.
pub trait FaultRegisters {
    fn clear_nonreplayable_interrupt(&mut self) -> Result<(), NvStatus>;
    fn publish_get(&mut self, index: u32) -> Result<(), NvStatus>;
}
/// Exact selected GV100 PF HAL: +0x2a8 is original040647's empty
/// implementation, not an omitted source acknowledgement. +0x230 is040984.
/// `I` retains the real register/GPU/module authority (e.g. LockedGpuRegisters).
pub struct Gv100Registers<I> {
    io: I,
    get: u32,
}
impl<I> Gv100Registers<I> {
    pub fn new(
        io: I,
        fb_delta: u32,
        variant: nv_rs_core::gpu::RuntimeVariant,
    ) -> Result<Self, (NvStatus, I)> {
        if variant != nv_rs_core::gpu::RuntimeVariant::PfMonolithic {
            return Err((NvStatus::NOT_SUPPORTED, io));
        }
        let Some(get) = fb_delta.checked_add(0x100e2c) else {
            return Err((NvStatus::INVALID_ARGUMENT, io));
        };
        if get & 3 != 0 {
            return Err((NvStatus::INVALID_ARGUMENT, io));
        }
        Ok(Self { io, get })
    }
    pub fn into_io(self) -> I {
        self.io
    }
}
impl<I: nv_rs_core::gpu::registers::RegisterIo> FaultRegisters for Gv100Registers<I> {
    fn clear_nonreplayable_interrupt(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn publish_get(&mut self, index: u32) -> Result<(), NvStatus> {
        self.io.write32(self.get, index & 0x3fff_ffff)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    State,
    Dma(BackendError),
}
/// Owns the coherent allocation/mapping and the interrupt/register owner. There
/// is intentionally no freeing Drop: loss of an active owner retains every DMA
/// resource and the register owner's module/GPU pins rather than freeing live
/// device memory. Explicit close remains required even before activation.
pub struct LinuxFaultRing<R> {
    dma: LinuxDma,
    backing: Option<DmaBacking>,
    mapping: Option<DeviceMapping>,
    registers: Option<ManuallyDrop<R>>,
    entries: u32,
    active: bool,
    readable: Option<u32>,
    acquired: bool,
    closed: bool,
    retiring: bool,
}
impl<R> LinuxFaultRing<R> {
    /// Initialize stable caller-owned storage before allocating DMA. The slot
    /// contains a valid owner even when this returns an error; the caller must
    /// retain it and explicitly close it. No existing value may occupy `slot`.
    ///
    /// # Safety
    /// `slot` is aligned, writable, exclusive storage for Self. Its enclosing
    /// module/GPU owner outlives every cleanup attempt and hardware reference.
    pub(super) unsafe fn prepare_in_place(
        slot: *mut Self,
        dma: LinuxDma,
        entries: u32,
    ) -> Result<(), Error> {
        // SAFETY: caller upholds `prepare_in_place`'s safety contract (`slot` is aligned,
        // writable, exclusive storage for `Self`); every field is initialized via raw writes
        // before creating `&mut Self` in `(*slot).allocate()`.
        unsafe {
            core::ptr::addr_of_mut!((*slot).dma).write(dma);
            core::ptr::addr_of_mut!((*slot).backing).write(None);
            core::ptr::addr_of_mut!((*slot).mapping).write(None);
            core::ptr::addr_of_mut!((*slot).registers).write(None);
            core::ptr::addr_of_mut!((*slot).entries).write(entries);
            core::ptr::addr_of_mut!((*slot).active).write(false);
            core::ptr::addr_of_mut!((*slot).readable).write(None);
            core::ptr::addr_of_mut!((*slot).acquired).write(false);
            core::ptr::addr_of_mut!((*slot).closed).write(false);
            core::ptr::addr_of_mut!((*slot).retiring).write(false);
            if entries == 0 || entries > (16 * 1024 * 1024 / 32) {
                return Err(Error::Invalid);
            }
            (*slot).allocate()
        }
    }
    /// `dma` must already have its enclosing module/GPU owner held by the caller.
    /// On failure the returned owner retains even partially allocated resources.
    #[allow(clippy::result_large_err)] // no allocator; ownership must survive errors
    pub fn prepare(dma: LinuxDma, entries: u32) -> Result<Self, (Error, Self)> {
        let mut slot = core::mem::MaybeUninit::<Self>::uninit();
        // SAFETY: `slot` provides aligned, writable, exclusive storage for `Self` and `dma`'s
        // module/GPU owner is retained by the caller.
        let result = unsafe { Self::prepare_in_place(slot.as_mut_ptr(), dma, entries) };
        // SAFETY: `prepare_in_place` initializes every field of `Self` unconditionally,
        // including on error paths.
        let owner = unsafe { slot.assume_init() };
        match result {
            Ok(()) => Ok(owner),
            Err(error) => Err((error, owner)),
        }
    }
    fn allocate(&mut self) -> Result<(), Error> {
        // Original040715 rounds the descriptor to whole4KiB GPU pages.
        // Own the padding too before a PTE can cover the final packet page.
        let bytes = (u64::from(self.entries) * 32 + 4095) & !4095;
        let b = self.dma.allocate(bytes, 4096).map_err(Error::Dma)?;
        self.backing = Some(b);
        // LinuxDma's C allocator zeroes the entire backing before this mapping
        // is made available. It is genuinely coherent, not a cached CPU buffer.
        if !b.coherent {
            return Err(Error::Invalid);
        }
        self.mapping = Some(self.dma.map(&b).map_err(Error::Dma)?);
        Ok(())
    }
    pub fn dma_address(&self) -> Result<u64, Error> {
        if self.closed {
            return Err(Error::State);
        }
        self.mapping.map(|m| m.address).ok_or(Error::State)
    }
    pub(super) fn flush_unpublished_cpu_writes(&mut self) -> Result<(), Error> {
        self.unpublished_extent()?;
        self.dma
            .flush_backing(self.backing.as_ref().ok_or(Error::State)?)
            .map_err(Error::Dma)
    }
    pub(super) fn logical_bytes(&self) -> u64 {
        u64::from(self.entries) * 32
    }
    pub(super) fn unpublished_extent(&self) -> Result<(u64, u64), Error> {
        if self.active || self.retiring || self.closed {
            return Err(Error::State);
        }
        let (backing, mapping) = self
            .backing
            .as_ref()
            .zip(self.mapping.as_ref())
            .ok_or(Error::State)?;
        if !backing.coherent || mapping.bytes != backing.bytes || backing.bytes & 4095 != 0 {
            return Err(Error::Invalid);
        }
        Ok((mapping.address, backing.bytes))
    }
    /// # Safety
    /// The selected GV100 PF/nonpolling/no-client-shadow ring is programmed with
    /// this exact address/entry count. Its sole producer writes payload before
    /// valid bit31 in DWORD7, and never reuses a valid entry until GET advances.
    /// Caller owns actual cached GET/wrap state, serializes all fault operations,
    /// retains GPU/FIFO access locks, and transfers its real IRQ/register/module
    /// authority in `registers`. IRQ handling must not race activation/removal.
    /// No allocation or zeroing is performed after the producer becomes active.
    pub unsafe fn activate(&mut self, registers: R) -> Result<(), (Error, R)> {
        if self.closed || self.active || self.retiring || self.mapping.is_none() {
            return Err((Error::State, registers));
        }
        self.registers = Some(ManuallyDrop::new(registers));
        self.active = true;
        Ok(())
    }
    /// Close an owner which has never been activated. Failure retains its state.
    pub fn close_unpublished(&mut self) -> Result<(), Error> {
        if self.active || self.registers.is_some() {
            return Err(Error::State);
        }
        self.cleanup()
    }
    /// # Safety
    /// First disable the fault producer and IRQ source, synchronize its hardirq,
    /// threaded and deferred handlers, remove every hardware reference to this
    /// allocation and prove all outstanding device writes completed. A barrier,
    /// GET==PUT, PCI removal flag or failed mask does not satisfy these conditions.
    /// Copied/failed fault packets must remain owned by the enclosing Ring owner.
    /// Retry after failure under the same quiescence; no reactivation is permitted.
    pub unsafe fn close_after_quiescence(&mut self) -> Result<Option<R>, Error> {
        self.active = false;
        self.retiring = true;
        self.readable = None;
        self.cleanup()?;
        Ok(self.registers.take().map(ManuallyDrop::into_inner))
    }
    fn cleanup(&mut self) -> Result<(), Error> {
        if self.closed {
            return Err(Error::State);
        }
        if let Some(m) = self.mapping {
            self.dma
                .unmap(self.backing.as_ref().ok_or(Error::State)?, &m)
                .map_err(Error::Dma)?;
            self.mapping = None;
        }
        if let Some(b) = self.backing {
            self.dma.release(&b).map_err(Error::Dma)?;
            self.backing = None;
        }
        self.dma.close_in_place().map_err(Error::Dma)?;
        self.closed = true;
        Ok(())
    }
    fn offset(&self, index: u32, word: u32) -> Result<u64, NvStatus> {
        if !self.active || self.closed || index >= self.entries || word >= 8 {
            return Err(INVALID_STATE);
        }
        Ok(u64::from(index) * 32 + u64::from(word) * 4)
    }
    fn read_word(&mut self, index: u32, word: u32) -> Result<u32, NvStatus> {
        let offset = self.offset(index, word)?;
        let (b, m) = self
            .backing
            .as_ref()
            .zip(self.mapping.as_ref())
            .ok_or(INVALID_STATE)?;
        // SAFETY: `offset` is bounds-checked within `entries * 32` while `self.active && !self.closed`,
        // `(b, m)` is a live coherent DMA mapping, and `activate`'s safety contract guarantees
        // producer ownership until the valid bit is set and consumer ownership until GET advances.
        unsafe { self.dma.read_shared_word(b, m, offset) }
            .map(u32::from_le)
            .map_err(|_| INVALID_STATE)
    }
}
impl<R: FaultRegisters> Backing for LinuxFaultRing<R> {
    fn entries(&self) -> u32 {
        self.entries
    }
    fn clear_nonreplayable_interrupt(&mut self) -> Result<(), NvStatus> {
        if !self.active {
            return Err(INVALID_STATE);
        }
        self.registers
            .as_mut()
            .ok_or(INVALID_STATE)?
            .clear_nonreplayable_interrupt()
    }
    fn header(&mut self, index: u32) -> Result<u32, NvStatus> {
        self.readable = None;
        self.acquired = false;
        let h = self.read_word(index, 7)?;
        if h & 0x8000_0000 != 0 {
            self.readable = Some(index);
        }
        Ok(h)
    }
    fn acquire_payload(&mut self, index: u32) -> Result<(), NvStatus> {
        if self.readable != Some(index) {
            return Err(INVALID_STATE);
        }
        let offset = self.offset(index, 0)?;
        let (b, m) = self
            .backing
            .as_ref()
            .zip(self.mapping.as_ref())
            .ok_or(INVALID_STATE)?;
        self.dma
            .sync_for_cpu(b, m, offset, 32)
            .map_err(|_| INVALID_STATE)?;
        self.acquired = true;
        Ok(())
    }
    fn packet(&mut self, index: u32) -> Result<Packet, NvStatus> {
        if self.readable != Some(index) || !self.acquired {
            return Err(INVALID_STATE);
        }
        let mut p = Packet::default();
        for (word, value) in p.0.iter_mut().enumerate() {
            *value = self.read_word(index, word as u32)?;
        }
        Ok(p)
    }
    fn clear_packet(&mut self, index: u32) -> Result<(), NvStatus> {
        // Original040712 clears the complete 32-byte packet, not merely valid.
        // Even a direct Backing caller must first establish consumer ownership.
        if self.header(index)? & 0x8000_0000 == 0 {
            return Err(INVALID_STATE);
        }
        self.acquire_payload(index)?;
        for word in 0..8 {
            let offset = self.offset(index, word)?;
            let (b, m) = self
                .backing
                .as_ref()
                .zip(self.mapping.as_ref())
                .ok_or(INVALID_STATE)?;
            // SAFETY: `header` observed the valid bit and `acquire_payload` synced the 32-byte
            // entry for CPU ownership; `offset` is bounds-checked within the live coherent mapping
            // `(b, m)` and the producer does not touch this slot until GET advances.
            unsafe { self.dma.write_shared_word(b, m, offset, 0) }.map_err(|_| INVALID_STATE)?;
        }
        self.readable = None;
        self.acquired = false;
        Ok(())
    }
    fn release_writes(&mut self) -> Result<(), NvStatus> {
        if !self.active {
            return Err(INVALID_STATE);
        }
        let (b, m) = self
            .backing
            .as_ref()
            .zip(self.mapping.as_ref())
            .ok_or(INVALID_STATE)?;
        self.dma
            .sync_for_device(b, m, 0, b.bytes)
            .map_err(|_| INVALID_STATE)
    }
    fn publish_get(&mut self, index: u32) -> Result<(), NvStatus> {
        self.offset(index, 0)?;
        self.registers
            .as_mut()
            .ok_or(INVALID_STATE)?
            .publish_get(index)
    }
}
