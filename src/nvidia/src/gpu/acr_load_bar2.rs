//! The memory and address-space services of `acr_load` on BAR0 and BAR2 of a
//! GV100 whose BAR2 space `mmu::bar2_setup` bound.
//!
//! Evidence, by part. [E] here is `tools/check_gpu_falcon_vaspace_binary.py`
//! (oracle `target/gpu-stage/original-falcon-vaspace.txt`, report
//! `reports/gpu-falcon-vaspace-original.json`): the original Falcon
//! functions at +0x260 (_nv028420rm), +0x270 (_nv028379rm) and +0x268
//! (_nv028781rm) executed with everything below them (vmmCreateVaspace
//! _nv060601rm, the space's pin and unpin at vtable +0xe0/+0xe8,
//! kgmmuInstBlkInit _nv040832rm, dmaAllocMapping _nv026096rm, dmaFreeMapping
//! _nv026107rm, _nv060602rm, the page-level walker and its callbacks, the
//! format code) on a BAR2 space the original bring-up bound in the same
//! emulation. The ignored test `compare_original_falcon_vaspace` compares
//! every event of every case.
//!
//! * [T] The order, BAR2 offsets and lengths of every access, and the BAR0
//!   invalidate and flush sequences, equal the physical trace of the
//!   original driver on a Tesla V100 (ignored test
//!   `physical_transcript_is_reproduced_from_the_container`; the trace
//!   records byte copies without data).
//! * [E] For the Falcon address space: the instance block words (the
//!   64-bit limit at 0x208, then 0x204 and 0x200; also [T]), the zero fills,
//!   every directory entry (`(table >> 12) << 8 | 2`; the directory above
//!   the page table holds a 16-byte dual entry whose first half is zero),
//!   every page entry (`(page >> 12) << 8 | 1`), the bytes, sizes and order
//!   of the teardown's fills, the invalidate of the space (0x800000c1 with
//!   the root's address) and the two bus flushes, the allocation order and
//!   the release order. The mapping flags the original passes (0 for the HS
//!   image, whose descriptor has cache attribute 1; 0x10 for attribute 0) do
//!   not change a page entry. Which service does what in the teardown is
//!   also [E]: the unmap clears all entries, releases the page table and the
//!   three directories and invalidates; the unpin releases the root; the
//!   destruction of the space has no device access.
//! * [E], through a fixture: the BAR2 mapping cache (memdescMapInternal
//!   _nv043739rm, memdescUnmapInternal _nv043773rm, descriptor destruction)
//!   is supplied by the harness, which places a mapping at the lowest free
//!   offset and lets the original aperture update _nv039638rm write its
//!   entries. That placement, the sparse entries of a released mapping and
//!   the absence of an access when a descriptor with a kept mapping goes
//!   away are [T]; the write-combine flush before the bus flush of an unmap
//!   follows the pseudocode of _nv043773rm [D] and cannot be seen in the
//!   trace.
//! * [I] Not executed and not in the trace: a failed allocation of a page
//!   level or of the root (the status is passed on and what was allocated
//!   stays), an instance block outside the framebuffer, an image of 17 to
//!   511 pages (same code, executed up to 16), a larger image or a second
//!   mapping (both refused), and the image-copy services of `acr_load`
//!   beyond their traced extents.
//!
//! The caller provides the framebuffer allocator (`Io::allocate`): the
//! original takes these pages from its internal heap (`mmu::placement`).
use super::{
    acr_load::{self, DescriptorRequest},
    acr_wpr_region, clock_gating,
    nvdec_hs_run::{self as flcn},
    registers::RegisterIo,
};
use crate::mmu::bar2_setup::{self, entry_offset, status, Plan};
use nv_rs_abi::NvStatus;

const PAGE: u64 = 0x1000;
/// Trigger, all VA, replay none, hub and engine TLBs: the command the
/// original writes for the Falcon address space (transcript line 141135).
pub const INVALIDATE_SPACE: u32 = 0x8000_00c1;
/// Descriptors alive at once: region primary, shadow, the image, the
/// instance block and five page levels.
pub const SLOTS: usize = 12;
/// Page levels below the root for one 4 KiB mapping.
const LEVELS: usize = 4;
/// Offsets inside the instance block.
const PDB_LOW: u32 = 0x200;
const PDB_HIGH: u32 = 0x204;
const VA_LIMIT: u32 = 0x208;

/// Device access and the services this module passes through.
pub trait Io: bar2_setup::Io {
    type Timeout;
    /// A byte copy into BAR2 (the original's os_mem_copy).
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus>;
    fn bar2_copy_from(&mut self, offset: u32, bytes: &mut [u8]) -> Result<(), NvStatus>;
    /// A byte fill of BAR2 (os_mem_set).
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus>;
    /// One 64-bit store.
    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus>;
    /// A framebuffer range for a descriptor: the original's _nv043691rm.
    fn allocate(
        &mut self,
        request: DescriptorRequest,
        tag: u32,
    ) -> Result<Result<u64, NvStatus>, NvStatus>;
    /// A page of the Falcon address space's page levels (root first).
    fn allocate_level(&mut self, level: u32) -> Result<Result<u64, NvStatus>, NvStatus>;
    fn release(&mut self, address: u64, bytes: u64) -> Result<(), NvStatus>;
    /// Whether the CPU copy buffer exists (`acr_load::Services::copy_buffer`).
    fn copy_buffer(&mut self, bytes: u64) -> Result<bool, NvStatus>;
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus>;
    fn falcon_timeout_start(
        &mut self,
        microseconds: u32,
        flags: u32,
    ) -> Result<<Self as Io>::Timeout, NvStatus>;
    fn falcon_timeout_check(
        &mut self,
        timeout: &mut <Self as Io>::Timeout,
        line: u32,
    ) -> Result<NvStatus, NvStatus>;
    fn fifo_lookup(
        &mut self,
        input_type: u32,
        input: u32,
        output_type: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus>;
    fn gpu_section(&mut self, begin: bool) -> Result<(), NvStatus>;
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus>;
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus>;
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus>;
    fn vbios_slot_240(&mut self, index: u32, value: u32) -> Result<(), NvStatus>;
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus>;
    fn pmu_slot_2f8_status(&mut self, status: NvStatus) -> Result<(), NvStatus>;
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    bytes: u64,
    request: Option<DescriptorRequest>,
    address: Option<u64>,
    /// BAR2 offset of the current mapping.
    mapped: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Space {
    /// Root directory, then the three lower directories and the page table.
    levels: [Option<usize>; LEVELS + 1],
    mapped: Option<(u64, u64)>,
}

/// `acr_load::Services` on a bound BAR2 space.
///
/// `bar2_base` is the lowest BAR2 offset the bus's mapping allocator has
/// free (0x2000 on the traced V100, where two earlier mappings stay); every
/// mapping is placed at the lowest free offset from there, as the trace
/// shows, and the caller guarantees the offsets up to the region's size are
/// free.
pub struct Bar2Services<'a, I: Io> {
    io: &'a mut I,
    plan: &'a Plan,
    bar2_base: u32,
    slots: [Option<Slot>; SLOTS],
    space: Option<Space>,
}

impl<'a, I: Io> Bar2Services<'a, I> {
    pub fn new(io: &'a mut I, plan: &'a Plan, bar2_base: u32) -> Self {
        Self {
            io,
            plan,
            bar2_base,
            slots: [None; SLOTS],
            space: None,
        }
    }
    /// A descriptor for memory that already exists (the region allocations
    /// of an earlier InitLocked).
    pub fn adopt(&mut self, bytes: u64, address: u64) -> Result<usize, NvStatus> {
        let index = self.vacant()?;
        self.slots[index] = Some(Slot {
            bytes,
            request: None,
            address: Some(address),
            mapped: None,
        });
        Ok(index)
    }
    fn vacant(&self) -> Result<usize, NvStatus> {
        self.slots
            .iter()
            .position(Option::is_none)
            .ok_or(NvStatus::INVALID_ARGUMENT)
    }
    fn slot(&self, descriptor: usize) -> Result<Slot, NvStatus> {
        self.slots
            .get(descriptor)
            .copied()
            .flatten()
            .ok_or(NvStatus::INVALID_ARGUMENT)
    }
    fn pages(bytes: u64) -> u64 {
        bytes.div_ceil(PAGE)
    }
    /// The lowest BAR2 offset from `bar2_base` that no live mapping covers.
    fn lowest_free(&self, bytes: u64) -> u32 {
        let size = (Self::pages(bytes) * PAGE) as u32;
        let mut offset = self.bar2_base;
        loop {
            let clash = self.slots.iter().flatten().find_map(|slot| {
                let start = slot.mapped?;
                let end = start + (Self::pages(slot.bytes) * PAGE) as u32;
                (offset < end && start < offset + size).then_some(end)
            });
            match clash {
                Some(end) => offset = end,
                None => return offset,
            }
        }
    }
    fn flush_read(&mut self) -> Result<(), NvStatus> {
        bar2_setup::flush_page_read(self.io, self.plan).map_err(status)
    }
    /// The end of an access through a mapping that stays in place
    /// (_nv043773rm without the release flag): write-combine flush, then the
    /// bus flush.
    fn unmap_kept(&mut self) -> Result<(), NvStatus> {
        self.io.write_combine_flush();
        self.flush_read()
    }
    fn copy_u64(&mut self, at: u32, value: u64) -> Result<(), NvStatus> {
        let mut bytes = [0u8; 8];
        crate::le::idx::put_u64(&mut bytes, 0, value);
        self.io.bar2_copy_to(at, &bytes)
    }
    /// Entries of the mapping, one write-combine flush, the flush read and
    /// the BAR-space invalidate.
    fn entries(&mut self, offset: u32, address: Option<u64>, bytes: u64) -> Result<(), NvStatus> {
        for page in 0..Self::pages(bytes) {
            let entry = match address {
                Some(address) => bar2_setup::page_entry(address + page * PAGE).map_err(status)?,
                None => bar2_setup::SPARSE_PTE,
            };
            let at = self
                .plan
                .entry_offset(u64::from(offset) + page * PAGE)
                .map_err(status)?;
            self.copy_u64(at, entry)?;
        }
        self.io.write_combine_flush();
        self.flush_read()?;
        bar2_setup::invalidate_bar(self.io, self.plan).map_err(status)
    }
    fn map_slot(&mut self, descriptor: usize) -> Result<u32, NvStatus> {
        let slot = self.slot(descriptor)?;
        if let Some(offset) = slot.mapped {
            return Ok(offset);
        }
        let address = slot.address.ok_or(NvStatus::INVALID_ARGUMENT)?;
        let offset = self.lowest_free(slot.bytes);
        self.entries(offset, Some(address), slot.bytes)?;
        self.slots[descriptor] = Some(Slot {
            mapped: Some(offset),
            ..slot
        });
        Ok(offset)
    }
    fn release_mapping(&mut self, descriptor: usize) -> Result<(), NvStatus> {
        let slot = self.slot(descriptor)?;
        if let Some(offset) = slot.mapped {
            self.entries(offset, None, slot.bytes)?;
            self.slots[descriptor] = Some(Slot {
                mapped: None,
                ..slot
            });
        }
        Ok(())
    }
    fn mapped(&self, descriptor: usize, offset: u64, bytes: usize) -> Result<u32, NvStatus> {
        let slot = self.slot(descriptor)?;
        let base = slot.mapped.ok_or(NvStatus::INVALID_ARGUMENT)?;
        if offset
            .checked_add(bytes as u64)
            .is_none_or(|end| end > Self::pages(slot.bytes) * PAGE)
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(base + offset as u32)
    }
    /// A zeroed page of the Falcon address space, mapped and left mapped.
    fn level(&mut self, level: u32) -> Result<Result<usize, NvStatus>, NvStatus> {
        let address = match self.io.allocate_level(level)? {
            Ok(address) => address,
            Err(status) => return Ok(Err(status)),
        };
        let index = self.vacant()?;
        self.slots[index] = Some(Slot {
            bytes: PAGE,
            request: None,
            address: Some(address),
            mapped: None,
        });
        let offset = self.map_slot(index)?;
        self.io.bar2_fill(offset, 0, PAGE as u32)?;
        self.unmap_kept()?;
        Ok(Ok(index))
    }
    fn level_slot(&self, space: &Space, index: usize) -> Result<Slot, NvStatus> {
        self.slot(space.levels[index].ok_or(NvStatus::INVALID_ARGUMENT)?)
    }
    /// Returns a page level to the allocator. Its BAR2 mapping goes with the
    /// descriptor, without an access.
    fn release_level(&mut self, space: &mut Space, index: usize) -> Result<(), NvStatus> {
        let descriptor = space.levels[index].ok_or(NvStatus::INVALID_ARGUMENT)?;
        let slot = self.slot(descriptor)?;
        if let Some(address) = slot.address {
            self.io.release(address, slot.bytes)?;
        }
        self.slots[descriptor] = None;
        space.levels[index] = None;
        Ok(())
    }
    fn space_invalidate(&mut self, root: u64) -> Result<(), NvStatus> {
        bar2_setup::invalidate_space(self.io, root, INVALIDATE_SPACE).map_err(status)?;
        bar2_setup::flush_bus(self.io).map_err(status)?;
        bar2_setup::flush_bus(self.io).map_err(status)
    }
}

impl<I: Io> RegisterIo for Bar2Services<'_, I> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        bar2_setup::Io::read32(self.io, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        bar2_setup::Io::write32(self.io, offset, value)
    }
}

/// The SEC2 reset loads no clock-gating table.
impl<I: Io> clock_gating::Services for Bar2Services<'_, I> {
    fn feature_state(&mut self, _: u32, _: u32) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn record_feature(&mut self, _: u32, _: u32, _: bool) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_118(&mut self, _: bool) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_178(&mut self, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl<I: Io> flcn::Io for Bar2Services<'_, I> {
    type Timeout = <I as Io>::Timeout;
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        self.io.delay_us(microseconds)
    }
    fn timeout_reset(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn timeout_start(&mut self, microseconds: u32, flags: u32) -> Result<Self::Timeout, NvStatus> {
        self.io.falcon_timeout_start(microseconds, flags)
    }
    fn timeout_check(
        &mut self,
        timeout: &mut Self::Timeout,
        line: u32,
    ) -> Result<NvStatus, NvStatus> {
        self.io.falcon_timeout_check(timeout, line)
    }
    fn fifo_lookup(
        &mut self,
        input_type: u32,
        input: u32,
        output_type: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        self.io.fifo_lookup(input_type, input, output_type)
    }
    fn gpu_section(&mut self, begin: bool) -> Result<(), NvStatus> {
        self.io.gpu_section(begin)
    }
    fn lsfm_manages_falcon(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn vbios_slot_270(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn fuse_register_67c(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_slot_3b8(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl<I: Io> acr_wpr_region::Services for Bar2Services<'_, I> {
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        self.io.gpu_check()
    }
    fn log_region(&mut self, _: u32, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl<I: Io> acr_load::Services for Bar2Services<'_, I> {
    type Descriptor = usize;
    fn descriptor_create(
        &mut self,
        request: DescriptorRequest,
    ) -> Result<Result<usize, NvStatus>, NvStatus> {
        let index = self.vacant()?;
        self.slots[index] = Some(Slot {
            bytes: request.bytes,
            request: Some(request),
            address: None,
            mapped: None,
        });
        Ok(Ok(index))
    }
    fn descriptor_allocate(
        &mut self,
        descriptor: usize,
        tag: u32,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let slot = self.slot(descriptor)?;
        let request = slot.request.ok_or(NvStatus::INVALID_ARGUMENT)?;
        Ok(match self.io.allocate(request, tag)? {
            Ok(address) => {
                self.slots[descriptor] = Some(Slot {
                    address: Some(address),
                    ..slot
                });
                Ok(address)
            }
            Err(status) => Err(status),
        })
    }
    fn descriptor_free(&mut self, descriptor: usize) -> Result<(), NvStatus> {
        let slot = self.slot(descriptor)?;
        if let Some(address) = slot.address {
            self.io.release(address, slot.bytes)?;
        }
        Ok(())
    }
    /// A mapping the unmap left in place goes with its descriptor; the trace
    /// shows no BAR2 or BAR0 access for it.
    fn descriptor_destroy(&mut self, descriptor: usize) -> Result<(), NvStatus> {
        self.slot(descriptor)?;
        self.slots[descriptor] = None;
        Ok(())
    }
    fn map(&mut self, descriptor: usize, _: u32) -> Result<bool, NvStatus> {
        self.map_slot(descriptor).map(|_| true)
    }
    fn unmap(&mut self, descriptor: usize, flags: u32) -> Result<(), NvStatus> {
        if flags & acr_load::UNMAP_RELEASE != 0 {
            self.release_mapping(descriptor)
        } else {
            self.unmap_kept()
        }
    }
    fn transfer_begin(&mut self, descriptor: usize, _: u32) -> Result<bool, NvStatus> {
        self.map_slot(descriptor).map(|_| true)
    }
    fn transfer_end(&mut self, descriptor: usize, _: u32) -> Result<(), NvStatus> {
        self.release_mapping(descriptor)?;
        self.flush_read()
    }
    fn copy_to(&mut self, descriptor: usize, offset: u64, bytes: &[u8]) -> Result<(), NvStatus> {
        let at = self.mapped(descriptor, offset, bytes.len())?;
        self.io.bar2_copy_to(at, bytes)
    }
    fn store_words(
        &mut self,
        descriptor: usize,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), NvStatus> {
        let at = self.mapped(descriptor, offset, bytes.len())?;
        for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
            self.io
                .bar2_write32(at + 4 * index as u32, crate::le::idx::u32(word, 0))?;
        }
        Ok(())
    }
    fn copy_from(
        &mut self,
        descriptor: usize,
        offset: u64,
        bytes: &mut [u8],
    ) -> Result<(), NvStatus> {
        let at = self.mapped(descriptor, offset, bytes.len())?;
        self.io.bar2_copy_from(at, bytes)
    }
    fn fill(&mut self, descriptor: usize, value: u8) -> Result<NvStatus, NvStatus> {
        let offset = self.map_slot(descriptor)?;
        let bytes = self.slot(descriptor)?.bytes;
        self.io.bar2_fill(offset, value, bytes as u32)?;
        self.unmap_kept()?;
        Ok(NvStatus::OK)
    }
    /// The operating-system cache flush of a CPU mapping has no device access.
    fn os_flush(&mut self, _: usize, _: u64) -> Result<(), NvStatus> {
        Ok(())
    }
    fn copy_buffer(&mut self, bytes: u64) -> Result<bool, NvStatus> {
        self.io.copy_buffer(bytes)
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        self.flush_read()
    }
    fn address_space_create(
        &mut self,
        start: u64,
        limit: u64,
        _: u64,
    ) -> Result<NvStatus, NvStatus> {
        if (start, limit) != (acr_load::FALCON_VA_START, acr_load::FALCON_VA_LIMIT)
            || self.space.is_some()
        {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.space = Some(Space {
            levels: [None; LEVELS + 1],
            mapped: None,
        });
        Ok(NvStatus::OK)
    }
    /// The root directory: a zeroed page whose four entries are cleared again.
    fn address_space_pin(&mut self) -> Result<NvStatus, NvStatus> {
        let mut space = self.space.ok_or(NvStatus::INVALID_ARGUMENT)?;
        let root = match self.level(0)? {
            Ok(root) => root,
            Err(status) => return Ok(status),
        };
        let offset = self.slot(root)?.mapped.ok_or(NvStatus::INVALID_ARGUMENT)?;
        self.io.bar2_fill(offset, 0, 32)?;
        self.unmap_kept()?;
        space.levels[0] = Some(root);
        self.space = Some(space);
        Ok(NvStatus::OK)
    }
    fn instance_block_init(&mut self, instance: usize) -> Result<NvStatus, NvStatus> {
        let space = self.space.ok_or(NvStatus::INVALID_ARGUMENT)?;
        let root = self
            .slot(space.levels[0].ok_or(NvStatus::INVALID_ARGUMENT)?)?
            .address
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        let offset = self.map_slot(instance)?;
        self.io
            .bar2_write64(offset + VA_LIMIT, acr_load::FALCON_VA_LIMIT)?;
        self.io
            .bar2_write32(offset + PDB_HIGH, (root >> 32) as u32)?;
        // Version 2 page tables with 64 KiB big pages, video memory target.
        self.io
            .bar2_write32(offset + PDB_LOW, root as u32 & 0xffff_f000 | 0xc00)?;
        self.unmap_kept()?;
        self.flush_read()?;
        Ok(NvStatus::OK)
    }
    fn page_size(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn address_space_map(
        &mut self,
        descriptor: usize,
        _: u64,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let mut space = self.space.ok_or(NvStatus::INVALID_ARGUMENT)?;
        let image = self.slot(descriptor)?;
        let address = image.address.ok_or(NvStatus::INVALID_ARGUMENT)?;
        let pages = Self::pages(image.bytes);
        // The first mapping of the empty space starts at its first address.
        let va = acr_load::FALCON_VA_START;
        if space.mapped.is_some() || (va >> 12 & 0x1ff) + pages > 0x200 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        for level in 1..=LEVELS {
            let page = match self.level(level as u32)? {
                Ok(page) => page,
                Err(status) => return Ok(Err(status)),
            };
            space.levels[level] = Some(page);
            self.space = Some(space);
            let child = self.slot(page)?.address.ok_or(NvStatus::INVALID_ARGUMENT)?;
            let parent = self
                .slot(space.levels[level - 1].ok_or(NvStatus::INVALID_ARGUMENT)?)?
                .mapped
                .ok_or(NvStatus::INVALID_ARGUMENT)?;
            let at = parent + entry_offset(level - 1, va);
            let pointer = bar2_setup::directory_pointer(child);
            if level == LEVELS {
                // A dual entry: no big-page table, then the 4 KiB page table.
                let mut entry = [0u8; 16];
                acr_load::put_u64(&mut entry, 8, pointer);
                self.io.bar2_copy_to(at, &entry)?;
            } else {
                self.copy_u64(at, pointer)?;
            }
            self.unmap_kept()?;
        }
        let table = self
            .slot(space.levels[LEVELS].ok_or(NvStatus::INVALID_ARGUMENT)?)?
            .mapped
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        for page in 0..pages {
            let entry = bar2_setup::page_entry(address + page * PAGE).map_err(status)?;
            self.copy_u64(table + entry_offset(LEVELS, va + page * PAGE), entry)?;
        }
        self.unmap_kept()?;
        self.flush_read()?;
        let root = self
            .slot(space.levels[0].ok_or(NvStatus::INVALID_ARGUMENT)?)?
            .address
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        self.space_invalidate(root)?;
        space.mapped = Some((va, pages));
        self.space = Some(space);
        Ok(Ok(va))
    }
    /// _nv026107rm for the only mapping of the space: the page entries are
    /// cleared twice; then, from the page table up to the first directory
    /// below the root, the parent's entry is cleared and the level is
    /// released; then the bus flush and the invalidate of the space. The
    /// root stays (it is pinned).
    fn address_space_unmap(&mut self, address: u64, _: usize) -> Result<(), NvStatus> {
        let mut space = self.space.ok_or(NvStatus::INVALID_ARGUMENT)?;
        let Some((va, pages)) = space.mapped.filter(|mapped| mapped.0 == address) else {
            return Err(NvStatus::INVALID_ARGUMENT);
        };
        let table = self
            .level_slot(&space, LEVELS)?
            .mapped
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        for _ in 0..2 {
            self.io
                .bar2_fill(table + entry_offset(LEVELS, va), 0, (pages * 8) as u32)?;
            self.unmap_kept()?;
        }
        for index in (0..LEVELS).rev() {
            let parent = self
                .level_slot(&space, index)?
                .mapped
                .ok_or(NvStatus::INVALID_ARGUMENT)?;
            // The directory above the page table holds a dual entry.
            let bytes = if index == LEVELS - 1 { 16 } else { 8 };
            self.io
                .bar2_fill(parent + entry_offset(index, va), 0, bytes)?;
            self.unmap_kept()?;
            self.release_level(&mut space, index + 1)?;
            self.space = Some(space);
        }
        let root = self
            .level_slot(&space, 0)?
            .address
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        self.flush_read()?;
        self.space_invalidate(root)?;
        space.mapped = None;
        self.space = Some(space);
        Ok(())
    }
    /// The space's function at +0xe8: the root directory is released. No
    /// entry is written and nothing is invalidated.
    fn address_space_unpin(&mut self) -> Result<(), NvStatus> {
        let mut space = self.space.ok_or(NvStatus::INVALID_ARGUMENT)?;
        if space.mapped.is_some() || space.levels[1..].iter().any(Option::is_some) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        if space.levels[0].is_some() {
            self.release_level(&mut space, 0)?;
        }
        self.space = Some(space);
        Ok(())
    }
    /// _nv060602rm after the unmap and the unpin: no device access and no
    /// release is left. A space that still holds a level (a mapping that
    /// failed half way, or no unpin) was not executed in the original and is
    /// refused.
    fn address_space_destroy(&mut self) -> Result<(), NvStatus> {
        let space = self.space.ok_or(NvStatus::INVALID_ARGUMENT)?;
        if space.mapped.is_some() || space.levels.iter().any(Option::is_some) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.space = None;
        Ok(())
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        self.io.gpu_1e70_slot_100()
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        self.io.lpwr_slot_178()
    }
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus> {
        self.io.vbios_slot_238(argument)
    }
    fn vbios_slot_240(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        self.io.vbios_slot_240(index, value)
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        self.io.pmu_slot_508()
    }
    fn pmu_slot_2f8_status(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        self.io.pmu_slot_2f8_status(status)
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        self.io.gpu_check()
    }
}

#[cfg(test)]
#[path = "acr_load_bar2_tests.rs"]
mod tests;
