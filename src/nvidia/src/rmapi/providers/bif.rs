//! PCIe atomics capability words of the bus-interface object: OBJBIF (GPU+0x1e88) +0xbf0,
//! thirteen records of a byte and a word, eight bytes apart. 0x2080182a
//! (`_nv057446rm` -> `_nv057447rm`) copies them for the GPU itself (first parameter word
//! 0); any other first word is NOT_SUPPORTED, as is a GPU without OBJBIF and KernelBif or
//! whose bus type (GPU+0x200) is not 3.
//!
//! After the original's constructors every record is zero, and the capture of an
//! initialized V100 shows zero records too; no writer was searched for.
//!
//! The bus-type gate is [`gpu_atomics_on_bus`]: an integrated GPU off PCIe (GV11B on
//! Tegra194) gets NOT_SUPPORTED whatever bus-type value its GPU+0x200 holds, because only
//! the value 3 passes. Which value 580 stores there for a Tegra iGPU, and whether it
//! constructs OBJBIF/KernelBif at all, is not recorded here.
use crate::le::idx::{put_u16, put_u32};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const ATOMICS_RECORDS: usize = 13;
pub const ATOMICS_PARAMS: usize = 112;
/// GPU+0x200 value that `_nv057446rm` accepts: PCI Express.
pub const BUS_TYPE_PCI_EXPRESS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Atomics {
    pub records: [(u8, u32); ATOMICS_RECORDS],
}

impl Atomics {
    pub const fn new() -> Self {
        Self {
            records: [(0, 0); ATOMICS_RECORDS],
        }
    }
}

impl Default for Atomics {
    fn default() -> Self {
        Self::new()
    }
}

/// `_nv057447rm` on a PCIe GPU with both bus-interface objects.
pub fn supported_gpu_atomics(atomics: &Atomics, params: &mut [u8]) -> NvStatus {
    gpu_atomics_on_bus(BUS_TYPE_PCI_EXPRESS, atomics, params)
}

/// `_nv057446rm` -> `_nv057447rm` for a GPU with both bus-interface objects whose GPU+0x200
/// holds `bus_type`. The bus-type and first-word refusals return the same status and
/// write nothing, so their order is not observable.
pub fn gpu_atomics_on_bus(bus_type: u32, atomics: &Atomics, params: &mut [u8]) -> NvStatus {
    if params.len() < ATOMICS_PARAMS {
        return status::INVALID_ARGUMENT;
    }
    if bus_type != BUS_TYPE_PCI_EXPRESS || params[..4] != [0; 4] {
        return status::NOT_SUPPORTED;
    }
    for (index, (flag, word)) in atomics.records.iter().enumerate() {
        params[8 + 8 * index] = *flag;
        params[12 + 8 * index..16 + 8 * index].copy_from_slice(&word.to_le_bytes());
    }
    status::OK
}

/// `0x8d400`: PEX lane error status. The original reads it as a 32-bit register and
/// stores only the low 16 bits (`mov word ptr [R13], AX` in `_nv017526rm`).
pub const PEX_LANE_ERROR_STATUS: u32 = 0x8d400;
/// `0x8d40c`, `0x8d410`, `0x8d414`, `0x8d418`: the four lane-group error counters,
/// each stored as a 32-bit word in that order.
pub const PEX_LANE_ERROR_COUNTS: [u32; 4] = [0x8d40c, 0x8d410, 0x8d414, 0x8d418];
/// `NV2080_CTRL_CMD_BUS_GET_PEX_LANE_COUNTERS` parameter size: a `u16` status and four
/// `u32` counters packed with no padding (the counters start at byte 2).
pub const PEX_LANE_PARAMS: usize = 18;

/// `0x20801816` `NV2080_CTRL_CMD_BUS_GET_PEX_LANE_COUNTERS` (`_nv057450rm` ->
/// `OBJBIF+0x418` `_nv017526rm`): writes the PEX lane error status to `params[0..2]` and
/// the four lane error counters to `params[2..18]`. `read32` is the GPU's BAR0 read; the
/// original reads exactly these five registers, in this order, through its GPU register
/// object.
///
/// `_nv017526rm` is bound to slot `0x418` on every chip tag from GM107 to GV100
/// (stock_hal), so nothing here depends on the chip. Stock answers `0x56` when the
/// bus-interface object is missing; when nvdriver has no active engine for the GPU the
/// kernel call is not made and the control dispatch answers `NOT_SUPPORTED`.
///
/// A failed BAR0 read returns that read's status (stock divergence SD-63). Stock's
/// register-read helper has no error return - it hands back a value for a failed access
/// and the handler still returns 0 - so the difference is only reachable on a failing GPU.
pub fn pex_lane_counters(
    mut read32: impl FnMut(u32) -> Result<u32, NvStatus>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < PEX_LANE_PARAMS {
        return status::INVALID_PARAM_STRUCT;
    }
    let (lane_status, counts) = match read_lane_error_registers(&mut read32) {
        Ok(values) => values,
        // stock divergence SD-63: `_nv017526rm` always returns 0; the checked read keeps its error.
        Err(status) => return status,
    };
    put_u16(params, 0, lane_status);
    for (index, &count) in counts.iter().enumerate() {
        put_u32(params, 2 + 4 * index, count);
    }
    status::OK
}

/// `_nv017526rm`: `0x8d400` as a 16-bit lane error status, then `0x8d40c`, `0x8d410`,
/// `0x8d414` and `0x8d418` as the four 32-bit lane-group error counters, in that order.
fn read_lane_error_registers(
    read32: &mut impl FnMut(u32) -> Result<u32, NvStatus>,
) -> Result<(u16, [u32; PEX_LANE_ERROR_COUNTS.len()]), NvStatus> {
    let lane_status = read32(PEX_LANE_ERROR_STATUS)?;
    let mut counts = [0u32; PEX_LANE_ERROR_COUNTS.len()];
    for (index, &register) in PEX_LANE_ERROR_COUNTS.iter().enumerate() {
        counts[index] = read32(register)?;
    }
    Ok((lane_status as u16, counts))
}

/// `NV2080_CTRL_CMD_BUS_GET_PEX_COUNTERS` (`0x20801813`) parameter size: the mask and five
/// scalars followed by thirty-one `u16` counters (`NV2080_CTRL_BUS_GET_PEX_COUNTERS_PARAMS`,
/// 76 bytes).
pub const PEX_COUNTERS_PARAMS: usize = 76;

/// Mask bit 21, `NV2080_CTRL_BUS_PEX_COUNTER_TOTAL_CORR_ERROR_COUNT`: the sum of the first
/// eleven counters. It is also part of the test of each of those eleven reads
/// (`mask & (0x200000 | bit)` in `_nv057449rm`), so it alone reads all of them.
const PEX_TOTAL_CORR_ERROR_COUNT: u32 = 0x0020_0000;

/// Where one PEX counter id comes from (`_nv017518rm` / `_nv017519rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PexCounterSource {
    /// One BAR0 register, stored as its low 16 bits (`ushort` in `_nv017518rm`).
    Word(u32),
    /// `_nv017526rm`'s lane-error registers: the byte sum of the four counters when the
    /// lane error status is non-zero, else 0.
    LaneErrors,
    /// The `0x884ac` PCI status word, one byte at `shift` bits.
    PciStatus(u32),
}

/// `0x884ac`: the PCI status word whose bytes answer counter ids `0x18`..`0x1a`.
const PEX_PCI_STATUS: u32 = 0x884ac;

/// The counter id that `_nv057449rm` reads for a mask bit [D]: bit `b` up to 27 is id
/// `b + 1`; bits 28..30 skip id `0x1d` and are `b + 2`. Bit 21 is the sum and has no id.
///
/// The clear control uses the same ids except at bit 21, where it clears id `0x16`
/// (`_nv057411rm`), so its mapping (`gpu::rc_recovery::bif_counter_id_for_bit`) is not this
/// one and is not shared.
fn pex_counter_id(bit: u32) -> u32 {
    if bit <= 27 {
        bit + 1
    } else {
        bit + 2
    }
}

/// The counter id behind each register, as `_nv017518rm` (ids `1`..`0x15`, `0x17`..`0x1a`)
/// and `_nv017519rm` (ids `0x1b`, `0x1c`, `0x1e`, `0x1f`, `0x20`) select them [D].
/// `0x16` and `0x1d` have no entry and answer `NOT_SUPPORTED`, as stock does.
fn pex_counter_source(id: u32) -> Option<PexCounterSource> {
    Some(match id {
        0x01 => PexCounterSource::Word(0x8d440),
        0x02 => PexCounterSource::Word(0x8d580),
        0x03 => PexCounterSource::Word(0x8d5c0),
        0x04 => PexCounterSource::Word(0x8d6c0),
        0x05 => PexCounterSource::Word(0x8d700),
        0x06 => PexCounterSource::Word(0x8d404),
        0x07 => PexCounterSource::Word(0x8d408),
        0x08 => PexCounterSource::Word(0x8d480),
        0x09 => PexCounterSource::Word(0x8d4c0),
        0x0a => PexCounterSource::Word(0x8d500),
        0x0b => PexCounterSource::Word(0x8d540),
        0x0c => PexCounterSource::LaneErrors,
        0x0d => PexCounterSource::Word(0x8d600),
        0x0e => PexCounterSource::Word(0x8d640),
        0x0f => PexCounterSource::Word(0x8d680),
        0x10 => PexCounterSource::Word(0x8d740),
        0x11 => PexCounterSource::Word(0x8d780),
        0x12 => PexCounterSource::Word(0x8d7c0),
        0x13 => PexCounterSource::Word(0x8d800),
        0x14 => PexCounterSource::Word(0x8d840),
        0x15 => PexCounterSource::Word(0x8d880),
        0x17 => PexCounterSource::Word(0x88854),
        0x18 => PexCounterSource::PciStatus(8),
        0x19 => PexCounterSource::PciStatus(16),
        0x1a => PexCounterSource::PciStatus(24),
        0x1b => PexCounterSource::Word(0x8d910),
        0x1c => PexCounterSource::Word(0x8d950),
        0x1e => PexCounterSource::Word(0x8d990),
        0x1f => PexCounterSource::Word(0x8d9d0),
        0x20 => PexCounterSource::Word(0x8e0c4),
        _ => return None,
    })
}

/// One counter id's value: `_nv017518rm` / `_nv017519rm` for `id`.
///
/// Every plain register is read as 32 bits and kept as 16 (`(uint)(ushort)value`), which
/// the offline run shows: `0x8d440 := 0x00010002` stores `0x0002` and adds `0x0002`.
/// The lane-error id sums the four counters byte by byte (full 32-bit counters), and the
/// PCI status ids keep one byte of the 32-bit read.
fn read_pex_counter(
    id: u32,
    read32: &mut impl FnMut(u32) -> Result<u32, NvStatus>,
) -> Result<u32, NvStatus> {
    match pex_counter_source(id) {
        Some(PexCounterSource::Word(register)) => Ok(u32::from(read32(register)? as u16)),
        Some(PexCounterSource::PciStatus(shift)) => Ok((read32(PEX_PCI_STATUS)? >> shift) & 0xff),
        Some(PexCounterSource::LaneErrors) => {
            let (lane_status, counts) = read_lane_error_registers(read32)?;
            let mut sum = 0u32;
            if lane_status != 0 {
                for count in counts {
                    sum += (count & 0xff)
                        + ((count >> 8) & 0xff)
                        + ((count >> 16) & 0xff)
                        + (count >> 24);
                }
            }
            Ok(sum)
        }
        None => Err(status::NOT_SUPPORTED),
    }
}

/// `0x20801813` `NV2080_CTRL_CMD_BUS_GET_PEX_COUNTERS` (`_nv057449rm`): for every set bit of
/// the caller's mask at `params[0..4]`, reads that counter and stores it in its field.
///
/// The reply fields (`NV2080_CTRL_BUS_GET_PEX_COUNTERS_PARAMS`): mask `+0x00` (never
/// changed), the sum `+0x04`, `u16` `+0x08`, `u8` `+0x0a`, `+0x0b`, `+0x0c`, and
/// `pexCounters[31]` at `+0x0e`. Bit `b` of the mask fills `pexCounters[b]` for
/// `0..=20` and `26..=30`; bit 21 writes the sum of the first eleven counters; bits 22
/// to 25 fill the four scalars. Bits 26..30 reach ids `0x1b`, `0x1c`, `0x1e`, `0x1f`,
/// `0x20` (id `0x1d` is skipped). Bit 31 is ignored.
///
/// The mask is not a validity report: stock leaves it as sent and returns OK for every
/// bit, so a caller cannot tell a supported counter from an unsupported one by it.
///
/// A failed BAR0 read returns that read's status, after the fields of the earlier bits
/// were written, and a PRI fault word is `NOT_SUPPORTED` (stock divergence SD-69). Stock's
/// read helper never fails, so stock finishes the reply and returns 0.
pub fn pex_counters(
    mut read32: impl FnMut(u32) -> Result<u32, NvStatus>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < PEX_COUNTERS_PARAMS {
        return status::INVALID_PARAM_STRUCT;
    }
    // A register that the chip does not have answers with a PRI fault word. Its low bits
    // would look like a count. The four lane counters are left out: all ones can be four
    // full byte counters there, and the lane status word before them is tested.
    let mut read32 = |register| match read32(register) {
        Ok(word)
            if crate::gpu::bar0_poll::is_pri_fault_word(word)
                && !PEX_LANE_ERROR_COUNTS.contains(&register) =>
        {
            Err(status::NOT_SUPPORTED)
        }
        other => other,
    };
    let mask = crate::le::idx::u32(params, 0);
    let mut total = 0u32;
    let mut bit = 0u32;
    while bit <= 30 {
        let requested = if bit <= 10 {
            mask & (PEX_TOTAL_CORR_ERROR_COUNT | (1 << bit)) != 0
        } else {
            mask & (1 << bit) != 0
        };
        if requested {
            if bit == 21 {
                // The mask's bit 21 writes the sum; no register belongs to it.
                put_u32(params, 4, total);
            } else {
                let value = match read_pex_counter(pex_counter_id(bit), &mut read32) {
                    Ok(value) => value,
                    Err(status) => return status,
                };
                match bit {
                    22 => put_u16(params, 0x08, value as u16),
                    23 => params[0x0a] = value as u8,
                    24 => params[0x0b] = value as u8,
                    25 => params[0x0c] = value as u8,
                    _ => put_u16(params, 0x0e + 2 * bit as usize, value as u16),
                }
                if bit <= 10 {
                    // Stock adds the values as `int`; the stored values are 16-bit, so the
                    // sum of at most eleven of them cannot overflow.
                    total = total.wrapping_add(value);
                }
            }
        }
        bit += 1;
    }
    status::OK
}

/// `NV2080_CTRL_CMD_BUS_GET_PEX_UTIL_COUNTERS` (`0x20801819`) parameter size: the mask and seven `u32` counters.
pub const PEX_UTIL_PARAMS: usize = 32;

/// The register behind each mask bit and the factor of its value (`_nv017531rm`): the bytes sent and received, which
/// the registers count in units of 1000 bytes, then five link state counters.
const PEX_UTIL_COUNTERS: [(u32, u32); 7] = [
    (0x88a48, 1000),
    (0x88a4c, 1000),
    (0x88a50, 1),
    (0x88a54, 1),
    (0x88a58, 1),
    (0x88a60, 1),
    (0x88a64, 1),
];

/// Bit 0 lets the seven counters run. The PMU firmware of stock 580.178.04 sets it, with the same code for GM107,
/// GM20x, GP100, GP10x and GV100: read, set bit 0, write if the word changed. Stock RM never sets it.
const PEX_UTIL_CONTROL: u32 = 0x88a44;
const PEX_UTIL_RUN: u32 = 1;

/// Lets the counters of [`pex_util_counters`] run, in place of the PMU firmware (stock divergence SD-139). Nothing is
/// written when the register cannot be read: the control then answers NOT_SUPPORTED.
pub fn start_pex_util_counters(
    read32: impl FnOnce(u32) -> Result<u32, NvStatus>,
    write32: impl FnOnce(u32, u32),
) {
    match read32(PEX_UTIL_CONTROL) {
        Ok(word) if crate::gpu::bar0_poll::is_pri_fault_word(word) => {}
        Ok(word) if word & PEX_UTIL_RUN == 0 => write32(PEX_UTIL_CONTROL, word | PEX_UTIL_RUN),
        _ => {}
    }
}

/// `0x20801819` (`_nv057451rm` -> `OBJBIF+0x3d8` `_nv017531rm`, the same function from GM107 to GV100): counter `b` for
/// each set bit `b` of the mask at `params[0..4]`, and 0 for the others. Bits above 6 are ignored and the mask stays.
/// Bit 31 of a register is not part of the count, and the byte counts wrap at 32 bits.
///
/// NVML reads one counter twice, 20 ms apart, and reports the difference.
///
/// A register that cannot be read (stock divergence SD-69) and counters that do not run (SD-139) give an error and
/// leave `params` as sent.
pub fn pex_util_counters(
    mut read32: impl FnMut(u32) -> Result<u32, NvStatus>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < PEX_UTIL_PARAMS {
        return status::INVALID_PARAM_STRUCT;
    }
    let mask = crate::le::idx::u32(params, 0);
    let mut read = |register| match read32(register) {
        Ok(word) if crate::gpu::bar0_poll::is_pri_fault_word(word) => Err(status::NOT_SUPPORTED),
        result => result,
    };
    let mut counters = [0u32; PEX_UTIL_COUNTERS.len()];
    if mask & 0x7f != 0 {
        match read(PEX_UTIL_CONTROL) {
            Ok(word) if word & PEX_UTIL_RUN != 0 => {}
            Ok(_) => return status::NOT_SUPPORTED,
            Err(status) => return status,
        }
    }
    for (bit, (counter, (register, factor))) in
        counters.iter_mut().zip(PEX_UTIL_COUNTERS).enumerate()
    {
        if mask & (1 << bit) != 0 {
            *counter = match read(register) {
                Ok(word) => (word & 0x7fff_ffff).wrapping_mul(factor),
                Err(status) => return status,
            };
        }
    }
    for (index, counter) in counters.into_iter().enumerate() {
        put_u32(params, 4 + 4 * index, counter);
    }
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled() -> Atomics {
        let mut atomics = Atomics::new();
        atomics.records[0] = (1, 0x1234_5678);
        atomics
    }

    #[test]
    fn a_pcie_gpu_gets_its_records() {
        let mut params = [0u8; ATOMICS_PARAMS];
        assert_eq!(supported_gpu_atomics(&filled(), &mut params), status::OK);
        assert_eq!(params[8], 1);
        assert_eq!(params[12..16], 0x1234_5678u32.to_le_bytes());
    }

    #[test]
    fn a_gpu_off_pcie_is_refused_untouched() {
        let mut params = [0u8; ATOMICS_PARAMS];
        for bus_type in [0, 1, 2, 4, 8] {
            assert_eq!(
                gpu_atomics_on_bus(bus_type, &filled(), &mut params),
                status::NOT_SUPPORTED
            );
            assert_eq!(params, [0u8; ATOMICS_PARAMS]);
        }
    }

    #[test]
    fn a_short_buffer_is_an_invalid_argument_on_any_bus() {
        let mut params = [0u8; ATOMICS_PARAMS - 1];
        assert_eq!(
            gpu_atomics_on_bus(8, &filled(), &mut params),
            status::INVALID_ARGUMENT
        );
    }

    #[test]
    fn lane_counters_read_the_five_pex_registers_in_order() {
        let mut reads = [0u32; 5];
        let mut read_count = 0;
        let mut params = [0u8; PEX_LANE_PARAMS];
        let status = pex_lane_counters(
            |register| {
                reads[read_count] = register;
                read_count += 1;
                Ok(match register {
                    PEX_LANE_ERROR_STATUS => 0xabcd_1234,
                    0x8d40c => 1,
                    0x8d410 => 2,
                    0x8d414 => 3,
                    0x8d418 => 4,
                    _ => return Err(status::INVALID_ARGUMENT),
                })
            },
            &mut params,
        );
        assert_eq!(status, status::OK);
        assert_eq!(
            reads,
            [PEX_LANE_ERROR_STATUS, 0x8d40c, 0x8d410, 0x8d414, 0x8d418]
        );
        assert_eq!(crate::le::idx::u16(&params, 0), 0x1234);
        assert_eq!(crate::le::idx::u32(&params, 2), 1);
        assert_eq!(crate::le::idx::u32(&params, 6), 2);
        assert_eq!(crate::le::idx::u32(&params, 10), 3);
        assert_eq!(crate::le::idx::u32(&params, 14), 4);
    }

    #[test]
    fn a_failed_lane_counter_read_returns_its_status_and_stops() {
        let mut reads = 0;
        let mut params = [0xa5u8; PEX_LANE_PARAMS];
        let status = pex_lane_counters(
            |register| {
                reads += 1;
                if register == 0x8d410 {
                    Err(status::INVALID_STATE)
                } else {
                    Ok(7)
                }
            },
            &mut params,
        );
        assert_eq!(status, status::INVALID_STATE);
        assert_eq!(reads, 3);
        assert_eq!(params, [0xa5u8; PEX_LANE_PARAMS]);
    }

    /// The addresses `pex_counters` read, in order (at most one per counter bit).
    struct ReadLog {
        addresses: [u32; 40],
        len: usize,
    }

    impl ReadLog {
        fn new() -> Self {
            Self {
                addresses: [0; 40],
                len: 0,
            }
        }

        fn push(&mut self, address: u32) {
            self.addresses[self.len] = address;
            self.len += 1;
        }

        fn as_slice(&self) -> &[u32] {
            &self.addresses[..self.len]
        }
    }

    /// A register map for `pex_counters` that records every address read, in order.
    fn counter_reads<'a>(
        values: &'static [(u32, u32)],
        order: &'a mut ReadLog,
    ) -> impl FnMut(u32) -> Result<u32, NvStatus> + 'a {
        move |register| {
            order.push(register);
            Ok(values
                .iter()
                .find(|&&(address, _)| address == register)
                .map_or(0, |&(_, value)| value))
        }
    }

    #[test]
    fn a_mask_without_counter_bits_reads_nothing_and_changes_nothing() {
        for mask in [0u32, 0x8000_0000] {
            let mut params = [0xa5u8; PEX_COUNTERS_PARAMS];
            params[0..4].copy_from_slice(&mask.to_le_bytes());
            let before = params;
            let mut order = ReadLog::new();
            assert_eq!(
                pex_counters(counter_reads(&[], &mut order), &mut params),
                status::OK
            );
            assert!(order.as_slice().is_empty());
            assert_eq!(params, before);
        }
    }

    #[test]
    fn the_replay_bit_reads_8d580_and_keeps_16_bits() {
        let mut order = ReadLog::new();
        let mut params = [0xa5u8; PEX_COUNTERS_PARAMS];
        params[0..4].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            pex_counters(
                counter_reads(&[(0x8d580, 0x0001_2345)], &mut order),
                &mut params
            ),
            status::OK
        );
        assert_eq!(order.as_slice(), [0x8d580]);
        assert_eq!(crate::le::idx::u32(&params, 0), 2);
        assert_eq!(crate::le::idx::u16(&params, 0x10), 0x2345);
        // Every other field keeps the caller's bytes, the sum included.
        assert_eq!(&params[4..0x10], &[0xa5u8; 12]);
        assert_eq!(&params[0x12..], &[0xa5u8; PEX_COUNTERS_PARAMS - 0x12]);
    }

    #[test]
    fn the_total_bit_alone_reads_the_first_eleven_counters_and_sums_them() {
        let mut order = ReadLog::new();
        let mut params = [0u8; PEX_COUNTERS_PARAMS];
        params[0..4].copy_from_slice(&0x0020_0000u32.to_le_bytes());
        assert_eq!(
            pex_counters(
                counter_reads(&[(0x8d440, 0x0001_0002), (0x8d580, 0x0202)], &mut order),
                &mut params
            ),
            status::OK
        );
        assert_eq!(order.as_slice().len(), 11);
        assert_eq!(order.as_slice()[0], 0x8d440);
        assert_eq!(order.as_slice()[10], 0x8d540);
        // The sum uses the 16-bit values, like the fields.
        assert_eq!(crate::le::idx::u32(&params, 4), 0x0204);
        assert_eq!(crate::le::idx::u16(&params, 0x0e), 0x0002);
        assert_eq!(crate::le::idx::u16(&params, 0x10), 0x0202);
    }

    #[test]
    fn every_mask_bit_lands_in_its_stock_field() {
        let values: &'static [(u32, u32)] = &[
            (0x8d440, 0x0001_0002),
            (0x8d580, 3),
            (0x8d404, 4),
            (0x8d540, 5),
            (0x8d400, 1),
            (0x8d40c, 0x0102_0304),
            (0x8d410, 1),
            (0x88854, 7),
            (0x884ac, 0x1122_3344),
            (0x8d910, 8),
            (0x8d950, 0x0b),
            (0x8d990, 0x0c),
            (0x8d9d0, 9),
            (0x8e0c4, 10),
        ];
        let mut order = ReadLog::new();
        let mut params = [0u8; PEX_COUNTERS_PARAMS];
        params[0..4].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        assert_eq!(
            pex_counters(counter_reads(values, &mut order), &mut params),
            status::OK
        );
        // The mask is not a validity report: stock never writes it back.
        assert_eq!(crate::le::idx::u32(&params, 0), 0xffff_ffff);
        // The sum of the first eleven counters (2 + 3 + 4 + 5).
        assert_eq!(crate::le::idx::u32(&params, 4), 14);
        assert_eq!(crate::le::idx::u16(&params, 0x08), 7);
        // 0x884ac: non-fatal in bits 15:8, fatal in bits 23:16, unsupported in bits 31:24.
        assert_eq!(params[0x0a], 0x33);
        assert_eq!(params[0x0b], 0x22);
        assert_eq!(params[0x0c], 0x11);
        assert_eq!(crate::le::idx::u16(&params, 0x0e), 2);
        assert_eq!(crate::le::idx::u16(&params, 0x10), 3);
        assert_eq!(crate::le::idx::u16(&params, 0x18), 4);
        assert_eq!(crate::le::idx::u16(&params, 0x22), 5);
        // The lane-error sum over the 16 bytes of 0x01020304, 1, 0, 0.
        assert_eq!(crate::le::idx::u16(&params, 0x24), 11);
        assert_eq!(crate::le::idx::u16(&params, 0x42), 8);
        assert_eq!(crate::le::idx::u16(&params, 0x44), 0x0b);
        assert_eq!(crate::le::idx::u16(&params, 0x46), 0x0c);
        assert_eq!(crate::le::idx::u16(&params, 0x48), 9);
        assert_eq!(crate::le::idx::u16(&params, 0x4a), 10);
        // Indexes 21..25 have no counter of their own.
        for index in 21..=25 {
            assert_eq!(crate::le::idx::u16(&params, 0x0e + 2 * index), 0, "{index}");
        }
        // Ids 1..0xb, the lane registers, 0xd..0x15, 0x17, 0x18..0x1a and 0x1b..0x20:
        // the same 34 reads in the same order as the offline stock run.
        assert_eq!(order.as_slice().len(), 34);
        assert_eq!(
            order.as_slice()[11..16],
            [0x8d400, 0x8d40c, 0x8d410, 0x8d414, 0x8d418]
        );
        assert_eq!(order.as_slice()[16], 0x8d600);
        assert_eq!(order.as_slice()[25], 0x88854);
        assert_eq!(&order.as_slice()[26..29], &[0x884ac, 0x884ac, 0x884ac]);
        assert_eq!(
            order.as_slice()[29..],
            [0x8d910, 0x8d950, 0x8d990, 0x8d9d0, 0x8e0c4]
        );
    }

    #[test]
    fn the_lane_error_sum_is_zero_while_the_status_is_zero() {
        let mut order = ReadLog::new();
        let mut params = [0u8; PEX_COUNTERS_PARAMS];
        params[0..4].copy_from_slice(&0x800u32.to_le_bytes());
        assert_eq!(
            pex_counters(
                counter_reads(&[(0x8d400, 0), (0x8d40c, 0x0101_0101)], &mut order),
                &mut params
            ),
            status::OK
        );
        assert_eq!(
            order.as_slice(),
            [0x8d400, 0x8d40c, 0x8d410, 0x8d414, 0x8d418]
        );
        assert_eq!(crate::le::idx::u16(&params, 0x24), 0);
    }

    #[test]
    fn a_failed_counter_read_returns_its_status_after_the_earlier_fields() {
        let mut params = [0xa5u8; PEX_COUNTERS_PARAMS];
        params[0..4].copy_from_slice(&0x3u32.to_le_bytes());
        let status = pex_counters(
            |register| {
                if register == 0x8d580 {
                    Err(status::INVALID_STATE)
                } else {
                    Ok(0x11)
                }
            },
            &mut params,
        );
        assert_eq!(status, status::INVALID_STATE);
        // Bit 0 was read and written before bit 1 failed.
        assert_eq!(crate::le::idx::u16(&params, 0x0e), 0x11);
        assert_eq!(crate::le::idx::u16(&params, 0x10), 0xa5a5);
    }

    /// The registers in the order in which stock 580.178.04 reads them for a mask of all
    /// ones, and its whole reply when register `i` contains `(i + 1) * 0x0103_0507`. Both
    /// come from one offline run of the stock control, the same on GM107 and GV100, and not
    /// from the table above.
    #[test]
    fn the_whole_reply_is_the_one_of_the_stock_control() {
        const ORDER: [u32; 32] = [
            0x8d440, 0x8d580, 0x8d5c0, 0x8d6c0, 0x8d700, 0x8d404, 0x8d408, 0x8d480, 0x8d4c0,
            0x8d500, 0x8d540, 0x8d400, 0x8d40c, 0x8d410, 0x8d414, 0x8d418, 0x8d600, 0x8d640,
            0x8d680, 0x8d740, 0x8d780, 0x8d7c0, 0x8d800, 0x8d840, 0x8d880, 0x88854, 0x884ac,
            0x8d910, 0x8d950, 0x8d990, 0x8d9d0, 0x8e0c4,
        ];
        const STOCK_REPLY: [u32; PEX_COUNTERS_PARAMS / 4] = [
            0xffff_ffff,
            0x0001_4bce,
            0x5187_82b6,
            0x0507_001b,
            0x0f15_0a0e,
            0x1923_141c,
            0x2331_1e2a,
            0x2d3f_2838,
            0x374d_3246,
            0x5577_03a0,
            0x5f85_5a7e,
            0x6993_648c,
            0x73a1_6e9a,
            0x7daf_78a8,
            0x0000_0000,
            0x0000_0000,
            0x8cc4_0000,
            0x96d2_91cb,
            0xa0e0_9bd9,
        ];
        let mut reads = [0u32; 40];
        let mut count = 0;
        let mut params = [0u8; PEX_COUNTERS_PARAMS];
        params[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let result = pex_counters(
            |register| {
                reads[count] = register;
                count += 1;
                let index = ORDER.iter().position(|&r| r == register).unwrap() as u32;
                Ok((index + 1).wrapping_mul(0x0103_0507))
            },
            &mut params,
        );
        assert_eq!(result, status::OK);
        for (index, &word) in STOCK_REPLY.iter().enumerate() {
            assert_eq!(
                crate::le::idx::u32(&params, 4 * index),
                word,
                "+{:#x}",
                4 * index
            );
        }
        // Stock reads the PCI status word once for each of its three counts.
        assert_eq!(count, 34);
        assert_eq!(reads[..27], ORDER[..27]);
        assert_eq!(reads[27..29], [PEX_PCI_STATUS; 2]);
        assert_eq!(reads[29..34], ORDER[27..]);
    }

    #[test]
    fn a_pri_fault_word_is_not_a_count() {
        for word in [0xbadf_5040u32, 0xbad0_0100, u32::MAX] {
            let mut params = [0xa5u8; PEX_COUNTERS_PARAMS];
            params[0..4].copy_from_slice(&0x2u32.to_le_bytes());
            assert_eq!(
                pex_counters(|_| Ok(word), &mut params),
                status::NOT_SUPPORTED
            );
            assert_eq!(crate::le::idx::u16(&params, 0x10), 0xa5a5);
        }
        // Lane counters that are full are a count (1 lane group: 4 * 255).
        let mut params = [0u8; PEX_COUNTERS_PARAMS];
        params[0..4].copy_from_slice(&0x800u32.to_le_bytes());
        let read = |register| {
            Ok(match register {
                PEX_LANE_ERROR_STATUS => 1,
                0x8d40c => u32::MAX,
                _ => 0,
            })
        };
        assert_eq!(pex_counters(read, &mut params), status::OK);
        assert_eq!(crate::le::idx::u16(&params, 0x24), 1020);
    }

    #[test]
    fn a_short_counter_buffer_is_refused_before_any_read() {
        let mut reads = 0;
        let mut params = [0u8; PEX_COUNTERS_PARAMS - 1];
        assert_eq!(
            pex_counters(
                |_| {
                    reads += 1;
                    Ok(0)
                },
                &mut params
            ),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(reads, 0);
    }

    #[test]
    fn the_two_gap_ids_are_not_supported() {
        for id in [0u32, 0x16, 0x1d, 0x21] {
            assert!(pex_counter_source(id).is_none(), "{id:#x}");
            assert_eq!(
                read_pex_counter(id, &mut |_| Ok(0)),
                Err(status::NOT_SUPPORTED)
            );
        }
    }

    #[test]
    fn a_short_lane_counter_buffer_is_refused_before_any_read() {
        let mut reads = 0;
        let mut params = [0u8; PEX_LANE_PARAMS - 1];
        assert_eq!(
            pex_lane_counters(
                |_| {
                    reads += 1;
                    Ok(0)
                },
                &mut params
            ),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(reads, 0);
    }

    /// Mask, register contents and reply, with the counters running (`0x88a44` reads 1). All replies come from
    /// stock 580.178.04, whose `0x20801819` was run offline for GM107, GP102 and GV100 with these register
    /// values; the three chips give the same words.
    #[test]
    fn the_utilisation_counters_are_the_ones_of_the_stock_control() {
        const REGISTERS: [(u32, u32); 7] = [
            (0x88a48, 0x0008_901f),
            (0x88a4c, 0x0013_2a1e),
            (0x88a50, 0x1111_1111),
            (0x88a54, 0x9222_2222),
            (0x88a58, 0x3333_3333),
            (0x88a60, 0xc444_4444),
            (0x88a64, 0x5555_5555),
        ];
        const ALL: [u32; 7] = [
            0x2172_f918,
            0x4adc_8530,
            0x1111_1111,
            0x1222_2222,
            0x3333_3333,
            0x4444_4444,
            0x5555_5555,
        ];
        let ask = |mask: u32, value: &dyn Fn(usize) -> u32| {
            let mut params = [0xa5u8; PEX_UTIL_PARAMS];
            put_u32(&mut params, 0, mask);
            let mut order = ReadLog::new();
            let read = |register| {
                order.push(register);
                Ok(match REGISTERS.iter().position(|r| r.0 == register) {
                    Some(index) => value(index),
                    None => 1,
                })
            };
            assert_eq!(pex_util_counters(read, &mut params), status::OK);
            assert_eq!(crate::le::idx::u32(&params, 0), mask);
            let reply: [u32; 7] = core::array::from_fn(|i| crate::le::idx::u32(&params, 4 + 4 * i));
            (reply, order)
        };
        let recorded = |index: usize| REGISTERS[index].1;
        for mask in [0x7f, u32::MAX] {
            let (reply, order) = ask(mask, &recorded);
            assert_eq!(reply, ALL);
            assert_eq!(order.as_slice()[0], 0x88a44);
            assert_eq!(order.as_slice()[1..], REGISTERS.map(|r| r.0));
        }
        // one bit reads one counter, and clears the other fields
        for bit in 0..7 {
            let (reply, order) = ask(1 << bit, &recorded);
            let mut only = [0; 7];
            only[bit] = ALL[bit];
            assert_eq!(reply, only);
            assert_eq!(order.as_slice(), [0x88a44, REGISTERS[bit].0]);
        }
        // no counter: mask 0, and a bit without a counter
        for mask in [0, 0x80] {
            let (reply, order) = ask(mask, &recorded);
            assert_eq!(reply, [0; 7]);
            assert!(order.as_slice().is_empty());
        }
        // register, bytes, link state count: bit 31 is dropped and the bytes wrap
        for (word, bytes, count) in [
            (1, 0x3e8, 1),
            (0x8000_0001, 0x3e8, 1),
            (0x0041_8937, 0xffff_fed8, 0x0041_8937),
            (0x0041_8938, 0x2c0, 0x0041_8938),
            (0x7fff_ffff, 0xffff_fc18, 0x7fff_ffff),
            (0x8000_0000, 0, 0),
        ] {
            let (reply, _) = ask(7, &|_| word);
            assert_eq!(reply, [bytes, bytes, count, 0, 0, 0, 0], "{word:#x}");
        }
    }

    #[test]
    fn a_utilisation_counter_that_cannot_be_read_is_an_error() {
        const FAULT: Result<u32, NvStatus> = Ok(0xbadf_5041);
        const FAILED: Result<u32, NvStatus> = Err(status::INVALID_STATE);
        start_pex_util_counters(|_| FAILED, |_, _| panic!("a failed read writes nothing"));
        for (control, second, expected) in [
            (Ok(1), Ok(u32::MAX), status::NOT_SUPPORTED),
            (Ok(1), FAULT, status::NOT_SUPPORTED),
            (Ok(1), FAILED, status::INVALID_STATE),
            // the counters do not run, or that cannot be read
            (Ok(0), Ok(5), status::NOT_SUPPORTED),
            (Ok(0xfe), Ok(5), status::NOT_SUPPORTED),
            (FAULT, Ok(5), status::NOT_SUPPORTED),
            (FAILED, Ok(5), status::INVALID_STATE),
        ] {
            let mut params = [0xa5u8; PEX_UTIL_PARAMS];
            put_u32(&mut params, 0, 3);
            let sent = params;
            let read = |register| match register {
                0x88a44 => control,
                0x88a48 => Ok(5),
                _ => second,
            };
            assert_eq!(pex_util_counters(read, &mut params), expected);
            assert_eq!(params, sent, "a refusal writes nothing");
        }
        let mut short = [0xa5u8; PEX_UTIL_PARAMS - 1];
        let read = |_| panic!("a short block reads nothing");
        assert_eq!(
            pex_util_counters(read, &mut short),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(short, [0xa5u8; PEX_UTIL_PARAMS - 1]);
    }
}
