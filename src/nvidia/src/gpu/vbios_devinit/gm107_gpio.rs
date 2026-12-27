//! GM107 host POST GPIO import and writes for the primary controller.

use crate::gpu::{
    registers::RegisterIo,
    rom_dcb::{self, DcbGpioEntry},
    timeout,
};
use core::num::NonZeroU32;
use nv_rs_abi::NvStatus;

const GPIO_LINE_BASE: u32 = 0xd610;
const GPIO_OUTPUT_TRIGGER: u32 = 0xd604;
const OUTPUT_DATA: u32 = 1 << 12;
const OUTPUT_DISABLE: u32 = 1 << 13;
const TRIGGER_PENDING: u32 = 1;
const TRIGGER_CHECK_LINE: u32 = 0x62;
const TRIGGER_FAILED: NvStatus = NvStatus(0xffff);

const PIN_COUNT: usize = 64;
const DCB_POINTER: usize = 0x36;

/// Active primary GPIO routes from the selected VBIOS image.
pub struct PrimaryGpio<'a> {
    entries: &'a [[u8; 5]],
    pins: u64,
}

impl<'a> PrimaryGpio<'a> {
    /// Import the GPIO 4.1 layout used by GM107 host POST. Decline boards
    /// that need an external controller, special function setup, or the
    /// stock driver's route conflict handling before any GPIO writes.
    pub fn parse(image: &'a [u8]) -> Result<Self, NvStatus> {
        let dcb = u32::from(read_word(image, DCB_POINTER)?);
        if dcb == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut header = [0; 60];
        let status = rom_dcb::parse_header(image, dcb, &mut header)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        if status != NvStatus::OK {
            return Err(status);
        }
        if crate::le::idx::u32(&header, 12) != rom_dcb::DCB_SIGNATURE {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let offset = crate::le::idx::u32(&header, 16) as usize;
        if offset == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let (header, entries) = table::<6, 5>(image, offset, 0x41)?;
        let external = usize::from(crate::le::idx::u16(header, 4));
        if external != 0 {
            let (_, controllers) = table::<4, 2>(image, external, 0x40)?;
            for pointer in controllers {
                let controller = usize::from(crate::le::idx::u16(pointer, 0));
                if controller != 0 {
                    let header = image
                        .get(controller..controller + 7)
                        .ok_or(NvStatus::INVALID_ARGUMENT)?;
                    if header[0] != 0x40 || header[1] < 7 || header[4] != 0 {
                        return Err(NvStatus::NOT_SUPPORTED);
                    }
                }
            }
        }
        let mut pins = 0u64;
        for raw in entries {
            let Some(entry) = decode_pin(raw) else {
                continue;
            };
            let function = rom_dcb::primary_gpio_function(entry.function);
            if matches!(function, 0x0d | 0x0e | 0x29 | 0x54) {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            if entry.pin == u8::MAX {
                continue;
            }
            let pin = 1 << entry.pin;
            if pins & pin != 0 {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            pins |= pin;
        }
        Ok(Self { entries, pins })
    }

    /// Select the default updates in physical pin order. Both the entries and
    /// the exclusion list use ROM function IDs.
    pub fn defaults<'b>(&'b self, excluded: &'b [u8]) -> impl Iterator<Item = DcbGpioEntry> + 'b {
        (0..PIN_COUNT as u8)
            .filter(|&pin| self.pins & (1 << pin) != 0)
            .filter_map(|pin| {
                self.entries
                    .iter()
                    .filter_map(decode_pin)
                    .find(|entry| entry.pin == pin)
            })
            .filter(move |entry| included(entry.function, excluded))
    }
}

fn read_word(image: &[u8], offset: usize) -> Result<u16, NvStatus> {
    crate::le::get::u16(image, offset).ok_or(NvStatus::INVALID_ARGUMENT)
}

fn table<const HEADER: usize, const ENTRY: usize>(
    image: &[u8],
    offset: usize,
    version: u8,
) -> Result<(&[u8], &[[u8; ENTRY]]), NvStatus> {
    let header = image
        .get(offset..offset.saturating_add(HEADER))
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if header[0] != version || usize::from(header[1]) < HEADER || usize::from(header[3]) != ENTRY {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let start = offset + usize::from(header[1]);
    let end = start + usize::from(header[2]) * ENTRY;
    let entries = image.get(start..end).ok_or(NvStatus::INVALID_ARGUMENT)?;
    Ok((header, entries.as_chunks::<ENTRY>().0))
}

fn decode_pin(raw: &[u8; 5]) -> Option<DcbGpioEntry> {
    DcbGpioEntry::decode_v41(crate::le::idx::u32(raw, 0), u16::from(raw[4]))
}

fn included(raw: u8, excluded: &[u8]) -> bool {
    let function = rom_dcb::primary_gpio_function(raw);
    !excluded
        .iter()
        .any(|&raw| rom_dcb::primary_gpio_function(raw) == function)
}

pub trait Io: RegisterIo {
    /// Begin the caller's default GPU timeout and return its polling limit.
    fn begin_timeout(&mut self) -> Result<NonZeroU32, NvStatus>;
    /// Outer errors indicate that the timeout service failed.
    fn check_timeout(&mut self, source_line: u32) -> Result<NvStatus, NvStatus>;
}

#[must_use = "advance POST only after the GPIO latch is confirmed"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Latched,
    TriggerFailed,
}

impl Outcome {
    pub const fn status(self) -> NvStatus {
        match self {
            Self::Latched => NvStatus::OK,
            Self::TriggerFailed => TRIGGER_FAILED,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidArgument,
    PollLimit,
    Service(NvStatus),
}

impl From<NvStatus> for Error {
    fn from(status: NvStatus) -> Self {
        Self::Service(status)
    }
}

/// Program one pin's ROM-selected state and latch it. The caller resolves
/// GPIO function IDs, exclusions and controller routing before invoking this
/// on a single pin. The first-owner path has exclusive register access.
///
/// Only `Outcome::Latched` permits advancing to the next pin. Trigger
/// expiry and errors after a write can leave the latch pending. The caller
/// retains device ownership and stops POST until it recovers the GPIO state
/// and establishes that the trigger is idle, before retrying or resuming.
pub fn configure_pin<I: Io>(io: &mut I, entry: DcbGpioEntry) -> Result<Outcome, Error> {
    if usize::from(entry.pin) >= PIN_COUNT {
        return Err(Error::InvalidArgument);
    }
    let (data, enabled) = match entry.init_state {
        0 => (entry.off_data, entry.off_enable),
        1 => (entry.on_data, entry.on_enable),
        _ => return Err(Error::InvalidArgument),
    };
    let register = GPIO_LINE_BASE + u32::from(entry.pin) * 4;
    let previous = io.read32(register)?;
    let mut output = previous & !(OUTPUT_DATA | OUTPUT_DISABLE);
    if data != 0 {
        output |= OUTPUT_DATA;
    }
    // A nonzero mode uses the callback's cached disable bit, which starts
    // clear for a single-pin call.
    if entry.mode == 0 && enabled == 0 {
        output |= OUTPUT_DISABLE;
    }
    io.write32(register, output)?;
    io.write32(GPIO_OUTPUT_TRIGGER, TRIGGER_PENDING)?;
    let limit = io.begin_timeout()?;
    for _ in 0..limit.get() {
        if io.read32(GPIO_OUTPUT_TRIGGER)? & TRIGGER_PENDING == 0 {
            return Ok(Outcome::Latched);
        }
        if io.check_timeout(TRIGGER_CHECK_LINE)? == timeout::EXPIRED {
            return Ok(Outcome::TriggerFailed);
        }
    }
    Err(Error::PollLimit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Read(u32, u32),
        Write(u32, u32),
        Begin,
        Check(u32, u32),
        CheckError(u32, NvStatus),
    }

    use Event::*;

    struct Vector {
        pin: u8,
        state: u8,
        mode: u8,
        bits: u8,
        status: u32,
        events: &'static [Event],
    }

    include!("gm107_gpio/gpio_vectors.rs");

    struct RoutingVector {
        entries: &'static [(u8, u8)],
        excluded: &'static [u8],
        expected: &'static [u8],
    }

    include!("gm107_gpio/gpio_routing_vectors.rs");

    struct Trace {
        events: &'static [Event],
        limit: NonZeroU32,
    }

    impl Trace {
        fn next(&mut self) -> Event {
            let (event, rest) = self.events.split_first().expect("extra GPIO operation");
            self.events = rest;
            *event
        }
    }

    impl RegisterIo for Trace {
        fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
            let Read(expected, value) = self.next() else {
                panic!("expected a GPIO read");
            };
            assert_eq!(register, expected);
            Ok(value)
        }

        fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
            assert_eq!(self.next(), Write(register, value));
            Ok(())
        }
    }

    impl Io for Trace {
        fn begin_timeout(&mut self) -> Result<NonZeroU32, NvStatus> {
            assert_eq!(self.next(), Begin);
            Ok(self.limit)
        }

        fn check_timeout(&mut self, line: u32) -> Result<NvStatus, NvStatus> {
            let (expected, result) = match self.next() {
                Check(expected, status) => (expected, Ok(NvStatus(status))),
                CheckError(expected, status) => (expected, Err(status)),
                _ => panic!("expected a GPIO timeout check"),
            };
            assert_eq!(line, expected);
            result
        }
    }

    fn entry(pin: u8, state: u8, mode: u8, bits: u8) -> DcbGpioEntry {
        DcbGpioEntry {
            pin,
            function: 0x20,
            off_data: bits & 1,
            off_enable: (bits >> 1) & 1,
            on_data: (bits >> 2) & 1,
            on_enable: (bits >> 3) & 1,
            pwm: 0,
            mode,
            input_hw_enum: 0,
            output_hw_enum: 0,
            init_state: state,
        }
    }

    #[test]
    fn pin_and_trigger_accesses_match_stock_gm107() {
        for vector in VECTORS {
            let mut io = Trace {
                events: vector.events,
                limit: NonZeroU32::new(4).unwrap(),
            };
            let result = configure_pin(
                &mut io,
                entry(vector.pin, vector.state, vector.mode, vector.bits),
            );
            assert_eq!(result.map(Outcome::status), Ok(NvStatus(vector.status)));
            assert!(io.events.is_empty());
        }
    }

    #[test]
    fn primary_functions_and_pin_selection_match_stock_gm107() {
        assert_eq!(
            STOCK_FUNCTION_MAP,
            core::array::from_fn(|i| { rom_dcb::primary_gpio_function(i as u8) })
        );
        for vector in ROUTING_VECTORS {
            let image = gpio_image(vector.entries);
            let pins = PrimaryGpio::parse(&image).unwrap();
            let selected = pins.defaults(vector.excluded).map(|entry| entry.pin);
            assert!(selected.eq(vector.expected.iter().copied()));
        }
    }

    fn gpio_image(entries: &[(u8, u8)]) -> [u8; 256] {
        let mut image = [0; 256];
        image[DCB_POINTER] = 0x40;
        image[0x40..0x44].copy_from_slice(&[0x40, 23, 0, 8]);
        image[0x46..0x4a].copy_from_slice(&0x4edc_bdcbu32.to_le_bytes());
        image[0x4a] = 0x60;
        image[0x60..0x66].copy_from_slice(&[0x41, 6, entries.len() as u8, 5, 0, 0]);
        for (index, &(pin, function)) in entries.iter().enumerate() {
            let offset = 0x66 + index * 5;
            image[offset..offset + 5].copy_from_slice(&[pin, function, 4, 0, 0x40]);
        }
        image
    }

    #[test]
    fn primary_gpio_rejects_tables_that_require_other_routes() {
        let mut image = gpio_image(&[(3, 0x09), (2, 0xff), (0x41, 0x81)]);
        image[0x64] = 0x90;
        image[0x90..0x96].copy_from_slice(&[0x40, 4, 1, 2, 0xa0, 0]);
        image[0xa0..0xa7].copy_from_slice(&[0x40, 7, 0, 5, 0, 0, 0]);
        let pins = PrimaryGpio::parse(&image).unwrap();
        assert!(pins.defaults(&[]).map(|entry| entry.pin).eq([3]));
        assert_eq!(
            PrimaryGpio::parse(&image[..0xa6]).err(),
            Some(NvStatus::INVALID_ARGUMENT)
        );
        image[0xa4] = 1;
        assert_eq!(
            PrimaryGpio::parse(&image).err(),
            Some(NvStatus::NOT_SUPPORTED)
        );
        for entries in [&[(2, 0x09), (2, 0x81)][..], &[(3, 0x0c)]] {
            assert_eq!(
                PrimaryGpio::parse(&gpio_image(entries)).err(),
                Some(NvStatus::NOT_SUPPORTED)
            );
        }
    }

    #[test]
    fn local_poll_limit_is_distinct_from_trigger_expiry() {
        let mut io = Trace {
            events: &[
                Read(0xd610, 0),
                Write(0xd610, 0x2000),
                Write(0xd604, 1),
                Begin,
                Read(0xd604, 1),
                Check(0x62, 0),
            ],
            limit: NonZeroU32::MIN,
        };
        assert_eq!(
            configure_pin(&mut io, entry(0, 0, 0, 0)),
            Err(Error::PollLimit)
        );
        assert!(io.events.is_empty());
    }

    #[test]
    fn timeout_service_failure_preserves_its_status() {
        let mut io = Trace {
            events: &[
                Read(0xd610, 0),
                Write(0xd610, 0x2000),
                Write(0xd604, 1),
                Begin,
                Read(0xd604, 1),
                CheckError(0x62, TRIGGER_FAILED),
            ],
            limit: NonZeroU32::MIN,
        };
        assert_eq!(
            configure_pin(&mut io, entry(0, 0, 0, 0)),
            Err(Error::Service(TRIGGER_FAILED))
        );
        assert!(io.events.is_empty());
    }
}
