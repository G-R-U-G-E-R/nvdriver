//! Kepler GK10x/GK110 channel state (RAMFC), the first 512 bytes of an instance block.
//!
//! The words are those 470.256.02 `_nv020888rm` stores, with the per-field bodies that its FIFO
//! installers select for GK107, for one GPU with no channel timeouts configured. nouveau
//! `nvkm/engine/fifo/gk104.c` writes these fields too, and also 0xac = 0x1f and 0xb8 = 0xf8000000,
//! which no 470 body read so far stores; they are left zero here. Copy-engine channels on an
//! NVS 510 (GK107) ran with them zero.
//!
//! This only builds the words. Nothing here allocates memory or touches a register.
use crate::gpu::legacy_hal::fifo::encode_ramfc_userd_ptr;

pub const WORDS: usize = 0x200 / 4;
/// Size and alignment of a channel's USERD (`_nv020555rm`).
pub const USERD_BYTES: u64 = 1 << USERD_SHIFT;
const USERD_SHIFT: u8 = 9;
const ADDRESS_LIMIT: u64 = 1 << 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Channel {
    pub id: u16,
    /// GPU virtual address of the GPFIFO ring.
    pub gpfifo: u64,
    /// Ring length in 8-byte entries, a power of two.
    pub gpfifo_entries: u32,
    /// Physical address of USERD.
    pub userd: u64,
    /// Aperture of `userd`: 0 is video memory, 2 and 3 are coherent and non-coherent system
    /// memory.
    pub userd_target: u8,
    pub privileged: bool,
}

/// RAMFC words of `channel`, or `None` if a value does not fit its field.
pub fn ramfc(channel: &Channel) -> Option<[u32; WORDS]> {
    if channel.id > 0xfff
        || !channel.gpfifo.is_multiple_of(8)
        || channel.gpfifo >= ADDRESS_LIMIT
        || !channel.gpfifo_entries.is_power_of_two()
        || !channel.userd.is_multiple_of(USERD_BYTES)
        || channel.userd >= ADDRESS_LIMIT
        || !matches!(channel.userd_target, 0 | 2 | 3)
    {
        return None;
    }
    let (userd_low, userd_high) =
        encode_ramfc_userd_ptr(channel.userd, USERD_SHIFT, u32::from(channel.userd_target));
    let mut words = [0; WORDS];
    for (offset, value) in [
        (0x08, userd_low),
        (0x0c, userd_high),
        (0x10, 0x0000_face),
        // Semaphore acquire with the timeout (bit 31) off.
        (0x30, 0x7fff_f902),
        (0x48, channel.gpfifo as u32),
        (
            0x4c,
            (channel.gpfifo >> 32) as u32 | channel.gpfifo_entries.ilog2() << 16,
        ),
        (0x84, 0x2040_0000),
        // Bits 11:0 are a mask of the linked GPUs that run the methods: only this one.
        (0x94, 0x3000_0001),
        (0x9c, 0x0000_0100),
        (0xe4, u32::from(channel.privileged) << 5),
        (0xe8, u32::from(channel.id)),
        // Time slices of the channel and of its PBDMA.
        (0xf8, 0x1000_3080),
        (0xfc, 0x1000_0010),
    ] {
        words[offset / 4] = value;
    }
    Some(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHANNEL: Channel = Channel {
        id: 0x123,
        gpfifo: 0x12_3456_7000,
        gpfifo_entries: 512,
        userd: 0x7_89ab_c200,
        userd_target: 3,
        privileged: true,
    };

    #[test]
    fn words_match_the_470_field_bodies() {
        let want = [
            (0x08, 0x89ab_c203),
            (0x0c, 0x0000_0007),
            (0x10, 0x0000_face),
            (0x30, 0x7fff_f902),
            (0x48, 0x3456_7000),
            (0x4c, 0x0009_0012),
            (0x84, 0x2040_0000),
            (0x94, 0x3000_0001),
            (0x9c, 0x0000_0100),
            (0xe4, 0x0000_0020),
            (0xe8, 0x0000_0123),
            (0xf8, 0x1000_3080),
            (0xfc, 0x1000_0010),
        ];
        let got = ramfc(&CHANNEL).unwrap();
        for (index, &word) in got.iter().enumerate() {
            let expected = want.iter().find(|&&(offset, _)| offset == index * 4);
            assert_eq!(word, expected.map_or(0, |&(_, value)| value), "{index:#x}");
        }
        let user = Channel {
            privileged: false,
            ..CHANNEL
        };
        assert_eq!(ramfc(&user).unwrap()[0xe4 / 4], 0);
    }

    #[test]
    fn values_that_do_not_fit_are_refused() {
        let refused = |change: fn(&mut Channel)| {
            let mut channel = CHANNEL;
            change(&mut channel);
            ramfc(&channel).is_none()
        };
        assert!(!refused(|_| ()));
        assert!(refused(|c| c.id = 0x1000));
        assert!(refused(|c| c.gpfifo += 4));
        assert!(refused(|c| c.gpfifo = 1 << 40));
        assert!(refused(|c| c.gpfifo_entries = 0));
        assert!(refused(|c| c.gpfifo_entries = 513));
        assert!(refused(|c| c.userd += 0x100));
        assert!(refused(|c| c.userd = 1 << 40));
        assert!(refused(|c| c.userd_target = 1));
    }
}
