//! SXM2 PMGR copy-outs. Keep the requested limit, the arbitration result
//! and the measured watts separate. None of these comes from the SET buffer.

use crate::gpu::gv100_pmu_tables::Sxm2Groups;
use crate::le::{get, idx};

/// `_nv058901rm`: E255 status, 0x30-byte header and 0x40-byte rows.
/// All 22 stock PG503 GETs selected channels 24..27 (devices 11..14,
/// type 0x10, stack selectors 0..3) and consumed each SFXP24.8 at +12.
pub const THERM_BASE: u32 = 0x3dd30;
pub const THERM_BYTES: usize = 0x3ff0;
pub const THERM_STRIDE: usize = 0x40;
pub(super) const STACK_WORDS: [usize; 4] = [0x63c, 0x67c, 0x6bc, 0x6fc];

pub fn stack_request(bytes: &mut [u8]) -> Option<()> {
    let b = bytes.get_mut(..THERM_BYTES)?;
    idx::zero(b);
    idx::put_u32(b, 0, 0x0023_0102);
    idx::put_u32(b, 4, 29);
    idx::put_u32(b, 8, 0x0f00_0000);
    Some(())
}

/// Zero is also the pre-cleared value and the PMU's startup placeholder.
/// Never substitute a partial maximum for a missing stack (SD-230).
pub fn stack_maximum(bytes: &[u8]) -> Option<u8> {
    let mut hottest = 0;
    for offset in STACK_WORDS {
        let word = get::u32(bytes, offset)?;
        if word & 255 != 0 || !(1..=127).contains(&(word >> 8)) {
            return None;
        }
        hottest = hottest.max((word >> 8) as u8);
    }
    Some(hottest)
}

pub const POLICY_STATUS_BASE: u32 = 0x27e00;
pub const POLICY_STATUS_BYTES: usize = 0x10890;
pub const POLICY_STRIDE: usize = 0x7d0;
pub const CHANNEL_STATUS_BASE: u32 = super::super::gv100_pmu_tables::COPY_OUT.surface;
pub const CHANNEL_STATUS_BYTES: usize = super::super::gv100_pmu_tables::COPY_OUT.region as usize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerReading {
    pub stamp: u64,
    pub mw: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PolicyReading {
    pub stamp: u64,
    pub client_mw: u32,
    pub active_mw: u32,
}

impl PolicyReading {
    /// Require a new status sample after each update, even if the request
    /// surface already contains the desired value.
    pub fn confirmed_budget(self, requested_mw: u32, after: u64) -> Option<u32> {
        // A lower arbitrated limit is binding, but cannot acknowledge a
        // different FE client request. Never reload the thermal result as FE.
        (self.stamp > after && self.client_mw == requested_mw && self.active_mw <= requested_mw)
            .then_some(self.active_mw)
    }
}

fn timestamp(bytes: &[u8]) -> Option<u64> {
    let stamp = get::u64(bytes, 4)?;
    (stamp != 0 && stamp != u64::MAX).then_some(stamp)
}

/// `_nv051683rm`: the total-board monitor is channel zero on these
/// layouts. Require its own timestamp, not the time the host polled it.
pub fn monitor_status(bytes: &[u8], after: u64) -> Option<PowerReading> {
    if bytes.len() != CHANNEL_STATUS_BYTES
        || get::u32(bytes, 0)? != 0x0028_ff01
        || get::u32(bytes, 4)? != 8
        || get::u32(bytes, 8)? != 0x83
        || get::u32(bytes, 16)? != 3
    {
        return None;
    }
    let stamp = timestamp(&bytes[16..])?;
    let mw = get::u32(bytes, 28)?;
    (stamp > after && (1..=400_000).contains(&mw)).then_some(PowerReading { stamp, mw })
}

impl Sxm2Groups<'_> {
    pub fn status_request(&self, out: &mut [u8]) -> Option<()> {
        use crate::le::idx;
        let out = out.get_mut(..POLICY_STATUS_BYTES)?;
        idx::zero(out);
        let slot = self.tgp_slot();
        idx::put_u32(out, 0, 0x0029_ff01);
        idx::put_u32(out, 4, 16 + u32::from(slot == 16));
        idx::put_u32(out, 8, 1 << slot);
        idx::put_u32(out, 0xfa70, 0x00ff_ff01);
        idx::put_u32(out, 0xfa74, 2);
        idx::put_u32(out, 0x10480, 0x00ff_ff01);
        Some(())
    }

    /// Keep a private mirror of the last verified SET. A reload is legal
    /// only when both current client locations agree with independent status.
    pub fn reload_policy(&self, image: &mut [u8], old: u32, new: u32) -> Option<[usize; 3]> {
        use crate::le::idx;
        let row = 0xa0 + usize::from(self.tgp_slot()) * 0x1e0;
        if image.len() != 0x46c0
            || get::u32(image, 0)? != 0x0029_ff01
            || image[0x12] != self.tgp_slot()
            || get::u32(image, 0x5c)? > 1
            || get::u32(image, row)? != 3
            || get::u32(image, row + 0x28)? != 0xfe
            || get::u32(image, row + 0x20)? != old
            || get::u32(image, row + 0x2c)? != old
            || !self.power_bounds().contains(&old)
            || !self.power_bounds().contains(&new)
        {
            return None;
        }
        if self.tgp_slot() == 16
            && (get::u32(image, row + 0x30)? != 0xfd
                || get::u32(image, row + 0x34)? != *self.power_bounds().end())
        {
            return None;
        }
        idx::put_u32(image, row + 0x20, new);
        idx::put_u32(image, row + 0x2c, new);
        idx::put_u32(image, 0x5c, 1);
        Some([row + 0x20, row + 0x2c, 0x5c])
    }

    /// `_nv053485rm`: E32 status, a single board bit and two empty
    /// subgroup masks. Read through the last required field only.
    pub fn policy_status(&self, bytes: &[u8]) -> Option<PolicyReading> {
        let slot = self.tgp_slot();
        let software = slot == 16;
        if bytes.len() != POLICY_STATUS_BYTES
            || get::u32(bytes, 0)? != 0x0029_ff01
            || get::u32(bytes, 4)? != 16 + u32::from(software)
            || get::u32(bytes, 8)? != 1 << slot
        {
            return None;
        }
        let b = bytes.get(0x70 + usize::from(slot) * POLICY_STRIDE..)?;
        let stamp = timestamp(b)?;
        let active_mw = get::u32(b, 0x10)?;
        let client_mw = get::u32(b, 0x24)?;
        let bounds = self.power_bounds();
        if get::u32(b, 0)? != 3
            || get::u32(b, 0x18)? != active_mw
            || get::u32(b, 0x20)? != 0xfe
            || !bounds.contains(&active_mw)
            || !bounds.contains(&client_mw)
        {
            return None;
        }
        match get::u32(b, 0x14)? {
            0x100 => {}
            0x200
                if software
                    && get::u32(b, 0x28)? == 0xfd
                    && get::u32(b, 0x2c)? == *bounds.end() => {}
            _ => return None,
        }
        Some(PolicyReading {
            stamp,
            client_mw,
            active_mw,
        })
    }
}
