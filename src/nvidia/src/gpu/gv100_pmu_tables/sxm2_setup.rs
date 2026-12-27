//! Factory SXM2 VOLT and THERM layouts for the fixed-rail owner. The
//! generic open-loop VOLT serializer uses a different set of VFE indices.
//! Both enforce the same board-intersected limits (stock divergence SD-215).

use super::{parse_volt_config, table_crc, vbios_volt_bounds, Sxm2Groups, VbiosVoltConfig};
use crate::gpu::pmu_volt as v;
use crate::le::{idx, set};

/// (unit, class, super-surface offset, bytes, DMEM scratch bytes).
/// `_nv060941rm`, `_nv060968rm`, `_nv060945rm`, `_nv059442rm`,
/// `_nv059036rm`, `_nv058901rm`, `_nv059151rm` in upload order.
pub const SETUP_GROUPS: [(u8, u8, u32, usize, usize); 7] = [
    (14, 0x13, v::SS_OFF_VOLT_DEVICE_SET, 0x810, 0x40),
    (14, 0x12, v::SS_OFF_VOLT_RAIL_SET, 0xa20, 0x50),
    (14, 0x14, v::SS_OFF_VOLT_POLICY_SET, 0x410, 0x20),
    (20, 0x25, 0x3c8c0, 0x220, 0x20),
    (20, 0x22, v::SS_OFF_THERM_DEVICE_SET, 0x410, 0x20),
    (20, 0x23, v::SS_OFF_THERM_CHANNEL_SET, 0x3000, 0x30),
    (20, 0x24, 0x3cae0, 0x1250, 0x90),
];

pub struct Sxm2Setup<'a> {
    gpio: &'a [u8],
    pwm: VbiosVoltConfig,
    bounds: (u32, u32),
    device: &'a [u8],
    rail: &'a [u8],
    policy: &'a [u8],
    sensors: &'a [u8],
    channels: &'a [u8],
    trips: &'a [u8],
    pub events: u32,
}

impl<'a> Sxm2Groups<'a> {
    /// Do not mix the GPIO map, rail or event sources of different boards.
    pub fn setup(&self) -> Option<Sxm2Setup<'a>> {
        let vb = self.vb;
        let table = |slot, bytes| vb.rom.get(vb.table(slot)?..)?.get(..bytes);
        let gpio = vb.dcb_table(vb.pmgr_dcb()?, 10)?.get(..166)?;
        let device = table(0x6c, 196)?;
        let sensors = table(0x14, 58)?;
        let channels = table(0x48, 169)?;
        let policy = table(0x70, 22)?;
        let rail = table(0x68, 5 + usize::from(table(0x68, 5)?[2]))?;
        let header = usize::from(table(0x50, 2)?[1]);
        let trips = table(0x50, header + 4 * 28)?;
        if table_crc(device) != 0x0c44_0918
            || table_crc(sensors) != 0x0a25_8df9
            || table_crc(channels) != 0xa87c_7d04
            || !matches!(rail.len(), 17 | 18)
        {
            return None;
        }
        let events = match (
            self.tgp_slot(),
            table_crc(gpio),
            table_crc(rail),
            table_crc(policy),
            table_crc(trips),
        ) {
            (4, 0x3829_7f85, 0x9fb7_4e0b, 0x38b2_1194, 0x8a0f_8983) => 0x4186c,
            (16, 0x6996_b7e7, 0xbe3b_0577, 0xa19c_a6d2, 0xd80d_e803) => 0x4186e,
            _ => return None,
        };
        let pwm = parse_volt_config(vb)?;
        if (
            pwm.logic_rail_idx,
            pwm.default_pwm_dev_idx,
            pwm.volt_domain_hal,
        ) != (0, 0, 0)
        {
            return None;
        }
        Some(Sxm2Setup {
            gpio: &gpio[6..],
            pwm,
            bounds: vbios_volt_bounds(vb)?,
            device: &device[4..28],
            rail: &rail[5..],
            policy: &policy[5..],
            sensors: &sensors[4..],
            channels: &channels[9..],
            trips: &trips[header..],
            events,
        })
    }
}

impl Sxm2Setup<'_> {
    /// `_nv030065rm`: preserve unassigned pins as empty records.
    pub fn gpio_rpc(&self, out: &mut [u8; 0xd4]) {
        idx::zero(out);
        out[1] = 0x18;
        out[2] = 4;
        out[16] = 32;
        for (i, pin) in self.gpio.as_chunks::<5>().0.iter().enumerate() {
            if pin[1] != 0xff {
                out[17 + 3 * i] = pin[4] >> 4;
                out[18 + 3 * i] = pin[3] & 31;
                out[19 + 3 * i] = pin[2];
            }
        }
    }

    pub fn encode(&self, index: usize, buf: &mut [u8]) -> Option<()> {
        let (_, class, _, size, _) = *SETUP_GROUPS.get(index)?;
        let out = buf.get_mut(..size)?;
        idx::zero(out);
        match class {
            0x13 => {
                v::write_volt_device_grp_hdr(out.first_chunk_mut()?, 1);
                let p = &self.pwm;
                v::write_volt_device_pwm_entry(
                    out[16..].first_chunk_mut()?,
                    p.raw_period,
                    p.volt_base_uv,
                    p.volt_offset_scale_uv,
                    self.bounds,
                );
                set::u32(out, 0x18, u32::from(idx::u16(self.device, 2)));
                set::u32(out, 0x24, p.volt_step_uv);
                out[0x3c] = self.device[7];
            }
            0x12 => {
                v::write_volt_rail_grp_hdr(out.first_chunk_mut()?, 1, self.pwm.volt_domain_hal);
                let e = &mut out[0x20..];
                e[0] = 2;
                set::u16(e, 8, u16::MAX);
                e[10] = self.rail[6];
                e[12] = self.rail[9];
                set::u16(e, 14, u16::MAX);
                e[0x12] = 0xff;
                e[0x13] = 1;
                e[0x18] = 1;
                e[0x1c] = 0xbf;
                e[0x3d] = 1;
                set::u32(e, 0x46, u32::MAX);
            }
            0x14 => {
                v::write_volt_policy_grp_hdr(out.first_chunk_mut()?, 1, 0);
                out[16] = self.policy[0];
                set::u32(out, 0x18, idx::u32(self.policy, 5));
                set::u32(out, 0x20, idx::u32(self.policy, 13));
            }
            0x25 => {
                crate::gpu::pmu_pmgr::write_boardobjgrp_e32_header(out, class, 1, 1);
                set::u32(out, 12, 108_000);
                out[32] = 1;
            }
            0x22 => self.encode_devices(out),
            0x23 => self.encode_channels(out),
            0x24 => self.encode_policies(out)?,
            _ => return None,
        }
        Some(())
    }

    fn encode_devices(&self, out: &mut [u8]) {
        crate::gpu::pmu_pmgr::write_boardobjgrp_e32_header(out, 0x22, 16, 0xfa7f);
        out[1] = 1;
        for (i, r) in self.sensors.as_chunks::<3>().0.iter().enumerate() {
            let e = &mut out[16 + i * 32..];
            match r[0] {
                1 => {
                    e[0] = 1;
                    e[6] = 1;
                    e[10] = 4;
                    set::u32(e, 14, u32::MAX);
                    set::u16(e, 18, 0x75f1);
                    set::u32(e, 20, 0x02a8_0001);
                }
                2 | 3 => e[0] = r[0],
                0x70 | 0x71 => e[0] = r[0] - 0x60,
                _ => continue,
            }
            if matches!(r[0], 2 | 0x70) {
                e[6] = r[1];
            }
        }
    }

    fn encode_channels(&self, out: &mut [u8]) {
        crate::gpu::pmu_pmgr::write_boardobjgrp_e32_header(out, 0x23, 29, 0x1f7c_3fff);
        out[0] = 2;
        out[1] = 1;
        for (i, r) in self.channels.as_chunks::<5>().0.iter().enumerate() {
            if r[0] == 0 {
                continue;
            }
            let e = &mut out[48 + i * 48..];
            e[0] = 1;
            e[4] = r[4] & 1;
            e[7] = 1;
            e[10] = 1;
            let (lo, hi) = match r[1] {
                0..=6 => (-40i32, 150u32),
                9 => (-256, 255),
                _ => (0, 127),
            };
            set::u32(e, 12, (lo * 256) as u32);
            set::u32(e, 16, hi * 256);
            e[0x1c] = r[3] & 15;
            set::u16(e, 0x24, idx::u16(r, 1));
        }
    }

    fn encode_policies(&self, out: &mut [u8]) -> Option<()> {
        crate::gpu::pmu_pmgr::write_boardobjgrp_e32_header(out, 0x24, 2, 3);
        set::u32(out, 16, 0x1ffff);
        set::u32(out, 20, 0xf00);
        set::u32(out, 24, 0x1000_0001);
        for i in 0..5 {
            set::u32(out, 0x3c + i * 4, 0xff00);
        }
        for (i, r) in self.trips.as_chunks::<28>().0[..2].iter().enumerate() {
            let e = &mut out[0x50 + i * 0x90..];
            let value = |at| u32::from(idx::u16(r, at)) << 3;
            let trip = value(2);
            e[0] = 4;
            e[4] = r[1];
            e[5] = 1;
            set::u32(e, 8, trip);
            set::u32(e, 12, value(4));
            set::u32(e, 16, value(6));
            set::u32(e, 32, u32::from(idx::u16(r, 8)) * 1000);
            set::u32(e, 0x54, 0x0103_0000);
            set::u16(e, 0x58, u16::MAX);
            set::u32(e, 0x5c, 0x40000 | trip.checked_sub(8)?);
            set::u32(e, 0x60, trip + 256);
            set::u32(e, 0x64, trip);
            set::u32(e, 0x68, trip.checked_sub(256)?);
            let delta = i32::from(idx::u16(r, 22) as i16) * 8;
            set::u32(e, 0x6c, trip.checked_add_signed(delta)?);
            set::u32(e, 0x70, 0xffff00);
            set::u16(e, 0x74, idx::u16(r, 24));
            e[0x78] = 4;
        }
        Some(())
    }
}
