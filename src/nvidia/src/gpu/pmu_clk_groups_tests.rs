extern crate std;
use super::*;
use crate::le::idx::{u16, u32};
use std::{vec, vec::Vec};

const C: usize = 0x20;
pub const DOMAIN: usize = 0x40;
pub const PROG: usize = 0xc0;
const NAFLL: usize = 0x340;
const ADC: usize = 0x400;
const FC: usize = 0x440;
const CAL: [(u8, i8, i8); ADC_COUNT] = [
    (0, -64, 15),
    (3, 63, -16),
    (4, 4, -4),
    (5, 5, -5),
    (6, 6, -6),
    (7, 7, -7),
    (8, 8, -8),
];

pub fn rom() -> Vec<u8> {
    let mut rom = vec![0; FC + 7 + 42 * 12];
    rom[..18].copy_from_slice(b"\xff\xb8BIT\0\0\x01\x0c\x06\x01\x56C\x02\x1c\0\x20\0");
    for (i, offset) in [DOMAIN, PROG, NAFLL, ADC, FC].into_iter().enumerate() {
        set::u32(&mut rom, C + 8 + 4 * i, offset as u32);
    }
    rom[DOMAIN..][..7].copy_from_slice(&[0x10, 7, 9, 10, 3, 0xe8, 3]);
    for (slot, first, last) in [(0, 0, 0), (2, 1, 1), (7, 2, 4)] {
        rom[DOMAIN + 7 + 9 * slot..][..3].copy_from_slice(&[1, first, last]);
    }
    rom[PROG..][..8].copy_from_slice(&[0x10, 8, 13, 23, 3, 4, 2, 1]);
    for (slot, freq) in [1912, 877, 810, 1080, 1325].into_iter().enumerate() {
        let row = &mut rom[PROG + 8 + 27 * slot..][..27];
        row[0] = if slot == 0 { 0xa0 } else { 1 };
        set::u16(row, 1, freq);
        row[25] = 9;
    }
    rom[NAFLL..][..6].copy_from_slice(&[0x10, 6, 15, 10, 0, 0]);
    rom[ADC..][..5].copy_from_slice(&[0x10, 9, 3, 9, 0x11]);
    rom[FC..][..7].copy_from_slice(&[0x10, 7, 42, 10, 100, 0, 1]);
    let domains = [1, 0, 0, 0, 0, 0, 0, 3, 5];
    let ids = [2, 3, 4, 5, 6, 7, 8, 0, 10];
    for (i, (domain, id)) in domains.into_iter().zip(ids).enumerate() {
        let row = &mut rom[NAFLL + 6 + 15 * i..][..15];
        row[..8].copy_from_slice(&[1, domain, id, 40, 0, i.min(6) as u8, 0xff, 27]);
        row[9] = 6;
        row[10] = i as u8;
        set::u16(row, 11, 405);
        set::u16(row, 13, 405);
        rom[FC + 7 + 42 * i..][..6].copy_from_slice(&[1, domain, id, 0xf2, 21, 3]);
    }
    for (i, id) in [3, 4, 5, 6, 7, 8, 0].into_iter().enumerate() {
        rom[ADC + 9 + 3 * i..][..3].copy_from_slice(&[2, 0, id]);
    }
    rom
}

fn parse(rom: &[u8]) -> Option<ClkTables<'_>> {
    ClkTables::parse(rom, 0, u32::MAX, 0)
}

#[test]
fn controller_workaround_depends_on_board_sku_and_strict_changelist_bound() {
    let mut bios = rom();
    bios.resize(0x760, 0);
    bios[10] += 1;
    bios[11] -= 1;
    bios[18..24].copy_from_slice(&[b'i', 2, 0x60, 0, 0, 7]);
    let original = encode(&bios, ClkGroup::FreqController, None);
    for (board, change, applies) in [
        (b"G5030201", 0x0155_95e2, true),
        (b"G5030202", 0x0159_ceca, true),
        (b"G5030201", 0x0159_cecb, false),
        (b"G5030202", 0x0159_cecc, false),
        (b"G5030203", 0x0155_95e2, false),
        (b"G5040201", 0x0155_95e2, false),
    ] {
        bios[0x734..0x73c].copy_from_slice(board);
        set::u32(&mut bios, 0x707, change);
        let out = encode(&bios, ClkGroup::FreqController, None);
        if !applies {
            assert_eq!(out, original);
            continue;
        }
        for i in 0..NAFLL_COUNT {
            let at = FC_SET.header + i * FC_SET.entry;
            assert_eq!(u32(&out, at + 0x24), 0x10_d000);
            assert_eq!(u32(&out, at + 0x30) as i32, -31_250);
            assert_eq!(u32(&out, at + 0x34), 31_250);
        }
    }
    assert!(parse(&bios[..0x75f]).is_none());
    bios.resize(0x860, 0);
    bios[10] += 1;
    bios[11] -= 1;
    bios[24..30].copy_from_slice(&[b'i', 2, 0x60, 0, 0, 8]);
    bios[0x834..0x83c].copy_from_slice(b"G5030201");
    assert_ne!(encode(&bios, ClkGroup::FreqController, None), original);
    assert_eq!(
        encode(&bios[..0x85f], ClkGroup::FreqController, None),
        original
    );
    bios[25] = 1;
    assert_eq!(encode(&bios, ClkGroup::FreqController, None), original);
}

fn encode(rom: &[u8], group: ClkGroup, cal: Option<&[(u8, i8, i8); ADC_COUNT]>) -> Vec<u8> {
    let mut out = vec![0x5a; group.set_window().len];
    parse(rom)
        .unwrap()
        .encode_set(group, &mut out, cal)
        .unwrap();
    out
}

#[test]
fn bit_checksum_and_boardobj_slots() {
    let mut rom = rom();
    assert!(parse(&rom).is_some());
    rom[11] = 0;
    assert!(parse(&rom).is_none());
    rom[11] = 0x56;
    // No padding, one extra padding row, and three padding rows, respectively.
    for (table, rows) in [(NAFLL, 9), (ADC, 10), (FC, 12)] {
        rom[table + 3] = rows;
        let first = table + usize::from(rom[table + 1]);
        let kind = rom[first];
        rom[first] = 0;
        assert!(parse(&rom).is_none());
        rom[first] = kind;
    }
    assert!(parse(&rom).is_some());
}

#[test]
fn controller_wire_fields() {
    let mut rom = rom();
    let row = &mut rom[FC + 7..][..42];
    set::u32(row, 6, 0x10d000);
    set::u32(row, 18, (-31250i32) as u32);
    set::u32(row, 22, 31250);
    set::u16(row, 26, 7);
    set::u16(row, 28, (-8i16) as u16);
    set::u16(row, 30, 5);
    set::u16(row, 32, (-6i16) as u16);
    row[34] = 0x35;
    set::u16(row, 35, 0x1234);
    row[38] = 0x46;
    set::u16(row, 39, 0x5678);
    let out = encode(&rom, ClkGroup::FreqController, None);
    let e = &out[FC_SET.header..];
    assert_eq!(u32(&out, 0x0c), 100);
    assert_eq!(&e[5..8], &[2, 2, 0]); // ID, mode, disable
    assert_eq!((u16(e, 0xc) as i16, u16(e, 0xe) as i16), (7, -8));
    assert_eq!((u16(e, 0x10) as i16, u16(e, 0x12) as i16), (5, -6));
    assert_eq!(u32(e, 0x24), 0x10d000);
    assert_eq!((u32(e, 0x30) as i32, u32(e, 0x34) as i32), (-31250, 31250));
    assert_eq!(&e[0x38..0x3b], &[21, 1, 0x46]); // slowdown, poison, BA monitor
    assert_eq!(u16(e, 0x3c), 0x5678);
    assert_eq!((e[0x3e], u16(e, 0x40)), (0x35, 0x1234));
}

#[test]
fn nafll_leaders_and_vf_ranges() {
    let mut rom = rom();
    rom[NAFLL + 6 + 3] = 0xe9; // vselect 1, hysteresis 10, upper bits set
    rom[NAFLL + 6 + 9] = 0xff; // Invalid DVCO VFE index
    let master = &mut rom[DOMAIN + 7..][..9];
    set::u16(master, 3, (-17i16) as u16);
    set::u16(master, 5, 25);
    master[8] = 0x81;
    let slave = &mut rom[DOMAIN + 7 + 9..][..9];
    slave[0] = 2; // XBAR, slave of GPC
    slave[8] = 1;
    rom[DOMAIN + 7 + 2 * 9 + 8] = 1; // MCLK has no NAFLL
    let mut nafll = encode(&rom, ClkGroup::Nafll, None);
    assert_eq!(u32(&nafll, 0x0c), 0x183); // XBAR, GPC slot 1, SYS, NVD
    let xbar = clk_entry(&mut nafll, NAFLL_SET, 0);
    assert_eq!(xbar[0x14], 1);
    assert_eq!(u16(xbar, 0x16), 10);
    assert_eq!(u16(xbar, 0x20), u16::MAX);
    assert_eq!(u32(xbar, 0x28), 1);
    assert_eq!(u32(clk_entry(&mut nafll, NAFLL_SET, 1), 0x28), 0x7e);
    assert_eq!(u32(clk_entry(&mut nafll, NAFLL_SET, 2), 0x28), 0);
    let mut domain = encode(&rom, ClkGroup::Domain, None);
    assert_eq!(u32(&domain, 0x0c), 0x87);
    let gpc = clk_entry(&mut domain, DOMAIN_SET, 0);
    assert_eq!(gpc[0x1e], 1);
    assert_eq!((u16(gpc, 0x28) as i16, u16(gpc, 0x2a) as i16), (-17, 25));
    assert_eq!(clk_entry(&mut domain, DOMAIN_SET, 1)[0x1e], 1);
    assert_eq!(clk_entry(&mut domain, DOMAIN_SET, 2)[0x1e], 0);
    let prog = encode(&rom, ClkGroup::Prog, None);
    assert_eq!(u16(&prog[PROG_SET.header..], 0x12), 127);
    let vf = encode(&rom, ClkGroup::VfPoint, None);
    assert_eq!(u32(&vf[VF_SET.header..], 8), 450_000);
    assert_eq!(u16(&vf[VF_SET.header + 128 * VF_SET.entry..], 6), 877);
}

fn sxm2_clock_rom() -> Vec<u8> {
    let mut bios = rom();
    for (slot, first, last) in [(0, 4, 4), (2, 3, 3), (7, 0, 2)] {
        bios[DOMAIN + 7 + 9 * slot..][1..3].copy_from_slice(&[first, last]);
    }
    for (slot, freq) in [810, 1080, 1325, 877, 1912].into_iter().enumerate() {
        let row = &mut bios[PROG + 8 + 27 * slot..][..27];
        row[0] = if slot == 4 { 0xa0 } else { 0x81 };
        set::u16(row, 1, freq);
    }
    bios[PROG + 8 + 27 * 3 + PROG_VF_OFFSET] = 0x29;
    bios
}

#[test]
fn sxm2_hbm_distinguishes_equal_mhz_points_and_rejects_stale_layouts() {
    let stock = HbmCoeff(0x0001_4102);
    assert!(parse(&rom()).unwrap().sxm2_hbm_layout(stock, 80).is_none());
    let bios = sxm2_clock_rom();
    let mut bad = bios.clone();
    bad[PROG + 8 + 27 * 3 + PROG_VF_OFFSET] = 9;
    assert!(parse(&bad).unwrap().sxm2_hbm_layout(stock, 80).is_none());
    let clk = parse(&bios).unwrap();
    for n in [64, 66, 73, 79, 83, 255] {
        assert!(clk.sxm2_hbm_layout(stock, n).is_none());
    }
    assert!(clk.sxm2_hbm_layout(stock.with_ndiv(74), 80).is_none());
    let plan = clk.sxm2_hbm_layout(stock, 80).unwrap();
    let target = stock.with_ndiv(80);
    let point = |freq_mhz, volt_uv| ClkVfPoint { freq_mhz, volt_uv };
    let mut rows = [
        point(877, 650_000),
        point(1080, 662_500),
        point(810, 643_750),
        point(1080, 693_750),
        point(1325, 775_000),
    ];
    // The inactive 1080 MHz DISP row must never supply MCLK's requirement.
    assert_eq!(plan.fixed_floor_uv(&rows, target, 662_500), Some(662_500));
    assert_eq!(plan.fixed_floor_uv(&rows, target, 662_499), None);
    assert_eq!(plan.fixed_floor_uv(&rows, stock, 650_000), Some(650_000));
    assert_eq!(plan.fixed_floor_uv(&rows[..4], target, 718_750), None);
    assert_eq!(
        plan.fixed_floor_uv(&rows, stock.with_ndiv(74), 718_750),
        None
    );
    rows[2].volt_uv = 675_000;
    assert_eq!(plan.fixed_floor_uv(&rows, target, 674_999), None);
    rows[1].volt_uv = 643_750;
    assert_eq!(plan.fixed_floor_uv(&rows, target, 718_750), None);
    rows[1] = point(999, 662_500);
    assert_eq!(plan.fixed_floor_uv(&rows, target, 718_750), None);
}

#[test]
fn sxm2_trial_ranges_are_ordered_and_bounded_by_the_layout() {
    let stock = HbmCoeff(0x0001_4102);
    let bios = sxm2_clock_rom();
    let clk = parse(&bios).unwrap();
    let factory = clk.sxm2_hbm_layout(stock, 0).unwrap();
    assert!(factory.for_tuning().is_none());
    for (cap, count) in [(70, 133), (74, 134), (78, 135), (80, 136), (82, 137)] {
        let manual = clk.sxm2_hbm_layout(stock, cap).unwrap();
        assert_eq!(manual.next_step(stock), None);
        let layout = manual.for_tuning().unwrap();
        assert_eq!(layout.point_count(), count);
        let mut current = stock;
        let mut rows = vec![ClkVfPoint {
            freq_mhz: 877,
            volt_uv: 650_000,
        }];
        for n in [70, 74, 78, 80, 82].into_iter().filter(|n| *n <= cap) {
            let next = layout.next_step(current).unwrap();
            assert_eq!(next, stock.with_ndiv(n));
            rows.push(ClkVfPoint {
                freq_mhz: next.khz() / 1000,
                volt_uv: 662_500,
            });
            current = next;
        }
        assert_eq!(layout.next_step(current), None);
        assert_eq!(layout.accepts(stock.with_ndiv(78)), cap >= 78);
        rows.extend([810, 1080, 1325].map(|freq_mhz| ClkVfPoint {
            freq_mhz,
            volt_uv: 656_250,
        }));
        assert_eq!(
            layout.fixed_floor_uv(&rows, current, 662_500),
            Some(662_500)
        );
        assert_eq!(layout.fixed_floor_uv(&rows, current, 662_499), None);
        let first_disp = layout.mclk_slots().count();
        rows.swap(1, first_disp);
        assert_eq!(layout.fixed_floor_uv(&rows, current, 718_750), None);
        rows.swap(1, first_disp);
        rows[first_disp - 1].volt_uv = if cap == 70 { 643_750 } else { 650_000 };
        assert_eq!(layout.fixed_floor_uv(&rows, stock, 718_750), None);
    }
}

const MASTER: usize = PROG + 8 + 27 * 4 + PROG_BASE_BYTES;
const P0: usize = 0x800 + 10 + 3 * 63;

pub(in crate::gpu) fn sxm2_profile_rom() -> Vec<u8> {
    let mut b = sxm2_clock_rom();
    b.resize(0xb00, 0);
    b[10] += 1;
    b[11] -= 1;
    b[18..24].copy_from_slice(&[b'P', 2, 0x30, 0, 0, 7]);
    set::u32(&mut b, 0x700, 0x800);
    set::u32(&mut b, 0x72c, 0xa00);
    b[MASTER..MASTER + 12].copy_from_slice(&[1, 95, 0, 3, 93, 0, 5, 90, 0, 255, 0, 0]);
    b[0x800..0x80a].copy_from_slice(&[0x50, 10, 3, 4, 6, 10, 0, 15, 0, 1]);
    for row in b[0x80a..P0].as_chunks_mut::<63>().0 {
        row[..3].copy_from_slice(&[255, 0, 255]);
    }
    b[P0..P0 + 3].copy_from_slice(&[15, 8, 255]);
    for (i, (nom, low, high)) in [
        (555, 135, 1530),
        (555, 555, 1447),
        (877, 877, 877),
        (555, 555, 1417),
        (600, 600, 600),
        (555, 555, 1372),
        (600, 600, 600),
        (810, 810, 810),
        (3, 3, 3),
        (0, 0, 0),
    ]
    .into_iter()
    .enumerate()
    {
        set::u16(&mut b, P0 + 3 + 6 * i, nom);
        set::u32(&mut b, P0 + 5 + 6 * i, low | high << 14);
    }
    b[0xa00..0xa04].copy_from_slice(&[0x30, 12, 14, 1]);
    for (off, value) in [(0xa0e, 100_000), (0xa12, 300_000), (0xa16, 300_000)] {
        set::u32(&mut b, off, value);
    }
    b
}

#[test]
fn sxm2_hbm_refuses_missing_or_ambiguous_board_limits() {
    use crate::gpu::gv100_sxm2::Sxm2Profile;
    let parse = |rom: &[u8]| Sxm2Profile::from_rom(rom, 0, u32::MAX, 0, HbmCoeff(0x0001_4102));
    let bios = sxm2_profile_rom();
    assert_eq!(parse(&bios).unwrap().minimum_ndiv(), [74, 74, 74, 18]);
    for (index, bad) in [
        (0x800, 0x60),
        (0x80a, 15),
        (P0, 0xff),
        (P0 + 5, 0),
        (MASTER, 3),
        (MASTER + 1, 0),
        (MASTER + 4, 101),
        (0xa0a, 1),
    ] {
        let mut b = bios.clone();
        b[index] = bad;
        assert!(parse(&b).is_none(), "byte {index:#x}");
    }
    assert!(parse(&bios[..P0 + 62]).is_none());
}

#[test]
fn sxm2_hbm_plan_respects_floor_thermal_epoch_and_direction() {
    use crate::gpu::gv100_sxm2::{MonitorSample, Snapshot, Sxm2Profile};
    use crate::gpu::pmu_clk_vf_status::{
        tests::fixture, ENTRY_STRIDE, HEADER_BYTES, MIN_READ_BYTES,
    };
    let factory = HbmCoeff(0x0001_4102);
    let p = Sxm2Profile::from_rom(&sxm2_profile_rom(), 0, u32::MAX, 0, factory).unwrap();
    let mut data = fixture((877, 650_000), MIN_READ_BYTES);
    idx::put_u32(&mut data, 0x108, 12);
    for row in data[HEADER_BYTES..].as_chunks_mut::<ENTRY_STRIDE>().0 {
        idx::put_u64(row, 4, 1);
    }
    let view = Snapshot::checked(&data, 12, 12, 850_000, factory).unwrap();
    assert!(Snapshot::checked(&data, 12, 13, 850_000, factory).is_none());
    assert!(Snapshot::checked(&data, 13, 13, 850_000, factory).is_none());
    assert_eq!(p.plan(&view, 412_000).unwrap().ndiv, [74, 74, 74, 55]);
    assert_eq!(p.plan(&view, 411_999).unwrap().ndiv, [74, 74, 74, 54]);
    assert!(p.plan(&view, 134_999).is_none());
    let sample = MonitorSample {
        stamp: 1,
        measured_mw: 133_247,
        limit_mw: 100_000,
        applied: [184, 180, 188, 74],
        requested_ndiv: 172,
        perf_ceiling_khz: 1_530_000,
        temperature_c: 46,
    };
    let mut gov = p.governor(sample.applied).unwrap();
    for bad in [
        MonitorSample { stamp: 0, ..sample },
        MonitorSample {
            temperature_c: 0,
            ..sample
        },
        MonitorSample {
            applied: [0; 4],
            ..sample
        },
        MonitorSample {
            limit_mw: 99_999,
            ..sample
        },
        MonitorSample {
            perf_ceiling_khz: 0,
            ..sample
        },
    ] {
        assert!(gov.tick(&view, bad).is_none());
    }
    let low = Snapshot::checked(&data, 12, 12, 649_999, factory).unwrap();
    assert!(gov.tick(&low, sample).is_none());
    let first = gov.tick(&view, sample).unwrap();
    assert_eq!(first.ndiv, [74, 74, 74, 66]);
    assert!(gov.tick(&view, sample).is_none());
    let hot = MonitorSample {
        stamp: 2,
        limit_mw: 300_000,
        temperature_c: 76,
        applied: first.ndiv,
        ..sample
    };
    assert_eq!(gov.tick(&view, hot).unwrap().ndiv, first.ndiv);
    // One sibling must drop while GPC would rise: require a lower intermediate.
    let mixed = MonitorSample {
        limit_mw: 300_000,
        ..sample
    };
    let mut second = p.governor(sample.applied).unwrap();
    assert_eq!(second.tick(&view, mixed).unwrap().ndiv, p.minimum_ndiv());
    data[HEADER_BYTES + 4..HEADER_BYTES + 12].fill(0);
    assert!(Snapshot::checked(&data, 12, 12, 850_000, factory).is_none());
}

#[test]
fn rejects_misplaced_fixed_domain_vf_programs() {
    let mclk = DOMAIN + 7 + 2 * 9;
    let disp = DOMAIN + 7 + 7 * 9;

    let mut no_mclk = rom();
    no_mclk[mclk] = 0; // Fixed MCLK, no master programs.
    no_mclk[disp + 1] = 1; // DISP programs 1..=4.
    assert!(parse(&no_mclk).is_none());

    let mut two_mclk = rom();
    two_mclk[mclk + 2] = 2; // MCLK programs 1..=2.
    two_mclk[disp + 1] = 3; // DISP programs 3..=4.
    assert!(parse(&two_mclk).is_none());
}

#[test]
fn adc_calibration_uses_id_and_vbios_flag() {
    let mut rom = rom();
    let out = encode(&rom, ClkGroup::Adc, Some(&CAL));
    assert_eq!(&out[0x0c..0x0e], &[1, 0]);
    let mut reversed = CAL;
    reversed.reverse();
    assert_eq!(encode(&rom, ClkGroup::Adc, Some(&reversed)), out);
    rom[ADC + 4] = 0x18; // Disable allowed, with svopDp bit 0 clear.
    rom[ADC + 9 + 2] = 0;
    rom[ADC + 9 + 6 * 3 + 2] = 3;
    let mut permuted = encode(&rom, ClkGroup::Adc, Some(&CAL));
    assert_eq!(&permuted[0x0c..0x0e], &[1, 1]);
    let e = clk_entry(&mut permuted, ADC_SET, 0);
    assert_eq!((e[4], e[0x18] as i8, e[0x19] as i8), CAL[0]);
    let parsed = parse(&rom).unwrap();
    for bad in [(3, -64, 15), (15, -64, 15), (0, -65, 15), (0, -64, 16)] {
        let mut cal = CAL;
        cal[0] = bad;
        assert_eq!(
            parsed.encode_set(ClkGroup::Adc, &mut permuted, Some(&cal)),
            None
        );
    }
}

#[test]
fn rejects_invalid_falcon_inputs() {
    let n = NAFLL + 6;
    let f = FC + 7;
    for (offset, bytes) in [
        (n + 2, &[0x12][..]),
        (n + 2, &[1]),
        (n + 2, &[0x0c]),
        (n + 2, &[3]), // Already used by GPC0.
        (n + 3, &[2]),
        (n + 6, &[0]),
        (n + 7, &[0x20]),
        (n + 10, &[9]),
        (n + 11, &[0, 0]),
        (n + 13, &[0, 0]),
        (ADC + 4, &[0x09]), // VBIOS slope/intercept calibration.
        (ADC + 4, &[0x29]), // Unsupported calibration type.
        (FC + 4, &[0, 0]),
        (f + 2, &[0x12]),
        (f + 18, &[1]),
        (f + 28, &[1]),
        (f + 30, &[0xff, 0xff]),
        (f + 32, &[1]),
        (PROG + 8 + 13, &[10]),
    ] {
        let mut rom = rom();
        rom[offset..][..bytes.len()].copy_from_slice(bytes);
        assert!(
            parse(&rom).is_none(),
            "accepted invalid field at {offset:#x}"
        );
    }
    let mut rom = rom();
    for i in 1..=6 {
        rom[n + 15 * i + 1] = 1;
    }
    assert!(parse(&rom).is_none());
}
