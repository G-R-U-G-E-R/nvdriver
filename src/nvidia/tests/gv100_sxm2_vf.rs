//! Offline replay of the four GV100 SXM2 captures from issue #573.
//! GV100_POLICY_ORACLE points to the local PROMs and the unmodified stock
//! 580.178.04 CLK captures. Nothing here opens a device or changes a clock.

use nv_rs_core::gpu::{
    gv100_adc_fuses::read_adc_calibration,
    gv100_pmu_tables::{Sxm2Groups, Vbios, GROUPS, SETUP_GROUPS},
    gv100_sxm2::{power, rpc, MonitorSample, PerfVotes, Snapshot, Sxm2Profile},
    hbm_clock::{HbmCoeff, STOCK_V100_NDIV},
    pmu_clk_groups::{ClkGroup, ClkTables},
    pmu_clk_vf_status::{ClkVfStatus, ENTRY_STRIDE, HEADER_BYTES},
    rom_bit,
};
use std::{fs, path::PathBuf};

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
#[ignore = "needs stock 580 limit events and original instruction oracle results"]
fn replay_perf_votes() {
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    let raw = fs::read(lab.join("native-pmgr/oracle-inputs/perf-limit-events.bin")).unwrap();
    assert_eq!(raw.len(), 598 * 68);
    for row in raw.as_chunks::<68>().0 {
        let mut frame = [0; 64];
        frame[..48].copy_from_slice(&row[..48]);
        let vote = PerfVotes::from_message(&frame).unwrap();
        assert_eq!(vote.clients, [48, 52, 56, 60].map(|i| word(row, i)));
        assert_eq!(vote.update_flags, word(row, 64));
        assert_eq!(vote.ceiling_khz(), Some(word(row, 52).min(word(row, 60))));
        frame[28] ^= 1;
        assert!(PerfVotes::from_message(&frame).is_none());
    }
    println!("598 PERF events matched");
}

struct FuseImage(Vec<u8>);

impl nv_rs_core::gpu::registers::RegisterIo for FuseImage {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        // The archive contains revision and seven raw fuses. Supply only
        // the calibration-enabled condition; it was not part of this dump.
        match offset {
            0x2162c => Ok(2),
            0x2164c..=0x21668 if offset.is_multiple_of(4) => {
                Ok(word(&self.0, (offset - 0x2164c) as usize))
            }
            _ => panic!("unexpected fuse read {offset:#x}"),
        }
    }

    fn write32(&mut self, _: u32, _: u32) -> Result<(), nv_rs_abi::NvStatus> {
        panic!("offline calibration must be read only")
    }
}

// Whole native records carry padding between the VF equation byte and
// its two u16 indices, and between slave domain and u16 frequency. Check
// both captures; never reproduce the uninitialized alignment bytes.
fn compare_programs(encoded: &[u8], captured: &[u8]) -> usize {
    let win = ClkGroup::Prog.set_window();
    assert_eq!(encoded.len(), captured.len());
    let mut pads = 0;
    for (i, (&a, &b)) in encoded.iter().zip(captured).enumerate() {
        if i >= win.header {
            let row = (i - win.header) / win.entry;
            let field = (i - win.header) % win.entry;
            let kind = encoded[i - field];
            if row < 23
                && ((matches!(kind, 3 | 4) && field == 15)
                    || (kind == 4 && matches!(field, 0x5f | 0x63 | 0x67 | 0x6b)))
            {
                assert_eq!(a, 0, "nonzero CLK_PROG padding at {i:#x}");
                pads += usize::from(a != b);
                continue;
            }
        }
        assert_eq!(a, b, "CLK_PROG at {i:#x}");
    }
    pads
}

#[test]
#[ignore = "needs the four PG503 PROM prefixes"]
fn replay_sxm2_memory_thermal_policy() {
    use nv_rs_core::gpu::{rom::PROM_BASE, thermal_power::ThermalPowerLimit};
    use nv_rs_core::rmapi::nvml_ctrl::{
        try_read_prom_vbios_thermal_policy_into, VbiosThermalPolicy,
    };
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    for bus in ["0100", "0200", "0300", "0400"] {
        let rom = fs::read(lab.join(format!("{bus}.prom-prefix"))).unwrap();
        let mut rows = VbiosThermalPolicy::EMPTY;
        assert!(try_read_prom_vbios_thermal_policy_into(
            false,
            false,
            |offset| {
                let at = usize::try_from(offset.checked_sub(u64::from(PROM_BASE))?).ok()?;
                Some(word(rom.get(at..at.checked_add(4)?)?, 0))
            },
            &mut rows,
        ));
        let policy = rows.memory_power_policy().expect("missing memory row");
        let row = rows.indices[2];
        let channel = rows.entries[usize::from(row)].ch_idx;
        assert_eq!((row, channel), (1, 28));
        println!("{bus}: {policy:?}, row={row}, channel={channel}");
        let hot = u8::try_from(policy.fast_above.whole_celsius() + 1).unwrap();
        let cool = u8::try_from(policy.release_below.whole_celsius() - 1).unwrap();
        let bit = rom_bit::locate(&rom, 0).unwrap().offset;
        let (base, expansion) = match bus {
            "0100" | "0200" => (0xe400, 0x11c00),
            _ => (0xe600, 0x10e00),
        };
        let vb = Vbios::new(&rom, bit, base, expansion).unwrap();
        let (min, _, max) = nv_rs_core::gpu::gv100_pmu_tables::pwr_policy_tgp_limits(&vb).unwrap();
        let mut limit = ThermalPowerLimit::new(Some(policy), min, max);
        assert!(!limit.permits_memory_raise(None));
        assert!(limit.permits_memory_raise(Some(cool)));
        assert!(!limit.permits_memory_raise(Some(hot)));
        let reduced = limit.tick(300_000, Some(250_000), Some(hot));
        assert_eq!(reduced, 250_000 - policy.fast_mw);
        assert!(reduced < 250_000);
        assert_eq!(limit.tick(200_000, Some(200_000), Some(cool)), 200_000);
        assert_eq!(limit.tick(300_000, Some(200_000), None), reduced);
        assert!(!limit.permits_memory_raise(Some(cool)));
        assert_eq!(limit.tick(300_000, None, Some(cool)), reduced);
        let hold = u8::try_from(policy.down_above.whole_celsius()).unwrap();
        assert_eq!(limit.tick(300_000, Some(200_000), Some(hold)), reduced);
        let recovering = u8::try_from(policy.hold_from.whole_celsius() - 1).unwrap();
        assert_eq!(
            limit.tick(300_000, Some(200_000), Some(recovering)),
            reduced + policy.up_mw
        );
        assert_eq!(limit.tick(300_000, Some(200_000), Some(cool)), 300_000);
        assert!(limit.permits_memory_raise(Some(cool)));
        println!("{bus}: hot sample={hot}, cool sample={cool}, limit={reduced} mW");
    }
}

#[test]
#[ignore = "needs stock PMGR, PERF, CLK and ADC fuse captures"]
fn replay_sxm2_boot_groups() {
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    let fixtures = lab.join("native-pmgr/oracle-inputs");
    for (bus, base, expansion, slot) in [
        ("0100", 0xe400, 0x11c00, 4),
        ("0200", 0xe400, 0x11c00, 4),
        ("0300", 0xe600, 0x10e00, 16),
        ("0400", 0xe600, 0x10e00, 16),
    ] {
        let mut rom = fs::read(lab.join(format!("{bus}.prom-prefix"))).unwrap();
        let bit = rom_bit::locate(&rom, 0).unwrap().offset;
        let vb = Vbios::new(&rom, bit, base, expansion).unwrap();
        let groups = Sxm2Groups::checked(&vb).unwrap();
        assert_eq!(groups.tgp_slot(), slot);
        let read = |file: &str| fs::read(fixtures.join(format!("{bus}-{file}"))).unwrap();
        let setup = groups.setup().expect("board-specific setup tables");
        let mut gpio = [0xee; 0xd4];
        setup.gpio_rpc(&mut gpio);
        let posted = read("rpc-18-04.buf");
        assert_eq!(gpio[4], 0);
        gpio[4] = nv_rs_core::gpu::pmu_fbq::STATUS_PRESET;
        assert_eq!(gpio.as_slice(), posted);
        assert_eq!(setup.events, word(&read("rpc-14-03.buf"), 16));
        for (i, (unit, class, _, size, _)) in SETUP_GROUPS.into_iter().enumerate() {
            let mut out = vec![0xee; size];
            setup.encode(i, &mut out).unwrap();
            let mut stock = read(&format!("unit{unit:02x}-class{class:02x}.buf"));
            assert_eq!(out.len(), stock.len());
            if (unit, class) == (0x0e, 0x13) {
                // SD-215: independently intersect the two captured device bounds.
                // Verify the raw capture against the ROM and compare every byte.
                use nv_rs_core::gpu::{gv100_pmu_tables::parse_volt_config, pmu_volt};
                let pwm = parse_volt_config(&vb).unwrap();
                assert_eq!(word(&stock, 0x1c), pwm.volt_min_uv);
                assert_eq!(word(&stock, 0x20), pwm.volt_max_uv);
                let low = pwm.volt_min_uv.max(pmu_volt::MIN_SAFE_VOLT_UV);
                let high = pwm.volt_max_uv.min(pmu_volt::MAX_SAFE_VOLT_UV);
                assert!(low <= high);
                stock[0x1c..0x20].copy_from_slice(&low.to_le_bytes());
                stock[0x20..0x24].copy_from_slice(&high.to_le_bytes());
            }
            let diff = out.iter().zip(stock).position(|(a, b)| *a != b);
            assert_eq!(diff, None, "{bus} {unit:02x}/{class:02x}");
        }
        // The separate stock A/B/A archive covers one BDF per ROM revision.
        if matches!(bus, "0100" | "0300") {
            replay_power_status(&groups, &read, bus);
        }
        for (i, group) in GROUPS.iter().enumerate() {
            let mut out = vec![0; group.region as usize];
            groups.emit(i, &mut |at, b| out[at as usize] = b).unwrap();
            let stock = read(&format!("class{:02x}.buf", group.class));
            assert_eq!(out.len(), stock.len());
            let diff = out.iter().zip(stock).position(|(a, b)| *a != b);
            assert_eq!(diff, None, "{bus} class {:02x}", group.class);
        }
        let tables = ClkTables::parse(&rom, bit, base, expansion).unwrap();
        let mut fuses = FuseImage(read("vin-fuses.bin"));
        let adc = read_adc_calibration(&mut fuses).unwrap();
        let cal = adc.entries.map(|v| (v.adc_id, v.offset, v.gain));
        for group in [
            ClkGroup::Adc,
            ClkGroup::Domain,
            ClkGroup::Nafll,
            ClkGroup::FreqController,
        ] {
            let mut out = vec![0xee; group.set_window().len];
            tables.encode_set(group, &mut out, Some(&cal)).unwrap();
            let stock = read(&format!("unit0d-class{:02x}.buf", group as u8));
            assert_eq!(out.len(), stock.len());
            let diff = out.iter().zip(stock).position(|(a, b)| *a != b);
            assert_eq!(diff, None, "{bus} {group:?}");
        }
        println!("{bus} boot groups matched with SD-215 bounds, PMU TGP slot {slot}");
        let p = rom_bit::find_bit_token(&rom, bit, rom_bit::BitTokenId::Perf)
            .unwrap()
            .unwrap();
        let policy = word(&rom, p.data_ptr as usize + 0x2c) + expansion;
        rom[policy as usize + 10] ^= 1;
        let invalid = Vbios::new(&rom, bit, base, expansion).unwrap();
        assert!(Sxm2Groups::checked(&invalid).is_none());
    }
}

fn replay_power_status(groups: &Sxm2Groups<'_>, read: &impl Fn(&str) -> Vec<u8>, bus: &str) {
    let raw = read("channel-status.buf");
    let measured = power::monitor_status(&raw, 0).unwrap();
    assert_eq!(measured.mw, word(&read("rm-status.buf"), 8));
    assert!(power::monitor_status(&raw, measured.stamp).is_none());
    assert!(power::monitor_status(&raw[..raw.len() - 1], 0).is_none());
    let mut stamp = 0;
    for (case, expected) in [
        ("initial", 300_000),
        ("200W", 200_000),
        ("restored", 300_000),
    ] {
        let mut raw = read(&format!("policy-status-{case}.buf"));
        let status = groups.policy_status(&raw).unwrap();
        assert_eq!(status.confirmed_budget(expected, stamp), Some(expected));
        assert_eq!(status.confirmed_budget(expected, status.stamp), None);
        stamp = status.stamp;
        let b = 0x70 + usize::from(groups.tgp_slot()) * power::POLICY_STRIDE;
        if expected == 200_000 {
            raw[b + 0x24..b + 0x28].copy_from_slice(&300_000u32.to_le_bytes());
            let capped = groups.policy_status(&raw).unwrap();
            assert_eq!(capped.confirmed_budget(300_000, 0), Some(200_000));
            assert_eq!(capped.confirmed_budget(200_000, 0), None);
        }
        raw[b + 0x18] ^= 1;
        assert!(groups.policy_status(&raw).is_none());
        raw[b + 0x18] ^= 1;
        raw[b + 0x20] = 0xfd;
        assert!(groups.policy_status(&raw).is_none());
    }
    println!("{bus} stock 300/200/300 W policy and monitor copy-outs matched");
}

#[test]
#[ignore = "needs stock PG503 THERM channel requests, reads and byte-validity maps"]
fn replay_sxm2_stack_temperatures() {
    let data = fs::read(std::env::var_os("GV100_THERM_ORACLE").unwrap()).unwrap();
    let mut request = vec![0xee; power::THERM_BYTES];
    power::stack_request(&mut request).unwrap();
    let (records, rest) = data.as_chunks::<{ 4 + 4 * power::THERM_BYTES }>();
    assert_eq!(records.len(), 22);
    assert!(rest.is_empty());
    for record in records {
        let [stock, valid, reply, read] = record[4..].as_chunks::<{ power::THERM_BYTES }>().0
        else {
            panic!("truncated THERM capture");
        };
        assert!(valid.iter().all(|&b| b == 1));
        assert_eq!(stock.as_slice(), request);
        let words: Vec<_> = read
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, ok)| **ok == [1; 4])
            .map(|(i, _)| word(reply, 4 * i))
            .collect();
        assert_eq!(words.len(), 4);
        let hottest = u8::try_from(words.iter().max().unwrap() >> 8).unwrap();
        assert_eq!(power::stack_maximum(reply), Some(hottest));
    }
}

#[test]
#[ignore = "needs fresh command and retirement captures in GV100_RAIL_WIRE"]
fn replay_controller_and_voltage_sanity() {
    use nv_rs_core::gpu::pmu_fbq::STATUS_PRESET;
    let dir = PathBuf::from(std::env::var_os("GV100_RAIL_WIRE").unwrap());
    let ctrl = fs::read(dir.join("0d-0a.bin")).unwrap();
    assert_eq!(ctrl.len(), 80 * 48);
    let mut counts = [0; 2];
    for row in ctrl.as_chunks::<48>().0 {
        if row[16] != 3 || row[28] != 4 {
            continue;
        }
        let release = row[20] == 2;
        let mut encoded = rpc::controller(release);
        encoded[4] = STATUS_PRESET;
        assert_eq!(&encoded, &row[..32]);
        counts[usize::from(release)] += 1;
    }
    assert_eq!(counts, [24, 24]);
    let sanity = fs::read(dir.join("0e-05.bin")).unwrap();
    assert_eq!(sanity.len(), 24 * 232);
    for row in sanity.as_chunks::<232>().0 {
        let mut encoded = [0xee; rpc::CHANGE_BYTES];
        rpc::encode_sanity(word(row, 28), word(row, 32), &mut encoded).unwrap();
        encoded[4] = STATUS_PRESET;
        assert_eq!(&encoded, &row[..216]);
    }
    println!("24 holds, 24 releases and 24 sanity RPCs matched");
}

#[test]
#[ignore = "needs pairs of stock CLK_CHANGE and following PERF notifications"]
fn replay_observed_perf_clocks() {
    use nv_rs_core::gpu::gv100_p0_boost::khz_to_gpc_ndiv;
    use nv_rs_core::gpu::gv100_sxm2::transition::ObservedClocks;

    const SIZE: usize = 16 + rpc::NOTIFY_BYTES;
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    let inputs = lab.join("native-pmgr/oracle-inputs");
    for bus in ["0100", "0200", "0300", "0400"] {
        let rom = fs::read(lab.join(format!("{bus}.prom-prefix"))).unwrap();
        let bit = rom_bit::locate(&rom, 0).unwrap().offset;
        let (base, expansion) = match bus {
            "0100" | "0200" => (0xe400, 0x11c00),
            _ => (0xe600, 0x10e00),
        };
        let profile = Sxm2Profile::from_rom(&rom, bit, base, expansion, HbmCoeff(0x0001_4102))
            .expect("P0 PERF layout");
        let fixture = fs::read(inputs.join(format!("{bus}-perf-notify.buf"))).unwrap();
        assert_eq!(fixture.len(), 6 * SIZE);
        for row in fixture.as_chunks::<SIZE>().0 {
            // The first four words are the preceding CLK sample in domain-ID
            // order. The independent stock PERF record follows at byte 16.
            let ndiv = [4, 12, 8, 0].map(|at| khz_to_gpc_ndiv(word(row, at)));
            let obs = ObservedClocks::from_dividers(ndiv, HbmCoeff(0x0001_4102));
            let perf = &row[16..];
            let mut encoded = [0xee; rpc::NOTIFY_BYTES];
            profile.encode_perf(obs, &mut encoded).unwrap();
            assert_eq!(encoded[4], 0);
            encoded[4] = nv_rs_core::gpu::pmu_fbq::STATUS_PRESET;
            assert_eq!(encoded.as_slice(), perf, "{bus} complete posted PERF");
            assert_eq!(&perf[..4], &[3, 0x13, 0x0a, 0]);
            assert_eq!(
                [obs.gpc, obs.xbar, obs.memory, obs.sys, obs.nvd],
                [0, 1, 2, 3, 5].map(|i| word(perf, 0x14 + 12 * i)),
                "{bus}"
            );
        }
    }
    println!("24 complete posted PERF payloads matched");
}

fn load_epoch(status: &mut [u8], src: &mut &[u8], points: usize) -> (u32, u32) {
    let epoch = word(src, 0);
    assert!(!matches!(epoch, 0 | u32::MAX));
    status[0x108..0x10c].copy_from_slice(&src[..4]);
    let count = word(src, 4);
    *src = &src[8..];
    let (entries, _) = status[HEADER_BYTES..].as_chunks_mut::<ENTRY_STRIDE>();
    for entry in &mut entries[..points] {
        entry[12..20].copy_from_slice(&src[..8]);
        *src = &src[8..];
    }
    (epoch, count)
}

#[test]
#[ignore = "needs per-board stock PROM prefixes and UNIT_CLK SET/GET_STATUS captures"]
fn replay_sxm2_clock_program_ownership() {
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    let captures = lab.join("native-pmgr/oracle-inputs");
    for (bus, base, expansion) in [
        ("0100", 0xe400, 0x11c00),
        ("0200", 0xe400, 0x11c00),
        ("0300", 0xe600, 0x10e00),
        ("0400", 0xe600, 0x10e00),
    ] {
        let rom = fs::read(lab.join(format!("{bus}.prom-prefix"))).unwrap();
        let bit = rom_bit::locate(&rom, 0).unwrap().offset;
        let tables = ClkTables::parse(&rom, bit, base, expansion).expect("clock tables");
        let read = |name| fs::read(captures.join(format!("{bus}-{name}.buf"))).unwrap();
        let status = read("live-vf-points");
        let vf = ClkVfStatus::parse(&status).expect("captured VF status");
        let encode = |group: ClkGroup| {
            let mut out = vec![0; group.set_window().len];
            tables.encode_set(group, &mut out, None).unwrap();
            out
        };
        let points = encode(ClkGroup::VfPoint);
        let original = read("unit0d-class05");
        assert_eq!(points.len(), original.len());
        let mismatch = points.iter().zip(&original).position(|(a, b)| a != b);
        assert_eq!(mismatch, None, "{bus}: first different VF SET byte");

        let programs = encode(ClkGroup::Prog);
        let stock_programs = read("unit0d-class02");
        let first = compare_programs(&programs, &stock_programs);
        let second = compare_programs(&programs, &read("unit0d-class02-second"));
        println!("{bus} CLK_PROG data matched; differing padding bytes {first}/{second}");
        let window = ClkGroup::Prog.set_window();
        let mem = vf.mclk_point();
        let display = vf.disp_points();
        // The 1080 MHz slot on these ROMs belongs to DISP, not HBM.
        // Verify ownership using program spans rather than searching by MHz.
        for (program, slot, point) in [
            (3, 128, mem),
            (0, 129, display[0]),
            (1, 130, display[1]),
            (2, 131, display[2]),
        ] {
            let at = window.header + program * window.entry;
            let span = word(&programs, at + 16);
            assert_eq!(span, word(&stock_programs, at + 16), "{bus} prog {program}");
            assert_eq!(span, slot | (slot << 16));
            assert_eq!(word(&programs, at + 8) & 0xffff, point.freq_mhz);
        }
        let factory = HbmCoeff(0x0001_4102);
        assert_eq!(factory.ndiv(), STOCK_V100_NDIV);
        assert_eq!(mem.freq_mhz, factory.khz() / 1000);
        assert_eq!(display[1].freq_mhz, factory.with_ndiv(80).khz() / 1000);
        let fixed = [mem, display[0], display[1], display[2]];
        let stock_layout = tables.sxm2_hbm_layout(factory, 0).unwrap();
        assert_eq!(stock_layout.point_count(), 132);
        assert_eq!(stock_layout.mclk_slots(), 128..=128);
        assert_eq!(
            stock_layout.fixed_floor_uv(&fixed, factory, 718_750),
            Some(mem.volt_uv.max(display[0].volt_uv))
        );
        for (ndiv, khz) in [
            (70, 945_000),
            (74, 999_000),
            (78, 1_053_000),
            (80, 1_080_000),
            (82, 1_107_000),
        ] {
            let layout = tables.sxm2_hbm_layout(factory, ndiv).unwrap();
            assert_eq!(layout.point_count(), 133);
            assert_eq!(layout.mclk_slots(), 128..=129);
            assert_eq!(layout.target_khz(), khz);
            // A factory-only readback must never grant the extra memory row.
            assert_eq!(
                layout.fixed_floor_uv(&fixed, factory.with_ndiv(ndiv), 718_750),
                None
            );
        }
        println!("{bus}: stock MCLK {mem:?}, DISP {display:?}");
    }
}

#[test]
#[ignore = "needs stock 580.178.04 matched clock and voltage observations"]
fn replay_same_epoch_gpc_requirements() {
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    let captures = lab.join("native-pmgr/oracle-inputs");
    let mut total = 0;
    for bus in ["0100", "0300"] {
        let mut status = fs::read(captures.join(format!("{bus}-live-vf-points.buf"))).unwrap();
        let bytes = fs::read(captures.join(format!("{bus}-same-epoch-voltages.buf"))).unwrap();
        let mut src = bytes.as_slice();
        let mut cases = 0;
        while !src.is_empty() {
            // Only GPC was captured per epoch. Use that epoch's separately
            // recorded floor, never the MCLK voltage from another sample.
            let (epoch, count) = load_epoch(&mut status, &mut src, 128);
            let vf = ClkVfStatus::parse(&status).unwrap();
            for _ in 0..count {
                let (khz, floor, observed) = (word(src, 0), word(src, 4), word(src, 8));
                src = &src[12..];
                let gpc = vf.gpc_min_voltage_uv(khz.div_ceil(1000)).unwrap();
                assert_eq!(gpc.max(floor), observed, "{bus} epoch {epoch}: {khz} kHz");
                cases += 1;
            }
        }
        println!("{bus}: {cases} same-epoch voltage checks");
        total += cases;
    }
    assert_eq!(total, 350);
}

#[test]
#[ignore = "needs stock 580.178.04 matched fixed-domain and CLK_CHANGE observations"]
fn replay_sxm2_fixed_domain_floors() {
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    let captures = lab.join("native-pmgr/oracle-inputs");
    let boards = [
        ("0100", 0xe400, 0x11c00, 148),
        ("0300", 0xe600, 0x10e00, 164),
    ];
    for (bus, base, expansion, expected) in boards {
        let rom = fs::read(lab.join(format!("{bus}.prom-prefix"))).unwrap();
        let bit = rom_bit::locate(&rom, 0).unwrap().offset;
        let tables = ClkTables::parse(&rom, bit, base, expansion).unwrap();
        let factory = HbmCoeff(0x0001_4102);
        let layout = tables.sxm2_hbm_layout(factory, 0).unwrap();
        let profile = Sxm2Profile::from_rom(&rom, bit, base, expansion, factory)
            .unwrap_or_else(|| panic!("{bus}: unrecognised SXM2 P0"));
        assert_eq!(profile.minimum_ndiv(), [74, 74, 74, 18]);
        let mut status = fs::read(captures.join(format!("{bus}-live-vf-points.buf"))).unwrap();
        let bytes = fs::read(captures.join(format!("{bus}-regulation-epochs.bin"))).unwrap();
        let mut src = bytes.as_slice();
        let mut cases = 0;
        while !src.is_empty() {
            let (epoch, count) = load_epoch(&mut status, &mut src, layout.point_count());
            let vf = ClkVfStatus::parse(&status).unwrap();
            let [d0, d1, d2] = vf.disp_points();
            let fixed = [vf.mclk_point(), d0, d1, d2];
            for _ in 0..count {
                // [O] Request captured separately from the table, not a
                // voltage inferred from the frequency, nor a new PMU write.
                let target = word(src, 0);
                let descending = word(src, 4) != 0;
                let rpc = &src[8..8 + 0xd8];
                src = &src[8 + 0xd8..];
                assert_eq!(&rpc[1..3], &[0x0d, 0x0b]);
                let rail = word(rpc, 0xac);
                let observed = word(rpc, 0xb0);
                let actual = layout.fixed_floor_uv(&fixed, factory, rail);
                assert_eq!(actual, Some(observed), "{bus} epoch {epoch}");
                assert_eq!(layout.fixed_floor_uv(&fixed, factory, observed - 1), None);
                let view = Snapshot::checked(&status, epoch, epoch, rail, factory).unwrap();
                let plan = profile
                    .plan(&view, target)
                    .unwrap_or_else(|| panic!("{bus} epoch {epoch} target {target} rail {rail}"));
                assert_eq!(plan.generation, epoch);
                assert_eq!(plan.fixed_uv, observed);
                assert!(plan.required_uv <= rail);
                let records = plan.ordered_clocks(descending);
                let mut encoded = [0xee; rpc::CHANGE_BYTES];
                plan.encode_change(rail, descending, &mut encoded).unwrap();
                assert_eq!(encoded.as_slice(), rpc, "{bus} epoch {epoch} complete CLK");
                assert_eq!(word(rpc, 0x10), 4);
                for (i, expected) in records.into_iter().enumerate() {
                    let off = 0x14 + 12 * i;
                    assert_eq!(
                        (word(rpc, off), word(rpc, off + 4)),
                        expected,
                        "{bus} epoch {epoch} target {target}, record {i}"
                    );
                }
                cases += 1;
            }
        }
        println!("{bus}: {cases} four-domain plans and voltage floors matched");
        assert_eq!(cases, expected);
    }
}

#[test]
#[ignore = "needs V100-SXM2 stock VBIOS and VF capture for 03:00.0"]
fn replay_observed_100w_saturation() {
    let lab = PathBuf::from(std::env::var_os("GV100_POLICY_ORACLE").unwrap());
    let rom = fs::read(lab.join("0300.prom-prefix")).unwrap();
    let bit = rom_bit::locate(&rom, 0).unwrap().offset;
    let factory = HbmCoeff(0x0001_4102);
    let p = Sxm2Profile::from_rom(&rom, bit, 0xe600, 0x10e00, factory).unwrap();
    let mut status =
        fs::read(lab.join("native-pmgr/oracle-inputs/0300-live-vf-points.buf")).unwrap();
    let epoch = word(&status, 0x108);
    let view = Snapshot::checked(&status, epoch, epoch, 718_750, factory).unwrap();
    // [Replacement hardware] d086457: XBAR/NVD/SYS remained in P0 while
    // GPC hit 555 MHz. The observed 133247 mW mean is a single replay input,
    // not a sequence of new physical samples or an estimate of resulting watts.
    let applied = [184, 180, 188, 74];
    let mut gov = p.governor(applied).unwrap();
    let sample = MonitorSample {
        stamp: 1,
        measured_mw: 133_247,
        limit_mw: 100_000,
        applied,
        requested_ndiv: 172,
        perf_ceiling_khz: 1_530_000,
        temperature_c: 46,
    };
    let first = gov.tick(&view, sample).unwrap();
    println!("0300: actual GPC 555 MHz, first replayed plan {first:?}");
    assert_eq!(first.ndiv, [74, 74, 74, 66]);
    assert!(gov.tick(&view, sample).is_none());
    assert!(Snapshot::checked(&status, epoch, epoch + 1, 718_750, factory).is_none());
    let too_low = Snapshot::checked(&status, epoch, epoch, 500_000, factory).unwrap();
    let next = MonitorSample {
        stamp: 2,
        applied: first.ndiv,
        ..sample
    };
    assert!(gov.tick(&too_low, next).is_none());
    assert_eq!(gov.tick(&view, next).unwrap().ndiv, [74, 74, 74, 58]);
    status[HEADER_BYTES + 4..HEADER_BYTES + 12].fill(0);
    assert!(Snapshot::checked(&status, epoch, epoch, 718_750, factory).is_none());
}
