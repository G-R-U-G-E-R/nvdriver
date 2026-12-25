//! Opt-in holder of SXM2 clocks, one per runtime thread. The communication
//! buffers and the PROM stay alive until the synchronous hold returns.

use super::*;
use crate::rmapi_node as rm;
use nv_rs_core::gpu::{
    gv100_adc_fuses, gv100_p0_boost as clk,
    gv100_sxm2::{
        owner::{self, Boot},
        rpc::{self, Board},
        transition::{ObservedClocks, Readback},
        Sxm2Profile,
    },
    hbm_clock::{self, HbmCoeff},
    pmu_clk_groups::ClkTables,
};

pub(super) struct Live {
    pub(super) surface: pmu_bar2::SurfaceClaim,
    gpu: u32,
    profile: Sxm2Profile,
    epoch: u32,
    memory: HbmCoeff,
    hbm: hbm_clock::Sxm2Memory,
    request: hbm_clock::HbmNdivSnapshot,
    returning: bool,
    report: FactoryReport,
    rail_uv: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FactoryReport {
    Clear,
    Pending,
    Unconfirmed,
}

fn requested_limit(gpu: u32) -> u32 {
    match rm::gpu_power_limit_mw(gpu) {
        0 => 300_000,
        mw => mw,
    }
}

fn compatible() -> bool {
    // SAFETY: getters only read the driver's resident parameter storage.
    let conflict = unsafe {
        nv_rs_v100_pmu_volt()
            || nv_rs_v100_p0_volt_uv() != 0
            || nv_rs_v100_pmu_power()
            || nv_rs_idle_pstate()
    };
    !conflict
}

impl Board for PmuIo<'_, '_> {
    fn owns_clocks(&self) -> bool {
        let Some(live) = field!(self, rail_live).as_ref() else {
            return false;
        };
        compatible()
            && !live.returning
            && live.report == FactoryReport::Clear
            && !live.hbm.cleanup_due()
            && rm::hbm_instability_epoch(live.gpu) == live.epoch
            && !rm::hbm_clock_unknown(live.gpu)
    }

    fn read_board(&mut self, t: &mut pmu_fbq::Transport) -> Option<Readback> {
        self.owns_clocks().then_some(())?;
        let rail_uv = owner::logic_uv(t, self)?;
        let live = field!(self, rail_live).as_ref()?;
        if rail_uv != live.rail_uv {
            return None;
        }
        let (ndiv, memory, temperature_c) = live.profile.checked_registers(self.registers, rail_uv)?;
        if memory != live.memory {
            return None;
        }
        let (lock, _) = rm::gpu_locked_gpc_clocks(live.gpu);
        let limit_mw = requested_limit(live.gpu);
        let request = effective_v100_p0_gpc_ndiv(self.registers.pci_token(), None);
        Some(Readback {
            ndiv,
            memory,
            temperature_c,
            rail_uv,
            generation: owner::generation(self)?,
            limit_mw,
            perf_ceiling_khz: t.sxm2_ceiling_khz()?,
            requested_ndiv: lock.clamp_active_ndiv(request).min(clk::AUTO_OPEN_LOOP_MAX_GPC_NDIV),
        })
    }

    fn raise_memory(&mut self, generation: u32) -> Option<rpc::MemoryBoot> {
        self.owns_clocks().then_some(())?;
        change_memory(self, Some(generation))?;
        let live = field!(self, rail_live).as_ref()?;
        if live.memory == live.hbm.factory()? && !live.hbm.restore_due() && live.hbm.verified() {
            self.parts.notes.note(0x5050_6035, 1);
            Some(rpc::MemoryBoot::BusyAtFactory)
        } else {
            Some(rpc::MemoryBoot::Raised)
        }
    }

    fn wait_for_clocks(&mut self) {
        // SAFETY: bounded delay in the register-locked runtime worker.
        unsafe { nv_rs_os_busy_us(500) };
    }
}

/// A generation is supplied only by the boot-time sanity check. Neither
/// a runtime sysfs change nor recovery can request another promotion.
#[inline(never)]
fn change_memory(io: &mut PmuIo<'_, '_>, generation: Option<u32>) -> Option<()> {
    let pci = io.registers.pci_token();
    let gpu = field!(io, rail_live).as_ref()?.gpu;
    // SD-131: all four qualified PG503 boards have 13 runlist owners,
    // not 16. Never discover a mask from a partial pause readback.
    let mask = hbm_runlist_mask(io.parts.records)?;
    if mask != 0x1fff {
        io.parts.notes.note(0x5050_6036, mask);
        return None;
    }
    let activity = rm::gpu_activity_epoch(gpu);
    if !rpc::ready(field!(io, transport), io) {
        return None;
    }
    // SAFETY: nonblocking admission under the register lock. The guard
    // drops after all scheduler state has been restored or retained.
    let Some(_guard) = (unsafe { rm::RmapiNodeLockGuard::try_acquire() }) else {
        if generation.is_some() {
            io.parts.notes.note(0x5050_6039, 0x10);
        }
        return generation.map(|_| ());
    };
    let (_, paused) = pause_hbm_pfifo_sched(io.registers, gpu, mask);
    let result = if !paused {
        io.parts.notes.note(0x5050_6037, mask);
        None
    } else if generation.is_some_and(|epoch| owner::generation(io) != Some(epoch)) {
        // Finish BAR2 traffic before measuring the strict GR/FB idle window.
        // The exclusive transport cannot publish another VF request here.
        None
    } else if let (false, status, fault) = drain_hbm_work(io.registers, 500)? {
        io.parts.notes.note(0x5050_6038, status);
        (generation.is_some() && !fault).then_some(())
    } else if rpc::ready(field!(io, transport), io) {
        program_memory(io, generation.is_some(), activity)
    } else {
        None
    };
    let live = field!(io, rail_live).as_ref()?;
    let verified = live.hbm.verified();
    rm::set_hbm_clock_unknown(gpu, !verified);
    if verified {
        restore_hbm_pfifo_sched(io.registers, pci, gpu, 4);
    }
    if rm::hbm_sched_held_mask(gpu) != 0 {
        return None;
    }
    result
}

#[inline(never)]
fn program_memory(io: &mut PmuIo<'_, '_>, raise: bool, activity: u32) -> Option<()> {
    use hbm_clock::HbmWritePhase;
    let live = field!(io, rail_live).as_mut()?;
    let base = live.hbm.factory()?;
    let target = if raise { base.with_ndiv(live.request.ndiv) } else { base };
    let gpu = live.gpu;
    let request = live.request;
    let epoch = live.epoch;
    if raise && !rm::sxm2_factory_guard(gpu, 0, base.0) {
        return None;
    }
    let changed = if !raise && !live.hbm.restore_due() && live.hbm.cleanup_due() {
        // The factory clock is already verified. Only finish the interrupted
        // counter release; do not program the PLL a second time.
        live.hbm.retry_cleanup(io.registers)
    } else {
        live.hbm.change(
            io.registers,
            target,
            |regs, phase| {
                let fresh = phase == HbmWritePhase::Rollback
                    || (rm::hbm_instability_epoch(gpu) == epoch
                        && effective_v100_hbm_ndiv(regs.pci_token()) == request
                        && clk::read_control_temperature(regs).is_some_and(|c| c < 70));
                fresh && rm::gpu_activity_epoch(gpu) == activity
            },
            // SAFETY: bounded PLL polling with the node and register locks held.
            |us| unsafe { nv_rs_os_busy_us(us) },
        )
    };
    if changed.is_some() {
        live.memory = target;
    }
    if live.hbm.cleanup_due() {
        live.returning = true;
        return None;
    }
    if !live.hbm.restore_due() && !rm::sxm2_factory_guard(gpu, base.0, 0) {
        return None;
    }
    if raise && changed.is_none() && live.hbm.busy_before_raise() {
        io.parts.notes.note(0x5050_6039, u32::from(live.hbm.busy_mask()));
        return Some(());
    }
    changed?;
    if !raise {
        live.report = FactoryReport::Pending;
    }
    io.parts.notes.note(0x5050_6033, target.khz());
    if raise && effective_v100_hbm_ndiv(io.registers.pci_token()) != request {
        return None;
    }
    Some(())
}

/// A pre-publication read failure can defer reporting. Never replay a
/// possibly posted PERF command. A new FBQ starts with its own boot report.
#[inline(never)]
fn report_factory(io: &mut PmuIo<'_, '_>) -> Option<()> {
    let live = field!(io, rail_live).as_ref()?;
    if live.report != FactoryReport::Pending || !compatible() || !live.hbm.verified()
        || live.hbm.restore_due() || live.hbm.cleanup_due() || live.memory != live.hbm.factory()?
        || rm::hbm_clock_unknown(live.gpu) || rm::hbm_sched_held_mask(live.gpu) != 0
    {
        return None;
    }
    let profile = live.profile;
    let rail = live.rail_uv;
    let t = field!(io, transport);
    let generation = owner::generation(io)?;
    if !rpc::ready(t, io) || owner::logic_uv(t, io)? != rail {
        return None;
    }
    let clocks = profile.factory_report(io.registers, rail)?;
    if owner::generation(io)? != generation || profile.factory_report(io.registers, rail)? != clocks {
        return None;
    }
    let buf = field!(io, volt_rpc_buf).first_chunk_mut()?;
    field!(io, rail_live).as_mut()?.report = FactoryReport::Unconfirmed;
    profile.notify_perf(t, io, clocks, buf).then_some(())?;
    let live = field!(io, rail_live).as_mut()?;
    live.report = FactoryReport::Clear;
    live.returning = false;
    // Keep the original epoch. Reporting never reauthorizes boost after a fault.
    Some(())
}

/// Keep pending returns across busy ticks, including a report still owed
/// after the hardware restore and slot release have both completed.
#[inline(never)]
fn watch_memory(io: &mut PmuIo<'_, '_>, force: bool) -> Option<()> {
    let live = field!(io, rail_live).as_mut()?;
    if live.report != FactoryReport::Clear {
        return report_factory(io);
    }
    if !live.hbm.restore_due() && !live.hbm.cleanup_due() {
        return Some(());
    }
    if !live.returning {
        let reason = if force {
            0x100
        } else if rm::hbm_instability_epoch(live.gpu) != live.epoch {
            0x1000
        } else if !hbm_clock::all_fbpa_ecc_clean(io.registers) {
            0x2000
        } else if !clk::read_control_temperature(io.registers).is_some_and(|c| c < 70) {
            0x4000
        } else if effective_v100_hbm_ndiv(io.registers.pci_token()).ndiv != live.request.ndiv {
            0x8000
        } else {
            return Some(());
        };
        live.returning = true;
        io.parts.notes.note(0x5050_6034, reason);
    }
    change_memory(io, None)?;
    publish_ecc_snapshot(io.registers);
    report_factory(io)
}

/// Resume only under the UUID-qualified reservation, at the same RM slot,
/// before any new clock owner is armed. The new PMU receives its own initial
/// PERF notification through Boot::start, not a replay of the old queue.
#[inline(never)]
fn recover_hardware(io: &mut PmuIo<'_, '_>, gpu: u32) -> Option<()> {
    let Some((saved_gpu, saved)) = io.registers.sxm2_recovery(|slot| *slot)? else {
        return Some(());
    };
    let base = saved.factory();
    if saved_gpu != gpu || !rm::sxm2_factory_guard(gpu, base.0, base.0)
        || hbm_runlist_mask(io.parts.records)? != 0x1fff || !rpc::ready(field!(io, transport), io)
    {
        return None;
    }
    // SAFETY: same nonblocking RM admission and register lock as change_memory.
    let _guard = unsafe { rm::RmapiNodeLockGuard::try_acquire() }?;
    let activity = rm::gpu_activity_epoch(gpu);
    let (_, paused) = pause_hbm_pfifo_sched(io.registers, gpu, 0x1fff);
    if !paused || !drain_hbm_work(io.registers, 500)?.0 || !rpc::ready(field!(io, transport), io) {
        return None;
    }
    let mut hbm = saved.resume(io.registers)?;
    let result = if hbm.restore_due() {
        hbm.change(io.registers, base, |_, _| rm::gpu_activity_epoch(gpu) == activity,
            // SAFETY: bounded polling under both locks.
            |us| unsafe { nv_rs_os_busy_us(us) })
    } else {
        hbm.retry_cleanup(io.registers)
    };
    // Update the checkpoint even when a write was only partly acknowledged.
    let next = saved.refresh(&hbm)?;
    io.registers.sxm2_recovery(|slot| *slot = Some((gpu, next)))?;
    result?;
    if hbm.restore_due() || hbm.cleanup_due() || !hbm.verified() {
        return None;
    }
    rm::set_hbm_clock_unknown(gpu, false);
    let pci = io.registers.pci_token();
    restore_hbm_pfifo_sched(io.registers, pci, gpu, 4);
    if rm::hbm_sched_held_mask(gpu) != 0 || !rm::sxm2_factory_guard(gpu, base.0, 0) {
        return None;
    }
    io.registers.sxm2_recovery(|slot| *slot = None)
}

fn initial_clocks(t: &mut pmu_fbq::Transport, io: &mut PmuIo<'_, '_>) -> Option<ObservedClocks> {
    let rail = owner::logic_uv(t, io)?;
    let live = field!(io, rail_live).as_ref()?;
    if rail != live.rail_uv {
        return None;
    }
    let (ndiv, memory, _) = live.profile.checked_registers(io.registers, rail)?;
    (memory == live.memory && ndiv == [74; 4]).then(|| ObservedClocks::from_dividers(ndiv, memory))
}

#[inline(never)]
fn prepare<'a>(
    io: &mut PmuIo<'_, '_>,
    cap: &'a PmuVbios,
    vb: &'a gv100_pmu_tables::Vbios<'a>,
    clocks: &'a ClkTables<'a>,
) -> Option<Boot<'a>> {
    let rom = cap.bytes();
    let token = rom_bit::find_bit_token(rom, cap.bit, rom_bit::BitTokenId::BiosData).ok()??;
    let bios = rom_bit::parse_bit_bios_data(rom, &token).ok()?;
    let pci = io.registers.read32(0x0008_8000).ok()?;
    let groups = gv100_pmu_tables::Sxm2Groups::checked(vb)?;
    if !matches!(
        (pci, bios.bios_version, bios.oem_version, groups.tgp_slot()),
        (0x1db5_10de, 0x8800_8000, 1, 4) | (0x1db1_10de, 0x8800_1300, 2, 16)
    ) {
        return None;
    }
    // SAFETY: the register guard pins the current GPU and its PCI token.
    let gpu = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    if gpu == u32::MAX || !rm::reserve_hbm_instability_slot(gpu)
        || !io.registers.reserve_gv100_recovery_slot()
        || io.registers.retained_gv100_p0().is_some()
        || io.registers.retained_gv100_pmu_volt().is_some()
    {
        return None;
    }
    recover_hardware(io, gpu)?;
    if rm::hbm_clock_unknown(gpu) || rm::hbm_sched_held_mask(gpu) != 0
        || requested_limit(gpu) != 300_000
        || !rm::sxm2_factory_guard(gpu, 0, 0)
    {
        return None;
    }
    let boot = rm::sxm2_boot(gpu)?;
    let spent = boot.spent();
    let hbm = hbm_clock::Sxm2Memory::survey(io.registers, boot)?;
    let memory = hbm.factory()?;
    let request = effective_v100_hbm_ndiv(io.registers.pci_token());
    let profile = Sxm2Profile::from_rom_with_hbm(
        rom, cap.bit, cap.base, cap.expansion, memory, if spent { 0 } else { request.ndiv },
    )?;
    let adc = gv100_adc_fuses::read_adc_calibration(io.registers).ok()?;
    let baseline = clk::snapshot_gv100_p0_baseline(io.registers)?;
    let rail_uv = clk::vid_pwm_to_rail_uv(baseline.vid_pwm0, baseline.vid_pwm1)?;
    let (boot, observed, _) = profile.checked_registers(io.registers, rail_uv)?;
    if observed != memory || boot != [74; 4] || adc.cal_rev != 1 {
        return None;
    }
    let (backing, mapping) = (*field!(io, buffer))?;
    let logger = field!(io, space).logger_init(&backing, &mapping)?;
    if *field!(io, buffer_va) != Some(nv_rs_core::le::idx::u64(&logger, 20)) {
        return None;
    }
    *field!(io, rail_live) = Some(Live {
        surface: field!(io, space).claim_surface()?,
        gpu,
        profile,
        epoch: rm::hbm_instability_epoch(gpu),
        memory,
        hbm,
        request,
        returning: false,
        report: FactoryReport::Clear,
        rail_uv,
    });
    Some(Boot {
        profile,
        clocks,
        groups,
        calibration: adc.entries.map(|v| (v.adc_id, v.offset, v.gain)),
        logger,
    })
}

#[inline(never)]
fn step(io: &mut PmuIo<'_, '_>, rail: &mut owner::Owner<'_>) -> Option<()> {
    let target = requested_limit(field!(io, rail_live).as_ref()?.gpu);
    let (limit, sample) = rail.tick(field!(io, transport), io, field!(io, volt_rpc_buf), target)?;
    publish(io, limit, sample.mw)
}

#[inline(never)]
fn publish(io: &mut PmuIo<'_, '_>, limit: u32, measured_mw: u32) -> Option<()> {
    let live = field!(io, rail_live).as_ref()?;
    let util = pmu_pmgr::sample_hw_idle_utilization(io.registers);
    publish_ecc_snapshot(io.registers);
    // SAFETY: only the current GPU's verified monitor and policy copy-outs
    // are published. No callback or staging reference escapes to RMAPI.
    unsafe {
        nv_rs_rmapi_update_power_telemetry(live.gpu, 0, 0, 0, limit);
        rm::update_live_telemetry(
            io.registers.pci_token(),
            live.memory.khz(),
            util,
            Some(measured_mw),
            Some(live.rail_uv),
            false, // Parked worker: never wait for the RM ioctl's node lock.
        );
    }
    Some(())
}

#[inline(never)]
pub(super) fn run(
    io: &mut PmuIo<'_, '_>,
    hold: &mut impl FnMut(&mut PmuIo<'_, '_>, &mut dyn FnMut(&mut LockedGpuRegisters)),
) -> bool {
    let mut result = run_checked(io, hold);
    if field!(io, rail_live).is_some() && watch_memory(io, true).is_none() {
        result = None;
        io.parts.notes.note(0x5050_60ff, 3);
        if field!(io, rail_live).as_ref().is_some_and(|s| s.hbm.cleanup_due()) {
            // The retained factory guard also fences a subsequent probe.
            io.parts.notes.note(0x5050_60fa, 4);
        }
        if let Some(live) = field!(io, rail_live).as_ref()
            && live.hbm.restore_due()
        {
            rm::set_hbm_clock_unknown(live.gpu, true);
            io.parts.notes.note(0x5050_60fb, live.memory.0);
        }
        if let Some(live) = field!(io, rail_live).as_ref() {
            if live.hbm.restore_due() || live.hbm.cleanup_due() {
                let saved = live.hbm.recovery(live.request.ndiv);
                if saved.and_then(|state| io.registers.sxm2_recovery(|slot| {
                    *slot = Some((live.gpu, state));
                })).is_none() {
                    io.parts.notes.note(0x5050_60fa, 5);
                    return false;
                }
            }
            if live.report != FactoryReport::Clear {
                io.parts.notes.note(0x5050_60fa, 6);
            }
        }
    }
    *field!(io, rail_live) = None;
    io.registers.release_clean_gv100_recovery_slot();
    result.is_some()
}

#[inline(never)]
fn run_checked(
    io: &mut PmuIo<'_, '_>,
    hold: &mut impl FnMut(&mut PmuIo<'_, '_>, &mut dyn FnMut(&mut LockedGpuRegisters)),
) -> Option<()> {
    if !compatible()
        || io.registers.retained_gv100_p0().is_some()
        || io.registers.retained_gv100_pmu_volt().is_some()
        || field!(io, rail_live).is_some()
    {
        return None;
    }
    publish_vbios_limits_and_vf(io)?;
    let cap = field!(io, pmu_vbios).take()?;
    let vb = gv100_pmu_tables::Vbios::new(cap.bytes(), cap.bit, cap.base, cap.expansion)?;
    let clocks = ClkTables::parse(cap.bytes(), cap.bit, cap.base, cap.expansion)?;
    let mut prepared = prepare(io, &cap, &vb, &clocks);
    let boot = prepared.as_mut()?;
    let size = owner::WORK_BYTES + owner::MIRROR_BYTES;
    let scratch = Storage::zeroed(size)?;
    // SAFETY: exclusive zeroed allocation of exactly size bytes. Owner is
    // dropped before scratch, and the synchronous hold never retains a slice.
    let bytes = unsafe { core::slice::from_raw_parts_mut(scratch.pointer.cast::<u8>().as_ptr(), size) };
    let (work, mirror) = bytes.split_at_mut(owner::WORK_BYTES);
    let mut started = boot.start(field!(io, transport), io, work, mirror, initial_clocks);
    let rail = started.as_mut()?;
    // SAFETY: process context on the runtime thread. Wait one monitor period.
    unsafe { nv_rs_os_sleep_us(100_000) };
    let (limit, initial) = rail.arm(field!(io, transport), io, field!(io, volt_rpc_buf))?;
    // RM clients can query the GPU before the first periodic tick.
    publish(io, limit, initial.mw)?;
    let parts: *mut Parts<'_> = io.parts;
    let mut active = true;
    hold(io, &mut |regs| {
        // SAFETY: the runtime calls these hooks serially while the parent
        // PmuIo is suspended, with no overlapping Parts reference in use.
        let parts = unsafe { &mut *parts };
        let mut pio = PmuIo { registers: regs, parts };
        let memory_ok = watch_memory(&mut pio, !active).is_some();
        if !active {
            return;
        }
        if !memory_ok && field!(pio, rail_live).as_ref().is_some_and(|s| s.returning) {
            return;
        }
        if !memory_ok || step(&mut pio, rail).is_none() {
            active = false;
            let (stage, before) = rail.failure_evidence();
            let after = field!(pio, transport).sxm2_ceiling_khz().unwrap_or(0);
            pio.parts.notes.note(0x5050_60fc, stage);
            pio.parts.notes.note(0x5050_60fd, before);
            pio.parts.notes.note(0x5050_60fe, after);
            pio.parts.notes.note(0x5050_60ff, 1);
        }
    });
    if !active || rail.finish(field!(io, transport), io, field!(io, volt_rpc_buf)).is_none() {
        io.parts.notes.note(0x5050_60ff, 2);
    }
    Some(())
}
