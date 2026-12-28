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
        trial::Lease,
        Sxm2Profile, HBM_ADMISSION_C,
    },
    hbm_clock::{self, HbmCoeff},
    pmu_clk_groups::ClkTables,
};

pub(super) struct Live {
    pub(super) surface: pmu_bar2::SurfaceClaim,
    pub(super) energy: nv_rs_core::gpu::thermal_power::EnergyAccumulator,
    gpu: u32,
    profile: Sxm2Profile,
    epoch: u32,
    memory: HbmCoeff,
    hbm: hbm_clock::Sxm2Memory,
    request: hbm_clock::HbmNdivSnapshot,
    nonce: u64,
    trial: Option<Lease<'static>>,
    recovery_target: u8,
    contact_lost: bool,
    retired: bool,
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

// stock divergence SD-271: no slot spinlock over sleeping PCI accesses.
// A raise takes this mutex after RM admission. A cancellation takes it
// only to publish recovery, releasing it before trying RM or rolling back.
struct TrialGate;

impl TrialGate {
    fn acquire() -> Self {
        // SAFETY: runtime worker in process context; no slot lock held.
        unsafe { nv_rs_sxm2_trial_lock() };
        Self
    }

    fn cancel(trial: &Lease<'_>, current: u8) {
        let _gate = Self::acquire();
        rm::retain_trial_recovery(trial, current);
    }
}

impl Drop for TrialGate {
    fn drop(&mut self) {
        // SAFETY: paired with acquire on this worker, including early exits.
        unsafe { nv_rs_sxm2_trial_unlock() };
    }
}

impl Live {
    fn scheduler_due(&self) -> bool {
        rm::hbm_sched_non_fault_held_mask(self.gpu) != 0
    }

    fn recovery_due(&self) -> bool {
        self.hbm.restore_due() || self.hbm.cleanup_due() || self.scheduler_due()
    }

    fn trial_recovered(&self) -> bool {
        !self.recovery_due() && self.report == FactoryReport::Clear && self.hbm.verified()
            && Some(self.memory) == self.hbm.factory() && !rm::hbm_clock_unknown(self.gpu)
    }

    /// Cancel without making the next GPU eligible while this worker still
    /// owes a factory return, counter release, scheduler clear or PERF report.
    fn cancel_trial(&mut self) {
        if let Some(trial) = self.trial.take() {
            if self.trial_recovered() {
                trial.close();
            } else {
                TrialGate::cancel(&trial, self.memory.ndiv());
            }
        }
    }

    fn release_trial(&self) -> Option<()> {
        if self.trial.is_none() && self.nonce != 0 && self.trial_recovered() {
            rm::trial_slot(self.gpu)?.close();
        }
        Some(())
    }
}

pub(super) fn ready_for_clients(io: &mut PmuIo<'_, '_>) -> bool {
    field!(io, rail_live).as_ref().is_some_and(|live| {
        live.hbm.verified() && !live.hbm.cleanup_due() && !live.contact_lost
            && !live.returning && live.report == FactoryReport::Clear
            && !rm::hbm_clock_unknown(live.gpu) && rm::hbm_sched_held_mask(live.gpu) == 0
    }) && io.registers.retained_gv100_hbm().is_none()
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
            || nv_rs_v100_power_balance()
            || nv_rs_idle_pstate()
    };
    !conflict
}

impl Board for PmuIo<'_, '_> {
    fn boot_perf_retired(&mut self) -> Option<()> {
        let live = field!(self, rail_live).as_ref()?;
        if live.nonce == 0 {
            let slot = rm::trial_slot(live.gpu)?;
            if slot.pending() {
                if !slot.awaiting_recovery() || !live.trial_recovered() || rm::sched_fault_held(live.gpu)
                    || !rm::sxm2_factory_guard(live.gpu, 0, 0) {
                    return None;
                }
                slot.close();
            }
        }
        Some(())
    }

    fn memory_budget(&mut self, request: u32, mw: u32, celsius: Option<u8>) -> (u32, bool) {
        let Some(live) = field!(self, rail_live).as_mut() else { return (0, false) };
        rm::set_live_hbm_celsius(live.gpu, celsius);
        let now = crate::clock::LinuxClock.monotonic_ns();
        rm::add_live_energy_mj(live.gpu, live.energy.record(now, Some(mw)));
        let policy = field!(self, memory_power_limit);
        let effective = policy.tick(request, Some(mw), celsius);
        (effective, policy.permits_memory_raise(celsius))
    }

    fn owns_clocks(&self) -> bool {
        let Some(live) = field!(self, rail_live).as_ref() else {
            return false;
        };
        compatible()
            && !live.contact_lost
            && !live.scheduler_due()
            && !rm::sched_fault_held(live.gpu)
            && live.report == FactoryReport::Clear
            && live.hbm.verified()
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
        // Keep this vote stable across the transition's independent reads.
        let ceiling = if live.returning { live.profile.minimum_ndiv()[3] } else { clk::AUTO_OPEN_LOOP_MAX_GPC_NDIV };
        Some(Readback {
            ndiv,
            memory,
            temperature_c,
            rail_uv,
            generation: owner::generation(self)?,
            limit_mw,
            perf_ceiling_khz: t.sxm2_ceiling_khz()?,
            requested_ndiv: lock.clamp_active_ndiv(request).min(ceiling),
        })
    }

    fn trial_requested(&mut self) -> bool {
        let Some(live) = field!(self, rail_live).as_mut() else { return false };
        let Some(trial) = live.trial.as_mut() else { return false };
        let current = live.memory.ndiv();
        let now = crate::clock::LinuxClock.monotonic_ns();
        trial.observe(current, now) && trial.advancing(current, now)
    }

    fn trial_applied(&mut self, previous: u8, current: u8) {
        if let Some(live) = field!(self, rail_live).as_mut()
            && let Some(trial) = live.trial.as_mut()
            && !trial.applied(previous,current,crate::clock::LinuxClock.monotonic_ns()) {
            TrialGate::cancel(trial, current);
        }
    }

    fn raise_memory(&mut self, transport: &mut pmu_fbq::Transport, generation: u32, target: HbmCoeff) -> Option<rpc::MemoryBoot> {
        self.owns_clocks().then_some(())?;
        let before = field!(self, rail_live).as_ref()?.memory;
        change_memory(self, transport, Some((generation,target)))?;
        let live = field!(self, rail_live).as_ref()?;
        if live.memory == before && live.hbm.verified() {
            self.parts.notes.note(0x5050_6035, 1);
            Some(rpc::MemoryBoot::Busy)
        } else {
            Some(rpc::MemoryBoot::Raised)
        }
    }

    fn wait_for_clocks(&mut self) {
        // SAFETY: bounded delay in the register-locked runtime worker.
        unsafe { nv_rs_os_busy_us(500) };
    }
}

/// Only the exclusive owner supplies a generation after voltage sanity.
#[inline(never)]
fn change_memory(io: &mut PmuIo<'_, '_>, transport: &mut pmu_fbq::Transport, promotion: Option<(u32,HbmCoeff)>) -> Option<()> {
    let pci = io.registers.pci_token();
    let live = field!(io, rail_live).as_ref()?;
    let gpu = live.gpu;
    let tuning = live.profile.memory_layout().tuning();
    let generation = promotion.map(|p| p.0);
    let activity = rm::gpu_activity_epoch(gpu);
    if live.contact_lost || !rpc::ready(transport, io) {
        field!(io, rail_live).as_mut()?.contact_lost = true;
        return None;
    }
    // SAFETY: nonblocking admission under the register lock. The guard
    // drops after all scheduler state has been restored or retained.
    let Some(guard) = (unsafe { rm::RmapiNodeLockGuard::try_acquire() }) else {
        if generation.is_some() {
            io.parts.notes.note(0x5050_6039, 0x10);
        }
        return generation.map(|_| ());
    };
    if tuning && (live.retired && promotion.is_some() || !guard.trial_idle(gpu, live.retired)) {
        return generation.map(|_| ());
    }
    // Reserve before even the first scheduler write. A pause can survive
    // a refused raise, or a successful factory PLL restore.
    let base = live.hbm.factory()?;
    if rm::sched_fault_held(gpu) { return None; }
    if let Some((_, target)) = promotion {
        let expected = if live.hbm.restore_due() { base.0 } else { 0 };
        if tuning != live.trial.is_some() || live.scheduler_due() || live.returning
            || !rm::sxm2_factory_guard(gpu, expected, base.0) {
            return None;
        }
        // Until programming begins the last applied step is the only
        // elevated value a successor may encounter after a failed pause.
        if !live.hbm.restore_due() {
            field!(io, rail_live).as_mut()?.recovery_target = target.ndiv();
        }
    } else if !rm::sxm2_factory_guard(gpu, base.0, base.0) {
        return None;
    }
    let result = if !pause_pg503(io, gpu) {
        io.parts.notes.note(0x5050_6037, 0x1fff);
        None
    } else if generation.is_some_and(|epoch| owner::generation(io) != Some(epoch)) {
        // Finish BAR2 traffic before measuring the strict GR/FB idle window.
        // The exclusive transport cannot publish another VF request here.
        None
    } else if let (false, status) = drain_pg503(io.registers).or_else(|| {
        // SD-192: a failed PGRAPH read (including PRI) retains the pause
        // and prevents even a subsequent cleanup write by this worker.
        field!(io, rail_live).as_mut()?.contact_lost = true;
        None
    })? {
        io.parts.notes.note(0x5050_6038, status);
        generation.is_some().then_some(())
    } else if rpc::ready(transport, io) {
        program_memory(io, promotion.map(|p| p.1), activity)
    } else {
        field!(io, rail_live).as_mut()?.contact_lost = true;
        return None;
    };
    let live = field!(io, rail_live).as_ref()?;
    let verified = live.hbm.verified();
    rm::set_hbm_clock_unknown(gpu, !verified);
    if verified && !rm::sched_fault_held(gpu) {
        restore_hbm_pfifo_sched(io.registers, pci, gpu, 4);
    }
    if !live.recovery_due() && !rm::sxm2_factory_guard(gpu, base.0, 0) {
        return None;
    }
    if rm::hbm_sched_held_mask(gpu) != 0 || !verified {
        return None;
    }
    result
}

#[inline(never)]
fn program_memory(io: &mut PmuIo<'_, '_>, promotion: Option<HbmCoeff>, activity: u32) -> Option<()> {
    use hbm_clock::HbmWritePhase;
    let live = field!(io, rail_live).as_mut()?;
    let base = live.hbm.factory()?;
    let raise = promotion.is_some();
    let target = promotion.unwrap_or(base);
    if raise { live.recovery_target = target.ndiv(); }
    let previous = live.memory.ndiv();
    let trial = live.trial.as_ref();
    let gpu = live.gpu;
    let request = live.request;
    let epoch = live.epoch;
    let changed = if !raise && !live.hbm.restore_due() && live.hbm.cleanup_due() {
        // The factory clock is already verified. Only finish the interrupted
        // counter release; do not program the PLL a second time.
        live.hbm.retry_cleanup(io.registers)
    } else {
        // Hold through the pre-write lease check and the guarded change.
        // The rollback path never needs peer approval or this mutex.
        let _gate = (raise && trial.is_some()).then(TrialGate::acquire);
        live.hbm.change(
            io.registers,
            target,
            |regs, phase| {
                let fresh = phase == HbmWritePhase::Rollback
                    || (rm::hbm_instability_epoch(gpu) == epoch
                        && trial.is_none_or(|lease| lease.advancing(previous, crate::clock::LinuxClock.monotonic_ns()))
                        && effective_v100_hbm_ndiv(regs.pci_token()) == request
                        && clk::read_control_temperature(regs).is_some_and(|c| c < HBM_ADMISSION_C));
                fresh && rm::gpu_activity_epoch(gpu) == activity
            },
            // SAFETY: bounded PLL polling with the node and register locks held.
            |us| unsafe { nv_rs_os_busy_us(us) },
        )
    };
    if changed.is_some() {
        live.memory = target;
    } else if raise && previous != base.ndiv() && !live.hbm.restore_due() && live.hbm.verified() {
        // A failed step returned directly to factory. The last PERF still
        // names the previous trial, so a report remains due even without a PLL write.
        live.memory = base;
        live.report = FactoryReport::Pending;
    } else if live.hbm.verified() && live.hbm.restore_due() && live.memory != base {
        live.recovery_target = previous;
    }
    if live.hbm.cleanup_due() {
        live.returning = true;
        return None;
    }
    if raise && changed.is_none() && live.hbm.busy_before_raise() {
        if let Some(trial) = trial { TrialGate::cancel(trial, previous); }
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
    live.release_trial()?;
    // Keep the original epoch. Reporting never reauthorizes boost after a fault.
    Some(())
}

/// Keep pending returns across busy ticks, including a report still owed
/// after the hardware restore and slot release have both completed.
#[inline(never)]
fn watch_memory(io: &mut PmuIo<'_, '_>, force: bool) -> Option<()> {
    let live = field!(io, rail_live).as_mut()?;
    let cancelled = live.trial.as_ref().is_some_and(|trial| {
        force || trial.cancelled(live.memory.ndiv(), crate::clock::LinuxClock.monotonic_ns())
            || effective_v100_hbm_ndiv(io.registers.pci_token()) != live.request
    });
    if cancelled { live.cancel_trial(); }
    if live.contact_lost { return None; }
    if live.scheduler_due() && !live.hbm.restore_due() && !live.hbm.cleanup_due() {
        let gpu = live.gpu;
        let base = live.hbm.factory()?;
        if !live.hbm.verified() || live.memory != base || rm::hbm_clock_unknown(gpu)
            || rm::sched_fault_held(gpu) || !rm::sxm2_factory_guard(gpu, base.0, base.0)
            || !rpc::ready(field!(io, transport), io) {
            return None;
        }
        // SAFETY: trylock under the register guard, held through the last
        // scheduler readback. This path never writes a coefficient.
        let _admission = unsafe { rm::RmapiNodeLockGuard::try_acquire() }?;
        release_scheduler(io.registers, gpu, base)?;
    }
    let live = field!(io, rail_live).as_mut()?;
    if live.report != FactoryReport::Clear && !live.hbm.cleanup_due() {
        return report_factory(io);
    }
    if !live.hbm.restore_due() && !live.hbm.cleanup_due() {
        return live.release_trial();
    }
    if !live.returning {
        let reason = if force {
            0x100
        } else if cancelled {
            0x200
        } else if rm::hbm_instability_epoch(live.gpu) != live.epoch {
            0x1000
        } else if !hbm_clock::all_fbpa_ecc_clean(io.registers) {
            0x2000
        } else if !clk::read_control_temperature(io.registers).is_some_and(|c| c < HBM_ADMISSION_C) {
            0x4000
        } else if effective_v100_hbm_ndiv(io.registers.pci_token()).ndiv != live.request.ndiv {
            0x8000
        } else {
            return Some(());
        };
        live.returning = true;
        live.cancel_trial();
        io.parts.notes.note(0x5050_6034, reason);
    }
    change_memory(io, field!(io, transport), None)?;
    publish_ecc(io)?;
    report_factory(io)
}

fn drain_pg503(regs: &mut LockedGpuRegisters) -> Option<(bool, u32)> {
    let (quiet, status, fault) = drain_hbm_work(regs, 500, |regs| {
        pmu_pmgr::reset_hw_idle_counters(regs);
    })?;
    (!fault).then_some((quiet, status))
}

/// Called under RM admission only after positive factory readback.
fn release_scheduler(regs: &mut LockedGpuRegisters, gpu: u32, base: HbmCoeff) -> Option<()> {
    if rm::sched_fault_held(gpu)
        || hbm_clock::survey_gv100_hbm_checked_with_mask(regs).ok()? != (base, u16::MAX) {
        return None;
    }
    let pci = regs.pci_token();
    restore_hbm_pfifo_sched(regs, pci, gpu, 4);
    (rm::hbm_sched_held_mask(gpu) == 0 && rm::sxm2_factory_guard(gpu, base.0, 0)).then_some(())
}

/// SD-192: use the upstream device-table pause. The two measured PG503
/// layouts also require exactly 13 scheduling owners and exact readback.
fn pause_pg503(io: &mut PmuIo<'_, '_>, gpu: u32) -> bool {
    let pause = pause_hbm_pfifo_sched(io.registers, gpu);
    pause.paused && pause.runlists == Some(0x1fff) && pause.readback == Some(0x1fff)
}

/// Resume only under the UUID-qualified reservation, at the same RM slot,
/// before any new clock owner is armed. The new PMU receives its own initial
/// PERF notification through Boot::start, not a replay of the old queue.
#[inline(never)]
fn recover_hardware(io: &mut PmuIo<'_, '_>, gpu: u32, device: u16) -> Option<hbm_clock::Sxm2Precharge> {
    let Some(checkpoint) = io.registers.sxm2_recovery(|_, slot| *slot)? else {
        if rm::hbm_clock_unknown(gpu) || rm::hbm_sched_held_mask(gpu) != 0
            || !rm::sxm2_factory_guard(gpu, 0, 0) || !rpc::ready(field!(io, transport), io) {
            return None;
        }
        return hbm_clock::Sxm2Precharge::for_start(runtime_hbm_precharge(io, device, true));
    };
    let saved = checkpoint.saved;
    let base = saved.factory();
    if checkpoint.gpu != gpu || !rm::sxm2_factory_guard(gpu, base.0, base.0)
        || !rpc::ready(field!(io, transport), io)
    {
        return None;
    }
    // SAFETY: same nonblocking RM admission and register lock as change_memory.
    let guard = unsafe { rm::RmapiNodeLockGuard::try_acquire() }?;
    if saved.was_trial() && !guard.trial_idle(gpu, true) {
        return None;
    }
    let activity = rm::gpu_activity_epoch(gpu);
    if rm::sched_fault_held(gpu) { return None; }
    // SD-193: never start a sequencer script over an unresolved clock or
    // scheduler hold. Without a verified timing leave the checkpoint intact.
    let precharge = hbm_clock::Sxm2Precharge::for_start(runtime_hbm_precharge(io, device, false))?;
    let mut hbm = saved.resume(io.registers, &precharge)?;
    if (hbm.restore_due() || hbm.cleanup_due())
        && (!pause_pg503(io, gpu) || !drain_pg503(io.registers)?.0 || !rpc::ready(field!(io, transport), io)) {
        return None;
    }
    let result = if hbm.restore_due() {
        hbm.change(io.registers, base, |_, _| rm::gpu_activity_epoch(gpu) == activity,
            // SAFETY: bounded polling under both locks.
            |us| unsafe { nv_rs_os_busy_us(us) })
    } else {
        hbm.retry_cleanup(io.registers)
    };
    // Update the checkpoint even when a write was only partly acknowledged.
    let next = saved.refresh(&hbm)?;
    io.registers.sxm2_recovery(|_, slot| {
        *slot = Some(crate::gpu::Sxm2Checkpoint { saved: next, ..checkpoint });
    })?;
    result?;
    if hbm.restore_due() || hbm.cleanup_due() || !hbm.verified() {
        return None;
    }
    rm::set_hbm_clock_unknown(gpu, false);
    release_scheduler(io.registers, gpu, base)?;
    io.registers.sxm2_recovery(|_, slot| *slot = None)?;
    // Keep an abandoned trial pending until the successor's own boot PERF
    // retirement, even if this was only a scheduler cleanup.
    Some(precharge)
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
    if gpu == u32::MAX || io.registers.retained_gv100_hbm().is_some()
        || !io.registers.reserve_gv100_recovery_slot()
        || !rm::reserve_hbm_instability_slot(gpu)
        || io.registers.retained_gv100_p0().is_some()
        || io.registers.retained_gv100_pmu_volt().is_some()
    {
        return None;
    }
    // Drop the retention lock before binding this verified die under the
    // HBM slot lock. An unresolved former occupant blocks a new binding.
    let uuid = io.registers.sxm2_recovery(|uuid, _| *uuid)?;
    let boot = rm::sxm2_boot(gpu, &uuid)?;
    let precharge = recover_hardware(io, gpu, (pci >> 16) as u16)?;
    if rm::hbm_clock_unknown(gpu) || rm::hbm_sched_held_mask(gpu) != 0
        || requested_limit(gpu) != 300_000
        || !rm::sxm2_factory_guard(gpu, 0, 0)
    {
        return None;
    }
    let spent = boot.spent();
    let mut hbm = hbm_clock::Sxm2Memory::survey(io.registers, boot, &precharge)?;
    let memory = hbm.factory()?;
    let request = effective_v100_hbm_ndiv(io.registers.pci_token());
    // SAFETY: pinned PCI device; the exact BDF selector is read-only.
    let nonce = if spent { 0 } else { unsafe { nv_rs_sxm2_trial_nonce(io.registers.pci_token()) } };
    let target = if nonce != 0 {
        if request.ndiv != 0 || request.map_entry.is_some() { return None; }
        // SD-271: reserve the whole GV100 trial range. The TGP slot is a
        // power-policy index, not a memory bin. Trials still start at factory.
        hbm_clock::MAX_SAFE_NDIV
    } else if spent { 0 } else { request.ndiv };
    let mut profile = Sxm2Profile::from_rom_with_hbm(
        rom, cap.bit, cap.base, cap.expansion, memory, target,
    )?;
    if nonce != 0 {
        profile = profile.enable_hbm_trials()?;
        hbm.begin_trials(profile.memory_layout())?;
    }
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
        energy: Default::default(),
        gpu,
        profile,
        epoch: rm::hbm_instability_epoch(gpu),
        memory,
        hbm,
        request,
        nonce,
        trial: None,
        recovery_target: target,
        contact_lost: false,
        retired: false,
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
fn publish_ecc(io: &mut PmuIo<'_, '_>) -> Option<()> {
    let live = field!(io, rail_live).as_ref()?;
    let history = field!(io, hbm_ecc);
    // SAFETY: the owner seeds this field before arm, the first point that
    // can change memory. Only the current runtime worker accesses it.
    let history = unsafe { history.assume_init_mut() };
    report_hbm_ecc_backoff(io.registers, history, live.gpu, live.memory.ndiv());
    Some(())
}

#[inline(never)]
fn publish(io: &mut PmuIo<'_, '_>, limit: u32, measured_mw: u32) -> Option<()> {
    let util = pmu_pmgr::peek_hw_idle_counters(io.registers).map(|s| pmu_pmgr::HwUtil {
        gpu_pct: s.gpu_pct,
        mem_pct: s.mem_pct,
        video: pmu_pmgr::peek_video_idle_counters(io.registers),
    });
    pmu_pmgr::reset_hw_idle_counters(io.registers);
    publish_ecc(io)?;
    let live = field!(io, rail_live).as_ref()?;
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
    hold: &mut impl FnMut(&mut PmuIo<'_, '_>, &mut dyn FnMut(&mut LockedGpuRegisters)) -> bool,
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
            if live.recovery_due() {
                let saved = live.hbm.recovery(live.recovery_target, live.profile.memory_layout().tuning());
                if saved.and_then(|state| io.registers.sxm2_recovery(|_, slot| {
                    *slot = Some(crate::gpu::Sxm2Checkpoint {
                        gpu: live.gpu,
                        saved: state,
                        retire: rm::retire_sxm2_guards,
                    });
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
    hold: &mut impl FnMut(&mut PmuIo<'_, '_>, &mut dyn FnMut(&mut LockedGpuRegisters)) -> bool,
) -> Option<()> {
    if !compatible()
        || io.registers.retained_gv100_p0().is_some()
        || io.registers.retained_gv100_pmu_volt().is_some()
        || field!(io, rail_live).is_some()
    {
        return None;
    }
    publish_vbios_limits_and_vf(io)?;
    // A fan session needs its own THERM groups, shutdown route and ROM.
    // Admit only passive boards; never steal a live fan's transport.
    if pmu_fan_session_open(io) != Err(NoFanSession::Passive) {
        return None;
    }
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
    let history = init_hbm_ecc(field!(io, hbm_ecc));
    poll_and_publish_ecc(io.registers, history, true);
    rm::reset_live_energy_mj(field!(io, rail_live).as_ref()?.gpu);
    let (limit, initial) = rail.arm(field!(io, transport), io, field!(io, volt_rpc_buf))?;
    poll_and_publish_ecc(io.registers, history, true);
    // RM clients can query the GPU before the first periodic tick.
    publish(io, limit, initial.mw)?;
    let live = field!(io, rail_live).as_mut()?;
    if live.nonce != 0 {
        live.trial = Some(Lease::open(rm::trial_slot(live.gpu)?, live.nonce)?);
    }
    let parts: *mut Parts<'_> = io.parts;
    let mut active = true;
    let retired = hold(io, &mut |regs| {
        // SAFETY: the runtime calls these hooks serially while the parent
        // PmuIo is suspended, with no overlapping Parts reference in use.
        let parts = unsafe { &mut *parts };
        let mut pio = PmuIo { registers: regs, parts };
        if let Some(live) = field!(pio, rail_live).as_ref() && !live.contact_lost {
            runtime_take_messages(&mut pio, live.gpu);
            if !field!(pio, transport).sxm2_available() {
                if let Some(live) = field!(pio, rail_live).as_mut() { live.contact_lost = true; }
            }
        }
        let memory_ok = watch_memory(&mut pio, !active).is_some();
        if !active {
            return;
        }
        // A healthy, verified elevated clock can be waiting solely for idle
        // or RM admission. Keep cooling it while waiting. The lease is already
        // cancelled, so neither another raise nor a COMMIT can be submitted.
        let cooling = !memory_ok && field!(pio, rail_live).as_ref().is_some_and(|s| s.returning && !s.contact_lost);
        if cooling && !pio.owns_clocks() {
            return;
        }
        if (!memory_ok && !cooling) || step(&mut pio, rail).is_none() {
            active = false;
            if let Some(live) = field!(pio, rail_live).as_mut() { live.cancel_trial(); }
            let (stage, before) = rail.failure_evidence();
            let after = field!(pio, transport).sxm2_ceiling_khz().unwrap_or(0);
            pio.parts.notes.note(0x5050_60fc, stage);
            pio.parts.notes.note(0x5050_60fd, before);
            pio.parts.notes.note(0x5050_60fe, after);
            pio.parts.notes.note(0x5050_60ff, 1);
        }
    });
    let live = field!(io, rail_live).as_mut()?;
    live.retired = retired;
    live.cancel_trial();
    if !retired && live.profile.memory_layout().tuning() {
        live.contact_lost = true;
        return None;
    }
    if !active || rail.finish(field!(io, transport), io, field!(io, volt_rpc_buf)).is_none() {
        io.parts.notes.note(0x5050_60ff, 2);
    }
    Some(())
}
