#![allow(dead_code)] // The production slot contains more state than these cases need.
use core::ffi::c_void;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::fifo::load::SCHEDULING_DISABLE;
use nv_rs_core::gpu::{hbm_clock::{self, *}, pmu_pmgr, registers::RegisterIo};
use crate as rm;
use crate as rmapi_node;

const NOTE_HBM_PFIFO_RESTORE_FAIL: u32 = 0x504d_001d;
unsafe fn nv_rs_os_busy_us(_: u32) {}
unsafe fn nv_rs_bringup_note(_: *mut c_void, _: u32, _: u32) {}
unsafe fn hbm_other_sched_held_mask(_: u32) -> u32 { 4 }

struct LockedGpuRegisters {
    gpu: MockGv100,
    pgraph: Result<u32, NvStatus>,
    disabled: u32,
    refuse: bool,
    attempts: usize,
}
impl LockedGpuRegisters {
    fn pci_token(&self) -> *mut c_void { core::ptr::null_mut() }
}
impl RegisterIo for LockedGpuRegisters {
    fn read32(&mut self, reg: u32) -> Result<u32, NvStatus> {
        if reg == nv_rs_core::gpu::ctxsw_dump::NV_PGRAPH_STATUS { return self.pgraph; }
        if reg == SCHEDULING_DISABLE { return Ok(self.disabled); }
        self.gpu.read32(reg)
    }
    fn write32(&mut self, reg: u32, value: u32) -> Result<(), NvStatus> {
        assert_eq!(reg, SCHEDULING_DISABLE, "scheduler-only recovery wrote another register");
        assert_eq!(value, 4, "released another owner's hold");
        self.attempts += 1;
        if !self.refuse { self.disabled = value; }
        Ok(())
    }
}

// Monotonic time for the production trial submission entry point in this fixture.
mod clock {
    pub struct LinuxClock;
    impl LinuxClock {
        pub fn monotonic_ns(&self) -> u64 { 1 }
    }
}

struct Gpus { live: Option<u32> }
impl Gpus {
    fn facts(&self, gpu_id: u32) -> Option<()> {
        (self.live == Some(gpu_id)).then_some(())
    }
}
pub struct Node {
    gpus: Gpus,
}
fn valid(node: *mut Node) -> bool {
    !node.is_null()
}

/* SLOTS */

#[test]
fn a_zero_pci_key_owns_a_slot_and_reclaims_it_on_removal() {
    assert!(reserve_hbm_instability_slot(0));
    signal_hbm_instability(0, HbmBackoffReason::EccDbe);
    assert_eq!(hbm_instability_epoch(0), 1);
    assert_eq!(hbm_instability_epoch(1), 0);
    for id in 1..HBM_INSTABILITY_SLOTS as u32 {
        assert!(reserve_hbm_instability_slot(id));
    }
    assert!(!reserve_hbm_instability_slot(HBM_INSTABILITY_SLOTS as u32));
    let mut node = Node { gpus: Gpus { live: Some(0) } };
    // SAFETY: the fixture owns the node and all test operations use one thread.
    unsafe { nv_rs_rmapi_hbm_slot_reclaim(&mut node, 0, false) };
    assert_eq!(hbm_instability_epoch(0), 1);
    assert!(!reserve_hbm_instability_slot(HBM_INSTABILITY_SLOTS as u32));

    set_hbm_clock_unknown(0, true);
    // SAFETY: the fixture owns the node and all test operations use one thread.
    unsafe { nv_rs_rmapi_hbm_slot_reclaim(&mut node, 0, false) };
    assert!(hbm_clock_unknown(0));
    assert_eq!(hbm_instability_epoch(0), 1);

    node.gpus.live = None;
    // SAFETY: the fixture owns the node and all test operations use one thread.
    unsafe { nv_rs_rmapi_hbm_slot_reclaim(&mut node, 0, false) };
    assert!(hbm_clock_unknown(0));
    assert_eq!(hbm_instability_epoch(0), 0);
    assert!(!reserve_hbm_instability_slot(HBM_INSTABILITY_SLOTS as u32));

    set_hbm_clock_unknown(0, false);
    // SAFETY: the fixture owns the node and all test operations use one thread.
    unsafe { nv_rs_rmapi_hbm_slot_reclaim(&mut node, 0, false) };
    assert_eq!(hbm_instability_epoch(0), 0);
    assert!(reserve_hbm_instability_slot(HBM_INSTABILITY_SLOTS as u32));
    assert!(!reserve_hbm_instability_slot(0));
    for id in 1..=HBM_INSTABILITY_SLOTS as u32 {
        reset_hbm_instability_slot(id, false);
    }
}

#[test]
fn a_missing_pci_token_does_not_get_a_slot() {
    assert!(!reserve_hbm_instability_slot(u32::MAX));
}

#[test]
fn a_pgraph_fault_is_not_a_busy_timeout() {
    let mut regs = LockedGpuRegisters { gpu: MockGv100::new(65), pgraph: Ok(1), disabled: 7, refuse: true, attempts: 0 };
    assert_eq!(drain_pg503(&mut regs), Some((false, 1)));
    for failure in [Ok(0xbad0_0001), Ok(u32::MAX), Err(NvStatus::INVALID_ARGUMENT)] {
        regs.pgraph = failure;
        assert_eq!(drain_pg503(&mut regs), None);
    }
    assert_eq!((regs.disabled, regs.attempts), (7, 0));
}

#[test]
fn permit_and_mailbox_follow_the_die_but_not_its_old_pci_slot() {
    use nv_rs_core::gpu::gv100_sxm2::trial::Lease;
    let (a, b) = (2000, 2001);
    let first = [1; 16];
    let mut second = first;
    second[15] = 2;
    assert!(reserve_hbm_instability_slot(a) && reserve_hbm_instability_slot(b));
    assert!(sxm2_boot(a, &[0; 16]).is_none());
    let boot = sxm2_boot(a, &first).unwrap();
    let rp = Sxm2Precharge::for_start(true).unwrap();
    Sxm2Memory::survey(&mut MockGv100::new(65), boot, &rp).unwrap();
    let lease = Lease::open(trial_slot(a).unwrap(), 1 << 16).unwrap();
    let next = (1 << 16) | (2 << 8) | 65;
    assert_eq!(nv_rs_sxm2_trial(a, next), 1);
    reset_hbm_instability_slot(a, false);
    reset_hbm_instability_slot(a, true); // NEXT is not a cancelled report.
    assert!(sxm2_boot(a, &second).is_none());
    assert!(sxm2_boot(b, &first).is_none());
    lease.close();
    reset_hbm_instability_slot(a, false);
    assert!(!has_hbm_instability_slot(a));
    assert!(trial_slot(a).is_none());
    assert!(reserve_hbm_instability_slot(a));
    assert!(!sxm2_boot(a, &second).unwrap().spent());
    let replacement = Lease::open(trial_slot(a).unwrap(), 2 << 16).unwrap();
    assert_eq!(nv_rs_sxm2_trial(a, next), 0);
    assert!(sxm2_boot(b, &first).unwrap().spent());
    assert!(Lease::open(trial_slot(b).unwrap(), 3 << 16).is_none());
    replacement.close();
    reset_hbm_instability_slot(a, false);
    reset_hbm_instability_slot(b, false);
}

#[test]
fn rollback_revokes_an_accepted_peer_step_even_after_the_report_retires() {
    use nv_rs_core::gpu::gv100_sxm2::trial::Lease;
    for (phase, expected) in [(2, 65), (3, 70), (4, 70)] {
        let (a, b) = (5000, 5001);
        assert!(reserve_hbm_instability_slot(a) && reserve_hbm_instability_slot(b));
        sxm2_boot(a, &[phase + 10; 16]).unwrap();
        sxm2_boot(b, &[phase + 20; 16]).unwrap();
        let mut first = Lease::open(trial_slot(a).unwrap(), 21 << 16).unwrap();
        let mut peer = Lease::open(trial_slot(b).unwrap(), 22 << 16).unwrap();
        let send = |gpu, op: u64| nv_rs_sxm2_trial(gpu, (nv_rs_sxm2_trial(gpu, 0) & !0xff00) | op << 8);
        assert_eq!(send(a, 2), 1);
        assert!(first.observe(65, 2) && first.applied(65, 70, 3));
        assert_eq!(send(a, 4), 1);
        assert!(first.observe(70, 4)); // DONE on A permits NEXT on B.
        assert_eq!(send(b, 2), 1);
        assert!(peer.observe(65, 5) && peer.advancing(65, 5));
        if phase != 2 { assert!(peer.applied(65, 70, 6)); }
        if phase == 4 { assert_eq!(send(b, 4), 1); }
        retain_trial_recovery(&first, 70);
        let revoked = peer.cancelled(expected, 7);
        first.close();
        let stale = peer.observe(expected, 8);
        peer.close();
        for gpu in [a, b] { reset_hbm_instability_slot(gpu, false); }
        assert!(revoked && !stale, "phase {phase} outlived peer rollback");
    }
}

#[test]
fn cancelled_report_follows_the_original_die_after_the_final_pci_join() {
    use nv_rs_core::gpu::gv100_sxm2::trial::Lease;
    let (a, b) = (4000, 4001);
    let original = [9; 16];
    let replacement = [10; 16];
    let mut node = Node { gpus: Gpus { live: Some(a) } };
    assert!(reserve_hbm_instability_slot(a) && reserve_hbm_instability_slot(b));
    let boot = sxm2_boot(a, &original).unwrap();
    let rp = Sxm2Precharge::for_start(true).unwrap();
    let mem = Sxm2Memory::survey(&mut MockGv100::new(65), boot, &rp).unwrap();
    let base = mem.factory().unwrap().0;
    let slot = trial_slot(a).unwrap();
    let trial = Lease::open(slot, 11 << 16).unwrap();
    let next = (11 << 16) | (2 << 8) | 65;
    assert_eq!(nv_rs_sxm2_trial(a, next), 1);
    trial.retain_recovery(70);
    let recovery = slot.status();
    // SAFETY: this fixture owns the node and runs the removal phases serially.
    let reclaim = |node: &mut Node| unsafe { nv_rs_rmapi_hbm_slot_reclaim(node, a, true) };
    reclaim(&mut node);
    assert!(has_hbm_instability_slot(a));
    node.gpus.live = None;
    assert!(sxm2_factory_guard(a, 0, base));
    reclaim(&mut node);
    assert!(sxm2_boot(a, &replacement).is_none());
    assert!(sxm2_factory_guard(a, base, 0));
    assert!(hold_sched_for_fault(a));
    reclaim(&mut node);
    assert!(clear_sched_fault_hold(a));
    assert!(sxm2_boot(b, &original).is_none());
    reset_hbm_instability_slot(a, false); // The earlier remove phase cannot detach this mailbox.
    assert!(has_hbm_instability_slot(a));
    reclaim(&mut node);
    assert!(!has_hbm_instability_slot(a));
    assert_eq!(slot.status(), recovery);
    assert!(slot.pending() && trial_slot(a).is_none());
    assert!(reserve_hbm_instability_slot(a));
    assert!(!sxm2_boot(a, &replacement).unwrap().spent());
    let peer = Lease::open(trial_slot(a).unwrap(), 12 << 16).unwrap();
    let request = (12 << 16) | (2 << 8) | 65;
    assert_eq!(nv_rs_sxm2_trial(a, request), 0);
    assert!(sxm2_boot(b, &original).unwrap().spent());
    assert_eq!(nv_rs_sxm2_trial(b, 0), recovery);
    assert_eq!(nv_rs_sxm2_trial(b, next), 0);
    assert_eq!(nv_rs_sxm2_trial(a, request), 0);
    // Only the original die's successor closes this after its own boot PERF.
    trial_slot(b).unwrap().close();
    // A later failure of PMGR LOAD need not strand the spent die either.
    reset_hbm_instability_slot(b, true);
    assert!(!has_hbm_instability_slot(b));
    assert_eq!(nv_rs_sxm2_trial(a, request), 1);
    peer.close();
    for gpu in [a, b] { reset_hbm_instability_slot(gpu, false); }
}

#[test]
fn only_a_verified_reset_of_the_checkpoint_die_retires_its_hbm_guards() {
    use nv_rs_core::gpu::gv100_sxm2::trial::Lease;
    static PUTS: AtomicU32 = AtomicU32::new(0);
    fn put() { PUTS.fetch_add(1, Ordering::Relaxed); }
    let (a, b) = (3000, 3001);
    let uuid = [7; 16];
    let mut other = uuid;
    other[15] = 8;
    let chip = nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100;
    assert!(reserve_gv100_recovery_payload_with_hooks(uuid, chip, 40, || true, put).0);
    assert!(reserve_hbm_instability_slot(a) && reserve_hbm_instability_slot(b));
    let boot = sxm2_boot(a, &uuid).unwrap();
    sxm2_boot(b, &other).unwrap();
    let mem = Sxm2Memory::survey(&mut MockGv100::new(65), boot, &Sxm2Precharge::for_start(true).unwrap()).unwrap();
    let base = mem.factory().unwrap().0;
    let trial = Lease::open(trial_slot(a).unwrap(), 9 << 16).unwrap();
    trial.retain_recovery(70);
    assert!(sxm2_factory_guard(a, 0, base));
    set_hbm_clock_unknown(a, true);
    set_hbm_sched_pause_mask(a, 7);
    set_hbm_sched_guard_mask(a, 0x1fff);
    with_sxm2_recovery(40, |_, slot| {
        *slot = Some(Sxm2Checkpoint { gpu: a, saved: mem.recovery(70, true).unwrap(), retire: retire_sxm2_guards });
    }).unwrap();
    let retire = |verified, id, generation| retire_waiting_after_late_uuid_if_verified_reset(
        verified, false, Some(id), chip, generation, put,
    );
    assert!(!retire(true, uuid, 41)); // Active owner.
    handoff_gv100_recovery_payload_at_removal_with_hooks(40, None, None, None, put);
    reset_hbm_instability_slot(a, false);
    reset_hbm_instability_slot(a, true);
    assert!(!retire(false, uuid, 41));
    assert!(!retire(true, other, 41));
    assert!(!retire(true, uuid, 40)); // A stale reset latch from the same probe.
    assert!(!retire_sxm2_guards(a, &other, base));
    assert!(!retire_sxm2_guards(a, &uuid, base ^ 1));
    assert!(hold_sched_for_fault(a));
    assert!(!retire(true, uuid, 41));
    assert!(clear_sched_fault_hold(a));
    assert!(fixture_waiting_gv100_recovery(uuid) && hbm_clock_unknown(a));
    assert!(sxm2_factory_guard(a, base, base));
    assert_eq!(hbm_sched_held_mask(a), 0x1fff);
    assert_eq!(PUTS.load(Ordering::Relaxed), 0);
    assert!(retire(true, uuid, 41));
    assert!(!retire(true, uuid, 41));
    assert_eq!(PUTS.load(Ordering::Relaxed), 1);
    assert!(!fixture_waiting_gv100_recovery(uuid) && !has_hbm_instability_slot(a));
    assert!(reserve_hbm_instability_slot(a));
    assert!(sxm2_boot(a, &uuid).unwrap().spent());
    assert!(sxm2_factory_guard(a, 0, 0) && !hbm_clock_unknown(a));
    assert_eq!(hbm_sched_held_mask(a), 0);
    assert!(trial_slot(a).unwrap().pending()); // Still owes boot PERF.
    trial_slot(a).unwrap().close();
    assert!(!sxm2_boot(b, &other).unwrap().spent());
    for gpu in [a, b] { reset_hbm_instability_slot(gpu, false); }
}

#[test]
fn cancelled_trial_owns_scheduler_until_a_verified_successor_clears_it() {
    use nv_rs_core::gpu::gv100_sxm2::trial::Lease;
    let (a, b) = (1000, 1001);
    assert!(reserve_hbm_instability_slot(a) && reserve_hbm_instability_slot(b));
    sxm2_boot(a, &[3; 16]).unwrap();
    sxm2_boot(b, &[4; 16]).unwrap();
    let mut trial = Lease::open(trial_slot(a).unwrap(), 1 << 16).unwrap();
    let peer = Lease::open(trial_slot(b).unwrap(), 2 << 16).unwrap();
    let next = |gpu| nv_rs_sxm2_trial(gpu, (nv_rs_sxm2_trial(gpu, 0) & !0xff00) | 2 << 8);
    assert_eq!(next(a), 1);
    assert!(trial.observe(65, 2) && trial.applied(65, 70, 3));
    assert_eq!(nv_rs_sxm2_trial(a, 1 << 16 | 6 << 8 | 70), 1);
    trial.retain_recovery(70);
    let mut regs = LockedGpuRegisters { gpu: MockGv100::new(65), pgraph: Ok(0), disabled: 7, refuse: true, attempts: 0 };
    let precharge = Sxm2Precharge::for_start(true).unwrap();
    let mem = Sxm2Memory::survey(&mut regs, &Sxm2Boot::new(), &precharge).unwrap();
    let base = mem.factory().unwrap();
    assert!(sxm2_factory_guard(a, 0, base.0));
    assert!(or_hbm_sched_pause_mask(a, 5) && or_hbm_sched_pause_mask(a, 2));
    set_hbm_sched_guard_mask(a, 0x1fff);
    assert!(release_scheduler(&mut regs, a, base).is_none());
    assert_eq!((regs.attempts, hbm_sched_held_mask(a)), (4, 3));
    let saved = mem.recovery(70, true).unwrap();
    reset_hbm_instability_slot(a, false);
    reset_hbm_instability_slot(a, true);
    assert_eq!(next(b), 0);
    let mut resumed = saved.resume(&mut regs, &Sxm2Precharge::for_start(true).unwrap()).unwrap();
    assert!(resumed.verified() && !resumed.restore_due() && !resumed.cleanup_due());
    resumed.retry_cleanup(&mut regs).unwrap();
    regs.refuse = false;
    assert!(hold_sched_for_fault(a));
    assert!(release_scheduler(&mut regs, a, base).is_none());
    assert!(clear_sched_fault_hold(a));
    regs.gpu.cfg[15] = 0;
    assert!(release_scheduler(&mut regs, a, base).is_none());
    assert_eq!(regs.attempts, 4);
    regs.gpu.cfg[15] = CFG_PLL_LOCK;
    release_scheduler(&mut regs, a, base).unwrap();
    assert_eq!((regs.disabled, hbm_sched_held_mask(a)), (4, 0));
    assert!(sxm2_factory_guard(a, 0, 0));
    assert_eq!(next(b), 0); // Successor still owes its boot PERF.
    trial_slot(a).unwrap().close();
    assert_eq!(next(b), 1);
    peer.close();
    assert!(!regs.gpu.read_forbidden);
    for gpu in [a, b] { reset_hbm_instability_slot(gpu, false); }
}
