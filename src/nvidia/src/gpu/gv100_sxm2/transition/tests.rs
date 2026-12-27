extern crate std;

use super::*;
use crate::gpu::pmu_clk_groups::tests::sxm2_profile_rom;
use crate::gpu::pmu_clk_vf_status::{tests::fixture, ENTRY_STRIDE, HEADER_BYTES, MIN_READ_BYTES};
use crate::le::idx;
use std::vec::Vec;

const BOOT: [u16; 4] = [74; 4];
const HIGH: [u16; 4] = [184, 180, 188, 74];
const MEMORY: HbmCoeff = HbmCoeff(0x0001_4102);

#[test]
fn four_clocks_require_the_whole_memory_and_rail_observation() {
    use crate::gpu::{hbm_clock as h, registers::RegisterIo};
    use nv_rs_abi::NvStatus;
    use std::collections::BTreeMap;

    struct Registers(BTreeMap<u32, u32>);
    impl RegisterIo for Registers {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.0.get(&offset).copied().ok_or(NvStatus(0x40))
        }

        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            panic!("readback attempted a hardware write")
        }
    }
    let profile = Sxm2Profile::from_rom(&sxm2_profile_rom(), 0, u32::MAX, 0, MEMORY).unwrap();
    let mut regs = Registers(BTreeMap::from([
        (boost::PMC_BOOT_0, boost::BOOT0_GV100),
        (boost::VID0_PWM_0, 0xa0),
        (boost::VID0_PWM_1, 0x43),
        (boost::LDIV_0, 0),
        (boost::LDIV_1, 0),
        (boost::THERM_TEMP_C, 46),
        (h::PTOP_SCAL_NUM_FBPAS, 16),
        (h::FUSE_OPT_FBIO, 0),
    ]));
    let bases = [
        boost::NAFLL_XBAR,
        boost::NAFLL_NVD,
        boost::NAFLL_SYS,
        boost::NAFLL_GPC,
    ];
    for (base, n) in bases.into_iter().zip(HIGH) {
        regs.0.insert(base, boost::NAFLL_LOCKED_MASK);
        regs.0
            .insert(base + boost::NAFLL_OFF_SW_FREQ_REQ, u32::from(n) << 4 | 4);
    }
    let mut counters = Vec::new();
    for i in 0..16 {
        regs.0
            .insert(h::FBPA_CFG_BASE + i * h::FBPA_STRIDE, h::CFG_PLL_LOCK);
        regs.0
            .insert(h::FBPA_COEFF_BASE + i * h::FBPA_STRIDE, MEMORY.0);
        for s in 0..2 {
            let base = h::FBPA_ECC_BASE + i * h::FBPA_ECC_STRIDE + s * 4;
            regs.0.insert(base + h::FBPA_ECC_STATUS_OFF, 0);
            for off in [h::FBPA_ECC_SEC_COUNT_OFF, h::FBPA_ECC_DED_COUNT_OFF] {
                regs.0.insert(base + off, 0);
                counters.push(base + off);
            }
        }
    }
    let sample = |regs: &mut Registers| profile.checked_registers(regs, 718_750);
    assert_eq!(sample(&mut regs), Some((HIGH, MEMORY, 46)));
    assert!(profile.checked_registers(&mut regs, 725_000).is_none());
    for addr in counters {
        regs.0.remove(&addr);
        assert!(sample(&mut regs).is_none());
        regs.0.insert(addr, 1);
        assert!(sample(&mut regs).is_none());
        assert_eq!(
            profile.factory_report(&mut regs, 718_750),
            Some(ObservedClocks::from_dividers(HIGH, MEMORY))
        );
        regs.0.insert(addr, 0);
    }
    for addr in bases {
        regs.0.insert(addr, 0);
        assert!(sample(&mut regs).is_none());
        assert!(profile.factory_report(&mut regs, 718_750).is_none());
        regs.0.insert(addr, boost::NAFLL_LOCKED_MASK);
    }
    for temp in [70, boost::TEMP_WARM_ENTER_C, 82] {
        regs.0.insert(boost::THERM_TEMP_C, temp);
        assert_eq!(sample(&mut regs), Some((HIGH, MEMORY, temp)));
        assert!(profile.factory_report(&mut regs, 718_750).is_some());
    }
    regs.0.insert(boost::THERM_TEMP_C, 0);
    assert!(sample(&mut regs).is_none());
    assert!(profile.factory_report(&mut regs, 718_750).is_none());
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Injection {
    None,
    Refusal,
    RefuseHold,
    RefuseSanity,
    UncertainHold,
    UncertainSanity,
    LostAfterChange,
    UncertainChange,
    UncertainRelease,
    StaleHold,
    StaleRead,
    DriftRail,
    WrongHbm,
    Partial(usize),
    FailRollback,
    Late,
    Notification,
    DriftAfterNotify,
    VoteDuringChange(u32),
    VoteAfterNotify(u32),
}

struct Model {
    live: Readback,
    injection: Injection,
    held: bool,
    validated: bool,
    lost: bool,
    changes: Vec<([u16; 4], bool)>,
    releases: usize,
    waits: usize,
    notifications: Vec<ObservedClocks>,
}

impl ClockLink for Model {
    fn ready(&mut self) -> bool {
        !self.lost
    }

    fn read(&mut self) -> Option<Readback> {
        assert!(!self.lost);
        Some(self.live)
    }

    fn validate(&mut self, plan: &ClockPlan) -> Reply {
        assert!(self.held && !self.lost && !self.validated);
        assert!(plan.required_uv <= self.live.rail_uv);
        match self.injection {
            Injection::RefuseSanity => return Reply::Refused,
            Injection::UncertainSanity => return Reply::Uncertain,
            _ => self.validated = true,
        }
        Reply::Confirmed
    }

    fn hold(&mut self) -> Reply {
        assert!(!self.held && !self.lost);
        match self.injection {
            Injection::RefuseHold => return Reply::Refused,
            Injection::UncertainHold => return Reply::Uncertain,
            _ => {}
        }
        self.held = true;
        if self.injection == Injection::StaleHold {
            self.live.perf_ceiling_khz = 405_000;
        }
        Reply::Confirmed
    }

    fn change(&mut self, plan: &ClockPlan, descending: bool) -> Reply {
        assert!(self.held && self.validated && !self.lost);
        self.changes.push((plan.ndiv, descending));
        if self.changes.len() == 2 {
            assert!(descending);
            if self.injection == Injection::FailRollback {
                return Reply::Refused;
            }
            self.live.ndiv = plan.ndiv;
            return Reply::Confirmed;
        }
        let from = self.live.ndiv;
        self.live.ndiv = plan.ndiv;
        match self.injection {
            Injection::Partial(i) => self.live.ndiv[i] = from[i],
            Injection::FailRollback => self.live.ndiv[0] = from[0],
            Injection::LostAfterChange => self.lost = true,
            Injection::UncertainChange => return Reply::Uncertain,
            Injection::Refusal => {
                self.live.ndiv = from;
                return Reply::Refused;
            }
            Injection::StaleRead => self.live.generation += 1,
            Injection::VoteDuringChange(khz) => self.live.perf_ceiling_khz = khz,
            Injection::DriftRail => self.live.rail_uv += 6250,
            Injection::WrongHbm => self.live.memory = MEMORY.with_ndiv(82),
            Injection::Late => self.live.ndiv = from,
            _ => {}
        }
        Reply::Confirmed
    }

    fn release(&mut self) -> Reply {
        assert!(self.held && !self.lost);
        self.releases += 1;
        if self.injection == Injection::UncertainRelease {
            return Reply::Uncertain;
        }
        self.held = false;
        self.validated = false;
        Reply::Confirmed
    }

    fn wait_for_readback(&mut self) {
        assert!(!self.held && !self.lost);
        self.waits += 1;
        if self.injection == Injection::Late && self.waits == 2 {
            self.live.ndiv = self.changes[0].0;
        }
    }

    fn notify(&mut self, verified: ObservedClocks) -> Reply {
        assert!(!self.held && !self.lost);
        assert_eq!(self.live.reported_clocks(), verified);
        self.notifications.push(verified);
        if self.injection == Injection::Notification {
            return Reply::Uncertain;
        }
        if self.injection == Injection::DriftAfterNotify {
            self.live.ndiv[3] += 1;
        }
        if let Injection::VoteAfterNotify(khz) = self.injection {
            self.live.perf_ceiling_khz = khz;
        }
        Reply::Confirmed
    }
}

fn status() -> Vec<u8> {
    let mut bytes = fixture((877, 650_000), MIN_READ_BYTES);
    idx::put_u32(&mut bytes, 0x108, 12);
    for row in bytes[HEADER_BYTES..].as_chunks_mut::<ENTRY_STRIDE>().0 {
        idx::put_u64(row, 4, 1);
    }
    bytes
}

fn setup(
    bytes: &[u8],
    applied: [u16; 4],
    injection: Injection,
) -> (Session<Model>, Snapshot<'_>, MonitorSample) {
    let profile = Sxm2Profile::from_rom(&sxm2_profile_rom(), 0, u32::MAX, 0, MEMORY).unwrap();
    let view = Snapshot::checked(bytes, 12, 12, 850_000, MEMORY).unwrap();
    let sample = MonitorSample {
        stamp: 1,
        measured_mw: 133_247,
        limit_mw: if applied == HIGH { 100_000 } else { 300_000 },
        applied,
        requested_ndiv: 172,
        perf_ceiling_khz: 1_530_000,
        temperature_c: 46,
    };
    let link = Model {
        live: Readback {
            ndiv: applied,
            generation: view.generation,
            rail_uv: view.rail_uv,
            memory: MEMORY,
            limit_mw: sample.limit_mw,
            perf_ceiling_khz: sample.perf_ceiling_khz,
            requested_ndiv: sample.requested_ndiv,
            temperature_c: sample.temperature_c,
        },
        injection,
        held: false,
        validated: false,
        lost: false,
        changes: Vec::new(),
        releases: 0,
        waits: 0,
        notifications: Vec::new(),
    };
    (Session::new(profile, link).unwrap(), view, sample)
}

#[test]
fn sxm2_warm_readback_reduces_the_clock_without_fencing_the_session() {
    let bytes = status();
    let (mut owner, view, mut sample) = setup(&bytes, [96; 4], Injection::None);
    sample.temperature_c = boost::TEMP_WARM_ENTER_C;
    owner.link.live.temperature_c = sample.temperature_c;
    let Outcome::Applied(plan) = owner.tick(&view, sample).unwrap() else {
        panic!("a verified warm sample must lower the ceiling");
    };
    assert_eq!(plan.ndiv, BOOT);
    assert_eq!(owner.confirmed(), Some(BOOT));
    sample.stamp += 1;
    sample.applied = BOOT;
    assert_eq!(owner.tick(&view, sample), Ok(Outcome::Unchanged));
}

#[test]
fn sxm2_rebound_does_not_repeat_a_two_step_power_cycle() {
    let bytes = status();
    // The 04:00.0 trace contained 34 and 36, but not 35. Exercise both
    // possible sides of that unknown boundary, and one tick of sensor lag.
    for first_over in [35, 36] {
        for lag in [false, true] {
            let (owner, view, mut s) = setup(&bytes, [74, 74, 74, 36], Injection::None);
            let mut governor = owner.state.governor;
            s.limit_mw = 100_000;
            let mut previous = 36;
            let mut changes = 0;
            let mut above = 0;
            let mut sum = 0;
            for stamp in 1..=120 {
                let applied = s.applied[GPC];
                let sensed = if lag { previous } else { applied };
                previous = applied;
                s.stamp = stamp;
                s.measured_mw = if sensed >= first_over {
                    101_371
                } else {
                    74_664
                };
                let next = governor.tick(&view, s).unwrap().ndiv;
                if s.measured_mw > s.limit_mw {
                    above += 1;
                    assert!(next[GPC] < applied, "never defer a downstep");
                }
                changes += usize::from(next != s.applied);
                sum += u32::from(next[GPC]);
                s.applied = next;
            }
            std::println!(
                "boundary={first_over} lag={lag} changes={changes} over={above} sum_ndiv={sum}"
            );
            assert!(
                above <= 12 && changes <= 32,
                "changes={changes} over={above}"
            );
            assert!(sum >= 120 * u32::from(first_over - 2), "stuck too low");
            // A new power budget must not inherit the previous probe delay.
            s.stamp += 1;
            s.limit_mw = 300_000;
            s.measured_mw = 90_000;
            assert_eq!(
                governor.tick(&view, s).unwrap().ndiv[GPC],
                s.applied[GPC] + 6
            );
        }
    }
}

#[test]
fn sxm2_rebound_uses_only_accepted_samples_and_releases_a_successful_probe() {
    let bytes = status();
    let (mut owner, view, mut s) = setup(&bytes, [74, 74, 74, 36], Injection::Refusal);
    s.limit_mw = 100_000;
    owner.link.live.limit_mw = s.limit_mw;
    s.measured_mw = 101_371;
    assert_eq!(owner.tick(&view, s), Err(Fault::Refused));
    assert_eq!(owner.state.governor.last_stamp, 0);
    // A refused lower clock must not install a recovery hold at 36.
    s.measured_mw = 74_664;
    s.stamp += 1;
    assert!(owner.state.governor.preview(&view, s).unwrap().0.ndiv[GPC] > 36);

    let mut gov = owner.state.governor;
    s.measured_mw = 101_371;
    s.applied = gov.tick(&view, s).unwrap().ndiv;
    assert_eq!(s.applied[GPC], 34);
    s.measured_mw = 74_664;
    s.stamp += 1;
    s.applied = gov.tick(&view, s).unwrap().ndiv;
    assert_eq!(s.applied[GPC], 35);
    for _ in 0..64 {
        assert!(gov.tick(&view, s).is_none());
    }
    // A tighter firmware cap wins even while the power vote has headroom.
    let tighter = MonitorSample {
        stamp: s.stamp + 1,
        perf_ceiling_khz: 225_000,
        ..s
    };
    assert_eq!(gov.preview(&view, tighter).unwrap().0.ndiv[GPC], 30);
    let mut steps = 0;
    while steps < 48 && s.applied[GPC] == 35 {
        s.stamp += 1;
        s.applied = gov.tick(&view, s).unwrap().ndiv;
        steps += 1;
    }
    assert!(steps > 1, "duplicate timestamps must not exhaust the hold");
    assert_eq!(s.applied[GPC], 36);
    // One lagged low reading is not enough to accelerate past the probe.
    s.stamp += 1;
    assert_eq!(gov.tick(&view, s).unwrap().ndiv[GPC], 36);
    for _ in 0..4 {
        s.stamp += 1;
        s.applied = gov.tick(&view, s).unwrap().ndiv;
    }
    assert!(s.applied[GPC] > 36, "a load change must allow recovery");
}

#[test]
fn readback_precedes_commit_even_for_a_late_change() {
    let bytes = status();
    for fault in [Injection::None, Injection::Late] {
        let (mut owner, view, sample) = setup(&bytes, HIGH, fault);
        let Outcome::Applied(plan) = owner.tick(&view, sample).unwrap() else {
            panic!("expected a change");
        };
        assert_eq!(plan.ndiv, [74, 74, 74, 66]);
        assert_eq!(owner.link.changes, [(plan.ndiv, true)]);
        assert_eq!(
            owner.link.notifications,
            [owner.link.live.reported_clocks()]
        );
        assert_eq!(owner.confirmed(), Some(plan.ndiv));
        assert_eq!(owner.state.governor.last_stamp, 1);
        assert_eq!(
            owner.link.waits,
            if fault == Injection::Late { 3 } else { 1 }
        );
        assert_eq!(owner.tick(&view, sample), Err(Fault::Replan));
        assert_eq!(owner.link.changes.len(), 1);
    }
}

#[test]
fn disabling_boost_restores_fabric_when_gpc_already_matches() {
    let bytes = status();
    let (mut owner, view, mut sample) = setup(&bytes, HIGH, Injection::None);
    sample.limit_mw = 300_000;
    sample.requested_ndiv = 0;
    owner.link.live.limit_mw = sample.limit_mw;
    owner.link.live.requested_ndiv = 0;
    let Outcome::Applied(plan) = owner.tick(&view, sample).unwrap() else {
        panic!("a GPC-only comparison would miss this change");
    };
    assert_eq!(plan.ndiv, BOOT);
    assert_eq!(owner.link.changes, [(BOOT, true)]);
    sample.applied = BOOT;
    sample.stamp += 1;
    assert_eq!(owner.tick(&view, sample), Ok(Outcome::Unchanged));
    assert_eq!(owner.link.changes.len(), 1);
    assert_eq!(owner.link.notifications.len(), 1);
    sample.applied[1] += 1;
    sample.stamp += 1;
    assert_eq!(owner.tick(&view, sample), Err(Fault::Readback));
    assert_eq!(owner.confirmed(), None);
}

#[test]
fn refused_or_changed_vote_releases_hold_without_committing() {
    let bytes = status();
    for (fault, error, writes, releases) in [
        (Injection::RefuseHold, Fault::Refused, 0, 0),
        (Injection::RefuseSanity, Fault::Refused, 0, 1),
        (Injection::StaleHold, Fault::Replan, 0, 1),
        (Injection::Refusal, Fault::Refused, 1, 1),
    ] {
        let (mut owner, view, sample) = setup(&bytes, HIGH, fault);
        assert_eq!(owner.tick(&view, sample), Err(error));
        assert_eq!(owner.link.changes.len(), writes);
        assert_eq!(owner.link.releases, releases);
        assert_eq!(owner.state.governor.last_stamp, 0);
        assert!(owner.link.notifications.is_empty());
        assert_eq!(owner.confirmed(), Some(HIGH));
        owner.link.injection = Injection::None;
        owner.link.live.perf_ceiling_khz = sample.perf_ceiling_khz;
        assert_eq!(owner.tick(&view, sample), Err(Fault::Replan));
        let retry = MonitorSample { stamp: 2, ..sample };
        let Outcome::Applied(plan) = owner.tick(&view, retry).unwrap() else {
            panic!("clean refusal must permit a new sample");
        };
        assert_eq!(plan.ndiv, [74, 74, 74, 66]);
    }
}

#[test]
fn valid_perf_feedback_is_not_a_lost_clock_ack() {
    let bytes = status();
    // Both are valid asynchronous changes. The first is a looser ceiling,
    // the second requires a further downstep on the next fresh sample.
    for injection in [
        Injection::VoteDuringChange(868_000),
        Injection::VoteAfterNotify(405_000),
    ] {
        let (mut owner, view, mut s) = setup(&bytes, HIGH, injection);
        let first = owner.tick(&view, s).unwrap();
        assert!(matches!(first, Outcome::Applied(_)));
        assert_eq!(owner.confirmed(), Some([74, 74, 74, 66]));
        assert_eq!(owner.link.notifications.len(), 1);
        assert_eq!(owner.tick(&view, s), Err(Fault::Replan));
        assert_eq!(owner.link.changes.len(), 1);
        owner.link.injection = Injection::None;
        s.applied = owner.link.live.ndiv;
        s.stamp += 1;
        s.perf_ceiling_khz = owner.link.live.perf_ceiling_khz;
        let Outcome::Applied(next) = owner.tick(&view, s).unwrap() else {
            panic!("expected a fresh downstep");
        };
        assert!(next.ndiv[GPC] < s.applied[GPC]);
        assert!(boost::ndiv_to_khz(next.ndiv[GPC]) <= s.perf_ceiling_khz);
        assert_eq!(owner.link.releases, 2);
        assert_eq!(owner.link.notifications.len(), 2);
    }
}

#[test]
fn invalid_perf_votes_after_post_keep_the_owner_fenced() {
    let bytes = status();
    for injection in [
        Injection::VoteDuringChange(0),
        Injection::VoteAfterNotify(1_530_001),
    ] {
        let (mut owner, view, s) = setup(&bytes, HIGH, injection);
        assert_eq!(owner.tick(&view, s), Err(Fault::Readback));
        assert_eq!(owner.confirmed(), None);
        assert_eq!(owner.tick(&view, s), Err(Fault::RecoveryRequired));
    }
}

#[test]
fn ambiguous_hold_or_sanity_stops_even_when_link_still_looks_ready() {
    let bytes = status();
    for fault in [Injection::UncertainHold, Injection::UncertainSanity] {
        let (mut owner, view, sample) = setup(&bytes, HIGH, fault);
        assert_eq!(owner.tick(&view, sample), Err(Fault::Uncertain));
        assert_eq!(owner.tick(&view, sample), Err(Fault::RecoveryRequired));
        assert!(owner.link.changes.is_empty());
        assert_eq!(owner.link.releases, 0);
        assert!(owner.link.notifications.is_empty());
        assert_eq!(owner.confirmed(), None);
    }
}

#[test]
fn partial_downclock_never_raises_clocks_to_undo_a_limit() {
    let bytes = status();
    for domain in 0..4 {
        let (mut owner, view, sample) = setup(&bytes, HIGH, Injection::Partial(domain));
        assert_eq!(owner.tick(&view, sample), Err(Fault::Readback));
        assert_eq!(owner.link.changes.len(), 1);
        assert!(owner.link.notifications.is_empty());
        assert_eq!(owner.confirmed(), None);
    }
}

#[test]
fn partial_increase_restores_only_verified_lower_tuple_and_fences() {
    let bytes = status();
    let (mut owner, view, sample) = setup(&bytes, BOOT, Injection::Partial(0));
    let result = owner.tick(&view, sample).unwrap();
    assert_eq!(result, Outcome::RolledBack(owner.link.live));
    assert_eq!(owner.link.live.ndiv, BOOT);
    assert_eq!(owner.link.changes.len(), 2);
    assert_eq!(owner.link.changes[1], (BOOT, true));
    assert_eq!(owner.link.releases, 2);
    assert_eq!(
        owner.link.notifications,
        [owner.link.live.reported_clocks()]
    );
    assert_eq!(owner.state.governor.last_stamp, 0);
    assert_eq!(owner.tick(&view, sample), Err(Fault::RecoveryRequired));
    let (mut owner, view, sample) = setup(&bytes, BOOT, Injection::FailRollback);
    assert_eq!(owner.tick(&view, sample), Err(Fault::RecoveryRequired));
    assert_eq!(owner.link.changes.len(), 2);
    assert!(owner.link.notifications.is_empty());
}

#[test]
fn lost_or_unconfirmed_transitions_never_publish_success_or_retry() {
    let bytes = status();
    for (fault, expected) in [
        (Injection::LostAfterChange, Fault::LinkLost),
        (Injection::UncertainChange, Fault::Uncertain),
        (Injection::UncertainRelease, Fault::Release),
        (Injection::StaleRead, Fault::Readback),
        (Injection::DriftRail, Fault::Readback),
        (Injection::WrongHbm, Fault::Readback),
        (Injection::Notification, Fault::Notification),
        (Injection::DriftAfterNotify, Fault::Readback),
    ] {
        let (mut owner, view, sample) = setup(&bytes, HIGH, fault);
        assert_eq!(owner.tick(&view, sample), Err(expected));
        assert_eq!(owner.state.governor.last_stamp, 0);
        assert_eq!(owner.confirmed(), None);
        assert_eq!(owner.tick(&view, sample), Err(Fault::RecoveryRequired));
        assert_eq!(owner.link.changes.len(), 1);
        assert_eq!(
            owner.link.releases,
            usize::from(!owner.link.lost && fault != Injection::UncertainChange)
        );
        if !matches!(fault, Injection::Notification | Injection::DriftAfterNotify) {
            assert!(owner.link.notifications.is_empty());
        }
    }
}
