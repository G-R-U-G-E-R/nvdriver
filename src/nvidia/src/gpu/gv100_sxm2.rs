//! Fixed-rail clock planning for the GV100 SXM2 P0 layout.
//! The connector to the PMU must supply a coherent board-specific snapshot,
//! fresh sensor samples, and actual clock readback. A plan is not a SET.

use super::gv100_p0_boost::{
    self as boost, BoardClockCal, AUTO_OPEN_LOOP_MAX_GPC_NDIV, MAX_SAFE_GPC_NDIV,
    MIN_IDLE_GPC_NDIV, MIN_SAFE_GPC_NDIV,
};
use super::gv100_pmu_tables::{parse_clk_prog_master_ratio, pwr_policy_tgp_limits, Vbios};
use super::hbm_clock::HbmCoeff;
use super::pmu_clk_groups::{ClkTables, Sxm2HbmLayout};
use super::pmu_clk_vf_status::ClkVfStatus;
use super::thermal_power::PowerCapGovernor;
use super::{hbm_clock, registers::RegisterIo};

pub mod owner;
pub mod power;
pub mod rpc;
pub mod transition;
pub mod trial;

/// Stock divergence SD-271: stricter than the running GPU thermal tier.
pub const HBM_ADMISSION_C: u32 = 70;

/// PERF limit event, not the host's 13/0a notification. `_nv052457rm`
/// passes message +4 to `_nv050826rm`; `_nv015017rm` consumes two pairs
/// of clients (B3/B4, 98/99) with a 12-byte stride. All ones clears a vote.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PerfVotes {
    pub clients: [u32; 4],
    pub update_flags: u32,
}

impl PerfVotes {
    pub fn from_message(frame: &[u8; super::pmu_fbq::MESSAGE_ELEMENT as usize]) -> Option<Self> {
        let header = super::pmu_fbq::MessageElement::parse(frame);
        if !header.checksum_ok
            || header.unit != 0x13
            || header.bytes != 0x30
            || header.length != 0x2c
            || (frame[5], frame[6]) != (0x13, 0)
        {
            return None;
        }
        Some(Self {
            clients: [0x18, 0x1c, 0x24, 0x28].map(|off| crate::le::idx::u32(frame, off)),
            update_flags: if frame[0x14] == 0 { 4 } else { 12 },
        })
    }

    /// Only P0 is described by these board profiles. Never interpret a
    /// vote for a different state or an invalid clock as unconstrained.
    pub fn ceiling_khz(self) -> Option<u32> {
        let [p0, first, p1, second] = self.clients;
        if !matches!(p0, 0 | u32::MAX) || !matches!(p1, 0 | u32::MAX) {
            return None;
        }
        let limit = |v| match v {
            u32::MAX => Some(1_530_000),
            135_000..=1_530_000 => Some(v),
            _ => None,
        };
        Some(limit(first)?.min(limit(second)?))
    }
}

// Match the existing NAFLL array, not the order of the four CLK_CHANGE records.
const DOMAINS: [usize; 4] = [1, 5, 3, 0];
const GPC: usize = 3;

fn reported_khz(ndiv: [u16; 4]) -> [u32; 4] {
    ndiv.map(|n| u32::from(boost::ndiv_to_1x_mhz(n)) * 1000)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClockPlan {
    /// XBAR, NVD, SYS, GPC, each in 7.5 MHz steps.
    pub ndiv: [u16; 4],
    pub generation: u32,
    pub fixed_uv: u32,
    pub required_uv: u32,
}

impl ClockPlan {
    pub fn reported_khz(self) -> [u32; 4] {
        reported_khz(self.ndiv)
    }

    fn mixed_direction(self, applied: [u16; 4]) -> bool {
        let mut changes = self.ndiv.iter().zip(applied);
        changes.clone().any(|(&n, old)| n < old) && changes.any(|(&n, old)| n > old)
    }

    /// PERF/CLK domain order differs from NAFLL readback order. Use this
    /// mapping only for whole-MHz reporting, never to verify a divider.
    pub fn ordered_clocks(self, descending: bool) -> [(u32, u32); 4] {
        let [xbar, nvd, sys, gpc] = self.reported_khz();
        let mut clocks = [(1, gpc), (2, xbar), (4, sys), (0x100000, nvd)];
        if descending {
            clocks.reverse();
        }
        clocks
    }
}

pub struct Snapshot<'a> {
    vf: ClkVfStatus<'a>,
    generation: u32,
    rail_uv: u32,
    memory: HbmCoeff,
}

impl<'a> Snapshot<'a> {
    pub fn checked(
        status: &'a [u8],
        before: u32,
        after: u32,
        rail_uv: u32,
        memory: HbmCoeff,
    ) -> Option<Self> {
        Self::parse(status, before, after, rail_uv, memory, 132)
    }

    fn parse(
        status: &'a [u8],
        before: u32,
        after: u32,
        rail_uv: u32,
        memory: HbmCoeff,
        count: usize,
    ) -> Option<Self> {
        if before != after {
            return None;
        }
        Some(Self {
            vf: ClkVfStatus::sxm2_snapshot(status, before, count)?,
            generation: before,
            rail_uv,
            memory,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sxm2Profile {
    cal: BoardClockCal,
    hbm: Sxm2HbmLayout,
    min: [u16; 4],
    max: [u16; 4],
    fixed: [u16; 6],
    power_mw: (u32, u32),
}

impl Sxm2Profile {
    pub fn from_rom(
        rom: &[u8],
        bit: u32,
        base: u32,
        expansion: u32,
        factory: HbmCoeff,
    ) -> Option<Self> {
        Self::from_rom_with_hbm(rom, bit, base, expansion, factory, 0)
    }

    pub fn from_rom_with_hbm(
        rom: &[u8],
        bit: u32,
        base: u32,
        expansion: u32,
        factory: HbmCoeff,
        requested: u8,
    ) -> Option<Self> {
        let tables = ClkTables::parse(rom, bit, base, expansion)?;
        let hbm = tables.sxm2_hbm_layout(factory, requested)?;
        let vb = Vbios::new(rom, bit, base, expansion)?;
        if hbm.target() != factory {
            super::gv100_pmu_tables::Sxm2Groups::checked(&vb)?.check_memory(hbm)?;
        }
        let p0 = vb.sxm2_p0_clocks()?;
        let (lo, _, hi) = pwr_policy_tgp_limits(&vb)?;
        let program =
            parse_clk_prog_master_ratio(rom, bit, base, expansion, tables.sxm2_gpc_program()?)?;
        if program.source != 2
            || program.max_mhz < p0[0][2]
            || p0[2] != [(factory.khz() / 1000) as u16; 3]
            || p0[7] != [810; 3]
        {
            return None;
        }
        let mut cal = BoardClockCal::STANDARD;
        let mut fixed = [0; 6];
        for (dst, i) in fixed.iter_mut().zip([2, 4, 6, 7, 8, 9]) {
            let [nom, low, high] = p0[i];
            if low != high || low != nom {
                return None;
            }
            *dst = nom;
        }
        let mut min = [0; 4];
        let mut max = [0; 4];
        for (i, domain) in DOMAINS.into_iter().enumerate() {
            let [nom, low, high] = p0[domain];
            if nom != boost::ndiv_to_1x_mhz(MIN_SAFE_GPC_NDIV) {
                return None;
            }
            min[i] = boost::ceil_khz_to_gpc_ndiv(u32::from(low) * 1000);
            max[i] = boost::quantize_1x_mhz_to_ndiv_floor_min1(high);
            if min[i] > MIN_SAFE_GPC_NDIV
                || max[i] < MIN_SAFE_GPC_NDIV
                || boost::ndiv_to_1x_mhz(min[i]) < low
                || (i != GPC && min[i] != MIN_SAFE_GPC_NDIV)
            {
                return None;
            }
            if i != GPC {
                let pct = program.slave_ratio_percent(domain as u8)?;
                if !(1..=100).contains(&pct) {
                    return None;
                }
                cal.ratios[i] = pct;
            }
        }
        Some(Self {
            cal,
            hbm,
            min,
            max,
            fixed,
            power_mw: (lo, hi),
        })
    }

    pub fn minimum_ndiv(&self) -> [u16; 4] {
        self.min
    }

    pub fn enable_hbm_trials(mut self) -> Option<Self> {
        self.hbm = self.hbm.for_tuning()?;
        Some(self)
    }

    pub fn memory_layout(self) -> Sxm2HbmLayout {
        self.hbm
    }

    pub fn snapshot<'a>(
        &self,
        status: &'a [u8],
        before: u32,
        after: u32,
        rail_uv: u32,
        memory: HbmCoeff,
    ) -> Option<Snapshot<'a>> {
        let view = Snapshot::parse(
            status,
            before,
            after,
            rail_uv,
            memory,
            self.hbm.point_count(),
        )?;
        self.fixed_floor(&view)?;
        Some(view)
    }

    fn fixed_floor(&self, view: &Snapshot<'_>) -> Option<u32> {
        let mut rows = [view.vf.mclk_point(); 9];
        let mut count = 0;
        for point in view.vf.fixed_points() {
            *rows.get_mut(count)? = point;
            count += 1;
        }
        self.hbm
            .fixed_floor_uv(&rows[..count], view.memory, view.rail_uv)
    }

    /// Read all four NAFLL requests under lock, not the driver's last target.
    /// The caller must independently verify the live PMU rail in this epoch.
    /// Valid warm readings must reach the running governor. Only promotion
    /// and trial confirmation require the stricter HBM admission threshold.
    #[inline(never)]
    pub fn checked_registers(
        &self,
        regs: &mut impl RegisterIo,
        pmu_uv: u32,
    ) -> Option<([u16; 4], HbmCoeff, u32)> {
        self.observe_registers(regs, pmu_uv, false)
    }

    /// Reporting an already restored factory clock does not grant another
    /// transition. A latched ECC count must not suppress the PERF report.
    pub fn factory_report(
        &self,
        regs: &mut impl RegisterIo,
        pmu_uv: u32,
    ) -> Option<transition::ObservedClocks> {
        let (ndiv, memory, _) = self.observe_registers(regs, pmu_uv, true)?;
        (memory == self.hbm.factory())
            .then(|| transition::ObservedClocks::from_dividers(ndiv, memory))
    }

    fn observe_registers(
        &self,
        regs: &mut impl RegisterIo,
        pmu_uv: u32,
        report_only: bool,
    ) -> Option<([u16; 4], HbmCoeff, u32)> {
        let p0 = boost::read_locked_p0(regs, true)?;
        if !self.valid_readback(p0.orig_ndiv)
            || boost::vid_pwm_to_rail_uv(p0.vid_pwm0, p0.vid_pwm1)? != pmu_uv
        {
            return None;
        }
        let temp = boost::read_control_temperature(regs)?;
        if !(1..125).contains(&temp) {
            return None;
        }
        let (memory, mask) = hbm_clock::survey_gv100_hbm_checked_with_mask(regs).ok()?;
        if mask != u16::MAX
            || !self.hbm.accepts(memory)
            || (!report_only && !hbm_clock::all_fbpa_ecc_clean(regs))
            || regs.read32(boost::PMC_BOOT_0).ok()? != boost::BOOT0_GV100
        {
            return None;
        }
        Some((p0.orig_ndiv, memory, temp))
    }

    /// Stock reports the 412.5 MHz step as 412000 kHz. Quantize on that
    /// reported grid, not by rounding the request to its nearest divider.
    fn ceiling(&self, khz: u32) -> Option<u16> {
        if khz > boost::ndiv_to_khz(self.max[GPC]) || khz < boost::ndiv_to_khz(self.min[GPC]) {
            return None;
        }
        Some(boost::quantize_1x_mhz_to_ndiv_floor_min1(
            (khz / 1000) as u16,
        ))
    }

    /// Reconstruct the four domains at a given ceiling, independently of
    /// the governor. This also handles stock observations above the auto cap.
    pub fn plan(&self, view: &Snapshot<'_>, ceiling_khz: u32) -> Option<ClockPlan> {
        let ceiling = self.ceiling(ceiling_khz)?;
        let fixed_uv = self.fixed_floor(view)?;
        let mut selected = None;
        for point in view.vf.gpc_points() {
            if point.volt_uv > view.rail_uv {
                break;
            }
            let mhz = u16::try_from(point.freq_mhz).ok()?;
            let step = boost::quantize_1x_mhz_to_ndiv_floor_min1(mhz).min(ceiling);
            if step >= self.min[GPC] && selected.is_none_or(|(last, _, _)| step > last) {
                selected = Some((step, mhz, point.volt_uv));
            }
            if step == ceiling {
                break;
            }
        }
        let (gpc, master_mhz, voltage) = selected?;
        // The three ratios apply to the selected VF point, not the requested
        // GPC clock. Respect each domain's distinct P0 minimum after scaling.
        let mut ndiv = self
            .cal
            .scale_fabric_from_master_mhz(gpc, master_mhz, u16::MAX);
        for (i, n) in ndiv.iter_mut().enumerate() {
            *n = (*n).max(self.min[i]);
            if *n > self.max[i] {
                return None;
            }
        }
        Some(ClockPlan {
            ndiv,
            generation: view.generation,
            fixed_uv,
            required_uv: fixed_uv.max(voltage),
        })
    }

    pub fn governor(self, applied: [u16; 4]) -> Option<Sxm2Governor> {
        self.valid_readback(applied).then_some(Sxm2Governor {
            feedback: Feedback {
                power: PowerCapGovernor::new(self.power_mw.1, self.min[GPC], applied[GPC]),
                limit_mw: 0,
                edge: 0,
                remaining: 0,
                above: false,
            },
            profile: self,
            last_stamp: 0,
        })
    }

    fn valid_readback(&self, applied: [u16; 4]) -> bool {
        applied
            .iter()
            .enumerate()
            .all(|(i, n)| (self.min[i]..=self.max[i]).contains(n))
    }
}

/// A board monitor sample, not the time of a userspace query. Every ceiling
/// includes the active thermal and firmware votes; missing input is not a grant.
#[derive(Clone, Copy, Debug)]
pub struct MonitorSample {
    pub stamp: u64,
    pub measured_mw: u32,
    /// Effective budget, including any tighter PMU or host thermal vote.
    pub limit_mw: u32,
    pub applied: [u16; 4],
    pub requested_ndiv: u16,
    pub perf_ceiling_khz: u32,
    pub temperature_c: u32,
}

/// SD-274: keep a recently over-budget divider out of the upward ramp.
/// This state is previewed and committed together with the power vote.
#[derive(Clone, Copy)]
struct Feedback {
    power: PowerCapGovernor,
    limit_mw: u32,
    edge: u16,
    remaining: u8,
    above: bool,
}

impl Feedback {
    // At the observed 240–281 ms monitor cadence, allow about eight
    // seconds of accepted upward votes before testing a failed level.
    const RETRY_SAMPLES: u8 = 32;
    const SETTLE_SAMPLES: u8 = 2;

    fn vote(&mut self, s: MonitorSample, target: u16) -> u16 {
        let applied = s.applied[GPC];
        let vote = self
            .power
            .tick_with_readback(s.limit_mw, target, applied, s.measured_mw);
        if s.limit_mw != self.limit_mw {
            self.limit_mw = s.limit_mw;
            self.edge = 0;
            self.remaining = 0;
            self.above = false;
        }
        if s.measured_mw > s.limit_mw {
            // Only the crossing identifies an edge. A late reading after
            // a downstep must not move that edge down with the clock.
            if !self.above {
                self.edge = applied;
                self.remaining = Self::RETRY_SAMPLES;
            }
            self.above = true;
            return vote;
        }
        self.above = false;
        if self.edge == 0 || vote <= applied {
            return vote;
        }
        if applied < self.edge {
            // The 34 <-> 36 trace skipped 35. Approach from below and
            // count headroom only at the adjacent confirmed divider.
            if applied < self.edge - 1 {
                return vote.min(self.edge - 1);
            }
            if self.remaining != 0 {
                self.remaining -= 1;
                return applied;
            }
            self.remaining = Self::SETTLE_SAMPLES;
            return self.edge;
        }
        // Wait for feedback at the probe before permitting a further rise.
        if self.remaining != 0 {
            self.remaining -= 1;
            return applied;
        }
        self.edge = 0;
        vote
    }
}

pub struct Sxm2Governor {
    profile: Sxm2Profile,
    feedback: Feedback,
    last_stamp: u64,
}

impl Sxm2Governor {
    /// Pure simulation: treat the computed plan as immediately accepted. Use
    /// `transition::Session` when submission and readback can fail.
    pub fn tick(&mut self, view: &Snapshot<'_>, s: MonitorSample) -> Option<ClockPlan> {
        let (plan, next) = self.preview(view, s)?;
        self.commit(next, s.stamp);
        Some(plan)
    }

    fn commit(&mut self, next: Feedback, stamp: u64) {
        self.feedback = next;
        self.last_stamp = stamp;
    }

    fn preview(&self, view: &Snapshot<'_>, s: MonitorSample) -> Option<(ClockPlan, Feedback)> {
        let p = &self.profile;
        if s.stamp <= self.last_stamp
            || s.stamp == u64::MAX
            || !(1..=400_000).contains(&s.measured_mw)
            || !(p.power_mw.0..=p.power_mw.1).contains(&s.limit_mw)
            || !(1..125).contains(&s.temperature_c)
            || !p.valid_readback(s.applied)
            || s.requested_ndiv > MAX_SAFE_GPC_NDIV
        {
            return None;
        }
        let mut target = match s.requested_ndiv {
            0 => MIN_SAFE_GPC_NDIV,
            n if n < MIN_IDLE_GPC_NDIV => return None,
            n => n.min(AUTO_OPEN_LOOP_MAX_GPC_NDIV),
        };
        target = target.min(p.ceiling(s.perf_ceiling_khz)?);
        if s.temperature_c >= boost::TEMP_WARM_ENTER_C {
            target = target.min(MIN_SAFE_GPC_NDIV).min(s.applied[GPC]);
        }
        if target < p.min[GPC] {
            return None;
        }
        let mut next = self.feedback;
        let vote = next.vote(s, target);
        let cap = vote.min(s.applied[GPC].saturating_add(boost::RAMP_STEP_NDIV));
        let mut plan = p.plan(view, boost::ndiv_to_khz(cap))?;
        if plan.mixed_direction(s.applied) {
            // No single forward/reverse ordering is valid. Only accept an
            // all-down intermediate, then plan again from the next readback.
            plan = p.plan(view, boost::ndiv_to_khz(p.min[GPC]))?;
            if plan.ndiv.iter().zip(s.applied).any(|(&n, old)| n > old) {
                return None;
            }
        }
        next.power.clamp_closed_loop_cap(plan.ndiv[GPC]);
        Some((plan, next))
    }
}
