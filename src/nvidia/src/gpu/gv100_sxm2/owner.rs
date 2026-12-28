//! One fixed-rail owner per FBQ initialization. The large buffers are owned
//! by the runtime thread; none of them is used by a receive callback.

use super::{
    power::{self, PolicyReading, PowerReading},
    rpc::{self, Board, PmuClockLink},
    transition::{Fault, ObservedClocks, Outcome, SessionState},
    MonitorSample, Sxm2Profile, HBM_ADMISSION_C,
};
use crate::gpu::{
    gv100_pmu_tables::{self as pm, Sxm2Groups, SETUP_GROUPS},
    pmu_clk_groups::{ClkGroup, ClkTables, ADC_COUNT, UNIT_CLK},
    pmu_clk_vf_status as vf,
    pmu_fbq::{Io, Transport},
    pmu_pmgr, pmu_volt,
};
use crate::le::idx;

const POLICY: pm::Group = pm::GROUPS[8];
const _: () = assert!(POLICY.class == 0x29);
pub const WORK_BYTES: usize = vf::RM_WINDOW_BYTES;
pub const MIRROR_BYTES: usize = POLICY.region as usize;
const VF_BASE: u32 = vf::CLK_VF_POINT_STATUS_OFFSET as u32;
const CLK_GROUPS: [ClkGroup; 6] = [
    ClkGroup::Domain,
    ClkGroup::Prog,
    ClkGroup::Adc,
    ClkGroup::Nafll,
    ClkGroup::VfPoint,
    ClkGroup::FreqController,
];

pub struct Boot<'a> {
    pub profile: Sxm2Profile,
    pub groups: Sxm2Groups<'a>,
    pub clocks: &'a ClkTables<'a>,
    pub calibration: [(u8, i8, i8); ADC_COUNT],
    pub logger: [u8; 64],
}

pub struct Owner<'a> {
    id: u64,
    profile: Sxm2Profile,
    groups: Sxm2Groups<'a>,
    session: Option<SessionState>,
    mirror: &'a mut [u8],
    work: &'a mut [u8],
    stamp: u64,
    limit: u32,
    blocked: bool,
    failure_stage: u32,
    sampled_ceiling: u32,
}

/// Verify staging before the PMU receives the command. Do not compare
/// post-SET memory as a substitute for firmware status.
fn matches_surface(io: &mut impl Io, base: u32, image: &[u8]) -> Option<()> {
    let mut buffer = [0; 128];
    for (i, chunk) in image.chunks(128).enumerate() {
        let dst = &mut buffer[..chunk.len()];
        io.surface_read(base + (i * 128) as u32, dst).ok()?;
        if !idx::eq(dst, chunk) {
            return None;
        }
    }
    Some(())
}

fn upload(
    t: &mut Transport,
    io: &mut impl Io,
    unit: u8,
    class: u8,
    base: u32,
    data: &[u8],
    scratch: usize,
) -> Option<()> {
    rpc::ready(t, io).then_some(())?;
    io.surface_write(base, data).ok()?;
    io.bus_flush().ok()?;
    matches_surface(io, base, data)?;
    rpc::group(t, io, unit, class, false, scratch).then_some(())
}

fn small<const N: usize>(
    t: &mut Transport,
    io: &mut impl Io,
    unit: u8,
    func: u8,
    arg: u32,
) -> Option<()> {
    let mut req = [0; N];
    req[1] = unit;
    req[2] = func;
    idx::put_u32(&mut req, 16, arg);
    rpc::checked(t, io, &mut req, 0).then_some(())
}

pub fn logic_uv(t: &mut Transport, io: &mut impl Io) -> Option<u32> {
    let mut get = pmu_volt::build_volt_rail_get_voltage_rpc(0);
    rpc::checked(t, io, &mut get, 0).then_some(())?;
    let uv = pmu_volt::parse_volt_rail_get_voltage_reply(&get);
    (pmu_volt::MIN_SAFE_VOLT_UV..=pmu_volt::MAX_SAFE_VOLT_UV)
        .contains(&uv)
        .then_some(uv)
}

pub fn generation(io: &mut impl Io) -> Option<u32> {
    let mut bytes = [0; 4];
    io.surface_read(VF_BASE + 0x108, &mut bytes).ok()?;
    let id = idx::u32(&bytes, 0);
    (!matches!(id, 0 | u32::MAX)).then_some(id)
}

impl<'a> Boot<'a> {
    #[inline(never)]
    fn tables(
        &self,
        t: &mut Transport,
        io: &mut impl Io,
        work: &mut [u8],
        mirror: &mut [u8],
        post: bool,
    ) -> Option<()> {
        for (i, g) in pm::GROUPS.iter().enumerate() {
            let data = work.get_mut(..g.region as usize)?;
            idx::zero(data);
            self.groups
                .emit(i, &mut |at, byte| data[at as usize] = byte)?;
            if g.class == 0x1c && self.profile.hbm.factory() != self.profile.hbm.target() {
                // SD-3157: P0 is slot 3, MCLK domain 2. Keep nominal and
                // minimum at factory so rollback needs no new table upload.
                const MCLK: usize = 0x10 + 3 * 0x420 + 0x14 + 2 * 12;
                let factory = self.profile.hbm.factory().khz() / 1000 * 1000;
                if idx::u32(data, 8) != 8
                    || [0, 4, 8]
                        .into_iter()
                        .any(|d| idx::u32(data, MCLK + d) != factory)
                {
                    return None;
                }
                idx::put_u32(data, MCLK + 8, self.profile.hbm.target_khz());
            }
            if g.class == POLICY.class {
                idx::copy(mirror, data);
            }
            if post {
                upload(
                    t,
                    io,
                    pm::request_byte(i, 1),
                    g.class,
                    g.surface,
                    data,
                    pm::request_len(i)?.checked_sub(20)?,
                )?;
            }
        }
        Some(())
    }

    #[inline(never)]
    fn clocks(
        &self,
        t: &mut Transport,
        io: &mut impl Io,
        work: &mut [u8],
        post: bool,
    ) -> Option<()> {
        for g in CLK_GROUPS {
            let w = g.set_window();
            let data = work.get_mut(..w.len)?;
            self.clocks
                .encode_layout(g, data, Some(&self.calibration), Some(self.profile.hbm))?;
            if !post {
                continue;
            }
            if g == ClkGroup::FreqController {
                for (feature, action) in [(2, 0x18), (4, 4)] {
                    let mut req = [0; 32];
                    req[1] = UNIT_CLK;
                    req[2] = 10;
                    req[16] = feature;
                    req[20] = action;
                    rpc::checked(t, io, &mut req, 0).then_some(())?;
                }
            }
            upload(
                t,
                io,
                UNIT_CLK,
                g as u8,
                w.offset as u32,
                data,
                w.header.max(w.entry),
            )?;
        }
        Some(())
    }

    /// Validate every serializer before publishing even the first group.
    /// The load sequence never issues VOLT_SET or starts unit 11 channels.
    #[inline(never)]
    pub fn start<B: Board>(
        &mut self,
        t: &mut Transport,
        io: &mut B,
        work: &'a mut [u8],
        mirror: &'a mut [u8],
        mut observe: impl FnMut(&mut Transport, &mut B) -> Option<ObservedClocks>,
    ) -> Option<Owner<'a>> {
        let work = work.get_mut(..WORK_BYTES)?;
        let mirror = mirror.get_mut(..MIRROR_BYTES)?;
        let setup = self.groups.setup()?;
        self.groups.check_memory(self.profile.hbm)?;
        self.tables(t, io, work, mirror, false)?;
        self.clocks(t, io, work, false)?;
        for i in 0..SETUP_GROUPS.len() {
            setup.encode(i, work)?;
        }
        let id = t.claim_sxm2()?;
        self.tables(t, io, work, mirror, true)?;
        if !rpc::checked(t, io, &mut self.logger, 0)
            || crate::gpu::pmu_sample_rings::write_positions(&self.logger) == 0
            || self.logger[16] & 3 != 0
        {
            return None;
        }
        let gpio = work.first_chunk_mut::<0xd4>()?;
        setup.gpio_rpc(gpio);
        rpc::checked(t, io, gpio, 0).then_some(())?;
        for (i, &(unit, class, base, size, scratch)) in SETUP_GROUPS.iter().enumerate() {
            if class == 0x25 {
                let mut load = pmu_volt::build_volt_load_rpc();
                rpc::checked(t, io, &mut load, 0).then_some(())?;
                logic_uv(t, io)?;
                small::<28>(t, io, 20, 6, 0)?;
                small::<20>(t, io, 20, 3, setup.events)?;
            }
            let data = work.get_mut(..size)?;
            setup.encode(i, data)?;
            upload(t, io, unit, class, base, data, scratch)?;
        }
        small::<20>(t, io, 20, 10, 1)?;
        small::<20>(t, io, 20, 4, 1)?;
        self.clocks(t, io, work, true)?;
        small::<20>(t, io, 19, 2, 1)?;
        let actual = observe(t, io)?;
        (actual == observe(t, io)?).then_some(())?;
        self.profile
            .report_boot_perf(t, io, actual, work.first_chunk_mut()?)?;
        Some(Owner {
            id,
            profile: self.profile,
            limit: *self.groups.power_bounds().end(),
            groups: self.groups,
            session: None,
            work,
            mirror,
            blocked: false,
            failure_stage: 0,
            sampled_ceiling: 0,
            stamp: 0,
        })
    }
}

impl Sxm2Profile {
    pub(in crate::gpu) fn report_boot_perf(
        &self,
        t: &mut Transport,
        io: &mut impl Board,
        actual: ObservedClocks,
        buf: &mut [u8; rpc::NOTIFY_BYTES],
    ) -> Option<()> {
        self.notify_perf(t, io, actual, buf).then_some(())?;
        io.boot_perf_retired()?;
        let mut load = pmu_pmgr::build_pmgr_load_rpc(0);
        rpc::checked(t, io, &mut load, 0).then_some(())?;
        small::<20>(t, io, 20, 2, 1)
    }
}

impl Owner<'_> {
    /// Diagnostics only. No queue access is necessary after the owner fences.
    pub fn failure_evidence(&self) -> (u32, u32) {
        (self.failure_stage, self.sampled_ceiling)
    }

    fn ready(&self, t: &Transport, io: &mut impl Io) -> Option<()> {
        (!self.blocked && t.owns_sxm2(self.id) && rpc::ready(t, io)).then_some(())
    }

    #[inline(never)]
    fn policy(&mut self, t: &mut Transport, io: &mut impl Io) -> Option<PolicyReading> {
        self.ready(t, io)?;
        let b = &mut self.work[..power::POLICY_STATUS_BYTES];
        self.groups.status_request(b)?;
        io.surface_write(power::POLICY_STATUS_BASE, b).ok()?;
        io.bus_flush().ok()?;
        rpc::group(t, io, 24, 0x29, true, power::POLICY_STRIDE).then_some(())?;
        io.surface_read(power::POLICY_STATUS_BASE, b).ok()?;
        self.groups.policy_status(b)
    }

    #[inline(never)]
    fn apply_limit(&mut self, t: &mut Transport, io: &mut impl Io, target: u32) -> Option<u32> {
        let old = self.policy(t, io)?;
        let active = old.confirmed_budget(self.limit, 0)?;
        if target == self.limit {
            return Some(active);
        }
        self.ready(t, io)?;
        matches_surface(io, POLICY.surface, self.mirror)?;
        let edits = self.groups.reload_policy(self.mirror, self.limit, target)?;
        for offset in edits {
            io.surface_write(
                POLICY.surface + offset as u32,
                &self.mirror[offset..offset + 4],
            )
            .ok()?;
        }
        io.bus_flush().ok()?;
        matches_surface(io, POLICY.surface, self.mirror)?;
        rpc::group(t, io, 24, POLICY.class, false, 0x1e0).then_some(())?;
        let actual = self.policy(t, io)?;
        let active = actual.confirmed_budget(target, old.stamp)?;
        self.limit = target;
        Some(active)
    }

    /// Stock divergence SD-231: use the same host policy with the PMU's
    /// temperatures. After THERM LOAD only the PMU may drive the serial ports.
    #[inline(never)]
    fn memory_budget(
        &mut self,
        t: &mut Transport,
        board: &mut impl Board,
        active: u32,
        measured: PowerReading,
    ) -> Option<(u32, bool)> {
        self.ready(t, board)?;
        let b = &mut self.work[..power::THERM_BYTES];
        power::stack_request(b)?;
        board.surface_write(power::THERM_BASE, b).ok()?;
        board.bus_flush().ok()?;
        // These four words have no timestamp. Verify the reset before posting
        // so an ignored write cannot make a previous reading look current.
        for offset in power::STACK_WORDS {
            let mut word = [0; 4];
            board
                .surface_read(power::THERM_BASE + offset as u32, &mut word)
                .ok()?;
            if idx::u32(&word, 0) != 0 {
                return None;
            }
        }
        rpc::group(t, board, 20, 0x23, true, power::THERM_STRIDE).then_some(())?;
        for offset in power::STACK_WORDS {
            board
                .surface_read(
                    power::THERM_BASE + offset as u32,
                    &mut b[offset..offset + 4],
                )
                .ok()?;
        }
        let celsius = power::stack_maximum(b);
        let (host, cool) = board.memory_budget(self.limit, measured.mw, celsius);
        let effective = active.min(host);
        self.groups.power_bounds().contains(&effective).then_some((
            effective,
            cool && effective == self.limit && measured.mw < effective,
        ))
    }

    #[inline(never)]
    fn power(&mut self, t: &mut Transport, io: &mut impl Io) -> Option<PowerReading> {
        self.ready(t, io)?;
        let b = &mut self.work[..power::CHANNEL_STATUS_BYTES];
        for (i, dst) in b.iter_mut().enumerate() {
            *dst = pm::copy_out_byte(0x83, 7, i);
        }
        io.surface_write(power::CHANNEL_STATUS_BASE, b).ok()?;
        io.bus_flush().ok()?;
        rpc::group(t, io, 24, 0x28, true, 0x60).then_some(())?;
        io.surface_read(power::CHANNEL_STATUS_BASE, b).ok()?;
        power::monitor_status(b, 0)
    }

    /// The copied status must come from this request. A stale type or
    /// timestamp from a prior sample cannot satisfy the profile's snapshot.
    #[inline(never)]
    fn refresh(&mut self, t: &mut Transport, io: &mut impl Io) -> Option<u32> {
        self.ready(t, io)?;
        let base = VF_BASE;
        let image = &mut self.work[..vf::RM_WINDOW_BYTES];
        let bytes = vf::HEADER_BYTES + self.profile.hbm.point_count() * vf::ENTRY_STRIDE;
        let reset = if self.session.is_none() {
            image.len()
        } else {
            bytes
        };
        idx::zero(&mut image[..reset]);
        self.profile.hbm.write_vf_header(image);
        io.surface_write(base, &image[..reset]).ok()?;
        io.bus_flush().ok()?;
        t.read_sxm2_vf_status(io, &mut image[..bytes])
    }

    /// One registration check before the runtime enters its tick loop.
    /// Startup must reproduce the four factory dividers on this rail.
    pub fn arm(
        &mut self,
        t: &mut Transport,
        board: &mut impl Board,
        buf: &mut [u8; rpc::CHANGE_BYTES],
    ) -> Option<(u32, PowerReading)> {
        self.ready(t, board)?;
        if self.session.is_some() {
            return None;
        }
        let active = self.policy(t, board)?.confirmed_budget(self.limit, 0)?;
        let initial = self.power(t, board)?;
        self.stamp = initial.stamp;
        let (_, may_raise) = self.memory_budget(t, board, active, initial)?;
        let epoch = self.refresh(t, board)?;
        let r = board.read_board(t)?;
        let view = self
            .profile
            .snapshot(self.work, epoch, r.generation, r.rail_uv, r.memory)?;
        if r.memory != self.profile.hbm.factory()
            || r.ndiv != [74; 4]
            || self.profile.plan(&view, 555_000)?.ndiv != r.ndiv
        {
            return None;
        }
        if !self.profile.hbm.tuning()
            && self.profile.hbm.target() != r.memory
            && r.temperature_c < HBM_ADMISSION_C
            && may_raise
        {
            // SD-134: no retry of a partial boot via arm(), even if an
            // immediate PLL rollback succeeded. Only the return path remains.
            self.blocked = true;
            self.change_memory(t, board, buf, r, self.profile.hbm.target())?;
            self.blocked = false;
        }
        let mut link = PmuClockLink::new(t, board, self.profile, buf);
        self.session = SessionState::new(self.profile, &mut link);
        if self.session.as_ref()?.confirmed()? != r.ndiv {
            self.blocked = true;
            return None;
        }
        Some((self.limit, initial))
    }

    #[inline(never)]
    fn change_memory(
        &mut self,
        t: &mut Transport,
        board: &mut impl Board,
        buf: &mut [u8; rpc::CHANGE_BYTES],
        r: super::transition::Readback,
        target: super::HbmCoeff,
    ) -> Option<()> {
        let epoch = r.generation;
        let rail_uv = r.rail_uv;
        let view = self
            .profile
            .snapshot(self.work, epoch, epoch, rail_uv, target)?;
        let plan = self
            .profile
            .plan(&view, super::boost::ndiv_to_khz(r.ndiv[super::GPC]))?;
        if plan.ndiv != r.ndiv || plan.required_uv > rail_uv || r.limit_mw != self.limit {
            return None;
        }
        rpc::encode_sanity(rail_uv, plan.fixed_uv, buf)?;
        rpc::checked(t, board, buf, 0).then_some(())?;
        let before = board.read_board(t)?;
        if !same_controls(r, before) || !t.owns_sxm2(self.id) || !rpc::ready(t, board) {
            return None;
        }
        let expected = match board.raise_memory(t, epoch, target)? {
            rpc::MemoryBoot::Raised => target,
            rpc::MemoryBoot::Busy => r.memory,
        };
        let after = board.read_board(t)?;
        if !same_controls(
            super::transition::Readback {
                memory: expected,
                ..r
            },
            after,
        ) {
            return None;
        }
        if expected == r.memory {
            return Some(());
        }
        self.profile
            .notify_perf(t, board, after.reported_clocks(), buf.first_chunk_mut()?)
            .then_some(())?;
        if self.profile.hbm.tuning() {
            same_controls(after, board.read_board(t)?).then_some(())?;
            board.trial_applied(r.memory.ndiv(), expected.ndiv());
        }
        Some(())
    }

    /// Teardown only: no automatic rise from a power-limited state and no
    /// attempt to recover an uncertain transaction by writing another RPC.
    pub fn finish(
        &mut self,
        t: &mut Transport,
        board: &mut impl Board,
        buf: &mut [u8; rpc::CHANGE_BYTES],
    ) -> Option<()> {
        self.ready(t, board)?;
        let epoch = self.refresh(t, board)?;
        let r = board.read_board(t)?;
        if r.limit_mw != self.limit || r.ndiv.iter().any(|&v| v < 74) {
            return None;
        }
        let view = self
            .profile
            .snapshot(self.work, epoch, r.generation, r.rail_uv, r.memory)?;
        let mut link = PmuClockLink::new(t, board, self.profile, buf);
        self.blocked = true;
        self.session.as_ref()?.restore_boot(&mut link, &view, r)
    }

    /// Any ambiguous post, read failure or device change fences the owner
    /// before the next tick can reuse the staging windows.
    pub fn tick(
        &mut self,
        t: &mut Transport,
        board: &mut impl Board,
        buf: &mut [u8; rpc::CHANGE_BYTES],
        target: u32,
    ) -> Option<(u32, PowerReading)> {
        let result = self.step(t, board, buf, target);
        if result.is_none() {
            self.blocked = true;
        }
        result
    }

    #[inline(never)]
    fn step(
        &mut self,
        t: &mut Transport,
        board: &mut impl Board,
        buf: &mut [u8; rpc::CHANGE_BYTES],
        target: u32,
    ) -> Option<(u32, PowerReading)> {
        self.failure_stage = 1;
        self.sampled_ceiling = 0;
        self.ready(t, board)?;
        if self.session.is_none()
            || !board.owns_clocks()
            || !self.groups.power_bounds().contains(&target)
        {
            return None;
        }
        self.failure_stage = 2;
        let active = self.apply_limit(t, board, target)?;
        self.failure_stage = 3;
        let measured = self.power(t, board)?;
        if measured.stamp < self.stamp {
            return None;
        }
        if measured.stamp == self.stamp {
            return Some((self.limit, measured));
        }
        self.stamp = measured.stamp;
        self.failure_stage = 9;
        let (effective, may_raise) = self.memory_budget(t, board, active, measured)?;
        self.failure_stage = 4;
        let epoch = self.refresh(t, board)?;
        self.failure_stage = 5;
        let r = board.read_board(t)?;
        self.sampled_ceiling = r.perf_ceiling_khz;
        self.failure_stage = 6;
        let view = self
            .profile
            .snapshot(self.work, epoch, r.generation, r.rail_uv, r.memory)?;
        let s = MonitorSample {
            stamp: measured.stamp,
            measured_mw: measured.mw,
            limit_mw: effective,
            applied: r.ndiv,
            requested_ndiv: r.requested_ndiv,
            perf_ceiling_khz: r.perf_ceiling_khz,
            temperature_c: r.temperature_c,
        };
        let mut link = PmuClockLink::new(t, board, self.profile, buf);
        let result = self.session.as_mut()?.tick(&mut link, &view, s, self.limit);
        match result {
            Ok(Outcome::Unchanged | Outcome::Applied(_)) => {
                if self.profile.hbm.tuning() && r.temperature_c < HBM_ADMISSION_C && may_raise {
                    // SD-271: never force boot P0 or undo a power vote for a trial.
                    self.failure_stage = 8;
                    let now = board.read_board(t)?;
                    if now.ndiv != self.session.as_ref()?.confirmed()? || now.memory != r.memory {
                        return None;
                    }
                    if now.generation == epoch
                        && now.limit_mw == self.limit
                        && now.requested_ndiv == r.requested_ndiv
                        && now.perf_ceiling_khz == r.perf_ceiling_khz
                        && now.rail_uv == r.rail_uv
                        && now.temperature_c < HBM_ADMISSION_C
                        && board.trial_requested()
                        && let Some(next) = self.profile.hbm.next_step(r.memory)
                        && self
                            .profile
                            .snapshot(self.work, epoch, epoch, now.rail_uv, next)
                            .is_some()
                    {
                        self.change_memory(t, board, buf, now, next)?;
                    }
                }
                Some((self.limit, measured))
            }
            Err(Fault::Replan) => Some((self.limit, measured)),
            Ok(Outcome::RolledBack(_)) => {
                self.failure_stage = 7;
                None
            }
            Err(fault) => {
                self.failure_stage = 0x100 + fault as u32;
                None
            }
        }
    }
}

fn same_controls(
    mut expected: super::transition::Readback,
    actual: super::transition::Readback,
) -> bool {
    expected.temperature_c = actual.temperature_c;
    actual.temperature_c < HBM_ADMISSION_C && actual == expected
}
