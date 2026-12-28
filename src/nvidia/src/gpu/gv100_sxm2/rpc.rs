//! SXM2 commands. Fill the caller's heap-backed staging area, not a local
//! RPC on the kernel stack. FBQ owns the status preset at offset 4.

use super::{
    transition::{ClockLink, ObservedClocks, Readback, Reply},
    ClockPlan, Sxm2Profile,
};
use crate::gpu::{
    bar0_poll::is_pri_fault_word, pmu_fbq as fbq, pmu_irq_service, pmu_ls_start, pmu_volt,
};
use crate::le::idx;

pub const CHANGE_BYTES: usize = 0xd8;
pub const NOTIFY_BYTES: usize = fbq::PERF_BYTES;

/// Admission for the full-reply route. No VOLT_SET, channel commands,
/// generic fan commands or arbitrary board-object classes.
pub(in crate::gpu) fn allowed(req: &[u8], scratch: usize) -> bool {
    if req.len() < 16 || req[0] != 0 || req[3] != 0 {
        return false;
    }
    use crate::gpu::gv100_pmu_tables as pm;
    if req[2] == 0 && req.len() == 20 {
        let (unit, class) = (req[1], req[16]);
        if req[17] == 1 {
            return matches!(
                (unit, class, scratch),
                (13, 5, 0x110)
                    | (20, 0x23, super::power::THERM_STRIDE)
                    | (24, 0x28, 0x60)
                    | (24, 0x29, 0x7d0)
            );
        }
        if req[17] != 0 {
            return false;
        }
        return pm::GROUPS.iter().enumerate().any(|(i, g)| {
            g.class == class
                && pm::request_byte(i, 1) == unit
                && pm::request_len(i) == scratch.checked_add(20)
        }) || pm::SETUP_GROUPS
            .iter()
            .any(|&(u, c, _, _, s)| (u, c, s) == (unit, class, scratch))
            || matches!(
                (unit, class, scratch),
                (13, 1, 0x190) | (13, 2, 0xb0) | (13, 3 | 4, 0x40) | (13, 5, 0x110) | (13, 6, 0xe0)
            );
    }
    scratch == 0
        && matches!(
            (req[1], req[2], req.len()),
            (4, 0, 64)
                | (13, 10, 32)
                | (13, 11, 216)
                | (14, 3, 16)
                | (14, 4, 24)
                | (14, 5, 216)
                | (19, 2, 20)
                | (20, 2 | 3 | 4 | 10, 20)
                | (20, 6, 28)
                | (24, 2, 20)
                | (24, 4, 212)
        )
}

pub fn ready(t: &fbq::Transport, io: &mut impl fbq::Io) -> bool {
    t.sxm2_available()
        && [pmu_irq_service::IRQSTAT, pmu_ls_start::CPUCTL]
            .into_iter()
            .all(|reg| {
                io.read32(reg).is_ok_and(|word| {
                    !is_pri_fault_word(word) && word & pmu_irq_service::BIT_HALT == 0
                })
            })
}

pub(super) fn checked(
    t: &mut fbq::Transport,
    io: &mut impl fbq::Io,
    rpc: &mut [u8],
    scratch: usize,
) -> bool {
    ready(t, io) && t.sxm2_command(io, rpc, scratch) == Reply::Confirmed && ready(t, io)
}

pub(super) fn group(
    t: &mut fbq::Transport,
    io: &mut impl fbq::Io,
    unit: u8,
    class: u8,
    get: bool,
    scratch: usize,
) -> bool {
    let mut rpc = pmu_volt::build_unit_boardobjgrp_rpc(unit, class, get);
    checked(t, io, &mut rpc, scratch) && rpc[16] == class && rpc[17] == u8::from(get)
}

/// `_nv020700rm`, reason 4 only. Reason zero is a different operation.
pub fn controller(release: bool) -> [u8; 32] {
    let mut rpc = [0; 32];
    rpc[1] = 13;
    rpc[2] = 10;
    rpc[16] = 3;
    rpc[20] = if release { 2 } else { 0 };
    rpc[28] = 4;
    rpc
}

/// `_nv060973rm`: LOGIC plus seven unused rail entries. No voltage write.
pub fn encode_sanity(rail_uv: u32, fixed_uv: u32, rpc: &mut [u8; CHANGE_BYTES]) -> Option<()> {
    if fixed_uv == 0 || !(fixed_uv..=pmu_volt::MAX_SAFE_VOLT_UV).contains(&rail_uv) {
        return None;
    }
    idx::zero(rpc);
    rpc[1] = pmu_volt::UNIT_VOLT;
    rpc[2] = pmu_volt::FUNC_VOLT_SANITY_CHECK;
    rpc[16] = pmu_volt::VOLT_CLIENT_PERF_CORE_VF_SEQ;
    rpc[20] = 1;
    idx::put_u32(rpc, 28, rail_uv);
    idx::put_u32(rpc, 32, fixed_uv);
    for off in (0x30..=0xc0).step_by(24) {
        rpc[off] = 0xff;
    }
    Some(())
}

impl ClockPlan {
    /// `_nv020896rm`: LOGIC is the already observed rail, not a setpoint.
    pub fn encode_change(
        &self,
        rail_uv: u32,
        descending: bool,
        rpc: &mut [u8; CHANGE_BYTES],
    ) -> Option<()> {
        if self.fixed_uv == 0
            || self.fixed_uv > self.required_uv
            || !(self.required_uv..=pmu_volt::MAX_SAFE_VOLT_UV).contains(&rail_uv)
        {
            return None;
        }
        idx::zero(rpc);
        rpc[1] = 0x0d;
        rpc[2] = 0x0b;
        let records = self.ordered_clocks(descending);
        rpc[0x10] = records.len() as u8;
        for (i, (domain, khz)) in records.into_iter().enumerate() {
            let off = 0x14 + 12 * i;
            idx::put_u32(rpc, off, domain);
            idx::put_u32(rpc, off + 4, khz);
        }
        rpc[0xa4] = 1;
        idx::put_u32(rpc, 0xac, rail_uv);
        idx::put_u32(rpc, 0xb0, self.fixed_uv);
        Some(())
    }
}

impl Sxm2Profile {
    /// `_nv050315rm` / `_nv015019rm`: public P0, ten domain records.
    /// The last two singleton values are not in MHz.
    pub fn encode_perf(&self, c: ObservedClocks, rpc: &mut [u8; NOTIFY_BYTES]) -> Option<()> {
        let [memory, a, b, disp, pcie, last] = self.fixed.map(u32::from);
        if c.memory != memory * 1000 && !self.hbm.accepts_report(c.memory) {
            return None;
        }
        for (i, khz) in [c.xbar, c.nvd, c.sys, c.gpc].into_iter().enumerate() {
            let step = super::boost::khz_to_gpc_ndiv(khz);
            if !(self.min[i]..=self.max[i]).contains(&step)
                || u32::from(super::boost::ndiv_to_1x_mhz(step)) * 1000 != khz
            {
                return None;
            }
        }
        let words = [
            c.gpc,
            c.xbar,
            c.memory,
            c.sys,
            a * 1000,
            c.nvd,
            b * 1000,
            disp * 1000,
            pcie,
            last,
        ];
        idx::zero(rpc);
        idx::copy(&mut rpc[..4], &fbq::PERF_HEADER);
        for (i, word) in words.into_iter().enumerate() {
            idx::put_u32(rpc, 0x14 + i * 12, word);
        }
        Some(())
    }

    #[must_use]
    pub fn notify_perf(
        &self,
        transport: &mut fbq::Transport,
        io: &mut impl fbq::Io,
        clocks: ObservedClocks,
        rpc: &mut [u8; NOTIFY_BYTES],
    ) -> bool {
        self.encode_perf(clocks, rpc).is_some()
            && ready(transport, io)
            && transport.notify_sxm2_perf(io, rpc)
            && ready(transport, io)
    }
}

/// A pre-write refusal leaves the verified prior coefficient intact.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MemoryBoot {
    Raised,
    Busy,
}

/// Runtime hooks run only between completed FBQ calls. Never implement these
/// by borrowing the transport through the IRQ/event callback.
pub trait Board: fbq::Io {
    /// A matching new owner may discharge an inherited factory report
    /// immediately after private PERF retirement, before unrelated LOADs.
    fn boot_perf_retired(&mut self) -> Option<()>;
    fn owns_clocks(&self) -> bool;
    /// Publish this sample and apply the VBIOS memory row to the host vote.
    /// The second result permits a promotion only with fresh thermal headroom.
    fn memory_budget(&mut self, request: u32, mw: u32, celsius: Option<u8>) -> (u32, bool);
    fn read_board(&mut self, transport: &mut fbq::Transport) -> Option<Readback>;
    fn raise_memory(
        &mut self,
        transport: &mut fbq::Transport,
        generation: u32,
        target: super::HbmCoeff,
    ) -> Option<MemoryBoot>;
    fn trial_requested(&mut self) -> bool;
    fn trial_applied(&mut self, previous: u8, current: u8);
    fn wait_for_clocks(&mut self);
}

/// SD-274: borrow one GPU's existing transport and staging area for a transaction.
/// The voltage used by both RPCs comes from a verified on-board observation.
pub struct PmuClockLink<'a, B> {
    transport: &'a mut fbq::Transport,
    board: &'a mut B,
    profile: Sxm2Profile,
    rpc: &'a mut [u8; CHANGE_BYTES],
    observed: Option<Readback>,
}

impl<'a, B: Board> PmuClockLink<'a, B> {
    pub fn new(
        transport: &'a mut fbq::Transport,
        board: &'a mut B,
        profile: Sxm2Profile,
        rpc: &'a mut [u8; CHANGE_BYTES],
    ) -> Self {
        Self {
            transport,
            board,
            profile,
            rpc,
            observed: None,
        }
    }

    fn rail(&self, plan: &ClockPlan) -> Option<u32> {
        let r = self.observed?;
        (r.generation == plan.generation && r.rail_uv >= plan.required_uv).then_some(r.rail_uv)
    }
}

impl<B: Board> ClockLink for PmuClockLink<'_, B> {
    fn ready(&mut self) -> bool {
        self.board.owns_clocks() && ready(self.transport, self.board)
    }

    fn read(&mut self) -> Option<Readback> {
        self.observed = self.board.read_board(self.transport);
        self.observed
    }

    fn hold(&mut self) -> Reply {
        self.transport
            .sxm2_control(self.board, &mut controller(false))
    }

    fn validate(&mut self, plan: &ClockPlan) -> Reply {
        if self
            .rail(plan)
            .and_then(|uv| encode_sanity(uv, plan.fixed_uv, self.rpc))
            .is_none()
        {
            return Reply::Refused;
        }
        self.transport.sxm2_control(self.board, self.rpc)
    }

    fn change(&mut self, plan: &ClockPlan, descending: bool) -> Reply {
        if self
            .rail(plan)
            .and_then(|uv| plan.encode_change(uv, descending, self.rpc))
            .is_none()
        {
            return Reply::Refused;
        }
        self.transport.sxm2_control(self.board, self.rpc)
    }

    fn release(&mut self) -> Reply {
        self.transport
            .sxm2_control(self.board, &mut controller(true))
    }

    fn wait_for_readback(&mut self) {
        self.board.wait_for_clocks();
    }

    fn notify(&mut self, verified: ObservedClocks) -> Reply {
        let Some(buf) = self.rpc.first_chunk_mut::<NOTIFY_BYTES>() else {
            return Reply::Refused;
        };
        if self.observed.map(|r| r.reported_clocks()) != Some(verified) {
            return Reply::Refused;
        }
        if self
            .profile
            .notify_perf(self.transport, self.board, verified, buf)
        {
            Reply::Confirmed
        } else {
            Reply::Uncertain
        }
    }
}
