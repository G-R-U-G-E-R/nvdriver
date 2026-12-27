//! Host-side transaction boundary for one SXM2 clock owner. The test link
//! simulates completed operations; this module neither encodes nor posts RPCs.
//! An ambiguous post or an unconfirmed release cannot be retried as a fresh
//! request. Keep the owner fenced until an independent recovery confirms it.

use super::{boost, ClockPlan, HbmCoeff, MonitorSample, Snapshot, Sxm2Governor, Sxm2Profile, GPC};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Readback {
    /// XBAR, NVD, SYS, GPC. Compare exact dividers, not rounded MHz.
    pub ndiv: [u16; 4],
    pub memory: HbmCoeff,
    pub rail_uv: u32,
    pub generation: u32,
    pub limit_mw: u32,
    pub perf_ceiling_khz: u32,
    pub requested_ndiv: u16,
    pub temperature_c: u32,
}

/// Frequency inputs for the PERF notification, in reported (whole MHz) kHz.
/// Do not substitute the requested clocks or the boot memory coefficient.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservedClocks {
    pub gpc: u32,
    pub xbar: u32,
    pub memory: u32,
    pub sys: u32,
    pub nvd: u32,
}

impl ObservedClocks {
    pub fn from_dividers(ndiv: [u16; 4], memory: HbmCoeff) -> Self {
        let [xbar, nvd, sys, gpc] = super::reported_khz(ndiv);
        Self {
            gpc,
            xbar,
            memory: memory.khz() / 1000 * 1000,
            sys,
            nvd,
        }
    }
}

impl Readback {
    pub fn reported_clocks(&self) -> ObservedClocks {
        ObservedClocks::from_dividers(self.ndiv, self.memory)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reply {
    Confirmed,
    /// Definite refusal, including a request known never to have been posted.
    Refused,
    /// Timeout, partial or malformed reply, or lost transport ownership.
    Uncertain,
}

/// Single-owner adapter contract. `ready` must fail on a stopped processor,
/// a still outstanding request, transport failure or loss of the owner.
/// `read` must sample fresh evidence
/// from that same board, including rail, clock lock and memory health. An
/// untrusted sensor or missing sample is `None`, never a cached value.
pub trait ClockLink {
    fn ready(&mut self) -> bool;
    fn read(&mut self) -> Option<Readback>;
    fn hold(&mut self) -> Reply;
    /// Firmware VOLT_SANITY_CHECK under the controller hold, never VOLT_SET.
    fn validate(&mut self, plan: &ClockPlan) -> Reply;
    fn change(&mut self, plan: &ClockPlan, descending: bool) -> Reply;
    fn release(&mut self) -> Reply;
    fn wait_for_readback(&mut self);
    fn notify(&mut self, verified: ObservedClocks) -> Reply;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    Unchanged,
    Applied(ClockPlan),
    /// A partial increase was brought back down and verified. Do not retry
    /// the failed increase automatically.
    RolledBack(Readback),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fault {
    Replan,
    Refused,
    LinkLost,
    Uncertain,
    Release,
    Readback,
    Notification,
    RecoveryRequired,
}

/// The link stays with its governor, including after an error. A caller cannot
/// submit a hand-constructed plan, nor advance the vote separately from I/O.
pub struct Session<L> {
    link: L,
    state: SessionState,
}

/// Kept in place between ticks: moving the governor together with each
/// short-lived register guard can lower to a kernel-forbidden memcpy.
pub(super) struct SessionState {
    governor: Sxm2Governor,
    confirmed: [u16; 4],
    attempted: u64,
    fenced: bool,
}

struct Check<'a> {
    view: &'a Snapshot<'a>,
    sample: MonitorSample,
    requested_mw: u32,
    profile: Sxm2Profile,
}

struct Transaction<'a, L> {
    link: &'a mut L,
}

impl Check<'_> {
    fn same_hardware_and_request(&self, r: &Readback) -> bool {
        let warm = boost::TEMP_WARM_ENTER_C;
        r.generation == self.view.generation
            && r.memory == self.view.memory
            && r.rail_uv == self.view.rail_uv
            && r.limit_mw == self.requested_mw
            && r.requested_ndiv == self.sample.requested_ndiv
            && (1..125).contains(&r.temperature_c)
            && (r.temperature_c < warm) == (self.sample.temperature_c < warm)
    }
}

impl<L: ClockLink> Session<L> {
    pub fn new(profile: Sxm2Profile, mut link: L) -> Option<Self> {
        let state = SessionState::new(profile, &mut link)?;
        Some(Self { link, state })
    }

    pub fn confirmed(&self) -> Option<[u16; 4]> {
        self.state.confirmed()
    }

    pub fn tick(&mut self, view: &Snapshot<'_>, s: MonitorSample) -> Result<Outcome, Fault> {
        self.state.tick(&mut self.link, view, s, s.limit_mw)
    }
}

impl SessionState {
    // Construct the governor directly in the owner's session slot. An
    // out-of-line Option return otherwise copies 136 bytes via memcpy.
    #[inline(always)]
    pub(super) fn new(profile: Sxm2Profile, link: &mut impl ClockLink) -> Option<Self> {
        if !link.ready() {
            return None;
        }
        let applied = link.read()?.ndiv;
        Some(Self {
            governor: profile.governor(applied)?,
            confirmed: applied,
            attempted: 0,
            fenced: false,
        })
    }

    pub(super) fn confirmed(&self) -> Option<[u16; 4]> {
        (!self.fenced).then_some(self.confirmed)
    }

    pub(super) fn tick(
        &mut self,
        link: &mut impl ClockLink,
        view: &Snapshot<'_>,
        s: MonitorSample,
        requested_mw: u32,
    ) -> Result<Outcome, Fault> {
        if self.fenced {
            return Err(Fault::RecoveryRequired);
        }
        if s.stamp <= self.attempted || s.limit_mw > requested_mw {
            return Err(Fault::Replan);
        }
        if s.applied != self.confirmed {
            self.fenced = true;
            return Err(Fault::Readback);
        }
        let (plan, next) = self.governor.preview(view, s).ok_or(Fault::Replan)?;
        let check = Check {
            view,
            sample: s,
            requested_mw,
            profile: self.governor.profile,
        };
        self.attempted = s.stamp;
        let result = Transaction { link }.apply(self.confirmed, &check, plan);
        match result {
            Ok(Outcome::Unchanged | Outcome::Applied(_)) => {
                self.governor.commit(next, s.stamp);
                self.confirmed = plan.ndiv;
            }
            Err(Fault::Replan | Fault::Refused) => {}
            _ => self.fenced = true,
        }
        result
    }

    pub(super) fn restore_boot(
        &self,
        link: &mut impl ClockLink,
        view: &Snapshot<'_>,
        r: Readback,
    ) -> Option<()> {
        if self.confirmed()? != r.ndiv || r.perf_ceiling_khz < 555_000 {
            return None;
        }
        let profile = self.governor.profile;
        let boot = profile.plan(view, 555_000)?;
        if boot.ndiv != [74; 4] || r.ndiv.iter().any(|&n| n < 74) {
            return None;
        }
        let check = Check {
            profile,
            view,
            requested_mw: r.limit_mw,
            sample: MonitorSample {
                stamp: self.attempted,
                measured_mw: 0,
                limit_mw: r.limit_mw,
                applied: r.ndiv,
                requested_ndiv: r.requested_ndiv,
                perf_ceiling_khz: r.perf_ceiling_khz,
                temperature_c: r.temperature_c,
            },
        };
        match (Transaction { link })
            .apply(self.confirmed, &check, boot)
            .ok()?
        {
            Outcome::Unchanged | Outcome::Applied(_) => Some(()),
            Outcome::RolledBack(_) => None,
        }
    }
}

impl<L: ClockLink> Transaction<'_, L> {
    fn ready(&mut self) -> Result<(), Fault> {
        self.link.ready().then_some(()).ok_or(Fault::LinkLost)
    }

    fn observe(&mut self, check: &Check<'_>) -> Result<Readback, Fault> {
        let r = self.read_checked(check)?;
        if !check.same_hardware_and_request(&r)
            || r.perf_ceiling_khz != check.sample.perf_ceiling_khz
        {
            return Err(Fault::Replan);
        }
        Ok(r)
    }

    fn read_checked(&mut self, check: &Check<'_>) -> Result<Readback, Fault> {
        self.ready()?;
        let r = self.link.read().ok_or(Fault::Readback)?;
        if !check.profile.valid_readback(r.ndiv)
            || check.profile.ceiling(r.perf_ceiling_khz).is_none()
        {
            return Err(Fault::Readback);
        }
        Ok(r)
    }

    /// PERF 13/00 can arrive while waiting for CLK, release, the 13/0a
    /// retirement or the last rail query. It changes the next decision,
    /// not the evidence for the clocks that were already programmed.
    /// Never issue a new change on the strength of this observation.
    fn after_change(&mut self, check: &Check<'_>) -> Result<Readback, Fault> {
        let r = self.read_checked(check)?;
        check
            .same_hardware_and_request(&r)
            .then_some(r)
            .ok_or(Fault::Readback)
    }

    fn ack(reply: Reply) -> Result<(), Fault> {
        match reply {
            Reply::Confirmed => Ok(()),
            Reply::Refused => Err(Fault::Refused),
            Reply::Uncertain => Err(Fault::Uncertain),
        }
    }

    fn submit(
        &mut self,
        check: &Check<'_>,
        from: [u16; 4],
        plan: &ClockPlan,
    ) -> Result<Readback, Fault> {
        if plan.mixed_direction(from) || plan.required_uv > check.view.rail_uv {
            return Err(Fault::Replan);
        }
        let descending = plan.ndiv.iter().zip(from).all(|(&n, old)| n <= old);
        self.ready()?;
        Self::ack(self.link.hold())?;
        // A clean refusal or a changed vote still owes one release. An
        // ambiguous post may still be outstanding: fence without a new RPC.
        let result = (|| {
            self.ready()?;
            Self::ack(self.link.validate(plan))?;
            if self.observe(check)?.ndiv != from {
                return Err(Fault::Readback);
            }
            self.ready()?;
            Self::ack(self.link.change(plan, descending))
        })();
        if let Err(e @ (Fault::LinkLost | Fault::Uncertain | Fault::Readback)) = result {
            return Err(e);
        }
        self.ready()?;
        if self.link.release() != Reply::Confirmed {
            return Err(Fault::Release);
        }
        if result == Err(Fault::Refused) {
            let r = self.after_change(check)?;
            if r.ndiv != from {
                return Err(Fault::Readback);
            }
        }
        result?;

        // Require two matching hardware observations, including
        // when deciding whether a partial increase can be reversed.
        let mut previous = None;
        for poll in 0..=4 {
            if poll != 0 {
                self.link.wait_for_readback();
            }
            let r = self.after_change(check)?;
            if previous == Some(r.ndiv) && (r.ndiv == plan.ndiv || poll == 4) {
                return Ok(r);
            }
            previous = Some(r.ndiv);
        }
        Err(Fault::Readback)
    }

    fn publish(&mut self, check: &Check<'_>, r: &Readback) -> Result<(), Fault> {
        self.ready()?;
        if self.link.notify(r.reported_clocks()) != Reply::Confirmed {
            return Err(Fault::Notification);
        }
        let live = self.after_change(check)?;
        if live.ndiv != r.ndiv {
            return Err(Fault::Readback);
        }
        Ok(())
    }

    fn apply(
        &mut self,
        from: [u16; 4],
        check: &Check<'_>,
        plan: ClockPlan,
    ) -> Result<Outcome, Fault> {
        if self.observe(check)?.ndiv != from {
            return Err(Fault::Readback);
        }
        if plan.ndiv == from {
            return Ok(Outcome::Unchanged);
        }
        let observed = self.submit(check, from, &plan)?;
        if observed.ndiv == plan.ndiv {
            self.publish(check, &observed)?;
            return Ok(Outcome::Applied(plan));
        }

        // Never undo a power/thermal downstep by raising a clock. A rollback
        // requires a known intermediate on an upward path and a fresh plan
        // reproducing the last confirmed tuple at the same voltage.
        let partial = observed.ndiv;
        if partial == from || (0..4).any(|i| !(from[i]..=plan.ndiv[i]).contains(&partial[i])) {
            return Err(Fault::Readback);
        }
        let restore = check
            .profile
            .plan(check.view, boost::ndiv_to_khz(from[GPC]))
            .filter(|old| old.ndiv == from)
            .ok_or(Fault::Readback)?;
        let restored = self
            .submit(check, partial, &restore)
            .map_err(|_| Fault::RecoveryRequired)?;
        if restored.ndiv != from {
            return Err(Fault::RecoveryRequired);
        }
        self.publish(check, &restored)?;
        Ok(Outcome::RolledBack(restored))
    }
}

#[cfg(test)]
mod tests;
