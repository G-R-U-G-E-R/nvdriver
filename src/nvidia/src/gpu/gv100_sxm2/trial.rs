//! SD-271. The only producer of clock acknowledgments is the FBQ owner.
//! The low byte always names the previously observed divider, never a target.
use core::sync::atomic::{AtomicU64, Ordering};

const READY: u64 = 1;
const NEXT: u64 = 2;
const PROBE: u64 = 3;
const COMMIT: u64 = 4;
const DONE: u64 = 5;
const ABORT: u64 = 6;
const LEASE_NS: u64 = 20_000_000_000;

#[derive(Default)]
pub struct Mailbox {
    state: AtomicU64,
    first_deadline: AtomicU64,
}

impl Mailbox {
    pub const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            first_deadline: AtomicU64::new(0),
        }
    }

    pub fn status(&self) -> u64 {
        self.state.load(Ordering::Acquire)
    }

    pub fn pending(&self) -> bool {
        matches!((self.status() >> 8) & 255, NEXT | PROBE | COMMIT | ABORT)
    }

    /// Cancellation is terminal for submissions, but still fences peers.
    pub fn awaiting_recovery(&self) -> bool {
        (self.status() >> 8) & 255 == ABORT
    }

    /// The caller excludes new submissions. Race the worker's acknowledgement
    /// without overwriting an already committed selection or an idle lease.
    pub fn revoke_uncommitted(&self) {
        let _ = self
            .state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                matches!((word >> 8) & 255, NEXT | PROBE | COMMIT)
                    .then_some((word & !0xff00) | ABORT << 8)
            });
    }

    /// Called under the shared slot lock. A peer can delay new work, but
    /// never prevent cancellation of a command already in flight.
    pub fn submit_exclusive(&self, word: u64, now: u64, other_pending: bool) -> bool {
        (!other_pending || (word >> 8) & 255 == ABORT) && self.submit(word, now)
    }

    fn replace(&self, before: u64, after: u64) -> bool {
        self.state
            .compare_exchange(before, after, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub fn submit(&self, word: u64, now: u64) -> bool {
        let old = self.status();
        if old == 0 || (old ^ word) & !0xff00 != 0 {
            return false;
        }
        let from = (old >> 8) & 255;
        let op = (word >> 8) & 255;
        // A worker stalled before the first tick must not grant an old
        // request a new lease when it resumes. Only the first writer wins.
        if from == READY
            && op == NEXT
            && self
                .first_deadline
                .compare_exchange(
                    0,
                    now.saturating_add(LEASE_NS),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
        {
            return false;
        }
        matches!(
            (from, op),
            (READY | PROBE, NEXT) | (PROBE, COMMIT) | (NEXT | PROBE | COMMIT, ABORT)
        ) && self.replace(old, word)
    }

    pub fn close(&self) {
        self.state.store(0, Ordering::Release);
    }
}

pub struct Lease<'a> {
    slot: &'a Mailbox,
    token: u64,
    deadline: u64,
}

impl<'a> Lease<'a> {
    pub fn open(slot: &'a Mailbox, nonce: u64) -> Option<Self> {
        let token = nonce & !0xffff;
        if token == 0
            || slot.first_deadline.load(Ordering::Acquire) != 0
            || !slot.replace(0, token | READY << 8 | 65)
        {
            return None;
        }
        Some(Self {
            slot,
            token,
            deadline: u64::MAX,
        })
    }

    fn phase(&self, current: u8, now: u64) -> u64 {
        let word = self.slot.status();
        if (word & !0xff00) != (self.token | u64::from(current)) || now >= self.deadline {
            return ABORT;
        }
        let phase = (word >> 8) & 255;
        if phase == NEXT && current == 65 && now >= self.slot.first_deadline.load(Ordering::Acquire)
        {
            return ABORT;
        }
        phase
    }

    pub fn advancing(&self, current: u8, now: u64) -> bool {
        self.deadline != u64::MAX && self.phase(current, now) == NEXT
    }

    pub fn cancelled(&self, current: u8, now: u64) -> bool {
        self.phase(current, now) == ABORT
    }

    /// Called only on fresh PMGR samples. Idle at factory and a final,
    /// verified selection need no lease. A stalled request cannot renew it.
    pub fn observe(&mut self, current: u8, now: u64) -> bool {
        match self.phase(current, now) {
            ABORT => false,
            NEXT if self.deadline == u64::MAX => {
                self.deadline = self.slot.first_deadline.load(Ordering::Acquire);
                true
            }
            COMMIT => {
                let id = self.token | u64::from(current);
                let done = self.slot.replace(id | COMMIT << 8, id | DONE << 8);
                if done {
                    self.deadline = u64::MAX;
                }
                done
            }
            _ => true,
        }
    }

    /// After PLL survey, PERF retirement and a second independent readback.
    pub fn applied(&mut self, old: u8, new: u8, now: u64) -> bool {
        if new <= old
            || !self.advancing(old, now)
            || !self.slot.replace(
                self.token | NEXT << 8 | u64::from(old),
                self.token | PROBE << 8 | u64::from(new),
            )
        {
            return false;
        }
        self.deadline = now.saturating_add(LEASE_NS);
        true
    }

    pub fn close(&self) {
        self.slot.close();
    }

    /// Keep a non-admitting, pending state even after the worker drops its
    /// lease. Only verified recovery may release this slot with Mailbox::close.
    pub fn retain_recovery(&self, current: u8) {
        self.slot.state.store(
            self.token | ABORT << 8 | u64::from(current),
            Ordering::Release,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sxm2_lease_rejects_replayed_or_forged_ack_and_stale_commit() {
        let m = Mailbox::new();
        let mut l = Lease::open(&m, 1 << 16).unwrap();
        let cmd = |op: u64, n: u64| (1u64 << 16) | op << 8 | n;
        assert!(!m.submit(cmd(PROBE, 70u64), 0));
        assert!(m.submit(cmd(NEXT, 65), 0));
        assert!(!m.submit(cmd(NEXT, 65), 1));
        assert!(l.observe(65, 1));
        assert!(l.applied(65, 70, 2));
        assert!(!m.submit(cmd(NEXT, 65), 3));
        assert!(m.submit(cmd(COMMIT, 70), 4));
        assert!(!l.observe(70, LEASE_NS + 2));
        l.close();
        assert!(Lease::open(&m, 2 << 16).is_none());
        let other = Mailbox::new();
        let mut new = Lease::open(&other, 2 << 16).unwrap();
        assert!(!other.submit(cmd(NEXT, 65), 5));
        assert!(other.submit((2 << 16) | NEXT << 8 | 65, 5));
        assert!(!new.observe(65, LEASE_NS + 5));
        assert!(!new.advancing(65, LEASE_NS + 6));
    }

    #[test]
    fn sxm2_cancel_reserves_peer_admission_until_recovery() {
        let a = Mailbox::new();
        let b = Mailbox::new();
        let mut first = Lease::open(&a, 1 << 16).unwrap();
        let _second = Lease::open(&b, 2 << 16).unwrap();
        b.revoke_uncommitted();
        assert_eq!(b.status(), (2 << 16) | READY << 8 | 65);
        let next = |slot: &Mailbox| (slot.status() & !0xff00) | NEXT << 8;
        assert!(a.submit_exclusive(next(&a), 1, b.pending()));
        assert!(!a.awaiting_recovery());
        assert!(first.observe(65, 2));
        assert!(first.applied(65, 70, 3));
        assert!(a.submit_exclusive((1 << 16) | ABORT << 8 | 70, 4, true));
        first.retain_recovery(70);
        assert!(a.awaiting_recovery());
        assert!(!b.submit_exclusive(next(&b), 5, a.pending()));
        assert!(!a.submit(next(&a), 5));
        assert!(!first.applied(70, 74, 6));
        a.close();
        assert!(b.submit_exclusive(next(&b), 7, a.pending()));
    }

    #[test]
    fn sxm2_cancel_wins_against_late_ack_and_commit_is_terminal() {
        for cancel in [false, true] {
            let m = Mailbox::new();
            let mut l = Lease::open(&m, 1 << 16).unwrap();
            assert!(!m.pending());
            let send = |op: u64| m.submit((m.status() & !0xff00) | op << 8, 0);
            assert!(send(NEXT));
            assert!(m.pending());
            assert!(l.observe(65, 1));
            assert!(l.applied(65, 70, 2));
            if cancel {
                assert!(send(NEXT) && send(ABORT));
                assert!(!l.applied(70, 74, 3));
                assert!(l.cancelled(70, 4));
                assert!(m.pending());
            } else {
                assert!(send(COMMIT));
                assert!(l.observe(70, 3));
                m.revoke_uncommitted();
                assert!(!l.cancelled(70, LEASE_NS + 4));
                assert!(!m.pending());
                assert!(!send(NEXT));
            }
        }
    }
}
