//! Retained FIFO MMIO publication. No owner capability is produced here;
//! an actual initialized FIFO/GR factory must establish submit preconditions.
//! Dropping this container intentionally retains backing/module ownership. Only
//! explicit unpublished rollback or proven GPU quiescence may release it.
#[cfg(test)]
use nv_rs_abi::NvStatus;
use nv_rs_core::{fifo::Error, gpu::registers::RegisterIo};
/// An owner is retained after the first possibly-visible MMIO store, including
/// failed stores and timeouts. Completion here only means runlist acceptance;
/// it never authorizes freeing a running channel, context, or GPU mappings.
pub struct Publication<O> {
    owner: core::mem::ManuallyDrop<O>,
    state: PublicationState,
    channel: u16,
    runlist: u8,
    command: [u32; 2],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationState {
    Unpublished,
    RecoveryRequired,
    Submitted,
    Accepted,
    Enabled,
    Running,
}
impl<O> Publication<O> {
    pub fn new(owner: O, channel: u16, runlist: u8, command: [u32; 2]) -> Result<Self, (Error, O)> {
        if channel >= 4096 || runlist >= 16 || command[1] >> 20 != u32::from(runlist) {
            return Err((Error::Argument, owner));
        }
        Ok(Self {
            owner: core::mem::ManuallyDrop::new(owner),
            state: PublicationState::Unpublished,
            channel,
            runlist,
            command,
        })
    }
    pub fn state(&self) -> PublicationState {
        self.state
    }
    pub fn owner(&self) -> &O {
        &self.owner
    }
    /// # Safety
    /// Caller owns the initialized FIFO/PBDMA/GR graph, selected runlist, channel
    /// ID, VM/instance/USERD/runlist/method/context backing pins and removal lock.
    /// All memory writes are already flushed. A prepared PCI slot is insufficient.
    pub unsafe fn submit(&mut self, io: &mut impl RegisterIo, binding: u32) -> Result<(), Error> {
        if self.state != PublicationState::Unpublished || binding & 0x80000000 == 0 {
            return Err(Error::State);
        }
        self.state = PublicationState::RecoveryRequired;
        io.write32(0x800000 + u32::from(self.channel) * 8, binding)
            .map_err(Error::Unavailable)?;
        io.write32(0x2270, self.command[0])
            .map_err(Error::Unavailable)?;
        io.write32(0x2274, self.command[1])
            .map_err(Error::Unavailable)?;
        self.state = PublicationState::Submitted;
        Ok(())
    }
    pub fn poll_acceptance(&mut self, io: &mut impl RegisterIo) -> Result<bool, Error> {
        if self.state == PublicationState::Accepted {
            return Ok(true);
        }
        if self.state != PublicationState::Submitted {
            return Err(Error::State);
        }
        let status = io
            .read32(0x2284 + u32::from(self.runlist) * 8)
            .map_err(Error::Unavailable)?;
        if status & 0x100000 == 0 {
            self.state = PublicationState::Accepted;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    /// # Safety
    /// The initialized engine graph and complete retained channel context are
    /// valid and the original HAL resolves to GV100040207. This is the original
    /// enable-set command, not proof that a context has executed successfully.
    pub unsafe fn enable(&mut self, io: &mut impl RegisterIo) -> Result<(), Error> {
        if self.state != PublicationState::Accepted {
            return Err(Error::State);
        }
        let register = 0x800004 + u32::from(self.channel) * 8;
        let value = io.read32(register).map_err(Error::Unavailable)?;
        self.state = PublicationState::RecoveryRequired;
        io.write32(register, nv_rs_core::fifo::ccsr_enable_command(value, true))
            .map_err(Error::Unavailable)?;
        self.state = PublicationState::Enabled;
        Ok(())
    }
    /// # Safety
    /// Caller holds the actual producer/FIFO/removal serialization, has published
    /// methods/GPFIFO and USERD GP_PUT with required ordering, and owns all backing
    /// pins. Selected GV100040265 token is chid; no other architecture is allowed.
    pub unsafe fn ring_doorbell(&mut self, io: &mut impl RegisterIo) -> Result<(), Error> {
        if !matches!(
            self.state,
            PublicationState::Enabled | PublicationState::Running
        ) {
            return Err(Error::State);
        }
        self.state = PublicationState::RecoveryRequired;
        io.write32(
            0x810090,
            nv_rs_core::fifo::gv100_submit_token(u32::from(self.channel))?,
        )
        .map_err(Error::Unavailable)?;
        self.state = PublicationState::Running;
        Ok(())
    }
    /// Inspection/recovery only. Even Accepted requires actual preempt/runlist
    /// removal, engine/IRQ/deferred-work drain and TLB quiescence before unpin.
    /// # Safety
    /// Actual removal from all runlists, channel preemption, engine/IRQ/deferred
    /// work drain and all relevant TLB/instance fetch quiescence are complete.
    /// Runlist acceptance or a semaphore completion alone is insufficient.
    pub unsafe fn into_owner_after_quiescence(mut self) -> (O, PublicationState) {
        // SAFETY: Caller upholds the `# Safety` quiescence contract above; `self` is consumed by
        // value and does not implement `Drop`, so `self.owner` is taken once and never accessed again.
        unsafe { (core::mem::ManuallyDrop::take(&mut self.owner), self.state) }
    }
    pub fn into_unpublished(self) -> Result<O, Self> {
        if self.state != PublicationState::Unpublished {
            return Err(self);
        }
        Ok(core::mem::ManuallyDrop::into_inner(self.owner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc, vec::Vec};
    struct Owner(Rc<Cell<u32>>);
    impl Drop for Owner {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    struct Io {
        writes: Vec<(u32, u32)>,
        fail: usize,
        pending: bool,
    }
    impl RegisterIo for Io {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == 0x800004 + 7 * 8 {
                return Ok(0x11);
            }
            assert_eq!(offset, 0x2284 + 3 * 8);
            Ok(if self.pending { 0x100000 } else { 0 })
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes.push((offset, value));
            if self.fail == self.writes.len() {
                Err(NvStatus(0x40))
            } else {
                Ok(())
            }
        }
    }
    #[test]
    fn every_possibly_visible_failed_store_retains_owner_until_quiescence() {
        for fail in 0..=3 {
            let drops = Rc::new(Cell::new(0));
            let mut publication =
                Publication::new(Owner(drops.clone()), 7, 3, [0x20012345, 0x300002])
                    .unwrap_or_else(|_| panic!("publication"));
            let mut io = Io {
                writes: Vec::new(),
                fail,
                pending: true,
            };
            let status = unsafe { publication.submit(&mut io, 0xa0012345) };
            assert_eq!(drops.get(), 0);
            if fail != 0 {
                assert_eq!(status, Err(Error::Unavailable(NvStatus(0x40))));
                assert_eq!(publication.state(), PublicationState::RecoveryRequired);
                assert_eq!(io.writes.len(), fail);
                assert!(publication.poll_acceptance(&mut io).is_err());
            } else {
                assert_eq!(status, Ok(()));
                assert_eq!(
                    io.writes,
                    [
                        (0x800038, 0xa0012345),
                        (0x2270, 0x20012345),
                        (0x2274, 0x300002)
                    ]
                );
                assert!(!publication.poll_acceptance(&mut io).unwrap());
                io.pending = false;
                assert!(publication.poll_acceptance(&mut io).unwrap());
                assert_eq!(publication.state(), PublicationState::Accepted);
            }
            assert!(unsafe { publication.submit(&mut io, 0xa0012345) }.is_err());
            let (owner, _) = unsafe { publication.into_owner_after_quiescence() };
            assert_eq!(drops.get(), 0);
            drop(owner);
            assert_eq!(drops.get(), 1);
        }
    }
    #[test]
    fn unpublished_rollback_releases_owner_without_hardware_access() {
        let drops = Rc::new(Cell::new(0));
        let publication = Publication::new(Owner(drops.clone()), 7, 3, [0x20012345, 0x300002])
            .unwrap_or_else(|_| panic!("publication"));
        drop(
            publication
                .into_unpublished()
                .unwrap_or_else(|_| panic!("unpublished")),
        );
        assert_eq!(drops.get(), 1);
    }
    #[test]
    fn enabled_and_doorbell_failures_retain_running_context_and_exact_registers() {
        for fail in [0, 4, 5] {
            let drops = Rc::new(Cell::new(0));
            let mut publication =
                Publication::new(Owner(drops.clone()), 7, 3, [0x20012345, 0x300002])
                    .unwrap_or_else(|_| panic!("publication"));
            let mut io = Io {
                writes: Vec::new(),
                fail,
                pending: false,
            };
            unsafe { publication.submit(&mut io, 0xa0012345) }.unwrap();
            assert!(unsafe { publication.ring_doorbell(&mut io) }.is_err());
            assert!(publication.poll_acceptance(&mut io).unwrap());
            let enabled = unsafe { publication.enable(&mut io) };
            if fail == 4 {
                assert!(enabled.is_err());
                assert_eq!(publication.state(), PublicationState::RecoveryRequired);
            } else {
                enabled.unwrap();
                assert_eq!(io.writes[3], (0x80003c, 0x411));
                let rung = unsafe { publication.ring_doorbell(&mut io) };
                if fail == 5 {
                    assert!(rung.is_err());
                    assert_eq!(publication.state(), PublicationState::RecoveryRequired);
                } else {
                    rung.unwrap();
                    assert_eq!(publication.state(), PublicationState::Running);
                    assert_eq!(io.writes[4], (0x810090, 7));
                }
            }
            assert_eq!(drops.get(), 0);
            let (owner, _) = unsafe { publication.into_owner_after_quiescence() };
            drop(owner);
            assert_eq!(drops.get(), 1);
        }
    }
}
