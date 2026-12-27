//! MMU software prefix sourced from its actual owned canonical PF parent.
//! Missing real engine/configuration children stop dispatch before BAR2 use.
use crate::{
    pf_software::PfSoftware,
    registry::{CompleteRegistry, LinuxRegistry, NbsiRegistry},
    system_os::OsReference,
};
use core::{mem::ManuallyDrop, num::NonZeroU64};
use nv_rs_core::{
    gpu::pf_construct::Profile,
    mmu::{
        bar2::{Error as FormatError, Formats},
        init::{self, GpuProperties, Initialization},
    },
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dependency {
    SystemOsLink,
    SystemOsOwner,
    RegistryOwner,
    NbsiRegistryOwner,
    MemoryManagerOwner,
    BoardDemandOwners,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Parent(i32),
    State(init::Error),
    Format(FormatError),
    ForeignParent,
    Registry(crate::registry::Error),
    Closed,
    Missing(Dependency),
}
/// Embedded child: the enclosing KernelGpu keeps PfSoftware and its allocations
/// alive until this MMU child is retired. No self-referential GpuLease is held.
pub struct MmuInitialization {
    parent: NonZeroU64,
    profile: Profile,
    state: Initialization,
    formats: Formats,
    blocked: Option<Dependency>,
    platform_handle: u64,
    os: Option<OsReference>,
    registry: Option<ManuallyDrop<LinuxRegistry>>,
    closed: bool,
}
impl MmuInitialization {
    /// Executes the selected Rust MMU format/property prefix from the successful
    /// canonical PF constructor. Actual runtime selection comes from that owner's
    /// Constructed proof; it is not guessed from PCI/boot identity.
    pub fn prepare_prefix(parent: &PfSoftware) -> Result<Self, Error> {
        let profile = parent.profile().map_err(Error::Parent)?;
        let logical = parent.logical_base().map_err(Error::Parent)?;
        let properties = parent
            .with_image(GpuProperties::pending_from_image)
            .map_err(Error::Parent)?
            .map_err(Error::State)?;
        let state = Initialization::construct_selected(profile.runtime, properties)
            .map_err(Error::State)?;
        let formats =
            Formats::initialize_selected(profile.runtime, 65536).map_err(Error::Format)?;
        Ok(Self {
            parent: logical,
            profile,
            state,
            formats,
            blocked: None,
            platform_handle: 0,
            os: None,
            registry: None,
            closed: false,
        })
    }
    /// Concrete parent-dispatch continuation. A canonical address is ONLY an
    /// object handle; it is never dereferenced as a host pointer. Ok means
    /// registry execution may begin, not initialized MMU or BAR2 readiness.
    /// The actual lookup decides whether NBSI fallback is required.
    pub fn advance_parent(&mut self, parent: &PfSoftware) -> Result<(), Error> {
        if self.closed {
            return Err(Error::Closed);
        }
        if parent.logical_base().map_err(Error::Parent)? != self.parent
            || parent.profile().map_err(Error::Parent)? != self.profile
        {
            return Err(Error::ForeignParent);
        }
        self.platform_handle = parent
            .with_image(|bytes| nv_rs_core::le::idx::u64(bytes, 0x1e60))
            .map_err(Error::Parent)?;
        let missing = if self
            .os
            .as_ref()
            .is_some_and(|os| os.logical_base().get() == self.platform_handle)
        {
            match self.state.phase() {
                init::Phase::Configured => Dependency::MemoryManagerOwner,
                init::Phase::Ready => Dependency::BoardDemandOwners,
                init::Phase::Failed => return Err(Error::State(init::Error::State)),
                _ if self.registry.is_some() => {
                    self.blocked = None;
                    return Ok(());
                }
                _ => Dependency::RegistryOwner,
            }
        } else if self.platform_handle == 0 {
            Dependency::SystemOsLink
        } else {
            Dependency::SystemOsOwner
        };
        self.blocked = Some(missing);
        Err(Error::Missing(missing))
    }
    /// Attach the same retained SYS OBJOS reference installed in this actual
    /// canonical GPU. Equality checks the parent link, never dereferences it.
    pub fn attach_system_os(
        &mut self,
        parent: &PfSoftware,
        os: OsReference,
    ) -> Result<(), (Error, OsReference)> {
        let result = (|| {
            if parent.logical_base().map_err(Error::Parent)? != self.parent {
                return Err(Error::ForeignParent);
            }
            let link = parent
                .with_image(|image| nv_rs_core::le::idx::u64(image, 0x1e60))
                .map_err(Error::Parent)?;
            if link != os.logical_base().get() {
                return Err(Error::ForeignParent);
            }
            Ok(())
        })();
        if let Err(e) = result {
            return Err((e, os));
        }
        if let Err(e) = self.state.attach_system_os(&os.state()) {
            return Err((Error::State(e), os));
        }
        self.os = Some(os);
        self.blocked = Some(Dependency::RegistryOwner);
        Ok(())
    }
    pub fn attach_registry(
        &mut self,
        parent: &PfSoftware,
        registry: LinuxRegistry,
    ) -> Result<(), (Error, LinuxRegistry)> {
        if self.closed || self.registry.is_some() {
            return Err((Error::Closed, registry));
        }
        if let Err(e) = registry.validate_parent(parent) {
            return Err((Error::Registry(e), registry));
        }
        if parent.logical_base().map_err(Error::Parent) != Ok(self.parent) {
            return Err((Error::ForeignParent, registry));
        }
        self.registry = Some(ManuallyDrop::new(registry));
        self.blocked = Some(Dependency::NbsiRegistryOwner);
        Ok(())
    }
    /// Execute the actual base lookup and only the required NBSI branch. A
    /// missing NBSI owner is outer unavailability, never executed not-found.
    pub fn configure_registry(
        &mut self,
        parent: &PfSoftware,
        nbsi: Option<&mut dyn NbsiRegistry>,
    ) -> Result<(), Error> {
        if self.closed {
            return Err(Error::Closed);
        }
        if parent.logical_base().map_err(Error::Parent)? != self.parent {
            return Err(Error::ForeignParent);
        }
        let mut properties = parent
            .with_image(GpuProperties::pending_from_image)
            .map_err(Error::Parent)?
            .map_err(Error::State)?;
        properties.attach_system_os(
            &self
                .os
                .as_ref()
                .ok_or(Error::Missing(Dependency::SystemOsOwner))?
                .state(),
        );
        self.state
            .refresh_parent_properties(properties)
            .map_err(Error::State)?;
        let base = self
            .registry
            .as_mut()
            .ok_or(Error::Missing(Dependency::RegistryOwner))?;
        let mut lookup = CompleteRegistry::new(base, parent, nbsi);
        let result = self.state.configure(&mut lookup);
        if lookup.missing_nbsi() {
            self.blocked = Some(Dependency::NbsiRegistryOwner);
            return Err(Error::Missing(Dependency::NbsiRegistryOwner));
        }
        if let Some(error) = lookup.last_base_error() {
            self.blocked = None;
            return Err(Error::Registry(error));
        }
        result.map_err(Error::State)?;
        self.blocked = Some(Dependency::MemoryManagerOwner);
        Ok(())
    }
    /// CPU-only prefix cleanup. Retain the actual registry and SYS references
    /// whenever the Linux backend refuses cleanup; no graph child is dropped.
    pub fn close(&mut self) -> Result<(), Error> {
        if let Some(registry) = self.registry.as_mut() {
            registry.close().map_err(Error::Registry)?;
        }
        if let Some(mut registry) = self.registry.take() {
            // SAFETY: `registry.close()` succeeded above and `Option::take()` moved ownership
            // exclusively to this local, so dropping it once cannot alias or double-drop.
            unsafe { ManuallyDrop::drop(&mut registry) }
        }
        self.os = None;
        self.closed = true;
        Ok(())
    }
    pub fn registry_status(&self) -> Option<(init::Key, nv_rs_abi::NvStatus)> {
        self.registry.as_ref().and_then(|r| r.last_base_status())
    }
    pub fn blocked(&self) -> Option<Dependency> {
        self.blocked
    }
    pub fn phase(&self) -> init::Phase {
        self.state.phase()
    }
    pub fn software_max_va_bytes(&self) -> u64 {
        self.state.max_va_bytes()
    }
    pub fn software_format_version(&self) -> Option<u32> {
        self.formats.default_format().ok().map(|f| f.version())
    }
    /// Readiness is deliberately unavailable until actual parent children finish
    /// StateInit and whole-board contributions. Initial64K is not final policy.
    pub fn configured_big_page(&self) -> Option<u64> {
        self.state.configured_big_page()
    }
}
