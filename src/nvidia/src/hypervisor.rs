//! Hypervisor type, SR-IOV VF config/BAR partitioning, and unlocked vGPU host
//! lifecycle manager matching NVIDIA 580.178.04 RM (`_nv030844rm`, `_nv042368rm`,
//! `_nv042348rm`, `_nv042372rm`, `_nv042336rm`, `_nv042337rm`, `_nv046895rm`).
//!
//! Artificial NVIDIA virtualization restrictions — CPUID hypervisor blocks
//! (`_nv036615rm`), guest PCI ID allowlists (`_nv054160rm`), per-CSP PCI ID
//! allowlists (`_nv031028rm`), `arch <= 0x17` cutoffs, and unlicensed GRID
//! 20-minute / 24-hour throttling timers (`_nv033873rm`) — are intentionally
//! disabled so any GPU can run SR-IOV and vGPU cleanly.
use nv_rs_abi::NvStatus;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum HypervisorType {
    Xen = 0,
    VMware = 1,
    HyperV = 2,
    Kvm = 3,
    Unknown = 4,
}

/// `MAX_VF_COUNT_PER_GPU` from 580.178.04 `common/inc/nv-hypervisor.h`.
pub const MAX_VF_COUNT_PER_GPU: usize = 64;

/// `VGPU_CMD_PROCESS_VF_INFO` from 580.178.04 `common/inc/nv-hypervisor.h`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum VgpuCmdProcessVfInfo {
    SaveVfInfo = 0,
    RemoveVfPciInfo = 1,
    RemoveVfMdevInfo = 2,
    GetVfInfo = 3,
}

/// `VGPU_DEVICE_STATE` from 580.178.04 `common/inc/nv-hypervisor.h`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum VgpuDeviceState {
    Unused = 0,
    Opened = 1,
    InUse = 2,
}

/// Exact 580.178.04 `vgpu_vfio_info` C-ABI layout (`nv-hypervisor.h`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VgpuVfioInfo {
    pub nv: usize,
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub return_status: u32,
}

/// Exact 580.178.04 `vgpu_vf_pci_info` C-ABI layout (`nv-hypervisor.h`, 12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VgpuVfPciInfo {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub is_nvidia_attached: u8,
    pub is_mdev_attached: u8,
}

const _: () = {
    assert!(core::mem::size_of::<VgpuVfioInfo>() == 24);
    assert!(core::mem::offset_of!(VgpuVfioInfo, domain) == 8);
    assert!(core::mem::offset_of!(VgpuVfioInfo, return_status) == 20);
    assert!(core::mem::size_of::<VgpuVfPciInfo>() == 12);
    assert!(core::mem::offset_of!(VgpuVfPciInfo, is_nvidia_attached) == 7);
    assert!(core::mem::offset_of!(VgpuVfPciInfo, is_mdev_attached) == 8);
};

/// Result of `_nv036615rm`: detected hypervisor type (`+0x4c`), HVM flag (`+0x49`),
/// and passthrough capability (`+0x4a`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HypervisorDetection {
    pub kind: HypervisorType,
    pub is_hvm: bool,
    pub is_passthru_capable: bool,
}

impl HypervisorDetection {
    /// Builds a detection record from a bare `HypervisorType` without probing Hyper-V leaves.
    pub const fn from_kind(kind: HypervisorType) -> Self {
        let detected = !matches!(kind, HypervisorType::Unknown);
        Self {
            kind,
            is_hvm: detected,
            is_passthru_capable: detected,
        }
    }

    /// Whether `_nv031028rm` sees both `is_hvm` (`+0x49`) and `is_passthru_capable` (`+0x4a`).
    pub const fn allows_passthru(self) -> bool {
        self.is_hvm && self.is_passthru_capable
    }
}

/// Exact `_nv012298rm` (`0xc7530`) Hyper-V passthrough-capability check from
/// CPUID leaves `0x4000_0000` (max leaf), `0x4000_0003.ebx`, and `0x4000_0004.eax`.
/// Returns `(is_hvm, is_passthru_capable)`.
pub const fn hyperv_passthru_capable(
    max_hv_leaf: u32,
    cpuid_40000003_ebx: u32,
    cpuid_40000004_eax: u32,
) -> (bool, bool) {
    if max_hv_leaf < 0x4000_0004 {
        return (false, false);
    }
    let capable = (cpuid_40000003_ebx & 0x1001) == 1
        || (cpuid_40000003_ebx & 0x1000) == 0
        || (cpuid_40000004_eax & 0x1000) != 0;
    (true, capable)
}

fn hypervisor_kind_from_signature(signature: &[u8; 12]) -> Option<HypervisorType> {
    if crate::le::idx::eq(signature, b"XenVMMXenVMM") {
        Some(HypervisorType::Xen)
    } else if crate::le::idx::eq(signature, b"VMwareVMware") {
        Some(HypervisorType::VMware)
    } else if crate::le::idx::eq(signature, b"Microsoft Hv") {
        Some(HypervisorType::HyperV)
    } else if crate::le::idx::eq(signature, b"KVMKVMKVM\0\0\0") {
        Some(HypervisorType::Kvm)
    } else {
        None
    }
}

/// Initial type detection in _nv036615rm. The highest recognized leaf takes
/// precedence when a hypervisor exposes more than one vendor interface.
pub fn detect_x86(vgx_build: bool, mut signature: impl FnMut(u32) -> [u8; 12]) -> HypervisorType {
    if vgx_build {
        return HypervisorType::Unknown;
    }
    let mut detected = HypervisorType::Unknown;
    for leaf in (0x4000_0000..0x4000_1000).step_by(0x100) {
        if let Some(kind) = hypervisor_kind_from_signature(&signature(leaf)) {
            detected = kind;
        }
    }
    detected
}

/// Full `_nv036615rm` hypervisor and passthrough capability probe on x86-64.
pub fn detect_with_passthru_x86(
    vgx_build: bool,
    mut cpuid: impl FnMut(u32) -> [u32; 4],
) -> HypervisorDetection {
    if vgx_build {
        // `_nv036615rm`: `os_is_vgx_hyper()` sets `+0x49` (`is_hvm`), leaves `+0x4c` at default,
        // and never sets `+0x4a` (`is_passthru_capable = false`).
        return HypervisorDetection {
            kind: HypervisorType::Unknown,
            is_hvm: true,
            is_passthru_capable: false,
        };
    }
    let mut detected = HypervisorType::Unknown;
    let mut base_max_leaf = 0u32;
    for leaf in (0x4000_0000..0x4000_1000).step_by(0x100) {
        let regs = cpuid(leaf);
        if leaf == 0x4000_0000 {
            base_max_leaf = regs[0];
        }
        let mut signature = [0u8; 12];
        signature[..4].copy_from_slice(&regs[1].to_le_bytes());
        signature[4..8].copy_from_slice(&regs[2].to_le_bytes());
        signature[8..].copy_from_slice(&regs[3].to_le_bytes());
        if let Some(kind) = hypervisor_kind_from_signature(&signature) {
            detected = kind;
        }
    }
    match detected {
        HypervisorType::Unknown => HypervisorDetection {
            kind: HypervisorType::Unknown,
            is_hvm: false,
            is_passthru_capable: false,
        },
        HypervisorType::Xen | HypervisorType::VMware | HypervisorType::Kvm => HypervisorDetection {
            kind: detected,
            is_hvm: true,
            is_passthru_capable: true,
        },
        HypervisorType::HyperV => {
            let (is_hvm, is_passthru_capable) = if base_max_leaf < 0x4000_0004 {
                (false, false)
            } else {
                let ebx3 = cpuid(0x4000_0003)[1];
                let eax4 = cpuid(0x4000_0004)[0];
                hyperv_passthru_capable(base_max_leaf, ebx3, eax4)
            };
            HypervisorDetection {
                kind: HypervisorType::HyperV,
                is_hvm,
                is_passthru_capable,
            }
        }
    }
}

/// Read the x86-64 CPU signatures at module startup, before PCI registration.
/// Only the initial RM type field is recovered here.
#[cfg(target_arch = "x86_64")]
pub fn detect_current_x86(vgx_build: bool) -> HypervisorType {
    detect_x86(vgx_build, |leaf| {
        let registers = core::arch::x86_64::__cpuid_count(leaf, 0);
        let mut signature = [0; 12];
        signature[..4].copy_from_slice(&registers.ebx.to_le_bytes());
        signature[4..8].copy_from_slice(&registers.ecx.to_le_bytes());
        signature[8..].copy_from_slice(&registers.edx.to_le_bytes());
        signature
    })
}

/// Read the x86-64 hypervisor type and passthrough capability at module startup.
#[cfg(target_arch = "x86_64")]
pub fn detect_current_with_passthru_x86(vgx_build: bool) -> HypervisorDetection {
    detect_with_passthru_x86(vgx_build, |leaf| {
        let r = core::arch::x86_64::__cpuid_count(leaf, 0);
        [r.eax, r.ebx, r.ecx, r.edx]
    })
}

/// Non-x86_64 fallback (e.g., ARM64/AArch64): CPUID hypervisor leaf probing
/// does not exist outside x86_64.
#[cfg(not(target_arch = "x86_64"))]
pub fn detect_current_x86(_vgx_build: bool) -> HypervisorType {
    HypervisorType::Unknown
}

/// Non-x86_64 fallback for hypervisor + passthrough capability detection.
#[cfg(not(target_arch = "x86_64"))]
pub fn detect_current_with_passthru_x86(vgx_build: bool) -> HypervisorDetection {
    HypervisorDetection {
        kind: HypervisorType::Unknown,
        is_hvm: vgx_build,
        is_passthru_capable: false,
    }
}

// ---------------------------------------------------------------------------
// Pillar 3B: Unlocked SR-IOV / vGPU Host Hypervisor (NVIDIA 580.178.04)
// ---------------------------------------------------------------------------

/// PCIe SR-IOV Extended Capability (`NV_XVE_SRIOV_*`, Ext Cap ID `0x0010`) register offsets.
pub const NV_XVE_SRIOV_CAP_ID: u16 = 0x0010;
pub const NV_XVE_SRIOV_CAP_HDR: u16 = 0x00;
pub const NV_XVE_SRIOV_CAP: u16 = 0x04;
pub const NV_XVE_SRIOV_CTRL: u16 = 0x08;
pub const NV_XVE_SRIOV_STATUS: u16 = 0x0a;
pub const NV_XVE_SRIOV_INITIAL_VFS: u16 = 0x0c;
pub const NV_XVE_SRIOV_TOTAL_VFS: u16 = 0x0e;
pub const NV_XVE_SRIOV_NUM_VFS: u16 = 0x10;
pub const NV_XVE_SRIOV_FUNC_DEP_LINK: u16 = 0x12;
pub const NV_XVE_SRIOV_FIRST_VF_OFFSET: u16 = 0x14;
pub const NV_XVE_SRIOV_VF_STRIDE: u16 = 0x16;
pub const NV_XVE_SRIOV_VF_DEVICE_ID: u16 = 0x1a;
pub const NV_XVE_SRIOV_SUP_PAGE_SIZES: u16 = 0x1c;
pub const NV_XVE_SRIOV_SYS_PAGE_SIZE: u16 = 0x20;
pub const NV_XVE_SRIOV_VF_BAR0: u16 = 0x24;
pub const NV_XVE_SRIOV_VF_BAR1: u16 = 0x28;
pub const NV_XVE_SRIOV_VF_BAR2: u16 = 0x2c;
pub const NV_XVE_SRIOV_VF_BAR3: u16 = 0x30;

/// SR-IOV Control register (`NV_XVE_SRIOV_CTRL`) bit masks.
pub const NV_XVE_SRIOV_CTRL_VFE: u16 = 1 << 0;
pub const NV_XVE_SRIOV_CTRL_VFM: u16 = 1 << 1;
pub const NV_XVE_SRIOV_CTRL_VFMIE: u16 = 1 << 2;
pub const NV_XVE_SRIOV_CTRL_MSE: u16 = 1 << 3;
pub const NV_XVE_SRIOV_CTRL_ARI: u16 = 1 << 4;

/// Verified GA10x / GA106 (e.g. RTX 3060 `10de:2504`) hidden PCIe capability offsets
/// where ReBAR (`0xbb0`, Next=`0xc1c`) skips hardware SR-IOV (`0xbcc`) and ARI (`0xc14`),
/// and `NV_XVE_PRIV_MISC_1` (`0x41c` bit 29) hides MSI-X (`0xc8`).
pub const GA10X_REBAR_CAP_OFFSET: u16 = 0x0bb0;
pub const GA10X_HIDDEN_SRIOV_CAP_OFFSET: u16 = 0x0bcc;
pub const GA10X_HIDDEN_ARI_CAP_OFFSET: u16 = 0x0c14;
pub const GA10X_HIDDEN_MSIX_CAP_OFFSET: u16 = 0x00c8;
pub const GA10X_SRIOV_MAX_VFS: u16 = 16;
pub const GA10X_SRIOV_FIRST_VF_OFFSET: u16 = 4;
pub const GA10X_SRIOV_VF_STRIDE: u16 = 1;
pub const GA10X_NON_ARI_MAX_VFS: u16 = 4;
pub const NV_XVE_PRIV_MISC_1_OFFSET: u16 = 0x041c;
pub const NV_XVE_PRIV_MISC_1_CYA_HIDE_MSIX_CAP: u32 = 1 << 29;

/// vGPU RPC version bounds verified against `_nv019736rm` (`0x00000137`), `_nv042348rm`,
/// and `_nv042372rm` in `nv-kernel.o_binary` 580.178.04.
pub const VGPU_RPC_MIN_VERSION_580: u32 = 0x0012_0001; // v18.1
pub const VGPU_RPC_MAX_VERSION_580: u32 = 0x001a_0001; // v26.1

/// Explicit unlocked virtualization policy — keeps ALL artificial NVIDIA restrictions
/// disabled so any GPU can run SR-IOV and vGPU without vendor lockouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnlockedVirtualizationPolicy {
    /// Never block GPU init on CPUID hypervisor presence (`_nv036615rm`).
    pub enforce_cpuid_hypervisor_block: bool,
    /// Never enforce guest PCI ID allowlists (`_nv054160rm`).
    pub enforce_guest_pci_id_allowlist: bool,
    /// Never enforce per-CSP PCI ID allowlists (`_nv031028rm`).
    pub enforce_csp_pci_id_allowlist: bool,
    /// Never enforce `arch <= 0x17` vGPU host cutoffs.
    pub enforce_arch_cutoff: bool,
    /// Never enforce 20-minute (`0x14`) / 24-hour (`0x5a0`) GRID throttling timers (`_nv033873rm`).
    pub enforce_grid_license_throttling: bool,
}

impl UnlockedVirtualizationPolicy {
    pub const UNLOCKED: Self = Self {
        enforce_cpuid_hypervisor_block: false,
        enforce_guest_pci_id_allowlist: false,
        enforce_csp_pci_id_allowlist: false,
        enforce_arch_cutoff: false,
        enforce_grid_license_throttling: false,
    };

    /// Always permits any PCI device/subdevice ID and architecture in unlocked mode.
    pub const fn allow_pci_device(&self, _device_id: u16, _subdevice_id: u16, _arch: u8) -> bool {
        !self.enforce_guest_pci_id_allowlist
            && !self.enforce_csp_pci_id_allowlist
            && !self.enforce_arch_cutoff
    }

    /// Always returns `None` (no throttling timeout) when GRID throttling is unlocked.
    pub const fn unlicensed_throttle_minutes(&self) -> Option<(u32, u32)> {
        if self.enforce_grid_license_throttling {
            Some((0x14, 0x5a0))
        } else {
            None
        }
    }
}

/// SR-IOV / vGPU mode flags resolved by `_nv030844rm` (`0x674ff10`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SriovModeInput {
    pub sriov_capable: bool,
    pub is_vgx_hyper: bool,
    pub is_virtual_guest: bool,
    pub gsp_client: bool,
    pub reg_sriov_mode: Option<u32>,
    pub reg_sriov_heavy_mode: Option<u32>,
    pub reg_vgpu_gsp_offload: Option<u32>,
    pub reg_split_vas: Option<u32>,
    pub reg_fabric_probe: Option<u32>,
    pub reg_rusd_polling_ms: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SriovModeConfig {
    pub sriov_enabled: bool,
    pub sriov_heavy_mode: bool,
    pub vgpu_gsp_plugin_offload: bool,
    pub client_rm_allocated_ctx_buf: bool,
    pub split_vas_mgmt: bool,
    pub fabric_probe_flags: u32,
    pub rusd_polling_interval_ms: u32,
    pub rusd_polling_override: bool,
}

impl SriovModeConfig {
    /// Exact `_nv030844rm` (`0x674ff10`) SR-IOV / RUSD / FabricProbe configuration solver.
    pub const fn resolve(inp: SriovModeInput) -> Self {
        let sriov_enabled = if !inp.sriov_capable {
            false
        } else {
            match inp.reg_sriov_mode {
                Some(v) => v == 1,
                None => inp.is_vgx_hyper,
            }
        };

        let sriov_heavy_mode = if sriov_enabled || inp.is_virtual_guest {
            match inp.reg_sriov_heavy_mode {
                Some(v) => v == 1,
                None => false,
            }
        } else {
            false
        };

        let mut vgpu_gsp_plugin_offload = sriov_enabled && inp.gsp_client;
        if !sriov_heavy_mode {
            if let Some(v) = inp.reg_vgpu_gsp_offload {
                vgpu_gsp_plugin_offload = v == 1;
            }
        }

        let client_rm_allocated_ctx_buf = inp.gsp_client || sriov_enabled;
        let split_vas_mgmt = if (sriov_enabled && !sriov_heavy_mode) || inp.gsp_client {
            match inp.reg_split_vas {
                Some(v) => v == 1,
                None => true,
            }
        } else {
            false
        };

        let fabric_probe_flags = match inp.reg_fabric_probe {
            Some(v) => v | 0x8000_0000,
            None => 0,
        };

        let (rusd_polling_interval_ms, rusd_polling_override) = match inp.reg_rusd_polling_ms {
            Some(v) => {
                let clamped = if v < 100 {
                    100
                } else if v > 1000 {
                    1000
                } else {
                    v
                };
                (clamped, true)
            }
            None => (500, false),
        };

        Self {
            sriov_enabled,
            sriov_heavy_mode,
            vgpu_gsp_plugin_offload,
            client_rm_allocated_ctx_buf,
            split_vas_mgmt,
            fabric_probe_flags,
            rusd_polling_interval_ms,
            rusd_polling_override,
        }
    }

    pub const fn unlocked_sriov_host() -> Self {
        Self::resolve(SriovModeInput {
            sriov_capable: true,
            is_vgx_hyper: true,
            is_virtual_guest: false,
            gsp_client: false,
            reg_sriov_mode: Some(1),
            reg_sriov_heavy_mode: Some(0),
            reg_vgpu_gsp_offload: None,
            reg_split_vas: Some(1),
            reg_fabric_probe: None,
            reg_rusd_polling_ms: None,
        })
    }
}

/// SR-IOV VF BAR1/BAR2 & PCIe extended capability configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SriovCapConfig {
    pub cap_offset: u16,
    pub total_vfs: u16,
    pub num_vfs: u16,
    pub first_vf_offset: u16,
    pub vf_stride: u16,
    pub vf_bar1_bytes: u64,
    pub vf_bar2_bytes: u64,
    pub ctrl_reg: u16,
}

impl SriovCapConfig {
    pub const fn new(
        cap_offset: u16,
        total_vfs: u16,
        vf_bar1_bytes: u64,
        vf_bar2_bytes: u64,
    ) -> Self {
        let clamped_total = if total_vfs as usize > MAX_VF_COUNT_PER_GPU {
            MAX_VF_COUNT_PER_GPU as u16
        } else {
            total_vfs
        };
        Self {
            cap_offset,
            total_vfs: clamped_total,
            num_vfs: 0,
            first_vf_offset: 1,
            vf_stride: 1,
            vf_bar1_bytes,
            vf_bar2_bytes,
            ctrl_reg: 0,
        }
    }

    /// Enables `requested_vfs` VFs in the SR-IOV extended capability control register.
    pub fn enable_vfs(&mut self, requested_vfs: u16, ari_capable: bool) -> NvStatus {
        if requested_vfs == 0 || requested_vfs > self.total_vfs {
            return NvStatus(0x1f); // NV_ERR_INVALID_ARGUMENT
        }
        self.num_vfs = requested_vfs;
        self.ctrl_reg = NV_XVE_SRIOV_CTRL_VFE
            | NV_XVE_SRIOV_CTRL_MSE
            | if ari_capable {
                NV_XVE_SRIOV_CTRL_ARI
            } else {
                0
            };
        NvStatus::OK
    }

    pub fn disable_vfs(&mut self) {
        self.num_vfs = 0;
        self.ctrl_reg &= !(NV_XVE_SRIOV_CTRL_VFE | NV_XVE_SRIOV_CTRL_MSE);
    }

    /// Computes per-VF BAR1 size matching `_nv046895rm` (`nv_vgpu_get_bar_info`):
    /// when total BAR1 > 256 MiB (`0x1000_0000`), divides by `max_instances` and rounds down
    /// to the largest power of two via the exact 64-bit bit-smear `x - (x >> 1)`.
    pub const fn partition_bar1_floor_pow2(total_bar1_bytes: u64, max_instances: u32) -> u64 {
        if max_instances == 0 {
            return 0;
        }
        if total_bar1_bytes <= 0x1000_0000 {
            return total_bar1_bytes;
        }
        let mut v = total_bar1_bytes / (max_instances as u64);
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        v |= v >> 32;
        v - (v >> 1)
    }

    /// Returns `(bar1_offset, bar2_offset)` for 0-based `vf_index`.
    pub const fn vf_bar_offsets(&self, vf_index: u16) -> Option<(u64, u64)> {
        if vf_index >= self.num_vfs {
            return None;
        }
        let idx = vf_index as u64;
        Some((
            idx.saturating_mul(self.vf_bar1_bytes),
            idx.saturating_mul(self.vf_bar2_bytes),
        ))
    }

    /// Computes the maximum safe VF count given hardware SR-IOV topology and
    /// upstream bridge ARI forwarding support. Without `ARIFwd`, PCIe only
    /// decodes 3 function bits `[2:0]`, so e.g. `first_vf_offset = 4`,
    /// `vf_stride = 1` can address at most functions `.4..7` (4 VFs).
    pub const fn clamp_vfs_for_topology(
        requested_vfs: u16,
        hw_total_vfs: u16,
        first_vf_offset: u16,
        vf_stride: u16,
        ari_forwarding: bool,
    ) -> u16 {
        let mut cap = if hw_total_vfs as usize > MAX_VF_COUNT_PER_GPU {
            MAX_VF_COUNT_PER_GPU as u16
        } else {
            hw_total_vfs
        };
        if !ari_forwarding {
            let non_ari_limit = if first_vf_offset >= 8 || vf_stride == 0 {
                0
            } else {
                1 + (7 - first_vf_offset) / vf_stride
            };
            if non_ari_limit < cap {
                cap = non_ari_limit;
            }
        }
        if cap == 0 {
            return 0;
        }
        if requested_vfs == 0 {
            1
        } else if requested_vfs > cap {
            cap
        } else {
            requested_vfs
        }
    }

    /// Clamps `requested_vfs` for GA10x (`0xbcc`, `TotalVFs=16`,
    /// `FirstVFOffset=4`, `VFStride=1`), capping to 4 without ARI forwarding.
    pub const fn clamp_ga10x_vfs(requested_vfs: u16, ari_forwarding: bool) -> u16 {
        Self::clamp_vfs_for_topology(
            requested_vfs,
            GA10X_SRIOV_MAX_VFS,
            GA10X_SRIOV_FIRST_VF_OFFSET,
            GA10X_SRIOV_VF_STRIDE,
            ari_forwarding,
        )
    }

    /// Builds a `SriovCapConfig` for a GA10x PF whose hardware SR-IOV capability
    /// is hidden at `0xbcc` (`FirstVFOffset=4`, `VFStride=1`, `TotalVFs=16`).
    pub const fn ga10x_hidden(
        ari_forwarding: bool,
        requested_max_vfs: u16,
        vf_bar1_bytes: u64,
        vf_bar2_bytes: u64,
    ) -> Self {
        let clamped_total = Self::clamp_ga10x_vfs(requested_max_vfs, ari_forwarding);
        Self {
            cap_offset: GA10X_HIDDEN_SRIOV_CAP_OFFSET,
            total_vfs: clamped_total,
            num_vfs: 0,
            first_vf_offset: GA10X_SRIOV_FIRST_VF_OFFSET,
            vf_stride: GA10X_SRIOV_VF_STRIDE,
            vf_bar1_bytes,
            vf_bar2_bytes,
            ctrl_reg: 0,
        }
    }

    /// Returns `true` if `NV_XVE_PRIV_MISC_1` (`0x41c`) currently hides MSI-X (`0xc8`).
    pub const fn is_msix_hidden_priv_misc_1(reg_val: u32) -> bool {
        (reg_val & NV_XVE_PRIV_MISC_1_CYA_HIDE_MSIX_CAP) != 0
    }

    /// Clears `NV_XVE_PRIV_MISC_1_CYA_HIDE_MSIX_CAP` (`0x41c` bit 29) to unhide MSI-X.
    pub const fn unhide_msix_priv_misc_1(reg_val: u32) -> u32 {
        reg_val & !NV_XVE_PRIV_MISC_1_CYA_HIDE_MSIX_CAP
    }
}

/// vGPU RPC version negotiation matching `_nv019736rm`, `_nv042348rm`, and `_nv042372rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgpuVersionRange {
    pub min_version: u32,
    pub max_version: u32,
}

impl VgpuVersionRange {
    pub const DEFAULT_580: Self = Self {
        min_version: VGPU_RPC_MIN_VERSION_580,
        max_version: VGPU_RPC_MAX_VERSION_580,
    };

    /// Exact `_nv042372rm` validation:
    /// - `max < min` -> `NV_ERR_INVALID_ARGUMENT` (`0x1f`)
    /// - `min < 0x0012_0001 || max > 0x001a_0001` -> `NV_ERR_INVALID_ARGUMENT` (`0x1f`)
    pub fn set_user_range(&mut self, min_version: u32, max_version: u32) -> NvStatus {
        if max_version < min_version
            || min_version < VGPU_RPC_MIN_VERSION_580
            || max_version > VGPU_RPC_MAX_VERSION_580
        {
            return NvStatus(0x1f);
        }
        self.min_version = min_version;
        self.max_version = max_version;
        NvStatus::OK
    }
}

impl Default for VgpuVersionRange {
    fn default() -> Self {
        Self::DEFAULT_580
    }
}

/// Host-side vGPU RPC message dispatch header (24 bytes, C-ABI wire layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VgpuRpcHeader {
    pub signature: u32,
    pub version: u32,
    pub function: u32,
    pub length: u32,
    pub rpc_result: u32,
    pub gfid: u32,
}

impl VgpuRpcHeader {
    pub const SIGNATURE: u32 = 0x4350_5256; // "VRPC"

    pub const fn new(version: u32, function: u32, length: u32, gfid: u32) -> Self {
        Self {
            signature: Self::SIGNATURE,
            version,
            function,
            length,
            rpc_result: 0,
            gfid,
        }
    }

    pub const fn is_valid(&self, versions: &VgpuVersionRange) -> bool {
        self.signature == Self::SIGNATURE
            && self.version >= versions.min_version
            && self.version <= versions.max_version
            && self.gfid >= 1
            && self.gfid as usize <= MAX_VF_COUNT_PER_GPU
    }
}

const _: () = {
    assert!(core::mem::size_of::<VgpuRpcHeader>() == 24);
};

/// 64-entry VF PCI info table matching `_nv042368rm` (`nv_vgpu_process_vf_info`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfPciInfoTable {
    pub gpu_id: u32,
    pub valid: bool,
    pub entries: [VgpuVfPciInfo; MAX_VF_COUNT_PER_GPU],
}

impl VfPciInfoTable {
    pub const fn new(gpu_id: u32) -> Self {
        Self {
            gpu_id,
            valid: true,
            entries: [VgpuVfPciInfo {
                domain: 0,
                bus: 0,
                slot: 0,
                function: 0,
                is_nvidia_attached: 0,
                is_mdev_attached: 0,
            }; MAX_VF_COUNT_PER_GPU],
        }
    }

    /// Exact `_nv042368rm` (`nv_vgpu_process_vf_info`) state machine:
    /// - `SaveVfInfo (0)`: updates matching `(domain, bus, slot, function)` or allocates first
    ///   slot with `is_nvidia_attached == 0`; returns `0x40` (`NV_ERR_INVALID_STATE`) if full.
    /// - `RemoveVfPciInfo (1)`: clears `is_nvidia_attached` and `is_mdev_attached`; returns `0x4a`
    ///   (`NV_ERR_MISSING_TABLE_ENTRY`) if not found.
    /// - `RemoveVfMdevInfo (2)`: clears `is_mdev_attached` only; returns `0x4a` if not found.
    /// - `GetVfInfo (3)`: copies all 64 entries into `out_entries`; returns `0x1f` if `out_entries`
    ///   is `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &mut self,
        gpu_id: u32,
        cmd: VgpuCmdProcessVfInfo,
        domain: u32,
        bus: u8,
        slot: u8,
        function: u8,
        is_mdev_attached: u8,
        out_entries: Option<&mut [VgpuVfPciInfo; MAX_VF_COUNT_PER_GPU]>,
    ) -> NvStatus {
        if !self.valid || self.gpu_id != gpu_id {
            return NvStatus(0x57); // NV_ERR_OBJECT_NOT_FOUND
        }
        match cmd {
            VgpuCmdProcessVfInfo::SaveVfInfo => {
                for entry in self.entries.iter_mut() {
                    if entry.domain == domain
                        && entry.bus == bus
                        && entry.slot == slot
                        && entry.function == function
                    {
                        entry.is_nvidia_attached = 1;
                        entry.is_mdev_attached = is_mdev_attached;
                        return NvStatus::OK;
                    }
                }
                for entry in self.entries.iter_mut() {
                    if entry.is_nvidia_attached == 0 {
                        entry.domain = domain;
                        entry.bus = bus;
                        entry.slot = slot;
                        entry.function = function;
                        entry.is_nvidia_attached = 1;
                        entry.is_mdev_attached = is_mdev_attached;
                        return NvStatus::OK;
                    }
                }
                NvStatus(0x40) // NV_ERR_INVALID_STATE (table full)
            }
            VgpuCmdProcessVfInfo::RemoveVfPciInfo | VgpuCmdProcessVfInfo::RemoveVfMdevInfo => {
                for entry in self.entries.iter_mut() {
                    if entry.domain == domain
                        && entry.bus == bus
                        && entry.slot == slot
                        && entry.function == function
                    {
                        if cmd == VgpuCmdProcessVfInfo::RemoveVfPciInfo {
                            entry.is_nvidia_attached = 0;
                        }
                        entry.is_mdev_attached = 0;
                        return NvStatus::OK;
                    }
                }
                NvStatus(0x4a) // NV_ERR_MISSING_TABLE_ENTRY
            }
            VgpuCmdProcessVfInfo::GetVfInfo => match out_entries {
                Some(dst) => {
                    for (d, s) in dst.iter_mut().zip(self.entries.iter()) {
                        *d = *s;
                    }
                    NvStatus::OK
                }
                None => NvStatus(0x1f), // NV_ERR_INVALID_ARGUMENT
            },
        }
    }
}

/// vGPU profile definition (`vgpuMgrCreateVgpuType` equivalent).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VgpuTypeProfile {
    pub active: bool,
    pub vgpu_type_id: u32,
    pub max_instances: u32,
    pub fb_length_bytes: u64,
    pub fb_reservation_bytes: u64,
    pub bar1_length_mb: u64,
    pub timeslice_us: u32,
    pub max_heads: u32,
    pub frl_config_hz: u32,
}

/// Active vGPU instance (`vgpuMgrAttachVgpu` / `_nv042336rm` / `_nv042337rm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VgpuInstance {
    pub active: bool,
    pub uuid: [u8; 16],
    pub vgpu_type_id: u32,
    pub gfid: u32,
    pub vgpu_id: u16,
    pub fb_offset_bytes: u64,
    pub fb_length_bytes: u64,
    pub timeslice_us: u32,
    pub state: u32,
}

pub const MAX_VGPU_TYPES: usize = 8;
pub const MAX_VGPU_INSTANCES: usize = 16;

/// Unlocked vGPU host profile & lifecycle manager (GFID allocation, FB/timeslice
/// partitioning, no GRID license timers or CSP/guest PCI ID allowlists).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgpuHostManager {
    pub policy: UnlockedVirtualizationPolicy,
    pub total_fb_bytes: u64,
    pub gfid_bitmap: u64,
    pub active_count: u32,
    pub next_vgpu_id: u16,
    pub types: [VgpuTypeProfile; MAX_VGPU_TYPES],
    pub instances: [VgpuInstance; MAX_VGPU_INSTANCES],
}

impl VgpuHostManager {
    pub const fn new(total_fb_bytes: u64) -> Self {
        Self {
            policy: UnlockedVirtualizationPolicy::UNLOCKED,
            total_fb_bytes,
            gfid_bitmap: 0,
            active_count: 0,
            next_vgpu_id: 1,
            types: [VgpuTypeProfile {
                active: false,
                vgpu_type_id: 0,
                max_instances: 0,
                fb_length_bytes: 0,
                fb_reservation_bytes: 0,
                bar1_length_mb: 0,
                timeslice_us: 0,
                max_heads: 0,
                frl_config_hz: 0,
            }; MAX_VGPU_TYPES],
            instances: [VgpuInstance {
                active: false,
                uuid: [0; 16],
                vgpu_type_id: 0,
                gfid: 0,
                vgpu_id: 0,
                fb_offset_bytes: 0,
                fb_length_bytes: 0,
                timeslice_us: 0,
                state: VgpuDeviceState::Unused as u32,
            }; MAX_VGPU_INSTANCES],
        }
    }

    /// Registers a vGPU profile (`vgpuMgrCreateVgpuType`).
    pub fn create_vgpu_type(&mut self, profile: VgpuTypeProfile) -> NvStatus {
        if profile.vgpu_type_id == 0 || profile.max_instances == 0 || profile.fb_length_bytes == 0 {
            return NvStatus(0x1f);
        }
        for slot in self.types.iter() {
            if slot.active && slot.vgpu_type_id == profile.vgpu_type_id {
                return NvStatus(0x63); // NV_ERR_STATE_IN_USE
            }
        }
        for slot in self.types.iter_mut() {
            if !slot.active {
                let mut p = profile;
                p.active = true;
                *slot = p;
                return NvStatus::OK;
            }
        }
        NvStatus(0x1a) // NV_ERR_INSUFFICIENT_RESOURCES
    }

    /// Allocates a GFID (`1..=64`), partitions framebuffer & timeslice, and attaches
    /// a vGPU instance (`vgpuMgrAttachVgpu` / `_nv042336rm`).
    pub fn attach_vgpu(
        &mut self,
        uuid: [u8; 16],
        vgpu_type_id: u32,
        requested_gfid: Option<u32>,
    ) -> Result<VgpuInstance, NvStatus> {
        let mut found_profile: Option<VgpuTypeProfile> = None;
        for p in self.types.iter() {
            if p.active && p.vgpu_type_id == vgpu_type_id {
                found_profile = Some(*p);
                break;
            }
        }
        let profile = match found_profile {
            Some(p) => p,
            None => return Err(NvStatus(0x57)), // NV_ERR_OBJECT_NOT_FOUND
        };

        if self.active_count >= profile.max_instances {
            return Err(NvStatus(0x1a)); // NV_ERR_INSUFFICIENT_RESOURCES
        }

        let gfid = match requested_gfid {
            Some(g) => {
                if g == 0 || g as usize > MAX_VF_COUNT_PER_GPU {
                    return Err(NvStatus(0x1f));
                }
                let bit = 1u64 << (g - 1);
                if (self.gfid_bitmap & bit) != 0 {
                    return Err(NvStatus(0x38)); // NV_ERR_INVALID_OPERATION (GFID in use)
                }
                g
            }
            None => {
                let mut free_gfid = 0u32;
                for i in 0..MAX_VF_COUNT_PER_GPU {
                    if (self.gfid_bitmap & (1u64 << i)) == 0 {
                        free_gfid = (i as u32) + 1;
                        break;
                    }
                }
                if free_gfid == 0 {
                    return Err(NvStatus(0x1a));
                }
                free_gfid
            }
        };

        let fb_offset = (gfid as u64 - 1).saturating_mul(profile.fb_length_bytes);
        if fb_offset.saturating_add(profile.fb_length_bytes) > self.total_fb_bytes {
            return Err(NvStatus(0x51)); // NV_ERR_NO_MEMORY
        }

        for slot in self.instances.iter_mut() {
            if !slot.active {
                let vgpu_id = self.next_vgpu_id;
                self.next_vgpu_id = self.next_vgpu_id.wrapping_add(1).max(1);
                self.gfid_bitmap |= 1u64 << (gfid - 1);
                self.active_count += 1;
                let inst = VgpuInstance {
                    active: true,
                    uuid,
                    vgpu_type_id,
                    gfid,
                    vgpu_id,
                    fb_offset_bytes: fb_offset,
                    fb_length_bytes: profile.fb_length_bytes,
                    timeslice_us: profile.timeslice_us,
                    state: VgpuDeviceState::InUse as u32,
                };
                *slot = inst;
                return Ok(inst);
            }
        }
        Err(NvStatus(0x1a))
    }

    /// Detaches a vGPU instance by UUID and releases its GFID (`vgpuMgrDetachVgpu` / `_nv042337rm`).
    pub fn detach_vgpu(&mut self, uuid: &[u8; 16]) -> NvStatus {
        for slot in self.instances.iter_mut() {
            if slot.active && &slot.uuid == uuid {
                if slot.gfid >= 1 && slot.gfid as usize <= MAX_VF_COUNT_PER_GPU {
                    self.gfid_bitmap &= !(1u64 << (slot.gfid - 1));
                }
                self.active_count = self.active_count.saturating_sub(1);
                slot.active = false;
                slot.state = VgpuDeviceState::Unused as u32;
                return NvStatus::OK;
            }
        }
        NvStatus(0x57) // NV_ERR_OBJECT_NOT_FOUND
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_every_slot_and_matches_only_original_signatures() {
        for (signature, expected) in [
            (*b"XenVMMXenVMM", HypervisorType::Xen),
            (*b"VMwareVMware", HypervisorType::VMware),
            (*b"Microsoft Hv", HypervisorType::HyperV),
            (*b"KVMKVMKVM\0\0\0", HypervisorType::Kvm),
            (*b"KVMKVMKVMxxx", HypervisorType::Unknown),
        ] {
            let mut next = 0x4000_0000;
            let result = detect_x86(false, |leaf| {
                assert_eq!(leaf, next);
                next += 0x100;
                if leaf == 0x4000_0f00 {
                    signature
                } else {
                    [0; 12]
                }
            });
            assert_eq!(next, 0x4000_1000);
            assert_eq!(result, expected);
        }
    }

    #[test]
    fn highest_recognized_leaf_wins_and_vgx_leaves_type_at_default() {
        assert_eq!(
            detect_x86(false, |leaf| match leaf {
                0x4000_0000 => *b"Microsoft Hv",
                0x4000_0100 => *b"XenVMMXenVMM",
                _ => [0; 12],
            }),
            HypervisorType::Xen
        );
        assert_eq!(
            detect_x86(true, |_| panic!("VGX must skip CPUID")),
            HypervisorType::Unknown
        );
    }

    #[test]
    fn detect_with_passthru_matches_580_rm_hypervisor_rules() {
        let leaf_sig = |sig: &[u8; 12], max_leaf: u32| -> [u32; 4] {
            [
                max_leaf,
                u32::from_le_bytes(sig[0..4].try_into().unwrap()),
                u32::from_le_bytes(sig[4..8].try_into().unwrap()),
                u32::from_le_bytes(sig[8..12].try_into().unwrap()),
            ]
        };

        // Bare metal / VGX host build.
        let bare = detect_with_passthru_x86(false, |_| [0; 4]);
        assert!(!bare.is_hvm && !bare.is_passthru_capable && !bare.allows_passthru());
        assert_eq!(bare.kind, HypervisorType::Unknown);

        let vgx = detect_with_passthru_x86(true, |_| panic!("VGX must skip CPUID"));
        assert!(vgx.is_hvm && !vgx.is_passthru_capable && !vgx.allows_passthru());
        assert_eq!(vgx.kind, HypervisorType::Unknown);

        // KVM / Xen / VMware always advertise passthrough capability in 580.178.04.
        for (sig, kind) in [
            (b"XenVMMXenVMM", HypervisorType::Xen),
            (b"VMwareVMware", HypervisorType::VMware),
            (b"KVMKVMKVM\0\0\0", HypervisorType::Kvm),
        ] {
            let det = detect_with_passthru_x86(false, |leaf| match leaf {
                0x4000_0000 => leaf_sig(sig, 0x4000_0001),
                _ => [0; 4],
            });
            assert_eq!(det.kind, kind);
            assert!(det.allows_passthru());
        }

        // Hyper-V `_nv012298rm` (`0xc7530`) rules:
        // 1. max_leaf < 0x4000_0004 fails CPUID check -> neither HVM nor passthru.
        let hv_short = detect_with_passthru_x86(false, |leaf| match leaf {
            0x4000_0000 => leaf_sig(b"Microsoft Hv", 0x4000_0003),
            _ => [0; 4],
        });
        assert_eq!(hv_short.kind, HypervisorType::HyperV);
        assert!(!hv_short.is_hvm && !hv_short.allows_passthru());

        // 2. Non-isolated partition (`ebx & 0x1000 == 0`): passthru capable.
        let hv_plain = detect_with_passthru_x86(false, |leaf| match leaf {
            0x4000_0000 => leaf_sig(b"Microsoft Hv", 0x4000_0005),
            _ => [0; 4],
        });
        assert!(hv_plain.is_hvm && hv_plain.allows_passthru());

        // 3. Isolated partition without enlightened device-passthru bit (`eax4 & 0x1000 == 0`): not capable.
        let hv_isolated = detect_with_passthru_x86(false, |leaf| match leaf {
            0x4000_0000 => leaf_sig(b"Microsoft Hv", 0x4000_0005),
            0x4000_0003 => [0, 0x1000, 0, 0],
            0x4000_0004 => [0, 0, 0, 0],
            _ => [0; 4],
        });
        assert!(hv_isolated.is_hvm && !hv_isolated.allows_passthru());

        // 4. Isolated partition with enlightened passthru bit (`0x4000_0004.eax & 0x1000 != 0`): capable.
        let hv_iso_vpci = detect_with_passthru_x86(false, |leaf| match leaf {
            0x4000_0000 => leaf_sig(b"Microsoft Hv", 0x4000_0005),
            0x4000_0003 => [0, 0x1000, 0, 0],
            0x4000_0004 => [0x1000, 0, 0, 0],
            _ => [0; 4],
        });
        assert!(hv_iso_vpci.is_hvm && hv_iso_vpci.allows_passthru());

        // 5. `0x4000_0003.ebx & 0x1001 == 1` (`CreatePartitions`, not `Isolation`): capable.
        let hv_root = detect_with_passthru_x86(false, |leaf| match leaf {
            0x4000_0000 => leaf_sig(b"Microsoft Hv", 0x4000_0005),
            0x4000_0003 => [0, 0x0001, 0, 0],
            _ => [0; 4],
        });
        assert!(hv_root.is_hvm && hv_root.allows_passthru());
    }

    #[test]
    fn sriov_mode_and_vf_bar_partitioning_match_580_rm() {
        let cfg = SriovModeConfig::resolve(SriovModeInput {
            sriov_capable: true,
            is_vgx_hyper: true,
            is_virtual_guest: false,
            gsp_client: false,
            reg_sriov_mode: None,
            reg_sriov_heavy_mode: Some(0),
            reg_vgpu_gsp_offload: None,
            reg_split_vas: None,
            reg_fabric_probe: Some(0x3),
            reg_rusd_polling_ms: Some(50),
        });
        assert!(cfg.sriov_enabled);
        assert!(!cfg.sriov_heavy_mode);
        assert!(cfg.split_vas_mgmt);
        assert_eq!(cfg.fabric_probe_flags, 0x8000_0003);
        assert_eq!(cfg.rusd_polling_interval_ms, 100);
        assert!(cfg.rusd_polling_override);

        // Floor-power-of-two BAR1 partitioning from `_nv046895rm`:
        // 32 GiB / 6 = 5.33 GiB -> 4 GiB.
        assert_eq!(
            SriovCapConfig::partition_bar1_floor_pow2(32u64 << 30, 6),
            4u64 << 30
        );
        assert_eq!(
            SriovCapConfig::partition_bar1_floor_pow2(256u64 << 20, 4),
            256u64 << 20
        );

        let mut sriov = SriovCapConfig::new(0x100, 16, 256u64 << 20, 32u64 << 20);
        assert_eq!(sriov.enable_vfs(8, true), NvStatus::OK);
        assert_eq!(
            sriov.ctrl_reg,
            NV_XVE_SRIOV_CTRL_VFE | NV_XVE_SRIOV_CTRL_MSE | NV_XVE_SRIOV_CTRL_ARI
        );
        assert_eq!(sriov.vf_bar_offsets(3), Some((768u64 << 20, 96u64 << 20)));
        assert_eq!(sriov.vf_bar_offsets(8), None);
    }

    #[test]
    fn vf_pci_info_table_matches_nv042368rm() {
        let mut tbl = VfPciInfoTable::new(0x100);
        assert_eq!(
            tbl.process(
                0x999,
                VgpuCmdProcessVfInfo::SaveVfInfo,
                0,
                0x1a,
                0,
                1,
                1,
                None
            ),
            NvStatus(0x57)
        );
        assert_eq!(
            tbl.process(
                0x100,
                VgpuCmdProcessVfInfo::SaveVfInfo,
                0,
                0x1a,
                0,
                1,
                1,
                None
            ),
            NvStatus::OK
        );
        assert_eq!(
            tbl.process(
                0x100,
                VgpuCmdProcessVfInfo::RemoveVfMdevInfo,
                0,
                0x1a,
                0,
                1,
                0,
                None
            ),
            NvStatus::OK
        );
        assert_eq!(tbl.entries[0].is_nvidia_attached, 1);
        assert_eq!(tbl.entries[0].is_mdev_attached, 0);
        assert_eq!(
            tbl.process(
                0x100,
                VgpuCmdProcessVfInfo::RemoveVfPciInfo,
                0,
                0x1a,
                0,
                1,
                0,
                None
            ),
            NvStatus::OK
        );
        assert_eq!(tbl.entries[0].is_nvidia_attached, 0);
        assert_eq!(
            tbl.process(0x100, VgpuCmdProcessVfInfo::GetVfInfo, 0, 0, 0, 0, 0, None),
            NvStatus(0x1f)
        );
    }

    #[test]
    fn unlocked_vgpu_host_lifecycle_and_version_negotiation() {
        let policy = UnlockedVirtualizationPolicy::UNLOCKED;
        assert!(policy.allow_pci_device(0x1db5, 0x1249, 0x14)); // GV100 allowed (no arch<=0x17 cutoff)
        assert_eq!(policy.unlicensed_throttle_minutes(), None);

        let mut vr = VgpuVersionRange::default();
        assert_eq!(vr.set_user_range(0x001a_0001, 0x0012_0001), NvStatus(0x1f));
        assert_eq!(vr.set_user_range(0x0011_0001, 0x001a_0001), NvStatus(0x1f));
        assert_eq!(vr.set_user_range(0x0013_0001, 0x0019_0001), NvStatus::OK);

        let mut mgr = VgpuHostManager::new(16u64 << 30);
        assert_eq!(
            mgr.create_vgpu_type(VgpuTypeProfile {
                active: true,
                vgpu_type_id: 0x101,
                max_instances: 4,
                fb_length_bytes: 4u64 << 30,
                fb_reservation_bytes: 256u64 << 20,
                bar1_length_mb: 256,
                timeslice_us: 2000,
                max_heads: 1,
                frl_config_hz: 60,
            }),
            NvStatus::OK
        );
        let u1 = [1u8; 16];
        let inst = mgr.attach_vgpu(u1, 0x101, None).unwrap();
        assert_eq!(inst.gfid, 1);
        assert_eq!(inst.fb_offset_bytes, 0);

        let hdr = VgpuRpcHeader::new(0x0015_0001, 0x42, 64, inst.gfid);
        assert!(hdr.is_valid(&vr));

        assert_eq!(mgr.detach_vgpu(&u1), NvStatus::OK);
        assert_eq!(mgr.detach_vgpu(&u1), NvStatus(0x57));
    }

    #[test]
    fn ga10x_hidden_sriov_clamping_and_msix_unhide() {
        assert_eq!(GA10X_HIDDEN_SRIOV_CAP_OFFSET, 0x0bcc);
        assert_eq!(GA10X_HIDDEN_ARI_CAP_OFFSET, 0x0c14);
        assert_eq!(GA10X_HIDDEN_MSIX_CAP_OFFSET, 0x00c8);
        assert_eq!(NV_XVE_PRIV_MISC_1_OFFSET, 0x041c);
        assert_eq!(NV_XVE_PRIV_MISC_1_CYA_HIDE_MSIX_CAP, 1 << 29);

        // Without upstream ARIFwd, GA106 FirstVFOffset=4/Stride=1 only reaches .4..7 -> max 4 VFs.
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(16, false), 4);
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(8, false), 4);
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(4, false), 4);
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(2, false), 2);
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(0, false), 1);

        // With upstream ARIFwd, up to hardware TotalVFs=16 are addressable.
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(32, true), 16);
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(16, true), 16);
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(6, true), 6);
        assert_eq!(SriovCapConfig::clamp_ga10x_vfs(0, true), 1);

        let mut ga106 = SriovCapConfig::ga10x_hidden(false, 16, 256u64 << 20, 32u64 << 20);
        assert_eq!(ga106.cap_offset, 0x0bcc);
        assert_eq!(ga106.total_vfs, 4);
        assert_eq!(ga106.first_vf_offset, 4);
        assert_eq!(ga106.vf_stride, 1);
        assert_eq!(ga106.enable_vfs(5, false), NvStatus(0x1f));
        assert_eq!(ga106.enable_vfs(4, false), NvStatus::OK);
        assert_eq!(
            ga106.ctrl_reg,
            NV_XVE_SRIOV_CTRL_VFE | NV_XVE_SRIOV_CTRL_MSE
        );
        ga106.disable_vfs();
        assert_eq!(ga106.num_vfs, 0);

        let hidden_val = 0x2000_0042u32;
        assert!(SriovCapConfig::is_msix_hidden_priv_misc_1(hidden_val));
        let unhidden = SriovCapConfig::unhide_msix_priv_misc_1(hidden_val);
        assert!(!SriovCapConfig::is_msix_hidden_priv_misc_1(unhidden));
        assert_eq!(unhidden, 0x0000_0042u32);
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[test]
    fn non_x86_hypervisor_probe_returns_unknown() {
        assert_eq!(detect_current_x86(false), HypervisorType::Unknown);
        assert_eq!(detect_current_x86(true), HypervisorType::Unknown);
    }
}
