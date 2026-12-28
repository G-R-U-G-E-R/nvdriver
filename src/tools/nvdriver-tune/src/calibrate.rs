//! Orchestrator for profile application, idle-only calibration, and live fault ratcheting.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::bench::{self, ProbeOutcome};
use crate::gpu::{
    discover_gpus_in, normalize_bdf, pci_gpu_id_of_bdf, read_hwmon_sample, DiscoveredGpu,
    GpuFamily, HwmonSample,
};
use crate::kmsg::{FaultEvent, FaultKind, KmsgTail};
use crate::profile::{
    canonicalize_hardware_id, now_epoch, ClockDomain, GpuProfile, PendingReset, ProfileStatus,
    ProfileStore, RailP0, RestoreTarget, SaveAtomicError, StateLock,
};
use crate::sys;
use crate::sysfs::{
    is_gpu_open_by_other_process, load_modprobe_overrides, read_param, read_v100_pmu_volt,
    write_param_classified, BdfClockMap, ClockMode, ManualOverrides, SysfsWriteError, MODPROBE_DIR,
    SYSFS_PARAMS_DIR,
};

pub const MAX_PROBE_TEMP_C: u32 = 80;
pub mod trial;
pub const MAX_IDLE_UTIL_PCT: u32 = 5;
/// Half of the smallest GV100 HBM rung gap (`67 - 65 = 27 MHz`) is 13.5 MHz -> ±10 MHz uniquely
/// distinguishes every HBM rung.
pub const HBM_CLOCK_TOL_MHZ: f32 = 10.0;
/// Half of the smallest GV100 GPC rung gap (`184 - 180 = 30 MHz`) is 15 MHz -> ±12 MHz uniquely
/// distinguishes every GPC rung.
pub const GPC_CLOCK_TOL_MHZ: f32 = 12.0;

fn hbm_clock_matches_target(family: GpuFamily, live_mhz: u32, target_ndiv: u16) -> bool {
    let expected = family.hbm_ndiv_to_mhz(target_ndiv);
    (live_mhz as f32 - expected).abs() <= HBM_CLOCK_TOL_MHZ
}

/// Returns true if `gpu` matches an optional `--gpu <bdf|id>` CLI filter.
pub fn matches_gpu_filter(gpu: &DiscoveredGpu, filter: Option<&str>) -> bool {
    let Some(target) = filter else {
        return true;
    };
    if gpu.id == target || gpu.bdf == target {
        return true;
    }
    if canonicalize_hardware_id(target).is_some_and(|cid| cid.eq_ignore_ascii_case(&gpu.id)) {
        return true;
    }
    normalize_bdf(target).is_some_and(|b| b == gpu.bdf)
}

/// Returns true if persisted `prof` matches an optional `--gpu <bdf|id>` filter given the current
/// discovered GPU inventory.
///
/// Explicit hardware ID filters (`dsn:...` / `uuid:...`) always select that profile even if the
/// card moved or is offline. BDF filters resolve to the current occupant of that slot first so a
/// historical `last_bdf` cannot match a moved-away card when another GPU now occupies that slot;
/// only when the slot is currently empty does a BDF filter fall back to `prof.last_bdf`.
pub fn matches_profile_filter(
    prof: &GpuProfile,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
) -> bool {
    let Some(target) = filter else {
        return true;
    };
    if prof.id == target
        || canonicalize_hardware_id(target).is_some_and(|cid| cid.eq_ignore_ascii_case(&prof.id))
    {
        return true;
    }
    if let Some(norm_bdf) = normalize_bdf(target) {
        if let Some(occupant) = gpus.iter().find(|g| g.bdf == norm_bdf) {
            return prof.id == occupant.id;
        }
        return normalize_bdf(&prof.last_bdf).as_deref() == Some(norm_bdf.as_str());
    }
    gpus.iter()
        .any(|g| g.id == prof.id && matches_gpu_filter(g, Some(target)))
}

/// Injectable system/hardware backend so every calibration & ratchet path is 100% unit-testable.
pub trait TuneBackend {
    fn clock_mode(&self) -> io::Result<ClockMode> {
        Ok(ClockMode::Standard)
    }
    fn discover_gpus(&self) -> Vec<DiscoveredGpu>;
    /// Absence from the bound GPU inventory does not establish PCI absence.
    fn pci_slot_empty(&self, _bdf: &str) -> bool {
        false
    }
    fn manual_overrides(&self) -> ManualOverrides;
    fn v100_pmu_volt_enabled(&self) -> bool;
    fn read_hwmon(&self, bdf: &str) -> HwmonSample;
    fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool;
    fn read_sysfs_map(&self, param: &str) -> io::Result<BdfClockMap>;
    fn write_sysfs_map(
        &mut self,
        param: &str,
        entries: &BdfClockMap,
    ) -> Result<(), SysfsWriteError>;
    fn drain_kmsg_events(&mut self) -> Vec<FaultEvent>;
    fn kmsg_deferred(&self) -> bool {
        false
    }
    fn kmsg_gap(&self) -> bool {
        false
    }
    fn watch_owns_faults(&self) -> bool {
        false
    }
    fn rail_deliveries(&mut self) -> Option<&mut BTreeSet<String>> {
        None
    }
    fn requeue_kmsg_events(&mut self, events: Vec<FaultEvent>);
    fn settle_clock_change(&mut self, gpu: &DiscoveredGpu, domain: ClockDomain, target_ndiv: u16);
    fn probe_hbm(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome;
    fn probe_gpc(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome;
    fn current_boot_id(&self) -> Option<String> {
        sys::read_boot_id()
    }
    fn current_kmsg_ts_us(&self) -> Option<u64> {
        sys::monotonic_us()
    }
}

/// Real Linux backend backed by sysfs, procfs, `/dev/kmsg`, and dynamic `libcuda.so.1`.
pub struct LinuxBackend {
    deliveries: BTreeSet<String>,
    pub sys_pci_root: PathBuf,
    pub proc_root: PathBuf,
    pub params_dir: PathBuf,
    pub modprobe_dir: PathBuf,
    pub dry_run: bool,
    pub hbm_probe_duration: Duration,
    pub sm_probe_duration: Duration,
    pub settle_duration: Duration,
    kmsg: Option<KmsgTail>,
    kmsg_open_err: Option<String>,
    /// Events drained during a probe that belong to other GPUs (or unattributed multi-GPU events)
    /// and must be forwarded to the live fault handler instead of dropped.
    pending_kmsg: VecDeque<FaultEvent>,
    rail_watch: bool,
    my_pid: u32,
}

impl LinuxBackend {
    pub fn new(dry_run: bool) -> Self {
        let (kmsg, kmsg_open_err) = match KmsgTail::open_at_end() {
            Ok(tail) => (Some(tail), None),
            Err(e) => (None, Some(e.to_string())),
        };
        Self {
            deliveries: BTreeSet::new(),
            sys_pci_root: PathBuf::from("/sys/bus/pci/devices"),
            proc_root: PathBuf::from("/proc"),
            params_dir: PathBuf::from(SYSFS_PARAMS_DIR),
            modprobe_dir: PathBuf::from(MODPROBE_DIR),
            dry_run,
            hbm_probe_duration: Duration::from_millis(1500),
            sm_probe_duration: Duration::from_millis(2000),
            settle_duration: Duration::from_millis(2500),
            kmsg,
            kmsg_open_err,
            pending_kmsg: VecDeque::new(),
            rail_watch: false,
            my_pid: sys::current_pid(),
        }
    }

    /// Ensures `/dev/kmsg` is open for live watch mode, failing with the open error if unavailable.
    pub fn ensure_kmsg(&mut self) -> io::Result<()> {
        if self.kmsg.is_some() {
            return Ok(());
        }
        match KmsgTail::open_at_end() {
            Ok(tail) => {
                self.kmsg = Some(tail);
                self.kmsg_open_err = None;
                Ok(())
            }
            Err(e) => {
                self.kmsg_open_err = Some(e.to_string());
                Err(io::Error::new(
                    e.kind(),
                    format!("cannot open /dev/kmsg for live fault monitoring: {e}"),
                ))
            }
        }
    }

    fn pull_raw_kmsg(&mut self) -> Vec<FaultEvent> {
        let mut out: Vec<FaultEvent> = self.pending_kmsg.drain(..).collect();
        if let Some(tail) = self.kmsg.as_mut() {
            out.extend(tail.drain_events());
        }
        out
    }

    /// Checks for a fault matching the active probe on `bdf` while preserving any events for other
    /// GPUs (or unattributed multi-GPU events) in `self.pending_kmsg` for the live handler.
    fn check_gpu_fault(
        &mut self,
        bdf: &str,
        domain: ClockDomain,
        multi_gv100: bool,
        rail_gpc_confirmed: Option<bool>,
    ) -> Option<(String, bool)> {
        let events = self.pull_raw_kmsg();
        let target_gpu_id = pci_gpu_id_of_bdf(bdf);
        let mut fault_reason = None;

        for mut ev in events {
            let attributed_to_this = if let Some(ref ev_bdf) = ev.bdf {
                ev_bdf == bdf
            } else if let Some(ev_gid) = ev.gpu_id {
                target_gpu_id.is_some_and(|gid| gid == ev_gid)
            } else {
                // Unattributed HBM backoff / PLL lock failure: only attribute to this card when
                // it is the sole GV100 in the system.
                !multi_gv100 && domain == ClockDomain::Hbm
            };

            if !attributed_to_this {
                self.pending_kmsg.push_back(ev);
                continue;
            }

            let matched = match ev.kind {
                FaultKind::SmFault { xid }
                | FaultKind::UnconfirmedSm { xid }
                | FaultKind::UnknownDelivery { xid } => {
                    Some(format!("kernel Xid {xid} (SM fault) during probe"))
                }
                FaultKind::HbmEccXid { xid } => {
                    Some(format!("kernel Xid {xid} (HBM ECC) during probe"))
                }
                FaultKind::HbmAdaptiveBackoff { from_ndiv, to_ndiv }
                    if domain == ClockDomain::Hbm =>
                {
                    Some(format!(
                        "kernel HBM adaptive backoff ({from_ndiv} -> {to_ndiv})"
                    ))
                }
                FaultKind::HbmLockFailed { ndiv } if domain == ClockDomain::Hbm => {
                    Some(format!("kernel HBM PLL lock failed at NDIV {ndiv}"))
                }
                _ => None,
            };

            if let Some(reason) = matched {
                let sm = ev.kind.is_sm();
                if rail_gpc_confirmed.is_none() && fault_reason.is_some() {
                    self.pending_kmsg.push_back(ev);
                    continue;
                }
                // A confirmed Rail trial owns all its SM records, even if an
                // ECC record arrived first. Never replay a second SM record
                // against the prior ceiling. HBM remains driver-owned.
                if fault_reason.is_none() || sm {
                    fault_reason = Some((reason, sm));
                }
                match rail_gpc_confirmed {
                    Some(false) => {
                        if let FaultKind::SmFault { xid } = ev.kind {
                            ev.kind = FaultKind::UnconfirmedSm { xid };
                        }
                        self.pending_kmsg.push_back(ev);
                    }
                    Some(true) if !sm => self.pending_kmsg.push_back(ev),
                    _ => {}
                }
            } else {
                // Event belonged to another domain on this GPU; keep for the live handler.
                self.pending_kmsg.push_back(ev);
            }
        }
        fault_reason
    }
}

impl TuneBackend for LinuxBackend {
    fn pci_slot_empty(&self, bdf: &str) -> bool {
        let Some(slot) = normalize_bdf(bdf) else {
            return false;
        };
        self.sys_pci_root.is_dir()
            && std::fs::symlink_metadata(self.sys_pci_root.join(slot))
                .is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
    }

    fn clock_mode(&self) -> io::Result<ClockMode> {
        ClockMode::detect(&self.params_dir)
    }

    fn discover_gpus(&self) -> Vec<DiscoveredGpu> {
        discover_gpus_in(
            &self.sys_pci_root,
            &self.proc_root.join("driver/nvidia/gpus"),
        )
    }

    fn manual_overrides(&self) -> ManualOverrides {
        load_modprobe_overrides(&self.modprobe_dir)
    }

    fn v100_pmu_volt_enabled(&self) -> bool {
        read_v100_pmu_volt(&self.params_dir)
    }

    fn read_hwmon(&self, bdf: &str) -> HwmonSample {
        read_hwmon_sample(&self.sys_pci_root, bdf)
    }

    /// Distinguishes unknown from idle: missing device minor, unreadable `/proc`, missing
    /// temperature, or missing GPU utilization are treated as busy (unsafe to probe).
    fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool {
        if bench::is_gpu_teardown_pending(&gpu.bdf) {
            return true;
        }
        let Some(minor) = gpu.minor else {
            return true;
        };
        if is_gpu_open_by_other_process(&self.proc_root, minor, self.my_pid) {
            return true;
        }
        let hw = self.read_hwmon(&gpu.bdf);
        if !self.clock_mode().is_ok_and(|mode| {
            mode.probe_temperature_ok(gpu.family, hw.temp_c)
                && (!mode.is_rail(gpu.family) || rail_clocks(gpu, hw).is_some())
        }) {
            return true;
        }
        let Some(util_pct) = hw.gpu_util_pct else {
            return true;
        };
        util_pct > MAX_IDLE_UTIL_PCT
    }

    fn read_sysfs_map(&self, param: &str) -> io::Result<BdfClockMap> {
        let raw = read_param(&self.params_dir, param)?;
        Ok(BdfClockMap::parse(&raw))
    }

    fn write_sysfs_map(
        &mut self,
        param: &str,
        entries: &BdfClockMap,
    ) -> Result<(), SysfsWriteError> {
        // Check the currently loaded owner again at the actual write boundary.
        self.clock_mode()
            .and_then(|mode| mode.check_write(param, entries))
            .map_err(SysfsWriteError::rejected)?;
        let formatted = entries
            .format_checked()
            .map_err(SysfsWriteError::rejected)?;
        if self.dry_run {
            eprintln!("nvdriver-tune [dry-run]: {param} = \"{formatted}\"");
            return Ok(());
        }
        write_param_classified(&self.params_dir, param, &formatted)
    }

    fn drain_kmsg_events(&mut self) -> Vec<FaultEvent> {
        self.pull_raw_kmsg()
    }

    fn kmsg_deferred(&self) -> bool {
        self.kmsg.as_ref().is_some_and(KmsgTail::deferred)
    }

    fn kmsg_gap(&self) -> bool {
        !self.kmsg.as_ref().is_some_and(KmsgTail::continuous)
    }

    fn watch_owns_faults(&self) -> bool {
        self.rail_watch
    }
    fn rail_deliveries(&mut self) -> Option<&mut BTreeSet<String>> {
        self.rail_watch.then_some(&mut self.deliveries)
    }

    fn requeue_kmsg_events(&mut self, events: Vec<FaultEvent>) {
        // Prepend preserved events ahead of any newer queued events to maintain chronological order.
        for ev in events.into_iter().rev() {
            self.pending_kmsg.push_front(ev);
        }
    }

    fn settle_clock_change(&mut self, gpu: &DiscoveredGpu, domain: ClockDomain, target_ndiv: u16) {
        if self.dry_run || self.settle_duration.is_zero() {
            return;
        }
        match domain {
            ClockDomain::Hbm => {
                // GV100 applies live HBM map writes on its next quiescent 1 Hz tick; poll hwmon
                // up to `settle_duration` so we catch the applied clock without wasting time.
                let deadline = Instant::now() + self.settle_duration;
                while Instant::now() < deadline {
                    if let Some(mhz) = self.read_hwmon(&gpu.bdf).mem_clock_mhz {
                        if hbm_clock_matches_target(gpu.family, mhz, target_ndiv) {
                            break;
                        }
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
            ClockDomain::Gpc => {
                // P0 GPC takes effect when the SM probe wakes the GPU from idle; short settle only.
                thread::sleep(self.settle_duration.min(Duration::from_millis(250)));
            }
            ClockDomain::None => {}
        }
    }

    fn probe_hbm(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome {
        self.run_probe_domain(gpu, ndiv, ClockDomain::Hbm, multi_gv100)
    }

    fn probe_gpc(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome {
        self.run_probe_domain(gpu, ndiv, ClockDomain::Gpc, multi_gv100)
    }
}

fn probe_busy_guard(
    proc_root: &Path,
    sys_pci: &Path,
    gpu: &DiscoveredGpu,
    my_pid: u32,
    mode: ClockMode,
    initial_hbm: Option<u16>,
) -> bool {
    if gpu
        .minor
        .is_none_or(|m| is_gpu_open_by_other_process(proc_root, m, my_pid))
    {
        return true;
    }
    let hw = read_hwmon_sample(sys_pci, &gpu.bdf);
    !mode.probe_temperature_ok(gpu.family, hw.temp_c)
        || (mode.is_rail(gpu.family) && rail_clocks(gpu, hw).map(|p| p.0) != initial_hbm)
}

// After CUDA teardown, hwmon can still report utilization from our own SM
// slices. Wait at most one sampling period plus margin, with no writes or
// launches. Missing telemetry, another client or a changed HBM are not lag.
fn settle_probe_util(mut sample: impl FnMut() -> Option<u32>, mut pause: impl FnMut()) -> bool {
    for attempt in 0..=12 {
        match sample() {
            Some(pct) if pct <= MAX_IDLE_UTIL_PCT => return true,
            Some(0..=100) if attempt < 12 => pause(),
            _ => return false,
        }
    }
    false
}

impl LinuxBackend {
    fn sm_probe_fault(
        &mut self,
        bdf: &str,
        multi: bool,
        rail: bool,
        confirmed: bool,
    ) -> Option<ProbeOutcome> {
        // A capped or not-yet-observed Rail rung is not a failed rung.
        // Retain every matching Xid for recovery against the prior profile.
        let (reason, sm) =
            self.check_gpu_fault(bdf, ClockDomain::Gpc, multi, rail.then_some(confirmed))?;
        Some(if rail && (!sm || !confirmed) {
            ProbeOutcome::SetupError { reason }
        } else {
            ProbeOutcome::Failed { reason }
        })
    }

    fn run_probe_domain(
        &mut self,
        gpu: &DiscoveredGpu,
        ndiv: u16,
        domain: ClockDomain,
        multi_gv100: bool,
    ) -> ProbeOutcome {
        let Ok(mode) = self.clock_mode() else {
            return ProbeOutcome::Unavailable;
        };
        let rail = mode.is_rail(gpu.family);
        if self.dry_run {
            return if rail {
                ProbeOutcome::Unavailable
            } else {
                ProbeOutcome::Passed { metric: 0.0 }
            };
        }
        // Do NOT discard kmsg here: faults emitted during `settle_clock_change` (such as PLL
        // lock failures) must be seen by `check_gpu_fault`.
        let sys_pci = self.sys_pci_root.clone();
        let proc_root = self.proc_root.clone();
        let my_pid = self.my_pid;
        let bdf = gpu.bdf.clone();
        let clk_sys_pci = self.sys_pci_root.clone();
        let clk_bdf = gpu.bdf.clone();
        let initial_hbm = if rail {
            let Some((memory, _)) = rail_clocks(gpu, self.read_hwmon(&bdf)) else {
                return ProbeOutcome::Unavailable;
            };
            if domain == ClockDomain::Hbm && ndiv != memory {
                return ProbeOutcome::Unavailable;
            }
            Some(memory)
        } else {
            None
        };
        let ecc = if rail {
            if self.ensure_kmsg().is_err() || !self.kmsg.as_ref().is_some_and(KmsgTail::caught_up) {
                return ProbeOutcome::Unavailable;
            }
            let Some(nvml) = bench::NvmlApi::open() else {
                return ProbeOutcome::Unavailable;
            };
            if !nvml.ecc_clean(&bdf) {
                return ProbeOutcome::SetupError {
                    reason: "missing or nonzero ECC baseline".into(),
                };
            }
            Some(nvml)
        } else {
            None
        };
        let is_busy = || probe_busy_guard(&proc_root, &sys_pci, gpu, my_pid, mode, initial_hbm);
        let outcome = match domain {
            ClockDomain::Hbm => bench::run_hbm_probe(
                &bdf,
                self.hbm_probe_duration,
                gpu.family.hbm_ndiv_to_mhz(ndiv),
                if rail { 0.5 } else { HBM_CLOCK_TOL_MHZ },
                is_busy,
                || {
                    self.check_gpu_fault(&bdf, ClockDomain::Hbm, multi_gv100, None)
                        .map(|p| p.0)
                },
                || read_hwmon_sample(&clk_sys_pci, &clk_bdf).mem_clock_mhz,
            ),
            ClockDomain::Gpc => bench::run_sm_probe_with_policy(
                rail,
                &bdf,
                self.sm_probe_duration,
                gpu.family.gpc_ndiv_to_mhz(ndiv),
                if rail { 1.0 } else { GPC_CLOCK_TOL_MHZ },
                is_busy,
                |confirmed| self.sm_probe_fault(&bdf, multi_gv100, rail, confirmed),
                || read_hwmon_sample(&clk_sys_pci, &clk_bdf).gpc_clock_mhz,
            ),
            ClockDomain::None => ProbeOutcome::Unavailable,
        };
        if rail
            && matches!(
                (&domain, &outcome),
                (ClockDomain::Hbm, ProbeOutcome::Passed { .. })
                    | (
                        ClockDomain::Gpc,
                        ProbeOutcome::ClockNotApplied { .. } | ProbeOutcome::Failed { .. }
                    )
            )
            && !settle_probe_util(
                || {
                    if bench::is_gpu_teardown_pending(&bdf) || is_busy() {
                        return None;
                    }
                    read_hwmon_sample(&clk_sys_pci, &clk_bdf).gpu_util_pct
                },
                || thread::sleep(Duration::from_millis(100)),
            )
        {
            // A completed fault must still be recorded if another client
            // arrives during settling. The next rung has its own idle gate.
            return match outcome {
                ProbeOutcome::Failed { .. } => outcome,
                _ => ProbeOutcome::YieldedBusy,
            };
        }
        if rail
            && matches!(
                outcome,
                ProbeOutcome::Passed { .. } | ProbeOutcome::ClockNotApplied { .. }
            )
        {
            let passed = matches!(outcome, ProbeOutcome::Passed { .. });
            let bad_ecc = passed && ecc.is_some_and(|nvml| !nvml.ecc_clean(&bdf));
            let confirmation = (domain == ClockDomain::Gpc).then_some(passed);
            if let Some((reason, sm)) =
                self.check_gpu_fault(&bdf, domain, multi_gv100, confirmation)
            {
                // A late event invalidates an inconclusive trial, but is
                // not evidence that the requested divider ever ran.
                return late_probe_fault(outcome, reason, sm);
            }
            if bad_ecc {
                return ProbeOutcome::SetupError {
                    reason: "missing or nonzero final ECC counters".into(),
                };
            }
            if !self.kmsg.as_ref().is_some_and(KmsgTail::caught_up) {
                return ProbeOutcome::SetupError {
                    reason: "incomplete /dev/kmsg coverage".into(),
                };
            }
        }
        outcome
    }
}

fn late_probe_fault(outcome: ProbeOutcome, reason: String, sm: bool) -> ProbeOutcome {
    match outcome {
        ProbeOutcome::Passed { .. } if sm => ProbeOutcome::Failed { reason },
        _ => ProbeOutcome::SetupError { reason },
    }
}

impl ClockMode {
    /// Removing the override on Rail normally requests auto (up to 172),
    /// which may be exactly the rung that just failed. Zero selects boot P0.
    fn recovery_target(
        self,
        gpu: &DiscoveredGpu,
        domain: ClockDomain,
        prior: RestoreTarget,
        profile: Option<&GpuProfile>,
    ) -> RestoreTarget {
        if self.is_rail(gpu.family)
            && domain == ClockDomain::Gpc
            && prior == RestoreTarget::Remove
            && profile.is_some_and(|p| {
                !p.is_gpc_allowed(gpu.family.safe_gpc_ndiv())
                    || (p.gpc_ndiv == 0
                        && (p.status == ProfileStatus::Failed || p.rail_p0 != RailP0::Unset))
            })
        {
            RestoreTarget::Set(0)
        } else {
            prior
        }
    }

    fn gpc_ladder(self, family: GpuFamily, pmu_volt: bool) -> &'static [u16] {
        if self.is_rail(family) {
            // Host policy, not VBIOS boost points. The last step is the
            // factory P0 divider. Every selected step still needs a probe.
            &[172, 168, 164, 160, 152, 144, 128, 112, 96, 80, 74]
        } else {
            family.gpc_ladder(pmu_volt)
        }
    }

    fn probe_temperature_ok(self, family: GpuFamily, temp_c: Option<u32>) -> bool {
        if self.is_rail(family) {
            matches!(temp_c, Some(1..70))
        } else {
            temp_c.is_some_and(|t| t < MAX_PROBE_TEMP_C)
        }
    }
}

fn rail_clocks(gpu: &DiscoveredGpu, hw: HwmonSample) -> Option<(u16, u16)> {
    let hbm = gpu.sxm2_hbm_ndiv(hw.mem_clock_mhz?)?;
    let mhz = hw.gpc_clock_mhz?;
    let gpc = (18..=gpu.family.safe_gpc_ndiv())
        .find(|&n| (gpu.family.gpc_ndiv_to_mhz(n) - mhz as f32).abs() <= 0.5)?;
    Some((hbm, gpc))
}

/// Verify an explicitly selected idle card at its observed clocks. This is
/// not calibration: no profile, fallback, sysfs write or new ceiling.
pub fn verify_current<B: TuneBackend>(
    backend: &mut B,
    target: &str,
    dry_run: bool,
) -> io::Result<()> {
    let mode = backend.clock_mode()?;
    let gpus = backend.discover_gpus();
    let mut matched = gpus
        .iter()
        .filter(|gpu| matches_gpu_filter(gpu, Some(target)));
    let gpu = matched
        .next()
        .ok_or_else(|| io::Error::other("GPU not found"))?;
    if matched.next().is_some() || !mode.is_rail(gpu.family) || !gpu.has_trial_identity() {
        return Err(io::Error::other(
            "verify requires one hardware-identified SXM2 GPU",
        ));
    }
    let sample = || io::Error::other("missing or unsupported SXM2 clock readback");
    let (hbm, gpc) = rail_clocks(gpu, backend.read_hwmon(&gpu.bdf)).ok_or_else(sample)?;
    let busy = backend.is_gpu_busy(gpu);
    if dry_run {
        println!("{} dry-run busy={busy} observed_hbm_ndiv={hbm} observed_gpc_ndiv={gpc} no probes or writes", gpu.bdf);
        return Ok(());
    }
    if busy {
        return Err(io::Error::other("GPU busy or telemetry unavailable"));
    }
    let multi = gpus.iter().filter(|g| g.family == GpuFamily::Gv100).count() > 1;
    // Both results belong to the initial identity, even if a replacement
    // at this address happens to run at exactly the same clocks.
    let check = |domain: &str, outcome: Result<ProbeOutcome, SysfsWriteError>| match outcome
        .map_err(|e| e.io_error)?
    {
        ProbeOutcome::Passed { metric } if metric.is_finite() && metric > 0.0 => Ok(metric),
        other => Err(io::Error::other(format!(
            "{domain} not verified: {other:?}"
        ))),
    };
    let bw = check(
        "HBM",
        with_rail_recipients(backend, &[gpu], |b| b.probe_hbm(gpu, hbm, multi)),
    )?;
    let (current, gpc) = rail_clocks(gpu, backend.read_hwmon(&gpu.bdf)).ok_or_else(sample)?;
    if current != hbm || backend.is_gpu_busy(gpu) {
        return Err(io::Error::other(
            "HBM changed or GPU busy after memory probe",
        ));
    }
    let sm = check(
        "GPC",
        with_rail_recipients(backend, &[gpu], |b| b.probe_gpc(gpu, gpc, multi)),
    )?;
    let final_clocks = rail_clocks(gpu, backend.read_hwmon(&gpu.bdf)).ok_or_else(sample)?;
    check_rail_recipients(backend, &[gpu])?;
    if final_clocks != (hbm, gpc) {
        return Err(io::Error::other("clocks or owner changed during GPC probe"));
    }
    println!(
        "{} verified_hbm_ndiv={hbm} verified_gpc_ndiv={gpc} hbm_gbps={bw:.1} sm_gflops={sm:.1}",
        gpu.bdf
    );
    Ok(())
}

/// Apply the same domain restrictions to automatic calibration, recovery,
/// live faults and cleanup. An explicit modprobe lock always takes priority.
fn policy<B: TuneBackend>(backend: &B) -> io::Result<(ClockMode, ManualOverrides, bool)> {
    let mode = backend.clock_mode()?;
    let mut locks = backend.manual_overrides();
    mode.protect_hbm(&mut locks);
    Ok((mode, locks, mode.pmu_volt(backend.v100_pmu_volt_enabled())))
}

/// Summary of actions taken by an apply / calibrate / watch cycle.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunReport {
    pub reconciled_crashes: usize,
    pub applied_gpus: usize,
    pub calibrated_gpus: usize,
    pub skipped_busy: usize,
    pub skipped_locked: usize,
    pub demotions: usize,
}

fn save_if_enabled(store: &ProfileStore, state_path: Option<&Path>) -> io::Result<()> {
    if let Some(p) = state_path {
        store.save_atomic(p)?;
    }
    Ok(())
}

/// A failed delivery and a failed save require different operator actions.
/// Keep the delivery error (including its kind) even if both failed.
fn save_after_delivery<T>(
    store: &ProfileStore,
    path: Option<&Path>,
    delivery: io::Result<T>,
) -> io::Result<T> {
    match (delivery, save_if_enabled(store, path)) {
        (Err(err), Err(save)) => Err(io::Error::new(
            err.kind(),
            format!("{err}; additionally failed to save partial sysfs acknowledgment: {save}"),
        )),
        (result, Ok(())) => result,
        (Ok(_), Err(save)) => Err(save),
    }
}

fn save_if_enabled_classified(
    store: &ProfileStore,
    state_path: Option<&Path>,
) -> Result<(), SaveAtomicError> {
    if let Some(p) = state_path {
        store.save_atomic_classified(p)?;
    }
    Ok(())
}

/// Applies `target` (`RestoreTarget::Set(v)` preserves explicit `0`, `RestoreTarget::Remove`
/// deletes the exact BDF entry) into `param`, preserving all other entries and skipping no-op
/// writes unless `force_write`.
fn update_single_gpu_param_classified<B: TuneBackend>(
    backend: &mut B,
    param: &str,
    bdf: &str,
    target: RestoreTarget,
    force_write: bool,
) -> Result<(), SysfsWriteError> {
    let mut map = backend
        .read_sysfs_map(param)
        .map_err(SysfsWriteError::rejected)?;
    let before = map.clone();
    match target {
        RestoreTarget::Set(v) => map.set_exact(bdf, v).map_err(SysfsWriteError::rejected)?,
        RestoreTarget::Remove => {
            map.remove_exact(bdf);
        }
    }
    if !force_write && map == before {
        return Ok(());
    }
    backend.write_sysfs_map(param, &map)
}

fn update_single_gpu_param<B: TuneBackend>(
    backend: &mut B,
    param: &str,
    bdf: &str,
    target: RestoreTarget,
    force_write: bool,
) -> io::Result<()> {
    update_single_gpu_param_classified(backend, param, bdf, target, force_write)
        .map_err(|e| e.io_error)
}

fn restore_target_from_opt(val: Option<u16>) -> RestoreTarget {
    match val {
        Some(v) => RestoreTarget::Set(v),
        None => RestoreTarget::Remove,
    }
}

fn check_rail_recipients<B: TuneBackend>(
    backend: &B,
    recipients: &[&DiscoveredGpu],
) -> io::Result<()> {
    check_owner(backend.clock_mode()?, ClockMode::Sxm2Rail)?;
    let current = backend.discover_gpus();
    for &gpu in recipients {
        if !gpu.has_stable_identity() || !gpu.is_unique_recipient(&current) {
            return Err(io::Error::other(format!(
                "{}: Rail recipient changed; check identity before reuse",
                gpu.bdf
            )));
        }
    }
    Ok(())
}

/// A GPC map write or a probe addresses a PCI slot. Only acknowledge the
/// result when the unique recipients still match.
fn with_rail_recipients<B: TuneBackend, T>(
    backend: &mut B,
    recipients: &[&DiscoveredGpu],
    operation: impl FnOnce(&mut B) -> T,
) -> Result<T, SysfsWriteError> {
    check_rail_recipients(backend, recipients).map_err(SysfsWriteError::rejected)?;
    let result = operation(backend);
    check_rail_recipients(backend, recipients).map_err(SysfsWriteError::uncertain)?;
    Ok(result)
}

fn deliver_rail_gpc<B: TuneBackend>(
    backend: &mut B,
    recipients: &[&DiscoveredGpu],
    write: impl FnOnce(&mut B) -> Result<(), SysfsWriteError>,
) -> Result<(), SysfsWriteError> {
    with_rail_recipients(backend, recipients, write)?
}

/// Reconciles any crash breadcrumbs left from an interrupted probe, retries pending restores,
/// retires stale BDF map entries when a profiled card moved slots, updates metadata for GPUs
/// with stable hardware identity, and applies saved per-GPU ceilings without overriding driver
/// autonomous HBM backoff.
pub fn reconcile_and_apply<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
) -> io::Result<RunReport> {
    reconcile_and_apply_filtered(backend, store, state_path, None)
}

/// Same as [`reconcile_and_apply`], scoped strictly to `filter_gpu` when provided so a single-GPU
/// `calibrate --gpu` / `watch --gpu` invocation never alters other GPUs' profiles or sysfs entries.
pub fn reconcile_and_apply_filtered<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
) -> io::Result<RunReport> {
    let mut report = RunReport::default();
    let gpus = backend.discover_gpus();
    let (mode, overrides, pmu_volt) = policy(backend)?;

    // Applying a profile may update its slot and UUID. Never rewrite the
    // identity evidence needed for a later Rail HBM acknowledgement.
    for p in store.profiles.values() {
        if p.rail_hbm_nonce.is_some() && !mode.is_rail(p.family) {
            return Err(io::Error::other(
                "unfinished Rail HBM trial in Standard store",
            ));
        }
        if mode.is_rail(p.family)
            && p.testing_domain == ClockDomain::Hbm
            && gpus.iter().any(|g| {
                g.id == p.id && matches_gpu_filter(g, filter_gpu) && !p.matches_rail_gpu(g)
            })
        {
            return Err(io::Error::other("unfinished HBM trial recipient changed"));
        }
    }
    let (mut dirty, interrupted) = recover_rail_state(backend, mode, store, &gpus, filter_gpu);
    report.reconciled_crashes = interrupted;
    for prof in store.profiles.values_mut() {
        if !matches_profile_filter(prof, &gpus, filter_gpu) {
            continue;
        }
        // Rail GPC recovery always requests boot P0. Only its original
        // owner can reconcile an interrupted live-HBM calibration.
        if mode.is_rail(prof.family) {
            continue;
        }
        if prof.reconcile_with_gpc_ladder(mode.gpc_ladder(prof.family, pmu_volt)) {
            report.reconciled_crashes += 1;
            dirty = true;
            eprintln!(
                "nvdriver-tune: recovered crash breadcrumb for {} (status={}, hbm_ndiv={}, gpc_ndiv={})",
                prof.id,
                prof.status.as_str(),
                prof.hbm_ndiv,
                prof.gpc_ndiv
            );
        }
    }

    // Persist old BDFs durably in `pending_retire_bdfs` (appending, never overwriting unfinished
    // retirements across repeated moves) so retries still retire every stale entry.
    for gpu in &gpus {
        if !matches_gpu_filter(gpu, filter_gpu) {
            continue;
        }
        // Never persist or restore silicon profiles keyed solely by PCI slot (`bdf:...`).
        if !gpu.has_stable_identity() {
            continue;
        }
        let entry = store.profiles.entry(gpu.id.clone()).or_insert_with(|| {
            dirty = true;
            GpuProfile::new_for_gpu(gpu)
        });
        if backend.watch_owns_faults() && mode.is_rail(gpu.family) && !entry.rail_watch_open {
            entry.resume_rail_p0();
            entry.rail_watch_open = true;
            dirty = true;
        }
        if entry.last_bdf != gpu.bdf || entry.pci_device != gpu.pci_device {
            if !entry.last_bdf.is_empty()
                && entry.last_bdf != gpu.bdf
                && !entry
                    .pending_retire_bdfs
                    .iter()
                    .any(|b| b == &entry.last_bdf)
            {
                entry.pending_retire_bdfs.push(entry.last_bdf.clone());
            }
            // If card moved back into a BDF that was pending retirement, cancel that retirement.
            entry.pending_retire_bdfs.retain(|b| b != &gpu.bdf);
            entry.touch_metadata(gpu);
            dirty = true;
        }
    }

    if dirty {
        save_if_enabled(store, state_path)?;
    }

    let (applied, mut synced_dirty) = apply_profiles_to_sysfs_inner(
        backend, store, &gpus, &overrides, pmu_volt, state_path, filter_gpu,
    )?;
    // The intent is already durable. An empty slot has no recipient to
    // acknowledge it. Release only the watch scope, never the P0 delivery.
    if mode == ClockMode::Sxm2Rail && !backend.watch_owns_faults() {
        for p in store.profiles.values_mut() {
            if p.rail_watch_open
                && matches_profile_filter(p, &gpus, filter_gpu)
                && can_defer_rail_p0(backend, &gpus, p, &store.pending_reset_bdfs)
            {
                p.rail_watch_open = false;
                p.rail_p0 = RailP0::Deferred;
                synced_dirty = true;
            }
        }
    }
    if synced_dirty {
        save_if_enabled(store, state_path)?;
    }
    report.applied_gpus = applied;
    Ok(report)
}

/// Writes active saved ceilings of currently discovered GPUs with stable hardware identity into
/// the corresponding sysfs `*_ndiv_map` parameters while:
/// - Respecting manual `/etc/modprobe.d` overrides (including domainless wildcards & `gpc=0`).
/// - Skipping GPUs without stable identity (`bdf:...`) or live-calibration support (GP100/GA100).
/// - Durably retiring stale BDF entries from moved cards per domain so an unprofiled successor never inherits them.
/// - Detecting autonomous driver HBM backoff (live clock < already-submitted map ceiling),
///   persisting the downward sync BEFORE writing sysfs and re-checking live clock before write.
/// - Tracking pending sysfs synchronization per clock domain (`pending_sync_hbm` / `pending_sync_gpc`).
/// - Skipping no-op map writes so `v100_hbm_ndiv_map_gen` is not bumped unnecessarily.
pub fn apply_profiles_to_sysfs<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    gpus: &[DiscoveredGpu],
    overrides: &ManualOverrides,
    pmu_volt_enabled: bool,
) -> io::Result<()> {
    let mode = backend.clock_mode()?;
    let mut overrides = overrides.clone();
    mode.protect_hbm(&mut overrides);
    recover_rail_state(backend, mode, store, gpus, None);
    let _ = apply_profiles_to_sysfs_inner(
        backend,
        store,
        gpus,
        &overrides,
        mode.pmu_volt(pmu_volt_enabled),
        None,
        None,
    )?;
    Ok(())
}

fn cap_gpc_ndiv(family: GpuFamily, ndiv: u16, pmu_volt_enabled: bool) -> u16 {
    if !pmu_volt_enabled {
        ndiv.min(family.safe_gpc_ndiv())
    } else {
        ndiv
    }
}

fn effective_hbm_restore(prof: &GpuProfile, restore_target: RestoreTarget) -> RestoreTarget {
    match restore_target {
        RestoreTarget::Set(v) if v > 0 && !prof.is_hbm_allowed(v) => {
            if prof.hbm_ndiv > 0 && prof.is_hbm_allowed(prof.hbm_ndiv) {
                RestoreTarget::Set(prof.hbm_ndiv)
            } else {
                RestoreTarget::Remove
            }
        }
        other => other,
    }
}

fn effective_gpc_restore(
    prof: &GpuProfile,
    family: GpuFamily,
    restore_target: RestoreTarget,
    pmu_volt_enabled: bool,
) -> RestoreTarget {
    match restore_target {
        RestoreTarget::Set(v) if v > 0 && !prof.is_gpc_allowed(v) => {
            if prof.gpc_ndiv > 0 && prof.is_gpc_allowed(prof.gpc_ndiv) {
                RestoreTarget::Set(cap_gpc_ndiv(family, prof.gpc_ndiv, pmu_volt_enabled))
            } else {
                RestoreTarget::Remove
            }
        }
        RestoreTarget::Set(v) if v > 0 => {
            RestoreTarget::Set(cap_gpc_ndiv(family, v, pmu_volt_enabled))
        }
        other => other,
    }
}

/// A pending removal and no requested override are distinct. A failed Rail
/// ladder still owns an explicit zero even after the delivery marker clears.
fn gpc_map_target(
    mode: ClockMode,
    prof: &GpuProfile,
    gpu: &DiscoveredGpu,
    pmu_volt_enabled: bool,
) -> Option<RestoreTarget> {
    let target = match prof.pending_restore_gpc {
        Some(rt) => effective_gpc_restore(prof, gpu.family, rt, pmu_volt_enabled),
        None if prof.gpc_ndiv != 0 => {
            RestoreTarget::Set(cap_gpc_ndiv(gpu.family, prof.gpc_ndiv, pmu_volt_enabled))
        }
        None => RestoreTarget::Remove,
    };
    let effective = mode.recovery_target(gpu, ClockDomain::Gpc, target, Some(prof));
    (prof.pending_restore_gpc.is_some() || effective != RestoreTarget::Remove).then_some(effective)
}

fn expected_gpu_map_value(
    prof: &GpuProfile,
    gpu: &DiscoveredGpu,
    domain: ClockDomain,
    pmu_volt_enabled: bool,
    mode: ClockMode,
) -> Option<u16> {
    match domain {
        ClockDomain::Hbm => {
            if let Some(rt) = prof.pending_restore_hbm {
                match effective_hbm_restore(prof, rt) {
                    RestoreTarget::Set(v) => Some(v),
                    RestoreTarget::Remove => None,
                }
            } else if prof.hbm_ndiv != 0 {
                Some(prof.hbm_ndiv)
            } else {
                None
            }
        }
        ClockDomain::Gpc => match gpc_map_target(mode, prof, gpu, pmu_volt_enabled)? {
            RestoreTarget::Set(v) => Some(v),
            RestoreTarget::Remove => None,
        },
        ClockDomain::None => None,
    }
}

fn successor_matches(
    mode: ClockMode,
    gpu: &DiscoveredGpu,
    actual: Option<u16>,
    expected: Option<u16>,
) -> bool {
    actual == expected || (actual.is_none() && !(mode.is_rail(gpu.family) && expected == Some(0)))
}

/// Returns the discovered GPU other than `owner_id` (if any) currently occupying
/// `canonical_bdf` that holds an active persisted override in the same kernel map parameter.
#[allow(clippy::too_many_arguments)]
fn successor_owner_for_slot<'a>(
    gpus: &'a [DiscoveredGpu],
    store: &ProfileStore,
    owner_id: Option<&str>,
    family: GpuFamily,
    canonical_bdf: &str,
    domain: ClockDomain,
    mode: ClockMode,
    pmu_volt_enabled: bool,
) -> Option<&'a DiscoveredGpu> {
    gpus.iter().find(|g| {
        g.bdf == canonical_bdf
            && owner_id != Some(g.id.as_str())
            && g.has_stable_identity()
            && match domain {
                ClockDomain::Hbm => {
                    g.family.hbm_map_param() == family.hbm_map_param()
                        && store
                            .profiles
                            .get(&g.id)
                            .is_some_and(|p| p.hbm_ndiv != 0 || p.pending_restore_hbm.is_some())
                }
                ClockDomain::Gpc => {
                    g.family.gpc_map_param() == family.gpc_map_param()
                        && store
                            .profiles
                            .get(&g.id)
                            .is_some_and(|p| gpc_map_target(mode, p, g, pmu_volt_enabled).is_some())
                }
                ClockDomain::None => false,
            }
    })
}

fn can_force_write_hbm(filter_gpu: Option<&str>, map: &BdfClockMap, bdf: &str) -> bool {
    filter_gpu.is_none() || map.entries.iter().all(|(sel, _)| sel.is_exact_bdf(bdf))
}

fn matches_pending_reset_filter(
    entry: &PendingReset,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
) -> bool {
    let Some(f) = filter else {
        return true;
    };
    let canonical = normalize_bdf(&entry.bdf);
    let canonical_filter_id = canonicalize_hardware_id(f);
    entry.gpu_ids.iter().any(|id| {
        id.eq_ignore_ascii_case(f)
            || canonical_filter_id
                .as_deref()
                .is_some_and(|cid| id.eq_ignore_ascii_case(cid))
    }) || canonical
        .as_deref()
        .is_some_and(|b| normalize_bdf(f).as_deref() == Some(b))
        || canonical.as_deref().is_some_and(|b| {
            gpus.iter()
                .any(|g| g.bdf == b && matches_gpu_filter(g, Some(f)))
        })
}

#[allow(clippy::too_many_arguments)]
fn apply_profiles_to_sysfs_inner<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    gpus: &[DiscoveredGpu],
    overrides: &ManualOverrides,
    pmu_volt_enabled: bool,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
) -> io::Result<(usize, bool)> {
    let mode = backend.clock_mode()?;
    let mut initial_maps: BTreeMap<&'static str, BdfClockMap> = BTreeMap::new();
    let mut pending_maps: BTreeMap<&'static str, BdfClockMap> = BTreeMap::new();
    let mut force_write_params: BTreeSet<&'static str> = BTreeSet::new();
    let mut applied = 0usize;
    let mut store_dirty = false;
    let mut pre_write_dirty = false;
    #[derive(Clone, Copy)]
    enum ConfirmHbmPostCommit {
        None,
        Clear,
        Stamp { pre_baseline_ndiv: u16 },
    }
    struct ClearedMarkers {
        gpu_id: String,
        gpu_bdf: String,
        gpu_family: GpuFamily,
        clear_hbm_restore: bool,
        clear_gpc_restore: bool,
        clear_sync_hbm: bool,
        clear_sync_gpc: bool,
        confirm_hbm: ConfirmHbmPostCommit,
        hbm_param: Option<&'static str>,
        gpc_param: Option<&'static str>,
    }
    let mut cleared_markers: Vec<ClearedMarkers> = Vec::new();
    let mut rail_recipients = Vec::new();
    // Autonomous backoff sync targets to re-check against live clock BEFORE mutating `pending_maps`.
    let mut backoff_sync_rechecks: Vec<(String, String, &'static str, u16, GpuFamily)> = Vec::new();

    let load_map = |param: &'static str,
                    initial: &mut BTreeMap<&'static str, BdfClockMap>,
                    pending: &mut BTreeMap<&'static str, BdfClockMap>,
                    backend: &B|
     -> io::Result<()> {
        if !pending.contains_key(param) {
            let cur = backend.read_sysfs_map(param)?;
            initial.insert(param, cur.clone());
            pending.insert(param, cur);
        }
        Ok(())
    };

    let stage_retire_domain = |owner_id: Option<&str>,
                               family: GpuFamily,
                               canonical_bdf: &str,
                               domain: ClockDomain,
                               initial: &mut BTreeMap<&'static str, BdfClockMap>,
                               pending: &mut BTreeMap<&'static str, BdfClockMap>,
                               store: &ProfileStore|
     -> io::Result<()> {
        let (global_param, map_param) = match domain {
            ClockDomain::Hbm => (family.hbm_global_param(), family.hbm_map_param()),
            ClockDomain::Gpc => (Some("v100_p0_gpc_ndiv"), family.gpc_map_param()),
            ClockDomain::None => return Ok(()),
        };
        let Some(param) = map_param else {
            return Ok(());
        };
        if overrides.is_locked(global_param, Some(param), canonical_bdf) {
            return Ok(());
        }
        load_map(param, initial, pending, backend)?;
        if mode.is_rail(family) && slot_outside_inventory(backend, gpus, canonical_bdf) {
            // Leave this slot unchanged. The final map check retains its
            // intent only if the exact override still exists. Other cards
            // must still be able to receive their boot-P0 recovery.
            return Ok(());
        }
        if successor_owner_for_slot(
            gpus,
            store,
            owner_id,
            family,
            canonical_bdf,
            domain,
            mode,
            pmu_volt_enabled,
        )
        .is_some()
        {
            // Keep the successor's slot untouched here; completion is verified AFTER step 2,
            // HBM recheck, and step 3 commit so deferred successor writes keep the intent alive.
            return Ok(());
        }
        if let Some(map) = pending.get_mut(param) {
            map.remove_exact(canonical_bdf);
        }
        Ok(())
    };

    // 1a. Stage removal of durable `pending_retire_bdfs` entries per domain.
    let retire_targets: Vec<(String, GpuFamily, String)> = store
        .profiles
        .values()
        .filter(|p| matches_profile_filter(p, gpus, filter_gpu))
        .flat_map(|p| {
            p.pending_retire_bdfs
                .iter()
                .map(move |old| (p.id.clone(), p.family, old.clone()))
        })
        .collect();
    for (id, family, raw_old_bdf) in &retire_targets {
        if let Some(old_bdf) = normalize_bdf(raw_old_bdf) {
            for domain in [ClockDomain::Hbm, ClockDomain::Gpc] {
                stage_retire_domain(
                    Some(id.as_str()),
                    *family,
                    &old_bdf,
                    domain,
                    &mut initial_maps,
                    &mut pending_maps,
                    store,
                )?;
            }
        }
    }

    // 1b. Stage removal of any durable `pending_reset_bdfs` left by an interrupted/failed `reset`.
    let pending_resets: Vec<PendingReset> = store.pending_reset_bdfs.clone();
    let mut reset_candidates: Vec<PendingReset> = Vec::new();
    for entry in &pending_resets {
        let Some(reset_bdf) = normalize_bdf(&entry.bdf) else {
            reset_candidates.push(entry.clone());
            continue;
        };
        if !matches_pending_reset_filter(entry, gpus, filter_gpu) {
            continue;
        }
        reset_candidates.push(entry.clone());
        for domain in [ClockDomain::Hbm, ClockDomain::Gpc] {
            stage_retire_domain(
                None,
                entry.family,
                &reset_bdf,
                domain,
                &mut initial_maps,
                &mut pending_maps,
                store,
            )?;
        }
    }

    // 2. Apply pending restores and verified saved ceilings for discovered GPUs.
    for gpu in gpus {
        if !matches_gpu_filter(gpu, filter_gpu) {
            continue;
        }
        if !gpu.has_stable_identity() || !gpu.family.supports_live_calibration() {
            continue;
        }
        let Some(prof) = store.profiles.get_mut(&gpu.id) else {
            continue;
        };
        if !prof.has_stable_identity() {
            continue;
        }

        let mut clear_hbm_restore = false;
        let mut clear_gpc_restore = false;
        let mut clear_sync_hbm = false;
        let mut clear_sync_gpc = false;
        let mut confirm_hbm = ConfirmHbmPostCommit::None;
        let mut gpu_applied = false;

        if let Some(hbm_param) = gpu.family.hbm_map_param() {
            if !overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                if let Some(restore_target) = prof.pending_restore_hbm {
                    // Revalidate pending restore target against the post-recovery blacklist so
                    // crash recovery never reinstates a now-blacklisted rung (preserving Set(0)).
                    let effective_restore = effective_hbm_restore(prof, restore_target);
                    load_map(hbm_param, &mut initial_maps, &mut pending_maps, backend)?;
                    let map = pending_maps.get_mut(hbm_param).expect("loaded above");
                    match effective_restore {
                        RestoreTarget::Remove => {
                            map.remove_exact(&gpu.bdf);
                            if prof.pending_confirm_hbm {
                                confirm_hbm = ConfirmHbmPostCommit::Clear;
                            }
                        }
                        RestoreTarget::Set(v) => {
                            map.set_exact(&gpu.bdf, v)?;
                            if prof.pending_confirm_hbm {
                                if v == 0 {
                                    confirm_hbm = ConfirmHbmPostCommit::Clear;
                                } else {
                                    let pre_baseline_ndiv = backend
                                        .read_hwmon(&gpu.bdf)
                                        .mem_clock_mhz
                                        .and_then(|mhz| {
                                            gpu.family.hbm_rung_for_mhz(mhz, HBM_CLOCK_TOL_MHZ)
                                        })
                                        .unwrap_or(0);
                                    confirm_hbm = ConfirmHbmPostCommit::Stamp { pre_baseline_ndiv };
                                }
                            }
                        }
                    }
                    // Never force a rewrite of an identical shared HBM map during a filtered
                    // single-GPU run when other GPUs have entries in the map, as writing the
                    // identical map bumps `v100_hbm_ndiv_map_gen` for unselected GPUs too.
                    if can_force_write_hbm(filter_gpu, map, &gpu.bdf) {
                        force_write_params.insert(hbm_param);
                    }
                    clear_hbm_restore = true;
                    if prof.pending_sync_hbm {
                        clear_sync_hbm = true;
                    }
                    gpu_applied = true;
                } else if prof.hbm_ndiv != 0 {
                    load_map(hbm_param, &mut initial_maps, &mut pending_maps, backend)?;
                    let cur_effective = initial_maps
                        .get(hbm_param)
                        .and_then(|m| m.effective_value(&gpu.bdf));
                    // Detect autonomous driver backoff when the kernel's effective sysfs map
                    // entry (last matching selector, matching `hbm_clock.rs`) is at or above
                    // `prof.hbm_ndiv`. While `pending_confirm_hbm` is active (crash recovery
                    // stepped down to an untested rung), require two-sided confirmation before
                    // clearing protection, and end protection to allow backoff only when the
                    // live clock moved off this boot's baseline to a rung below target.
                    let mut observed_backoff = false;
                    let mut allow_backoff_check = !prof.pending_confirm_hbm;
                    let mut sampled_live_mhz: Option<u32> = None;
                    if prof.pending_confirm_hbm {
                        sampled_live_mhz = backend.read_hwmon(&gpu.bdf).mem_clock_mhz;
                        if let Some(live_mhz) = sampled_live_mhz {
                            if hbm_clock_matches_target(gpu.family, live_mhz, prof.hbm_ndiv) {
                                prof.clear_pending_confirm_hbm();
                                store_dirty = true;
                            } else if cur_effective == Some(prof.hbm_ndiv) {
                                let expected = gpu.family.hbm_ndiv_to_mhz(prof.hbm_ndiv);
                                if (live_mhz as f32) < expected - HBM_CLOCK_TOL_MHZ {
                                    let live_rung =
                                        gpu.family.hbm_rung_for_mhz(live_mhz, HBM_CLOCK_TOL_MHZ);
                                    let cur_boot = backend.current_boot_id();
                                    if prof.pending_confirm_hbm_same_boot(cur_boot.as_deref()) {
                                        // Only treat a same-boot live clock below target as
                                        // backoff of `prof.hbm_ndiv` when it rose strictly above
                                        // the recorded baseline (`baseline < live < target`, e.g.
                                        // stock 65 -> driver applied 78 -> backed off to 74). A
                                        // drop below `baseline` (e.g. 74 -> 65 DBE cancellation
                                        // or 82 -> 65 before 78 ran) cannot be attributed to
                                        // `prof.hbm_ndiv`, so lower the baseline without
                                        // blacklisting `prof.hbm_ndiv`.
                                        let climbed_then_backed_off = prof
                                            .pending_confirm_hbm_baseline
                                            != 0
                                            && prof.pending_confirm_hbm_baseline < prof.hbm_ndiv
                                            && live_rung.is_some_and(|r| {
                                                r > prof.pending_confirm_hbm_baseline
                                                    && r < prof.hbm_ndiv
                                            });
                                        if climbed_then_backed_off {
                                            prof.clear_pending_confirm_hbm();
                                            store_dirty = true;
                                            allow_backoff_check = true;
                                        } else if let Some(rung) = live_rung {
                                            if prof.pending_confirm_hbm_baseline == 0
                                                || rung < prof.pending_confirm_hbm_baseline
                                            {
                                                prof.pending_confirm_hbm_baseline = rung;
                                                store_dirty = true;
                                            }
                                        }
                                    } else if cur_boot.as_deref().is_some_and(|b| !b.is_empty()) {
                                        // Never compare against a previous boot's baseline (e.g.
                                        // an interrupted apply after reboot); record this boot's
                                        // observed baseline without demoting.
                                        prof.stamp_pending_confirm_hbm(
                                            live_rung.unwrap_or(0),
                                            cur_boot,
                                        );
                                        store_dirty = true;
                                    }
                                }
                            }
                        }
                    }
                    if allow_backoff_check
                        && cur_effective.is_some_and(|cur| {
                            cur == prof.hbm_ndiv || (prof.pending_sync_hbm && cur >= prof.hbm_ndiv)
                        })
                    {
                        let live_mhz_opt =
                            sampled_live_mhz.or_else(|| backend.read_hwmon(&gpu.bdf).mem_clock_mhz);
                        if let Some(live_mhz) = live_mhz_opt {
                            let expected = gpu.family.hbm_ndiv_to_mhz(prof.hbm_ndiv);
                            if (live_mhz as f32) < expected - HBM_CLOCK_TOL_MHZ {
                                observed_backoff = true;
                                if let Some(live_rung) =
                                    gpu.family.hbm_rung_for_mhz(live_mhz, HBM_CLOCK_TOL_MHZ)
                                {
                                    if live_rung < prof.hbm_ndiv {
                                        let old = prof.hbm_ndiv;
                                        if let Some(next) =
                                            prof.demote_hbm(Some(old), Some(live_rung))
                                        {
                                            eprintln!(
                                                "nvdriver-tune: detected autonomous driver HBM backoff on {} ({old} -> {next}, live {live_mhz} MHz); syncing profile downward",
                                                gpu.bdf
                                            );
                                            prof.pending_sync_hbm = true;
                                            pre_write_dirty = true;
                                            store_dirty = true;
                                            clear_sync_hbm = true;
                                            if next == 0 {
                                                let map = pending_maps
                                                    .get_mut(hbm_param)
                                                    .expect("loaded above");
                                                map.remove_exact(&gpu.bdf);
                                            } else {
                                                // Defer staging `set_exact` until AFTER the
                                                // post-save live-clock recheck so a deferred write
                                                // preserves original selector order & precedence.
                                                backoff_sync_rechecks.push((
                                                    gpu.id.clone(),
                                                    gpu.bdf.clone(),
                                                    hbm_param,
                                                    next,
                                                    gpu.family,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !observed_backoff {
                        let map = pending_maps.get_mut(hbm_param).expect("loaded above");
                        map.set_exact(&gpu.bdf, prof.hbm_ndiv)?;
                        if prof.pending_confirm_hbm && cur_effective != Some(prof.hbm_ndiv) {
                            let pre_baseline_ndiv = sampled_live_mhz
                                .and_then(|mhz| gpu.family.hbm_rung_for_mhz(mhz, HBM_CLOCK_TOL_MHZ))
                                .unwrap_or(0);
                            confirm_hbm = ConfirmHbmPostCommit::Stamp { pre_baseline_ndiv };
                        }
                        if prof.pending_sync_hbm {
                            if can_force_write_hbm(filter_gpu, map, &gpu.bdf) {
                                force_write_params.insert(hbm_param);
                            }
                            clear_sync_hbm = true;
                        }
                        gpu_applied = true;
                    }
                }
            }
        }

        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                if let Some(effective_restore) = gpc_map_target(mode, prof, gpu, pmu_volt_enabled) {
                    if mode.is_rail(gpu.family) {
                        rail_recipients.push(gpu);
                    }
                    load_map(gpc_param, &mut initial_maps, &mut pending_maps, backend)?;
                    let map = pending_maps.get_mut(gpc_param).expect("loaded above");
                    match effective_restore {
                        RestoreTarget::Remove => {
                            map.remove_exact(&gpu.bdf);
                        }
                        RestoreTarget::Set(v) => {
                            map.set_exact(&gpu.bdf, v)?;
                        }
                    }
                    clear_gpc_restore = prof.pending_restore_gpc.is_some();
                    clear_sync_gpc = prof.pending_sync_gpc;
                    if clear_gpc_restore || clear_sync_gpc {
                        force_write_params.insert(gpc_param);
                    }
                    gpu_applied = true;
                }
            }
        }

        if gpu_applied {
            applied += 1;
        }
        if clear_hbm_restore
            || clear_gpc_restore
            || clear_sync_hbm
            || clear_sync_gpc
            || !matches!(confirm_hbm, ConfirmHbmPostCommit::None)
        {
            cleared_markers.push(ClearedMarkers {
                gpu_id: gpu.id.clone(),
                gpu_bdf: gpu.bdf.clone(),
                gpu_family: gpu.family,
                clear_hbm_restore,
                clear_gpc_restore,
                clear_sync_hbm,
                clear_sync_gpc,
                confirm_hbm,
                hbm_param: gpu.family.hbm_map_param(),
                gpc_param: gpu.family.gpc_map_param(),
            });
        }
    }

    // Persist any detected autonomous backoff demotion BEFORE changing the live sysfs map, so
    // an interruption or failed save cannot leave a lower map with a stale higher profile.
    if pre_write_dirty {
        save_if_enabled(store, state_path)?;
    }

    // Re-check live HBM clock BEFORE staging an autonomous-backoff sync write: if the driver
    // backed off even further while we were saving, leave the BDF's original entries untouched
    // (preserving selector order and wildcard precedence) and keep `pending_sync_hbm` active.
    let mut deferred_hbm_params: BTreeSet<&'static str> = BTreeSet::new();
    for (gpu_id, bdf, param, next_ndiv, family) in &backoff_sync_rechecks {
        let stepped_lower = backend
            .read_hwmon(bdf)
            .mem_clock_mhz
            .is_some_and(|live_mhz| {
                let planned_mhz = family.hbm_ndiv_to_mhz(*next_ndiv);
                (live_mhz as f32) < planned_mhz - HBM_CLOCK_TOL_MHZ
            });
        if stepped_lower {
            deferred_hbm_params.insert(*param);
            for m in &mut cleared_markers {
                if m.gpu_id == *gpu_id {
                    m.clear_sync_hbm = false;
                }
            }
        } else if let Some(pending) = pending_maps.get_mut(param) {
            pending.set_exact(bdf, *next_ndiv)?;
        }
    }

    // 3. Commit only maps that actually changed (or have a pending sync/restore).
    // When any GPU on a shared HBM map deferred its backoff update, suppress identical forced
    // rewrites on that map so the kernel does not treat the generation bump as a fresh explicit
    // request for the deferred GPU, and retain the HBM sync/restore markers that depended on it.
    // Record per-parameter success/failure so a later map write failure (e.g. GPC) still
    // acknowledges an already-committed map (e.g. HBM) without clearing the failed map's markers.
    let mut committed_params: BTreeSet<&'static str> = BTreeSet::new();
    let mut failed_params: BTreeSet<&'static str> = BTreeSet::new();
    let mut first_write_err: Option<io::Error> = None;
    for (param, map) in &pending_maps {
        let unchanged = initial_maps.get(param).is_some_and(|orig| orig == map);
        if unchanged && (!force_write_params.contains(param) || deferred_hbm_params.contains(param))
        {
            if force_write_params.contains(param) && deferred_hbm_params.contains(param) {
                for m in &mut cleared_markers {
                    if m.hbm_param == Some(*param) {
                        m.clear_hbm_restore = false;
                        m.clear_sync_hbm = false;
                    }
                }
            }
            continue;
        }
        let delivery =
            if !rail_recipients.is_empty() && Some(*param) == GpuFamily::Gv100.gpc_map_param() {
                deliver_rail_gpc(backend, &rail_recipients, |b| b.write_sysfs_map(param, map))
            } else {
                backend.write_sysfs_map(param, map)
            };
        if mode == ClockMode::Sxm2Rail
            && backend.watch_owns_faults()
            && delivery
                .as_ref()
                .err()
                .is_none_or(|e| !e.confirmed_not_applied)
        {
            let mut changed = Vec::new();
            for gpu in gpus {
                if gpu.family.gpc_map_param() != Some(*param) {
                    continue;
                }
                let prior = initial_maps
                    .get(param)
                    .and_then(|m| m.effective_value(&gpu.bdf));
                if map.effective_value(&gpu.bdf) != prior {
                    changed.push(gpu.id.as_str());
                }
            }
            fence_delivery(backend, &changed);
        }
        match delivery {
            Ok(()) => {
                committed_params.insert(param);
            }
            Err(e) => {
                failed_params.insert(param);
                if first_write_err.is_none() {
                    first_write_err = Some(e.io_error);
                }
            }
        }
    }

    // Verify retirement and reset completion AFTER the HBM recheck and map commit so a deferred
    // successor replacement keeps the retirement/reset intent alive while the stale entry remains.
    let slot_retirement_done =
        |owner_id: Option<&str>, family: GpuFamily, canonical_bdf: &str, store: &ProfileStore| {
            for domain in [ClockDomain::Hbm, ClockDomain::Gpc] {
                let (global_param, map_param) = match domain {
                    ClockDomain::Hbm => (family.hbm_global_param(), family.hbm_map_param()),
                    ClockDomain::Gpc => (Some("v100_p0_gpc_ndiv"), family.gpc_map_param()),
                    ClockDomain::None => continue,
                };
                let Some(param) = map_param else {
                    continue;
                };
                if overrides.is_locked(global_param, Some(param), canonical_bdf) {
                    continue;
                }
                let final_map = if committed_params.contains(param) {
                    pending_maps.get(param)
                } else {
                    initial_maps.get(param)
                };
                let final_val = final_map.and_then(|m| m.exact_value(canonical_bdf));
                if let Some(succ) = successor_owner_for_slot(
                    gpus,
                    store,
                    owner_id,
                    family,
                    canonical_bdf,
                    domain,
                    mode,
                    pmu_volt_enabled,
                ) {
                    let succ_expected = store.profiles.get(&succ.id).and_then(|p| {
                        expected_gpu_map_value(p, succ, domain, pmu_volt_enabled, mode)
                    });
                    if !successor_matches(mode, succ, final_val, succ_expected) {
                        return false;
                    }
                } else if final_val.is_some() {
                    return false;
                }
            }
            true
        };

    // Only clear pending recovery/sync/retirement/reset markers AFTER ALL sysfs writes succeeded.
    for (id, family, raw_old_bdf) in retire_targets {
        let done = match normalize_bdf(&raw_old_bdf) {
            Some(old_bdf) => slot_retirement_done(Some(id.as_str()), family, &old_bdf, store),
            None => true,
        };
        if done {
            if let Some(prof) = store.profiles.get_mut(&id) {
                let before = prof.pending_retire_bdfs.len();
                prof.pending_retire_bdfs.retain(|b| b != &raw_old_bdf);
                if prof.pending_retire_bdfs.len() != before {
                    store_dirty = true;
                }
            }
        }
    }
    let mut reset_targets_done: Vec<PendingReset> = Vec::new();
    for entry in reset_candidates {
        let done = match normalize_bdf(&entry.bdf) {
            Some(reset_bdf) => slot_retirement_done(None, entry.family, &reset_bdf, store),
            None => true,
        };
        if done {
            reset_targets_done.push(entry);
        }
    }
    if !reset_targets_done.is_empty() {
        let before = store.pending_reset_bdfs.len();
        store
            .pending_reset_bdfs
            .retain(|item| !reset_targets_done.contains(item));
        if store.pending_reset_bdfs.len() != before {
            store_dirty = true;
        }
    }
    for m in cleared_markers {
        let hbm_ok = m.hbm_param.is_none_or(|p| !failed_params.contains(p));
        let gpc_ok = m.gpc_param.is_none_or(|p| !failed_params.contains(p));
        let hbm_write_info = m.hbm_param.map(|p| {
            let orig_map = initial_maps.get(p);
            let new_map = pending_maps.get(p);
            let orig_eff = orig_map.and_then(|map| map.effective_value(&m.gpu_bdf));
            let new_eff = new_map.and_then(|map| map.effective_value(&m.gpu_bdf));
            let committed = committed_params.contains(p);
            // If the raw map contained malformed tokens (e.g. `,garbage`) that `format_checked()`
            // stripped while keeping this GPU's effective entry identical, the kernel saw a hash
            // change rather than an explicit targeted write for this GPU. Keep restore/sync
            // retryable so the next pass (now on a clean map) delivers the targeted write.
            let stripped_malformed_only = committed
                && orig_eff == new_eff
                && orig_map.is_some_and(|o| o.has_malformed_tokens);
            // Mirror `HbmWriteTracker::observe`: only consider the committed map as targeting this
            // GPU when its effective entry changed OR the kernel's raw-map hash stayed identical.
            let targeted_gpu = committed
                && (orig_eff != new_eff
                    || orig_map.is_some_and(|o| {
                        new_map.is_some_and(|n| o.same_kernel_hbm_hash_for_bdf(n, &m.gpu_bdf))
                    }));
            (orig_eff, targeted_gpu, stripped_malformed_only)
        });
        let stripped_malformed_only = hbm_write_info.is_some_and(|(_, _, s)| s);
        if let Some(prof) = store.profiles.get_mut(&m.gpu_id) {
            if m.clear_hbm_restore && hbm_ok && !stripped_malformed_only {
                prof.pending_restore_hbm = None;
                store_dirty = true;
            }
            if m.clear_gpc_restore && gpc_ok {
                prof.pending_restore_gpc = None;
                store_dirty = true;
            }
            if m.clear_sync_hbm && hbm_ok && !stripped_malformed_only {
                prof.pending_sync_hbm = false;
                store_dirty = true;
            }
            if m.clear_sync_gpc && gpc_ok {
                prof.pending_sync_gpc = false;
                prof.resume_rail_p0();
                // A present GPU must receive P0 before releasing its scope.
                if mode.is_rail(prof.family) && !backend.watch_owns_faults() && prof.gpc_ndiv == 0 {
                    prof.rail_watch_open = false;
                }
                store_dirty = true;
            }
            if hbm_ok {
                match m.confirm_hbm {
                    ConfirmHbmPostCommit::None => {}
                    ConfirmHbmPostCommit::Clear => {
                        if m.clear_hbm_restore && !stripped_malformed_only {
                            prof.clear_pending_confirm_hbm();
                            store_dirty = true;
                        }
                    }
                    ConfirmHbmPostCommit::Stamp { pre_baseline_ndiv } => {
                        let (orig_eff, hbm_targeted_gpu) = hbm_write_info
                            .map_or((None, false), |(orig, targeted, _)| (orig, targeted));
                        if hbm_targeted_gpu {
                            let post_mhz = backend.read_hwmon(&m.gpu_bdf).mem_clock_mhz;
                            if post_mhz.is_some_and(|mhz| {
                                prof.hbm_ndiv != 0
                                    && hbm_clock_matches_target(m.gpu_family, mhz, prof.hbm_ndiv)
                            }) {
                                prof.clear_pending_confirm_hbm();
                            } else {
                                // Raise `pre_baseline_ndiv` to any lower pre-write effective
                                // request (`orig < target`, e.g. a previously queued 74) so a
                                // rise explainable by that pre-write request is never mistaken
                                // for backoff from `prof.hbm_ndiv`. Then keep the lower of
                                // `effective_pre` and `post_rung` so a fast `65 -> 78 -> 74`
                                // backoff before `post_mhz` keeps baseline 65 while a pre-write
                                // `82 -> 65` drop still re-baselines down to 65.
                                let effective_pre = match orig_eff {
                                    Some(orig) if orig < prof.hbm_ndiv => {
                                        pre_baseline_ndiv.max(orig)
                                    }
                                    _ => pre_baseline_ndiv,
                                };
                                let post_rung = post_mhz
                                    .and_then(|mhz| {
                                        m.gpu_family.hbm_rung_for_mhz(mhz, HBM_CLOCK_TOL_MHZ)
                                    })
                                    .unwrap_or(0);
                                let baseline_ndiv = match (effective_pre, post_rung) {
                                    (0, p) => p,
                                    (pre, 0) => pre,
                                    (pre, p) => pre.min(p),
                                };
                                prof.stamp_pending_confirm_hbm(
                                    baseline_ndiv,
                                    backend.current_boot_id(),
                                );
                            }
                            store_dirty = true;
                        }
                    }
                }
            }
        }
    }

    if let Some(err) = first_write_err {
        // Persist any partial progress (e.g. HBM succeeded before GPC failed) before returning
        // the write error so retry does not re-issue already-acknowledged map requests; if that
        // save also fails, report both errors.
        return save_after_delivery(store, state_path.filter(|_| store_dirty), Err(err));
    }

    Ok((applied, store_dirty))
}

/// Removes retired GPU BDF entries from live sysfs `*_ndiv_map` parameters (e.g. during `reset`),
/// skipping admin-locked entries and ignoring `NotFound` when `nvidia_rs` is not loaded.
pub fn clear_sysfs_entries_for_profiles<B: TuneBackend>(
    backend: &mut B,
    removed: &[(GpuFamily, String)],
) -> io::Result<()> {
    let (_, overrides, _) = policy(backend)?;
    for (family, raw_bdf) in removed {
        let Some(bdf) = normalize_bdf(raw_bdf) else {
            continue;
        };
        if let Some(hbm_param) = family.hbm_map_param() {
            if !overrides.is_locked(family.hbm_global_param(), Some(hbm_param), &bdf) {
                match update_single_gpu_param(
                    backend,
                    hbm_param,
                    &bdf,
                    RestoreTarget::Remove,
                    false,
                ) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        if let Some(gpc_param) = family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &bdf) {
                match update_single_gpu_param(
                    backend,
                    gpc_param,
                    &bdf,
                    RestoreTarget::Remove,
                    false,
                ) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }
    Ok(())
}

/// Resets saved profile(s) and clears matching live sysfs map entries with durable reset intent.
///
/// When `state_path` is `Some(path)`, profile deletion and `pending_reset_bdfs` are committed
/// atomically to disk BEFORE mutating any live sysfs map. If live cleanup fails or is interrupted,
/// the old profile cannot be replayed and the next `apply`/`watch` cycle finishes clearing sysfs.
/// Returns the number of persisted profiles removed.
pub fn reset_profiles<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter: Option<&str>,
) -> io::Result<usize> {
    let (mode, overrides, pmu_volt_enabled) = policy(backend)?;
    let discovered = backend.discover_gpus();
    let mut removed_bdfs: Vec<PendingReset> = Vec::new();
    let mut reset_gpu_ids: Vec<String> = Vec::new();
    let mut push_unique = |family: GpuFamily, raw_bdf: &str, gpu_id: Option<&str>| {
        let Some(bdf) = normalize_bdf(raw_bdf) else {
            return;
        };
        let clean_id = gpu_id.and_then(canonicalize_hardware_id);
        if let Some(existing) = removed_bdfs
            .iter_mut()
            .find(|e| e.family == family && e.bdf == bdf)
        {
            if let Some(id) = clean_id {
                if !existing.gpu_ids.iter().any(|x| x == &id) {
                    existing.gpu_ids.push(id);
                }
            }
            return;
        }
        let mut gpu_ids = Vec::new();
        if let Some(id) = clean_id {
            gpu_ids.push(id);
        }
        removed_bdfs.push(PendingReset {
            family,
            bdf,
            gpu_ids,
        });
    };
    let mut push_reset_id = |id: &str| {
        if let Some(canonical) = canonicalize_hardware_id(id) {
            if !reset_gpu_ids.iter().any(|x| x == &canonical) {
                reset_gpu_ids.push(canonical);
            }
        }
    };
    let before = store.profiles.len();
    if let Some(target) = filter {
        store.profiles.retain(|id, p| {
            let matches = matches_profile_filter(p, &discovered, Some(target));
            if matches {
                push_reset_id(id);
                // Canonicalize historical BDFs BEFORE checking successor occupancy so a
                // noncanonical address (e.g. `0000:81:0.0`) cannot bypass the occupancy check
                // and remove another GPU's canonical override.
                for raw_bdf in std::iter::once(p.last_bdf.as_str())
                    .chain(p.pending_retire_bdfs.iter().map(String::as_str))
                {
                    let Some(bdf) = normalize_bdf(raw_bdf) else {
                        continue;
                    };
                    let occupied_by_other = discovered.iter().any(|g| g.bdf == bdf && g.id != *id);
                    if !occupied_by_other {
                        push_unique(p.family, &bdf, Some(id.as_str()));
                    }
                }
            }
            !matches
        });
        // Also retire any live sysfs entry for a matching discovered GPU even if no profile existed.
        for g in &discovered {
            if matches_gpu_filter(g, Some(target)) {
                push_reset_id(&g.id);
                push_unique(g.family, &g.bdf, Some(g.id.as_str()));
            }
        }
        // If `target` is a valid explicit hardware ID (`dsn:` / `uuid:` / `pci:`) for an offline
        // GPU whose profile was already absent, advance its per-GPU reset generation/boundary
        // without accepting malformed selectors that could corrupt `profiles.conf`.
        if let Some(canonical_id) = canonicalize_hardware_id(target) {
            push_reset_id(&canonical_id);
        }
    } else {
        for p in store.profiles.values() {
            push_unique(p.family, &p.last_bdf, Some(p.id.as_str()));
            for old_bdf in &p.pending_retire_bdfs {
                push_unique(p.family, old_bdf, Some(p.id.as_str()));
            }
        }
        for g in &discovered {
            push_unique(g.family, &g.bdf, Some(g.id.as_str()));
        }
        store.profiles.clear();
    }
    let cleared = before.saturating_sub(store.profiles.len());

    // Persist profile deletion + durable reset intent BEFORE editing live sysfs maps so no
    // mid-cleanup failure or interruption can leave live state cleared with an authoritative old
    // profile that the watcher would replay.
    if let Some(path) = state_path {
        let boot_id = backend.current_boot_id();
        let reset_ts_us = backend.current_kmsg_ts_us();
        for entry in &removed_bdfs {
            if entry.gpu_ids.is_empty() {
                store.record_pending_reset(entry.family, &entry.bdf, None);
            } else {
                for id in &entry.gpu_ids {
                    store.record_pending_reset(entry.family, &entry.bdf, Some(id.as_str()));
                }
            }
        }
        if filter.is_none() {
            // Advance global reset generation & kmsg boundary on EVERY persisted unfiltered reset,
            // even when no profiles/GPUs were present locally (e.g. offline card with queued fault).
            store.record_global_reset(boot_id.as_deref(), reset_ts_us);
        } else if !reset_gpu_ids.is_empty() {
            store.record_gpu_resets(
                reset_gpu_ids.iter().map(String::as_str),
                boot_id.as_deref(),
                reset_ts_us,
            );
        }
        store.save_atomic(path)?;
    }

    // Collect cleanup targets: both newly removed BDFs AND any pre-existing durable
    // `pending_reset_bdfs` matching `filter` (so a second `reset` retries failed cleanup even
    // when the profile was already deleted and the slot is empty or the GPU went offline).
    let mut cleanup_targets = removed_bdfs.clone();
    for entry in &store.pending_reset_bdfs {
        let Some(bdf) = normalize_bdf(&entry.bdf) else {
            continue;
        };
        if matches_pending_reset_filter(entry, &discovered, filter)
            && !cleanup_targets
                .iter()
                .any(|e| e.family == entry.family && e.bdf == bdf)
        {
            cleanup_targets.push(PendingReset {
                family: entry.family,
                bdf,
                gpu_ids: entry.gpu_ids.clone(),
            });
        }
    }

    // Preflight may have accepted the map only after removing this exact
    // override. Retire it before any historical slot writes the shared map.
    if mode == ClockMode::Sxm2Rail && filter.is_some() && cleanup_targets.len() > 1 {
        let param = GpuFamily::Gv100.gpc_map_param().expect("GV100 GPC map");
        if let Ok(map) = backend.read_sysfs_map(param) {
            if let Some(current) =
                rail_reset_slot(backend, &discovered, filter, &overrides, store, &map)
            {
                if let Some(pos) = cleanup_targets
                    .iter()
                    .position(|entry| entry.family == GpuFamily::Gv100 && entry.bdf == current)
                {
                    cleanup_targets[..=pos].rotate_right(1);
                }
            }
        }
    }
    let mut completed_targets: Vec<(GpuFamily, String)> = Vec::new();
    for entry in &cleanup_targets {
        let family = entry.family;
        let bdf = &entry.bdf;
        let mut all_domains_done = true;
        for domain in [ClockDomain::Hbm, ClockDomain::Gpc] {
            let (global_param, map_param) = match domain {
                ClockDomain::Hbm => (family.hbm_global_param(), family.hbm_map_param()),
                ClockDomain::Gpc => (Some("v100_p0_gpc_ndiv"), family.gpc_map_param()),
                ClockDomain::None => continue,
            };
            let Some(param) = map_param else {
                continue;
            };
            if overrides.is_locked(global_param, Some(param), bdf) {
                continue;
            }
            if let Some(succ) = successor_owner_for_slot(
                &discovered,
                store,
                None,
                family,
                bdf,
                domain,
                mode,
                pmu_volt_enabled,
            ) {
                // Preserve a kept successor's override; acknowledge completion only if the live
                // map is absent/unloaded or already matches the successor's expected target.
                match backend.read_sysfs_map(param) {
                    Ok(map) => {
                        let cur_val = map.exact_value(bdf);
                        let succ_expected = store.profiles.get(&succ.id).and_then(|p| {
                            expected_gpu_map_value(p, succ, domain, pmu_volt_enabled, mode)
                        });
                        if !successor_matches(mode, succ, cur_val, succ_expected) {
                            all_domains_done = false;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
                continue;
            }
            if mode.is_rail(family) && slot_outside_inventory(backend, &discovered, bdf) {
                if backend.read_sysfs_map(param)?.exact_value(bdf).is_none() {
                    continue;
                }
                return Err(io::Error::other(format!(
                    "cannot reset occupied or unknown PCI slot {bdf}"
                )));
            }
            match update_single_gpu_param(backend, param, bdf, RestoreTarget::Remove, false) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        if all_domains_done {
            completed_targets.push((family, bdf.clone()));
        }
    }

    if let Some(path) = state_path {
        if !completed_targets.is_empty() {
            let before_pending = store.pending_reset_bdfs.len();
            store.pending_reset_bdfs.retain(|e| {
                let norm = normalize_bdf(&e.bdf).unwrap_or_else(|| e.bdf.clone());
                !completed_targets
                    .iter()
                    .any(|(cf, cb)| *cf == e.family && cb == &norm)
            });
            if store.pending_reset_bdfs.len() != before_pending {
                store.save_atomic(path)?;
            }
        }
    }

    Ok(cleared)
}

enum LadderResult {
    Completed,
    YieldedBusy,
    Unavailable,
    AbortedNonFault,
    Exhausted,
}

fn non_probing_status(st: ProfileStatus) -> ProfileStatus {
    if st == ProfileStatus::Probing {
        ProfileStatus::Unprofiled
    } else {
        st
    }
}

/// One recipient for the whole ladder. A changed identity is not a failed
/// rung and must not fall through to ordinary write-error cleanup.
struct ProbeTarget<'a> {
    gpu: &'a DiscoveredGpu,
    domain: ClockDomain,
    param: &'a str,
    rail: bool,
    path: Option<&'a Path>,
    filter: Option<&'a str>,
}

impl ProbeTarget<'_> {
    fn guarded<B: TuneBackend, T>(
        &self,
        backend: &mut B,
        store: &mut ProfileStore,
        operation: impl FnOnce(&mut B) -> T,
    ) -> io::Result<T> {
        if !self.rail {
            return Ok(operation(backend));
        }
        match with_rail_recipients(backend, &[self.gpu], operation) {
            Ok(result) => Ok(result),
            Err(lost) => {
                let p = store
                    .profiles
                    .get_mut(&self.gpu.id)
                    .ok_or_else(|| io::Error::other("missing Rail trial profile"))?;
                if p.testing_domain == ClockDomain::Gpc {
                    p.testing_domain = ClockDomain::None;
                    p.testing_ndiv = 0;
                }
                revoke_rail_gpc(p, RailRevocation::RecipientChanged);
                p.rail_watch_open = true;
                save_after_delivery(store, self.path, Err(lost.io_error))
            }
        }
    }

    fn write<B: TuneBackend>(
        &self,
        backend: &mut B,
        store: &mut ProfileStore,
        target: RestoreTarget,
        force: bool,
    ) -> io::Result<Result<(), SysfsWriteError>> {
        self.guarded(backend, store, |b| {
            update_single_gpu_param_classified(b, self.param, &self.gpu.bdf, target, force)
        })
    }

    fn restore_after_interrupt<B: TuneBackend>(
        &self,
        backend: &mut B,
        store: &mut ProfileStore,
        prior: RestoreTarget,
        prev_status: ProfileStatus,
    ) -> io::Result<()> {
        // Both a pre-rung busy check and post-probe settling can see load
        // after the last log drain. A late SM decision supersedes the prior.
        let standalone = self.rail && !backend.watch_owns_faults();
        if !standalone || !recover_unconfirmed_sm(backend, store, self.path, self.gpu)? {
            let result = self.write(backend, store, prior, true)?;
            if let Some(p) = store.profiles.get_mut(&self.gpu.id) {
                p.testing_domain = ClockDomain::None;
                p.testing_ndiv = 0;
                // A failed restore skips the final log drain. Leave a
                // restart fence for any SM fault during that write.
                p.rail_watch_open |= self.rail && result.is_err();
                let pending = result.is_err().then_some(prior);
                match self.domain {
                    ClockDomain::Hbm => p.pending_restore_hbm = pending,
                    ClockDomain::Gpc => p.pending_restore_gpc = pending,
                    ClockDomain::None => {}
                }
                p.status = non_probing_status(prev_status);
                p.updated_epoch = now_epoch();
            }
            if standalone && result.is_ok() {
                // Keep the on-disk fence until the restore and its last drain.
                flush_kmsg_before_probe(backend, store, self.path, self.filter)?;
                if let Some(p) = store.profiles.get_mut(&self.gpu.id) {
                    p.rail_watch_open = false;
                }
            }
            save_after_delivery(store, self.path, result.map_err(|e| e.io_error))?;
        } else {
            flush_kmsg_before_probe(backend, store, self.path, self.filter)?;
        }
        Ok(())
    }
}

/// Drains queued kmsg events before a probe step so pre-existing faults are processed by the live
/// ratchet instead of discarded, while leaving post-write settle faults intact for the probe.
/// If a fault demotion cannot be delivered to sysfs (or fails before save), preserves all
/// unprocessed events back on the backend queue and defers probing.
fn flush_kmsg_before_probe<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
) -> io::Result<()> {
    let mode = backend.clock_mode()?;
    let mut events = backend.drain_kmsg_events();
    if mode == ClockMode::Sxm2Rail {
        // All of these records predate the first delivery in this flush.
        let gpus = backend.discover_gpus();
        let boot = backend.current_boot_id();
        let mut seen = BTreeSet::new();
        events.retain(|ev| {
            if !ev.kind.is_sm() {
                return true;
            }
            let Some(gpu) = resolve_fault_gpu(&gpus, ev) else {
                return false;
            };
            !is_fault_before_reset(store, &gpu.id, ev, boot.as_deref()) && seen.insert(&gpu.id)
        });
    }
    let mut iter = events.into_iter();
    while let Some(ev) = iter.next() {
        match handle_fault_event_detailed(backend, store, state_path, &ev, filter_gpu) {
            Ok(FaultApplyOutcome::Applied | FaultApplyOutcome::Unchanged) => {}
            Ok(FaultApplyOutcome::DurablePendingSync(e)) => {
                // Already durably committed: do NOT requeue `ev`, only preserve remaining events.
                let remaining: Vec<FaultEvent> = iter.collect();
                if !remaining.is_empty() {
                    backend.requeue_kmsg_events(remaining);
                }
                return Err(e);
            }
            Err(e) => {
                // Failed before durable commit: preserve `ev` AND all remaining events.
                let mut remaining = Vec::with_capacity(1 + iter.len());
                remaining.push(ev);
                remaining.extend(iter);
                backend.requeue_kmsg_events(remaining);
                return Err(e);
            }
        }
    }
    Ok(())
}

/// A Rail watcher must retain ownership of retries. Yield before writing a
/// candidate if any records need binding to the locked profile snapshot.
fn probe_log_ready<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    path: Option<&Path>,
    filter: Option<&str>,
) -> io::Result<bool> {
    if !backend.watch_owns_faults() {
        flush_kmsg_before_probe(backend, store, path, filter)?;
        return Ok(true);
    }
    let events = backend.drain_kmsg_events();
    let ready = events.is_empty() && !backend.kmsg_deferred() && !backend.kmsg_gap();
    backend.requeue_kmsg_events(events);
    Ok(ready)
}

#[allow(clippy::too_many_arguments)]
fn probe_domain_ladder<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    domain: ClockDomain,
    param: &str,
    ladder: &[u16],
    mode: ClockMode,
    multi_gv100: bool,
    filter_gpu: Option<&str>,
) -> io::Result<LadderResult> {
    let recipient = ProbeTarget {
        gpu,
        domain,
        param,
        rail: mode.is_rail(gpu.family) && domain == ClockDomain::Gpc,
        path: state_path,
        filter: filter_gpu,
    };
    if recipient.rail
        && !store
            .profiles
            .get(&gpu.id)
            .is_some_and(|p| p.matches_rail_gpu(gpu))
    {
        return Err(io::Error::other("Rail profile changed since application"));
    }
    // Drain pre-existing kmsg events BEFORE taking eligibility and restoration baselines so a
    // queued fault that demotes this GPU/domain governs both candidate selection and restore.
    if !probe_log_ready(backend, store, state_path, filter_gpu)? {
        return Ok(LadderResult::AbortedNonFault);
    }

    let mut prev_status = non_probing_status(
        store
            .profiles
            .get(&gpu.id)
            .map_or(ProfileStatus::Unprofiled, |p| p.status),
    );
    let mut prior_entry = backend.read_sysfs_map(param)?.exact_value(&gpu.bdf);
    let mut failed_rung_active = false;

    for &ndiv in ladder {
        // Re-flush any newly queued faults before evaluating each rung, and refresh baseline if
        // a queued fault updated this GPU's profile/blacklist.
        let prev_demotions = store.profiles.get(&gpu.id).map_or(0, |p| p.demotions);
        if !probe_log_ready(backend, store, state_path, filter_gpu)? {
            if failed_rung_active {
                if let Some(target) = store
                    .profiles
                    .get(&gpu.id)
                    .and_then(|p| p.pending_restore_gpc)
                {
                    recipient.restore_after_interrupt(backend, store, target, prev_status)?;
                }
            }
            return Ok(LadderResult::AbortedNonFault);
        }
        let cur_demotions = store.profiles.get(&gpu.id).map_or(0, |p| p.demotions);
        if cur_demotions != prev_demotions {
            prev_status = non_probing_status(
                store
                    .profiles
                    .get(&gpu.id)
                    .map_or(ProfileStatus::Unprofiled, |p| p.status),
            );
            prior_entry = backend.read_sysfs_map(param)?.exact_value(&gpu.bdf);
        }

        let allowed = store.profiles.get(&gpu.id).is_none_or(|p| match domain {
            ClockDomain::Hbm => p.is_hbm_allowed(ndiv),
            ClockDomain::Gpc => p.is_gpc_allowed(ndiv),
            ClockDomain::None => true,
        });
        if !allowed {
            continue;
        }
        // Ensure our restore target preserves explicit `Some(0)` while never re-applying a rung
        // that has since been blacklisted.
        let safe_prior = restore_target_from_opt(prior_entry.filter(|&v| {
            v == 0
                || store.profiles.get(&gpu.id).is_none_or(|p| match domain {
                    ClockDomain::Hbm => p.is_hbm_allowed(v),
                    ClockDomain::Gpc => p.is_gpc_allowed(v),
                    ClockDomain::None => true,
                })
        }));
        let safe_prior = mode.recovery_target(gpu, domain, safe_prior, store.profiles.get(&gpu.id));
        if recipient.guarded(backend, store, |b| b.is_gpu_busy(gpu))? {
            recipient.restore_after_interrupt(backend, store, safe_prior, prev_status)?;
            return Ok(LadderResult::YieldedBusy);
        }

        // Persist crash breadcrumb BEFORE applying the candidate clock rung.
        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            if recipient.rail && !backend.watch_owns_faults() {
                // The new breadcrumb takes over the between-rung fence.
                prof.rail_watch_open = false;
            }
            prof.status = ProfileStatus::Probing;
            prof.testing_domain = domain;
            prof.testing_ndiv = ndiv;
            prof.updated_epoch = now_epoch();
        }
        save_if_enabled(store, state_path)?;

        if let Err(write_err) = recipient.write(backend, store, RestoreTarget::Set(ndiv), true)? {
            if write_err.confirmed_not_applied {
                // Candidate never reached the driver: clear breadcrumb so recovery does not
                // falsely blacklist this untested rung. If an earlier rung ALREADY failed and
                // remains in the live map, keep `pending_restore_*` set so reconciliation replaces it.
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    prof.status = prev_status;
                    // A late Xid can still belong to the live request. The
                    // rejected candidate must not remain a crash record.
                    prof.rail_watch_open |= recipient.rail;
                    if failed_rung_active {
                        match domain {
                            ClockDomain::Hbm => prof.pending_restore_hbm = Some(safe_prior),
                            ClockDomain::Gpc => prof.pending_restore_gpc = Some(safe_prior),
                            ClockDomain::None => {}
                        }
                    }
                    prof.updated_epoch = now_epoch();
                }
                return save_after_delivery(store, state_path, Err(write_err.io_error));
            }
            return Err(write_err.io_error);
        }
        // New rung reached sysfs; clear any prior failed-rung pending restore while testing it.
        if failed_rung_active {
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                match domain {
                    ClockDomain::Hbm => prof.pending_restore_hbm = None,
                    ClockDomain::Gpc => prof.pending_restore_gpc = None,
                    ClockDomain::None => {}
                }
            }
        }

        backend.settle_clock_change(gpu, domain, ndiv);

        let outcome = recipient.guarded(backend, store, |b| match domain {
            ClockDomain::Hbm => b.probe_hbm(gpu, ndiv, multi_gv100),
            ClockDomain::Gpc => b.probe_gpc(gpu, ndiv, multi_gv100),
            ClockDomain::None => ProbeOutcome::Unavailable,
        })?;
        match outcome {
            ProbeOutcome::Passed { metric } => {
                // Rail must finish the final delivery check before storing
                // any certification. Standard keeps its save-before-sync order.
                if recipient.rail {
                    recipient
                        .write(backend, store, RestoreTarget::Set(ndiv), false)?
                        .map_err(|e| e.io_error)?;
                }
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    prof.status = prev_status;
                    match domain {
                        ClockDomain::Hbm => {
                            prof.hbm_ndiv = ndiv;
                            prof.hbm_bw_gbps = metric;
                            prof.pending_restore_hbm = None;
                            prof.clear_pending_confirm_hbm();
                        }
                        ClockDomain::Gpc => {
                            prof.gpc_ndiv = ndiv;
                            prof.sm_gflops = metric;
                            prof.pending_restore_gpc = None;
                            prof.rail_p0 = RailP0::Unset;
                        }
                        ClockDomain::None => {}
                    }
                    prof.updated_epoch = now_epoch();
                }
                save_if_enabled(store, state_path)?;
                if !recipient.rail {
                    update_single_gpu_param(
                        backend,
                        param,
                        &gpu.bdf,
                        RestoreTarget::Set(ndiv),
                        false,
                    )?;
                }
                return Ok(LadderResult::Completed);
            }
            ProbeOutcome::Failed { reason } => {
                let mhz = match domain {
                    ClockDomain::Hbm => gpu.family.hbm_ndiv_to_mhz(ndiv),
                    ClockDomain::Gpc => gpu.family.gpc_ndiv_to_mhz(ndiv),
                    ClockDomain::None => 0.0,
                };
                eprintln!(
                    "nvdriver-tune: {} {} NDIV {} ({:.1} MHz) failed: {reason}",
                    gpu.bdf,
                    domain.as_str().to_ascii_uppercase(),
                    ndiv,
                    mhz
                );
                failed_rung_active = true;
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    prof.status = prev_status;
                    // Never store an unpassed lower rung as a validated ceiling, AND keep a
                    // pending recovery target recorded until the failed rung is replaced in sysfs.
                    match domain {
                        ClockDomain::Hbm => {
                            prof.record_bad_hbm(ndiv);
                            if prof.hbm_ndiv != 0 && !prof.is_hbm_allowed(prof.hbm_ndiv) {
                                prof.hbm_ndiv = 0;
                                prof.clear_pending_confirm_hbm();
                            }
                            let fallback = restore_target_from_opt(
                                prior_entry.filter(|&v| v == 0 || prof.is_hbm_allowed(v)),
                            );
                            prof.pending_restore_hbm = Some(fallback);
                        }
                        ClockDomain::Gpc => {
                            prof.record_bad_gpc(ndiv);
                            if prof.gpc_ndiv != 0 && !prof.is_gpc_allowed(prof.gpc_ndiv) {
                                prof.gpc_ndiv = 0;
                            }
                            let fallback = restore_target_from_opt(
                                prior_entry.filter(|&v| v == 0 || prof.is_gpc_allowed(v)),
                            );
                            prof.pending_restore_gpc =
                                Some(mode.recovery_target(gpu, domain, fallback, Some(prof)));
                        }
                        ClockDomain::None => {}
                    }
                    prof.updated_epoch = now_epoch();
                }
            }
            // The driver can hold GPC at a lower rung (the #1676 1290 MHz cap), which can still be
            // confirmed. Rail can also return an intermediate divider. Only
            // a new successful probe can certify a lower rung in either case.
            ProbeOutcome::ClockNotApplied {
                requested_mhz,
                observed_mhz: Some(observed),
            } if domain == ClockDomain::Gpc
                && ladder.iter().any(|&lower| {
                    let mhz = gpu.family.gpc_ndiv_to_mhz(lower);
                    lower < ndiv
                        && ((mhz - observed as f32).abs() < 1.0
                            || (mode.is_rail(gpu.family)
                                && mhz <= observed as f32
                                && (observed as f32) < requested_mhz))
                }) =>
            {
                eprintln!(
                    "nvdriver-tune: {} GPC requested NDIV {ndiv} ({requested_mhz:.1} MHz) was not confirmed on hwmon (observed {observed} MHz); trying a lower rung",
                    gpu.bdf,
                );
                // The unconfirmed rung stays in the live map until something replaces it.
                failed_rung_active = true;
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    prof.status = prev_status;
                    prof.pending_restore_gpc = Some(safe_prior);
                    prof.updated_epoch = now_epoch();
                }
            }
            other => {
                let result = match other {
                    ProbeOutcome::YieldedBusy => LadderResult::YieldedBusy,
                    ProbeOutcome::Unavailable => LadderResult::Unavailable,
                    ProbeOutcome::SetupError { reason } => {
                        eprintln!(
                            "nvdriver-tune: {} {} probe setup failed (not blacklisting NDIV {}): {reason}",
                            gpu.bdf,
                            domain.as_str().to_ascii_uppercase(),
                            ndiv,
                        );
                        LadderResult::AbortedNonFault
                    }
                    ProbeOutcome::ClockNotApplied {
                        requested_mhz,
                        observed_mhz,
                    } => {
                        eprintln!(
                            "nvdriver-tune: {} {} requested NDIV {} ({:.1} MHz) was not confirmed on hwmon (observed {:?} MHz); not certifying",
                            gpu.bdf,
                            domain.as_str().to_ascii_uppercase(),
                            ndiv,
                            requested_mhz,
                            observed_mhz,
                        );
                        LadderResult::AbortedNonFault
                    }
                    ProbeOutcome::TimedOut { reason } => {
                        eprintln!(
                            "nvdriver-tune: {} {} NDIV {} timed out: {reason}",
                            gpu.bdf,
                            domain.as_str().to_ascii_uppercase(),
                            ndiv,
                        );
                        LadderResult::AbortedNonFault
                    }
                    ProbeOutcome::Passed { .. } | ProbeOutcome::Failed { .. } => unreachable!(),
                };
                recipient.restore_after_interrupt(backend, store, safe_prior, prev_status)?;
                return Ok(result);
            }
        }
        // Only a failed or unconfirmed step falls through. The old request
        // is still live. Fence late SM records like a watcher, without leaving
        // a crash breadcrumb that would blacklist an unconfirmed request.
        if recipient.rail
            && let Some(p) = store.profiles.get_mut(&gpu.id)
        {
            p.rail_watch_open = true;
        }
        save_if_enabled(store, state_path)?;
    }

    // No rung passed (ladder exhausted or all rungs blacklisted): revert per-BDF override to
    // driver default and mark profile `Failed` rather than `Calibrated`.
    let revert = mode.recovery_target(
        gpu,
        domain,
        RestoreTarget::Remove,
        store.profiles.get(&gpu.id),
    );
    let revert_res = recipient
        .write(backend, store, revert, false)?
        .map_err(|e| e.io_error);
    if let Some(prof) = store.profiles.get_mut(&gpu.id) {
        prof.testing_domain = ClockDomain::None;
        prof.testing_ndiv = 0;
        prof.status = ProfileStatus::Failed;
        match domain {
            ClockDomain::Hbm => {
                prof.hbm_ndiv = 0;
                prof.pending_restore_hbm = revert_res.is_err().then_some(RestoreTarget::Remove);
                prof.clear_pending_confirm_hbm();
            }
            ClockDomain::Gpc => {
                prof.gpc_ndiv = 0;
                prof.pending_restore_gpc = revert_res.is_err().then_some(revert);
                if recipient.rail && !backend.watch_owns_faults() && revert_res.is_ok() {
                    prof.rail_watch_open = false;
                }
            }
            ClockDomain::None => {}
        }
        prof.updated_epoch = now_epoch();
    }
    save_after_delivery(store, state_path, revert_res)?;
    Ok(LadderResult::Exhausted)
}

/// Restores a GPC isolation setting applied before Stage 1 (HBM) if Stage 1 exits early,
/// honoring any newer GPC-specific demotion that occurred while Stage 1 drained queued faults
/// (while preserving `orig_gpc_entry`, including `Set(0)`, after an HBM-only demotion).
#[allow(clippy::too_many_arguments)]
fn restore_gpc_isolation<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    gpc_param: &str,
    orig_gpc_entry: Option<u16>,
    gpc_state_before: (u16, u16),
) -> io::Result<()> {
    let (gpc_ndiv_before, gpc_min_bad_before) = gpc_state_before;
    let target = match store.profiles.get(&gpu.id) {
        Some(prof)
            if prof.gpc_ndiv != gpc_ndiv_before
                || prof.gpc_min_bad_ndiv != gpc_min_bad_before
                || orig_gpc_entry.is_some_and(|v| v != 0 && !prof.is_gpc_allowed(v)) =>
        {
            if prof.gpc_ndiv > 0 {
                RestoreTarget::Set(prof.gpc_ndiv)
            } else {
                RestoreTarget::Remove
            }
        }
        _ => restore_target_from_opt(orig_gpc_entry),
    };
    if let Err(err) = update_single_gpu_param(backend, gpc_param, &gpu.bdf, target, true) {
        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            prof.pending_restore_gpc = Some(target);
            prof.updated_epoch = now_epoch();
        }
        let _ = save_if_enabled(store, state_path);
        return Err(err);
    }
    Ok(())
}

/// Calibrates unprofiled (or `force`d) idle GPUs one by one, persisting crash breadcrumbs before
/// each probe step and yielding immediately if a user opens a GPU mid-probe.
pub fn calibrate_gpus<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
    force: bool,
) -> io::Result<RunReport> {
    let mut report = reconcile_and_apply_filtered(backend, store, state_path, filter_gpu)?;
    let gpus = backend.discover_gpus();
    let (mode, overrides, pmu_volt) = policy(backend)?;
    let multi_gv100 = gpus.iter().filter(|g| g.family == GpuFamily::Gv100).count() > 1;

    for gpu in &gpus {
        if !matches_gpu_filter(gpu, filter_gpu) {
            continue;
        }
        // Only calibrate GPUs with hardware-bound identity (DSN/UUID) and live-applied clock
        // controls + readback (currently GV100). GP100, GA100, Other, and BDF-only devices remain
        // inventory-only so untested or slot-swapped ceilings are never saved.
        if !gpu.has_stable_identity() || !gpu.family.supports_live_calibration() {
            continue;
        }
        let needs_cal = store
            .profiles
            .get(&gpu.id)
            .is_none_or(|p| force || p.status == ProfileStatus::Unprofiled);
        if !needs_cal {
            continue;
        }
        let rail = mode.is_rail(gpu.family);
        if rail
            && (overrides.is_locked(
                Some("v100_p0_gpc_ndiv"),
                gpu.family.gpc_map_param(),
                &gpu.bdf,
            ) || store
                .profiles
                .get(&gpu.id)
                .is_some_and(|p| p.testing_domain == ClockDomain::Hbm))
        {
            // Both domains are locked. Never certify a GPU without a probe,
            // or let --force erase evidence for a domain we cannot test.
            report.skipped_locked += 1;
            continue;
        }
        if backend.is_gpu_busy(gpu) {
            report.skipped_busy += 1;
            continue;
        }

        // If `force`, clear previous blacklists so the user explicitly re-tests the full ladder.
        if force {
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                if !rail {
                    prof.hbm_min_bad_ndiv = 0;
                }
                prof.gpc_min_bad_ndiv = 0;
            }
        }

        // Hold GPC at safe baseline while probing HBM so memory and core stability stay isolated.
        // Record the original GPC entry & GPC-specific profile state so any early HBM exit restores safely.
        let mut isolated_gpc: Option<(&'static str, Option<u16>, (u16, u16))> = None;
        if let Some(gpc_param) = gpu.family.gpc_map_param().filter(|_| !rail) {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                let orig_gpc = backend.read_sysfs_map(gpc_param)?.exact_value(&gpu.bdf);
                let gpc_state_before = store
                    .profiles
                    .get(&gpu.id)
                    .map_or((0, 0), |p| (p.gpc_ndiv, p.gpc_min_bad_ndiv));
                update_single_gpu_param(
                    backend,
                    gpc_param,
                    &gpu.bdf,
                    RestoreTarget::Set(gpu.family.safe_gpc_ndiv()),
                    true,
                )?;
                isolated_gpc = Some((gpc_param, orig_gpc, gpc_state_before));
            }
        }

        // --- Stage 1: HBM ladder ---
        if let Some(hbm_param) = gpu.family.hbm_map_param() {
            if !overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                let stage1 = probe_domain_ladder(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Hbm,
                    hbm_param,
                    gpu.family.hbm_ladder(),
                    mode,
                    multi_gv100,
                    filter_gpu,
                );
                let result = match stage1 {
                    Ok(r) => r,
                    Err(e) => {
                        if let Some((gpc_param, orig_gpc, dem_before)) = isolated_gpc {
                            let _ = restore_gpc_isolation(
                                backend, store, state_path, gpu, gpc_param, orig_gpc, dem_before,
                            );
                        }
                        return Err(e);
                    }
                };
                match result {
                    LadderResult::Completed => {}
                    other => {
                        if let Some((gpc_param, orig_gpc, dem_before)) = isolated_gpc {
                            restore_gpc_isolation(
                                backend, store, state_path, gpu, gpc_param, orig_gpc, dem_before,
                            )?;
                        }
                        if matches!(other, LadderResult::YieldedBusy) {
                            report.skipped_busy += 1;
                        }
                        continue;
                    }
                }
            }
        }

        // --- Stage 2: P0 GPC / SM LRF ladder ---
        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                // Restore original GPC entry before starting Stage 2 so `probe_domain_ladder`
                // sees the pre-calibration GPC entry as its restore target if Stage 2 yields.
                if let Some((param, orig_gpc, dem_before)) = isolated_gpc {
                    restore_gpc_isolation(
                        backend, store, state_path, gpu, param, orig_gpc, dem_before,
                    )?;
                }
                match probe_domain_ladder(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Gpc,
                    gpc_param,
                    mode.gpc_ladder(gpu.family, pmu_volt),
                    mode,
                    multi_gv100,
                    filter_gpu,
                )? {
                    LadderResult::Completed => {}
                    LadderResult::YieldedBusy => {
                        report.skipped_busy += 1;
                        continue;
                    }
                    // Yield to watch's identity-bound queue before a later
                    // GPU can consume the preserved event in its probe flush.
                    LadderResult::AbortedNonFault if backend.watch_owns_faults() => break,
                    LadderResult::Unavailable
                    | LadderResult::AbortedNonFault
                    | LadderResult::Exhausted => continue,
                }
            }
        }

        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            prof.status = ProfileStatus::Calibrated;
            prof.testing_domain = ClockDomain::None;
            prof.testing_ndiv = 0;
            prof.updated_epoch = now_epoch();
            if rail {
                eprintln!(
                    "nvdriver-tune: {} GPC ceiling NDIV {} confirmed; HBM is boot-managed",
                    gpu.bdf, prof.gpc_ndiv
                );
            } else {
                eprintln!(
                    "nvdriver-tune: calibrated {} ({}) -> HBM NDIV {} ({:.1} MHz, {:.1} GB/s), GPC NDIV {} ({:.1} MHz, {:.1} GFLOPS)",
                    gpu.bdf,
                    gpu.id,
                    prof.hbm_ndiv,
                    gpu.family.hbm_ndiv_to_mhz(prof.hbm_ndiv),
                    prof.hbm_bw_gbps,
                    prof.gpc_ndiv,
                    gpu.family.gpc_ndiv_to_mhz(prof.gpc_ndiv),
                    prof.sm_gflops,
                );
            }
        }
        save_if_enabled(store, state_path)?;
        report.calibrated_gpus += 1;
    }

    Ok(report)
}

/// Resolves the target GPU for a [`FaultEvent`] using explicit identity (`bdf` or `gpu_id`),
/// falling back to a sole GV100 only for unattributed GV100 HBM events on single-GV100 hosts.
fn resolve_fault_gpu<'a>(
    gpus: &'a [DiscoveredGpu],
    event: &FaultEvent,
) -> Option<&'a DiscoveredGpu> {
    if let Some(ref bdf) = event.bdf {
        return gpus.iter().find(|g| &g.bdf == bdf);
    }
    if let Some(gid) = event.gpu_id {
        let mut matches = gpus
            .iter()
            .filter(|g| pci_gpu_id_of_bdf(&g.bdf) == Some(gid));
        let first = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        return Some(first);
    }
    match event.kind {
        FaultKind::HbmAdaptiveBackoff { .. } | FaultKind::HbmLockFailed { .. } => {
            let gv100s: Vec<&DiscoveredGpu> = gpus
                .iter()
                .filter(|g| g.family == GpuFamily::Gv100)
                .collect();
            if gv100s.len() == 1 {
                Some(gv100s[0])
            } else {
                if gv100s.len() > 1 {
                    eprintln!(
                        "nvdriver-tune: ignoring unattributed GV100 HBM fault on multi-GPU host ({} GV100s); event lacked PCI BDF",
                        gv100s.len()
                    );
                }
                None
            }
        }
        FaultKind::SmFault { .. }
        | FaultKind::UnconfirmedSm { .. }
        | FaultKind::UnknownDelivery { .. }
        | FaultKind::HbmEccXid { .. } => None,
    }
}

/// Outcome of applying a live fault event, separating a pre-commit save error from a post-commit
/// sysfs delivery failure so the watcher retries synchronization instead of double-demoting.
#[derive(Debug)]
pub enum FaultApplyOutcome {
    Unchanged,
    Applied,
    /// Demotion was durably saved with `pending_sync_* = true`, but live sysfs application failed.
    /// Retry `reconcile_and_apply` rather than replaying the `FaultEvent`.
    DurablePendingSync(io::Error),
}

/// Persists a fault demotion to `profiles.conf` BEFORE writing sysfs so a failed sysfs write or
/// restart can never lose the demotion or replay the old higher ceiling.
#[allow(clippy::too_many_arguments)]
fn persist_and_apply_demotion<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    domain: ClockDomain,
    param: &str,
    mode: ClockMode,
    next_ndiv: u16,
) -> io::Result<FaultApplyOutcome> {
    let gpu_id = gpu.id.as_str();
    // Use the target selected by the demotion itself. No fallible owner
    // lookup after commit may turn a delivery retry into a second fault.
    let target = if next_ndiv > 0 {
        RestoreTarget::Set(next_ndiv)
    } else if domain == ClockDomain::Gpc {
        store
            .profiles
            .get(gpu_id)
            .and_then(|p| p.pending_restore_gpc)
            .unwrap_or(RestoreTarget::Remove)
    } else {
        RestoreTarget::Remove
    };
    if let Some(prof) = store.profiles.get_mut(gpu_id) {
        match domain {
            ClockDomain::Hbm => prof.pending_sync_hbm = true,
            ClockDomain::Gpc => prof.pending_sync_gpc = true,
            ClockDomain::None => {}
        }
    }
    // Distinguish pre-rename failures (safe to retry the fault event) from post-rename directory
    // sync failures (the new demoted profile is ALREADY visible on disk, so do not replay the event).
    if let Err(save_err) = save_if_enabled_classified(store, state_path) {
        if save_err.committed_rename {
            return Ok(FaultApplyOutcome::DurablePendingSync(save_err.io_error));
        }
        return Err(save_err.io_error);
    }
    // Once saved durably, a sysfs failure returns `DurablePendingSync` so the watcher retries
    // sysfs synchronization of this target instead of re-interpreting the event a second time.
    let write = |b: &mut B| update_single_gpu_param_classified(b, param, &gpu.bdf, target, false);
    let delivery = if domain == ClockDomain::Gpc && mode.is_rail(gpu.family) {
        deliver_rail_gpc(backend, &[gpu], write)
    } else {
        write(backend)
    };
    if domain == ClockDomain::Gpc
        && backend.watch_owns_faults()
        && delivery
            .as_ref()
            .err()
            .is_none_or(|e| !e.confirmed_not_applied)
    {
        fence_delivery(backend, &[gpu_id]);
    }
    if let Err(e) = delivery {
        return Ok(FaultApplyOutcome::DurablePendingSync(e.io_error));
    }
    if let Some(prof) = store.profiles.get_mut(gpu_id) {
        match domain {
            ClockDomain::Hbm => {
                prof.pending_sync_hbm = false;
                if next_ndiv == 0 {
                    prof.pending_restore_hbm = None;
                }
            }
            ClockDomain::Gpc => {
                prof.pending_sync_gpc = false;
                if next_ndiv == 0 {
                    prof.pending_restore_gpc = None;
                }
            }
            ClockDomain::None => {}
        }
    }
    let _ = save_if_enabled(store, state_path);
    Ok(FaultApplyOutcome::Applied)
}

/// Processes a single live `/dev/kmsg` fault event, returning [`FaultApplyOutcome`] so callers can
/// distinguish pre-commit errors from post-commit sysfs delivery failures.
pub fn handle_fault_event_detailed<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    event: &FaultEvent,
    filter_gpu: Option<&str>,
) -> io::Result<FaultApplyOutcome> {
    handle_fault_event_detailed_bound(backend, store, state_path, event, filter_gpu, None)
}

/// Returns `true` when `event` carries a `/dev/kmsg` monotonic timestamp emitted at or before
/// the persisted reset boundary for `gpu_id` in the current boot.
fn is_fault_before_reset(
    store: &ProfileStore,
    gpu_id: &str,
    event: &FaultEvent,
    current_boot_id: Option<&str>,
) -> bool {
    event.kmsg_ts_us.is_some_and(|ev_ts| {
        store
            .effective_reset_ts_us(gpu_id, current_boot_id)
            .is_some_and(|rst_ts| ev_ts <= rst_ts)
    })
}

/// Same as [`handle_fault_event_detailed`], but when `expected_gpu_id` is `Some(id)`, binds the
/// fault strictly to that hardware ID in a single discovery snapshot (so a moved card still
/// receives its demotion and a replacement card in the old slot can never receive it).
fn handle_fault_event_detailed_bound<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    event: &FaultEvent,
    filter_gpu: Option<&str>,
    expected_gpu_id: Option<&str>,
) -> io::Result<FaultApplyOutcome> {
    let gpus = backend.discover_gpus();
    let gpu = match expected_gpu_id {
        Some(id) => gpus.iter().find(|g| g.id == id),
        None => resolve_fault_gpu(&gpus, event),
    };
    let Some(gpu) = gpu else {
        return Ok(FaultApplyOutcome::Unchanged);
    };
    if !matches_gpu_filter(gpu, filter_gpu)
        || !gpu.has_stable_identity()
        || !gpu.family.supports_live_calibration()
    {
        return Ok(FaultApplyOutcome::Unchanged);
    }
    let boot_id = backend.current_boot_id();
    if is_fault_before_reset(store, &gpu.id, event, boot_id.as_deref()) {
        return Ok(FaultApplyOutcome::Unchanged);
    }
    let (mode, overrides, pmu_volt) = policy(backend)?;
    if mode.is_rail(gpu.family) && !event.kind.is_sm() {
        eprintln!(
            "nvdriver-tune: {} HBM fault {:?}; rollback owned by SXM2 driver",
            gpu.bdf, event.kind
        );
        return Ok(FaultApplyOutcome::Unchanged);
    }

    match event.kind {
        FaultKind::SmFault { xid }
        | FaultKind::UnconfirmedSm { xid }
        | FaultKind::UnknownDelivery { xid } => {
            let Some(gpc_param) = gpu.family.gpc_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let previous = store.profiles.get(&gpu.id).cloned();
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                prof.rail_watch_open |= backend.watch_owns_faults() && mode.is_rail(gpu.family);
                demote_sm(prof, mode, pmu_volt, &event.kind)
            };
            if let Some(next) = next_opt {
                if next == 0 && mode.is_rail(gpu.family) {
                    eprintln!("nvdriver-tune: live Xid {xid} on {} -> no certified GPC rung, requesting boot P0", gpu.bdf);
                } else {
                    eprintln!(
                        "nvdriver-tune: live Xid {xid} on {} -> demoting GPC NDIV to {next} ({:.1} MHz)",
                        gpu.bdf,
                        gpu.family.gpc_ndiv_to_mhz(next)
                    );
                }
                let result = persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Gpc,
                    gpc_param,
                    mode,
                    next,
                );
                // An uncommitted vote must not make its own retry look stale.
                if result.is_err() {
                    if let Some(profile) = previous {
                        store.profiles.insert(gpu.id.clone(), profile);
                    } else {
                        store.profiles.remove(&gpu.id);
                    }
                }
                return result;
            }
        }
        FaultKind::HbmEccXid { xid } => {
            let Some(hbm_param) = gpu.family.hbm_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                prof.demote_hbm(None, None)
            };
            if let Some(next) = next_opt {
                eprintln!(
                    "nvdriver-tune: live HBM Xid {xid} on {} -> demoting HBM NDIV to {next} ({:.1} MHz)",
                    gpu.bdf,
                    gpu.family.hbm_ndiv_to_mhz(next)
                );
                return persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Hbm,
                    hbm_param,
                    mode,
                    next,
                );
            }
        }
        FaultKind::HbmAdaptiveBackoff { from_ndiv, to_ndiv } => {
            let Some(hbm_param) = gpu.family.hbm_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                if prof.hbm_ndiv == from_ndiv || prof.hbm_ndiv == 0 || prof.hbm_ndiv > to_ndiv {
                    prof.demote_hbm(Some(from_ndiv), Some(to_ndiv))
                } else {
                    None
                }
            };
            if let Some(next) = next_opt {
                eprintln!(
                    "nvdriver-tune: persisting kernel HBM backoff on {} ({from_ndiv} -> {next})",
                    gpu.bdf
                );
                return persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Hbm,
                    hbm_param,
                    mode,
                    next,
                );
            }
        }
        FaultKind::HbmLockFailed { ndiv } => {
            let Some(hbm_param) = gpu.family.hbm_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                if prof.hbm_ndiv == ndiv || prof.hbm_ndiv == 0 {
                    prof.demote_hbm(Some(ndiv), None)
                } else {
                    None
                }
            };
            if let Some(next) = next_opt {
                return persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Hbm,
                    hbm_param,
                    mode,
                    next,
                );
            }
        }
    }

    Ok(FaultApplyOutcome::Unchanged)
}

/// Processes a single live `/dev/kmsg` fault event, persisting the demotion durably first and
/// then stepping down the affected GPU's ceiling live via sysfs.
pub fn handle_fault_event<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    event: &FaultEvent,
    filter_gpu: Option<&str>,
) -> io::Result<bool> {
    match handle_fault_event_detailed(backend, store, state_path, event, filter_gpu)? {
        FaultApplyOutcome::Unchanged => Ok(false),
        FaultApplyOutcome::Applied => Ok(true),
        FaultApplyOutcome::DurablePendingSync(e) => Err(e),
    }
}

/// Queued fault bound to the stable hardware identity and per-GPU reset generation observed
/// under `StateLock` when the batch was drained, so a deferred retry follows that physical card
/// across moves, never demotes a replacement occupant, and cannot reverse or corrupt a reset
/// even if calibration later rebuilds that GPU's profile.
struct BoundFaultEvent {
    gpu: DiscoveredGpu,
    event: FaultEvent,
    observed_reset_gen: u64,
    observed_gpc: Option<u16>,
}

impl FaultKind {
    fn is_sm(&self) -> bool {
        matches!(
            self,
            Self::SmFault { .. } | Self::UnconfirmedSm { .. } | Self::UnknownDelivery { .. }
        )
    }
}

enum RailRevocation {
    CoverageLost,
    SmFault,
    RecipientChanged,
}

fn revoke_rail_gpc(p: &mut GpuProfile, reason: RailRevocation) {
    if p.testing_domain == ClockDomain::Gpc {
        // Consume an interrupted trial once, then override any proposed
        // step-down with boot P0. Keep the independent HBM breadcrumb.
        p.reconcile_with_gpc_ladder(ClockMode::Sxm2Rail.gpc_ladder(p.family, false));
    }
    // A watcher also arms brand-new profiles. A gap alone is not a
    // failed first calibration. An observed SM fault still blocks retry.
    if !matches!(reason, RailRevocation::CoverageLost)
        || p.status != ProfileStatus::Unprofiled
        || p.gpc_ndiv != 0
        || p.gpc_min_bad_ndiv != 0
        // A between-rung restore is an interrupted probe, even on a
        // previously fresh card. A pending P0 delivery alone is not.
        || (p.pending_restore_gpc.is_some() && !p.pending_sync_gpc)
    {
        p.status = ProfileStatus::Failed;
    }
    p.rail_p0 = RailP0::Required;
    p.gpc_ndiv = 0;
    p.sm_gflops = 0.0;
    p.pending_restore_gpc = Some(RestoreTarget::Set(0));
    p.pending_sync_gpc = true;
    p.updated_epoch = now_epoch();
}

fn demote_sm(p: &mut GpuProfile, mode: ClockMode, volt: bool, fault: &FaultKind) -> Option<u16> {
    let rail = mode.is_rail(p.family);
    if rail && (p.gpc_ndiv == 0 || matches!(fault, FaultKind::UnknownDelivery { .. })) {
        revoke_rail_gpc(p, RailRevocation::SmFault);
        return Some(0);
    }
    p.demote_with_gpc_ladder(mode.gpc_ladder(p.family, volt), rail)
}

/// A standalone probe has no watcher to retain an Xid after a failed
/// restore. Persist the decision against the hardware identity pinned at
/// trial start before the first fallible map operation. The unobserved
/// request is not a crash, nor a new certified ceiling.
fn recover_unconfirmed_sm<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    path: Option<&Path>,
    gpu: &DiscoveredGpu,
) -> io::Result<bool> {
    let mut events = backend.drain_kmsg_events();
    let boot = backend.current_boot_id();
    let ours = |ev: &FaultEvent| {
        ev.kind.is_sm()
            && resolve_fault_gpu(std::slice::from_ref(gpu), ev).is_some()
            && !is_fault_before_reset(store, &gpu.id, ev, boot.as_deref())
    };
    // A raw Xid can land after the last in-probe poll. It has no more
    // evidence against the candidate than an explicitly unconfirmed Xid.
    // If even delivery was uncertain, prefer P0 to any lower rung.
    let fault = events
        .iter()
        .filter(|ev| ours(ev))
        .max_by_key(|ev| matches!(ev.kind, FaultKind::UnknownDelivery { .. }))
        .cloned();
    let Some(fault) = fault else {
        backend.requeue_kmsg_events(events);
        return Ok(false);
    };
    // All of these SM records predate the first recovery delivery. Apply
    // one decision per ceiling and leave unrelated records in order.
    events.retain(|ev| !ours(ev));
    backend.requeue_kmsg_events(events);
    let p = store
        .profiles
        .get_mut(&gpu.id)
        .ok_or_else(|| io::Error::other("missing Rail trial profile"))?;
    p.testing_domain = ClockDomain::None;
    p.testing_ndiv = 0;
    // Replace the standalone fence atomically with the SM decision. A
    // successful demotion must not look like a lost watch on the next apply.
    p.rail_watch_open = false;
    demote_sm(p, ClockMode::Sxm2Rail, false, &fault.kind)
        .ok_or_else(|| io::Error::other("no Rail SM recovery target"))?;
    p.pending_sync_gpc = true;
    save_if_enabled(store, path)?;
    check_owner(backend.clock_mode()?, ClockMode::Sxm2Rail)?;
    reconcile_and_apply_filtered(backend, store, path, Some(&gpu.id))?;
    Ok(true)
}

fn stored_gpc(store: &ProfileStore, id: &str) -> u16 {
    store.profiles.get(id).map_or(0, |p| p.gpc_ndiv)
}

/// A post-write WouldBlock establishes ordering on the actual kmsg cursor.
/// Anything already readable may predate delivery, even on a write error.
/// Preserve it as safety evidence, never as proof against the new rung.
fn fence_delivery<B: TuneBackend>(backend: &mut B, ids: &[&str]) {
    if ids.is_empty() {
        return;
    }
    if let Some(pending) = backend.rail_deliveries() {
        pending.extend(ids.iter().map(|id| (*id).to_owned()));
    }
    let mut events = backend.drain_kmsg_events();
    let gpus = backend.discover_gpus();
    qualify_delivery(backend, &gpus, &mut events);
    backend.requeue_kmsg_events(events);
}

fn qualify_delivery<B: TuneBackend>(
    backend: &mut B,
    gpus: &[DiscoveredGpu],
    events: &mut [FaultEvent],
) {
    let complete = !backend.kmsg_deferred() && !backend.kmsg_gap();
    let Some(pending) = backend.rail_deliveries() else {
        return;
    };
    if pending.is_empty() {
        return;
    }
    for event in events {
        if let FaultKind::SmFault { xid } = event.kind {
            if resolve_fault_gpu(gpus, event).is_some_and(|gpu| pending.contains(&gpu.id)) {
                event.kind = FaultKind::UnknownDelivery { xid };
            }
        }
    }
    if complete {
        pending.clear();
    }
}

/// Drains pending `/dev/kmsg` fault events and stamps the entire batch with each GPU's current
/// effective reset generation from the locked `store` snapshot so events behind a failing queue
/// head never inherit a post-reset generation on a later retry.
fn drain_and_stamp_faults<B: TuneBackend>(
    backend: &mut B,
    store: &ProfileStore,
    retry_events: &mut VecDeque<BoundFaultEvent>,
    filter_gpu: Option<&str>,
    mode: ClockMode,
) {
    let mut drained = backend.drain_kmsg_events();
    if drained.is_empty()
        && backend
            .rail_deliveries()
            .is_none_or(|pending| pending.is_empty())
    {
        return;
    }
    let gpus = backend.discover_gpus();
    qualify_delivery(backend, &gpus, &mut drained);
    let boot_id = backend.current_boot_id();
    for mut event in drained {
        // Only enqueue events that resolve to a stable hardware identity at drain time;
        // never defer unbound/unattributed events that could later match a new occupant.
        if let Some(gpu) = resolve_fault_gpu(&gpus, &event) {
            if gpu.has_stable_identity()
                && gpu.family.supports_live_calibration()
                && matches_gpu_filter(gpu, filter_gpu)
            {
                if is_fault_before_reset(store, &gpu.id, &event, boot_id.as_deref()) {
                    continue;
                }
                let observed_reset_gen = store.effective_reset_gen(&gpu.id);
                let observed_gpc = if event.kind.is_sm() && mode.is_rail(gpu.family) {
                    let stored = stored_gpc(store, &gpu.id);
                    // A pending marker can survive a successful write if
                    // saving its acknowledgement failed. Check the map.
                    if store
                        .profiles
                        .get(&gpu.id)
                        .is_some_and(|p| p.pending_sync_gpc)
                    {
                        let applied = gpu
                            .family
                            .gpc_map_param()
                            .and_then(|param| backend.read_sysfs_map(param).ok())
                            .and_then(|map| map.effective_value(&gpu.bdf));
                        match applied {
                            Some(actual) if actual == stored => {}
                            Some(actual) if actual > stored => continue,
                            _ => {
                                // Don't blacklist an unverified target or replay a
                                // possibly unsafe ceiling after a failed map read.
                                if let FaultKind::SmFault { xid }
                                | FaultKind::UnconfirmedSm { xid } = event.kind
                                {
                                    event.kind = FaultKind::UnknownDelivery { xid };
                                }
                            }
                        }
                    }
                    Some(stored)
                } else {
                    None
                };
                retry_events.push_back(BoundFaultEvent {
                    gpu: gpu.clone(),
                    event,
                    observed_reset_gen,
                    observed_gpc,
                });
            }
        }
    }
}

fn process_retry_events<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    persist_path: Option<&Path>,
    retry_events: &mut VecDeque<BoundFaultEvent>,
    needs_sysfs_resync: &mut bool,
    filter_gpu: Option<&str>,
) {
    if *needs_sysfs_resync {
        match reconcile_and_apply_filtered(backend, store, persist_path, filter_gpu) {
            Ok(_) => *needs_sysfs_resync = false,
            Err(e) => {
                eprintln!("nvdriver-tune: pending sysfs synchronization failed (retrying): {e}");
                return;
            }
        }
    }
    while let Some(item) = retry_events.pop_front() {
        if item
            .observed_gpc
            .is_some_and(|n| n != stored_gpc(store, &item.gpu.id))
        {
            continue;
        }
        let cur_gpu_gen = store.effective_reset_gen(&item.gpu.id);
        if cur_gpu_gen != item.observed_reset_gen {
            eprintln!(
                "nvdriver-tune: discarding pre-reset deferred fault for {} (gpu_reset_gen {} -> {})",
                item.gpu.id, item.observed_reset_gen, cur_gpu_gen
            );
            continue;
        }
        match handle_fault_event_detailed_bound(
            backend,
            store,
            persist_path,
            &item.event,
            filter_gpu,
            Some(&item.gpu.id),
        ) {
            Ok(FaultApplyOutcome::Applied | FaultApplyOutcome::Unchanged) => {}
            Ok(FaultApplyOutcome::DurablePendingSync(e)) => {
                // Demotion is already durably saved with `pending_sync_* = true`:
                // do NOT requeue `item` (which would double-demote), schedule sysfs resync instead!
                eprintln!(
                    "nvdriver-tune: demotion persisted; live sysfs write failed (will retry sync): {e}"
                );
                *needs_sysfs_resync = true;
                break;
            }
            Err(e) => {
                eprintln!("nvdriver-tune: fault demotion failed before save (retrying): {e}");
                retry_events.push_front(item);
                break;
            }
        }
    }
}

fn revoke_lost_coverage(
    store: &mut ProfileStore,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
) -> bool {
    let mut dirty = false;
    for p in store.profiles.values_mut() {
        if p.family == GpuFamily::Gv100
            && p.rail_p0 != RailP0::Deferred
            && matches_profile_filter(p, gpus, filter)
        {
            revoke_rail_gpc(p, RailRevocation::CoverageLost);
            dirty = true;
        }
    }
    dirty
}

/// A GPC breadcrumb may outlive a failed save of an SM recovery decision.
/// Neither the old ceiling nor the next lower rung is evidence of a safe
/// clock. Keep the crash record but replace its suggested target with P0.
fn recover_rail_state<B: TuneBackend>(
    backend: &B,
    mode: ClockMode,
    store: &mut ProfileStore,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
) -> (bool, usize) {
    if mode != ClockMode::Sxm2Rail {
        return (false, 0);
    }
    let mut dirty = false;
    let mut interrupted = 0;
    for p in store.profiles.values_mut() {
        if !mode.is_rail(p.family) || !matches_profile_filter(p, gpus, filter) {
            continue;
        }
        let trial = p.testing_domain == ClockDomain::Gpc;
        if trial || (p.rail_watch_open && !backend.watch_owns_faults()) {
            interrupted += usize::from(trial);
            revoke_rail_gpc(p, RailRevocation::CoverageLost);
            dirty = true;
        }
    }
    (dirty, interrupted)
}

/// A new watcher opens at the end of kmsg. It cannot prove the previous
/// watcher persisted its last drain. Fence each selected identity before
/// the first probe or live drain, including cards added after startup.
/// Return whether a boot-P0 delivery is owed even while kmsg is backlogged.
fn arm_rail_watch(
    store: &mut ProfileStore,
    path: &Path,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
    startup: bool,
) -> io::Result<bool> {
    let mut dirty = false;
    let mut sync = false;
    for gpu in gpus {
        if gpu.family == GpuFamily::Gv100
            && gpu.has_stable_identity()
            && matches_gpu_filter(gpu, filter)
        {
            store
                .profiles
                .entry(gpu.id.clone())
                .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
        }
    }
    for p in store.profiles.values_mut() {
        if p.family != GpuFamily::Gv100 || !matches_profile_filter(p, gpus, filter) {
            continue;
        }
        if p.rail_p0 == RailP0::Deferred {
            if !gpus.iter().any(|g| g.id == p.id) {
                continue;
            }
            p.resume_rail_p0();
            dirty = true;
        }
        if startup && (p.rail_watch_open || p.testing_domain == ClockDomain::Gpc) {
            revoke_rail_gpc(p, RailRevocation::CoverageLost);
            dirty = true;
        }
        sync |= p.pending_restore_gpc == Some(RestoreTarget::Set(0))
            || (startup && p.rail_p0 == RailP0::Required);
        if !p.rail_watch_open {
            p.rail_watch_open = true;
            dirty = true;
        }
    }
    if dirty {
        store.save_atomic(path)?;
    }
    Ok(sync)
}

/// The watcher must exit. Commit already-bound Rail SM
/// faults as pending delivery without opening a device or writing sysfs.
/// The caller holds the mode and profile locks. Reload once, compute the
/// decision once, then retry only persistence (never the demotion).
fn commit_before_exit<B: TuneBackend>(
    backend: &mut B,
    path: &Path,
    queue: &mut VecDeque<BoundFaultEvent>,
    filter: Option<&str>,
) -> io::Result<()> {
    let mut store = ProfileStore::load(path)?;
    arm_rail_watch(&mut store, path, &backend.discover_gpus(), filter, false)?;
    let already_bound = queue.len();
    // Include the probe's preserved events and unread batches even when the
    // retry queue started empty. Bound shutdown under a continuous log flood.
    for _ in 0..16 {
        drain_and_stamp_faults(backend, &store, queue, filter, ClockMode::Sxm2Rail);
        if !backend.kmsg_deferred() {
            break;
        }
    }
    let locks = backend.manual_overrides();
    let boot = backend.current_boot_id();
    let mut dirty = false;
    if backend.kmsg_deferred() || backend.kmsg_gap() {
        eprintln!("nvdriver-tune: shutdown log incomplete; revoking Rail certification");
        dirty = revoke_lost_coverage(&mut store, &backend.discover_gpus(), filter);
    }
    let current = backend.discover_gpus();
    for (index, item) in queue.iter().enumerate() {
        let Some(gpu) = current.iter().find(|g| g.id == item.gpu.id) else {
            continue;
        };
        if gpu.family != GpuFamily::Gv100
            || !matches_gpu_filter(gpu, filter)
            || !item.event.kind.is_sm()
            || store.effective_reset_gen(&gpu.id) != item.observed_reset_gen
            || is_fault_before_reset(&store, &gpu.id, &item.event, boot.as_deref())
            || locks.is_locked(
                Some("v100_p0_gpc_ndiv"),
                gpu.family.gpc_map_param(),
                &gpu.bdf,
            )
        {
            continue;
        }
        let p = store
            .profiles
            .entry(gpu.id.clone())
            .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
        // No clock delivery occurs in this loop. Once a target is pending,
        // further events cannot establish failure at that undelivered rung.
        if item.observed_gpc.is_some_and(|n| n != p.gpc_ndiv) {
            continue;
        }
        if p.pending_restore_gpc.is_some() {
            // A shutdown gap can have queued P0 for a fresh profile just
            // above. An actual SM record still rules out an automatic probe.
            if p.status == ProfileStatus::Unprofiled && p.pending_rail_p0() {
                revoke_rail_gpc(p, RailRevocation::SmFault);
                dirty = true;
            }
            continue;
        }
        if index >= already_bound {
            // An address first seen during teardown cannot prove who
            // occupied the slot when the record was emitted. Contain the
            // risk without blacklisting the current occupant's divider.
            revoke_rail_gpc(p, RailRevocation::SmFault);
            p.rail_watch_open = true;
            dirty = true;
            continue;
        }
        if demote_sm(p, ClockMode::Sxm2Rail, false, &item.event.kind).is_some() {
            p.rail_watch_open = true;
            p.pending_sync_gpc = true;
            dirty = true;
        }
    }
    // Faults can still arrive after the final drain. Leave the marker
    // open for the next exclusive owner.
    if !dirty {
        return Ok(());
    }
    for attempt in 1..=3 {
        match store.save_atomic_classified(path) {
            Ok(()) => return Ok(()),
            Err(e) if e.committed_rename => {
                // The new state is visible. Retry only the directory sync.
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                return std::fs::File::open(parent)?.sync_all().map_err(|err| {
                    io::Error::other(format!("profile committed but sync failed: {err}"))
                });
            }
            Err(e) if attempt == 3 => return Err(e.io_error),
            Err(_) => thread::sleep(Duration::from_millis(100)),
        }
    }
    unreachable!()
}

fn check_owner(actual: ClockMode, expected: ClockMode) -> io::Result<()> {
    if actual != expected {
        return Err(io::Error::other(
            "clock owner changed; restart nvdriver-tune",
        ));
    }
    Ok(())
}

/// All real Rail CLI operations take the same owner lock before their
/// profile lock. Check mode again after both potentially blocking waits.
pub fn lock_operation(
    state_path: &Path,
    mode: ClockMode,
) -> io::Result<(Option<StateLock>, StateLock)> {
    lock_writer(state_path, mode, |_| Ok(()))
}

fn lock_writer(
    state_path: &Path,
    mode: ClockMode,
    validate: impl FnOnce(&ProfileStore) -> io::Result<()>,
) -> io::Result<(Option<StateLock>, StateLock)> {
    let locks = lock_verification(state_path, mode)?;
    if let Some(lock) = &locks.0 {
        lock.bind_rail_store(state_path, validate)?;
    }
    Ok(locks)
}

/// A read-only probe serializes with writers but does not choose a store.
pub fn lock_verification(
    state_path: &Path,
    mode: ClockMode,
) -> io::Result<(Option<StateLock>, StateLock)> {
    let owner = (mode == ClockMode::Sxm2Rail)
        .then(StateLock::rail_owner)
        .transpose()?;
    let profile = StateLock::acquire(state_path)?;
    check_owner(ClockMode::detect(Path::new(SYSFS_PARAMS_DIR))?, mode)?;
    Ok((owner, profile))
}

fn rail_reset_card<'a>(
    gpus: &'a [DiscoveredGpu],
    selector: Option<&str>,
    overrides: &ManualOverrides,
) -> Option<&'a DiscoveredGpu> {
    let selector = selector?;
    let mut selected = gpus
        .iter()
        .filter(|g| g.family == GpuFamily::Gv100 && matches_gpu_filter(g, Some(selector)));
    let gpu = selected.next()?;
    if selected.next().is_some()
        || overrides.is_locked(
            Some("v100_p0_gpc_ndiv"),
            gpu.family.gpc_map_param(),
            &gpu.bdf,
        )
    {
        return None;
    }
    Some(gpu)
}

fn slot_outside_inventory<B: TuneBackend>(backend: &B, gpus: &[DiscoveredGpu], bdf: &str) -> bool {
    !gpus.iter().any(|g| g.bdf == bdf) && !backend.pci_slot_empty(bdf)
}

fn unlocked_empty_slot<B: TuneBackend>(
    backend: &B,
    gpus: &[DiscoveredGpu],
    locks: &ManualOverrides,
    bdf: &str,
) -> bool {
    !gpus.iter().any(|g| g.bdf == bdf)
        && backend.pci_slot_empty(bdf)
        && !locks.is_locked(
            Some("v100_p0_gpc_ndiv"),
            GpuFamily::Gv100.gpc_map_param(),
            bdf,
        )
}

/// A deferred delivery follows the original die, never a successor at its
/// historical slot. An alias or unidentified peer cannot prove absence.
fn rail_p0_owner_absent(gpus: &[DiscoveredGpu], p: &GpuProfile, resets: &[PendingReset]) -> bool {
    let uuid = p.id.strip_prefix("uuid:").or(p.uuid.as_deref());
    let valid_key = p.id.strip_prefix("dsn:").map_or_else(
        || p.id.starts_with("uuid:GPU-") && p.uuid.as_deref() == uuid,
        |hex| u64::from_str_radix(hex, 16).is_ok_and(|n| n != 0 && n != u64::MAX),
    );
    valid_key
        && canonicalize_hardware_id(&p.id).as_deref() == Some(p.id.as_str())
        && p.pending_rail_p0()
        && p.pending_retire_bdfs.is_empty()
        && !resets.iter().any(|r| r.family == p.family)
        && !gpus.iter().any(|g| {
            g.id.eq_ignore_ascii_case(&p.id)
                || uuid
                    .zip(g.uuid.as_deref())
                    .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
                || (g.family == p.family && !g.has_stable_identity())
        })
}

/// A missing discovery result alone does not establish PCI absence. Keep
/// the same proof at scope release, narrower takeover and HBM admission.
fn can_defer_rail_p0<B: TuneBackend>(
    backend: &B,
    gpus: &[DiscoveredGpu],
    p: &GpuProfile,
    resets: &[PendingReset],
) -> bool {
    let Some(bdf) = normalize_bdf(&p.last_bdf) else {
        return false;
    };
    let Some(param) = p.family.gpc_map_param() else {
        return false;
    };
    rail_p0_owner_absent(gpus, p, resets)
        && unlocked_empty_slot(backend, gpus, &backend.manual_overrides(), &bdf)
        && backend.read_sysfs_map(param).is_ok_and(|map| {
            ClockMode::Sxm2Rail.check_write(param, &map).is_ok()
                && matches!(map.effective_value(&bdf), None | Some(0))
        })
}

/// An unfiltered watch also covers the new occupant under its own ID.
/// This admits monitoring only; neither P0 delivery nor HBM admission
/// may use this exception. Require a comparable hardware identifier.
fn watch_covers_successor(gpus: &[DiscoveredGpu], p: &GpuProfile, resets: &[PendingReset]) -> bool {
    let Some(gpu) = gpus.iter().find(|g| g.bdf == p.last_bdf) else {
        return false;
    };
    gpu.family == p.family
        && gpu.has_trial_identity()
        && ((p.id.starts_with("dsn:") && gpu.dsn.is_some())
            || (p.uuid.is_some() && gpu.uuid.is_some()))
        && gpu.is_unique_recipient(gpus)
        && rail_p0_owner_absent(gpus, p, resets)
}

fn rail_reset_slot<B: TuneBackend>(
    backend: &B,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
    locks: &ManualOverrides,
    store: &ProfileStore,
    map: &BdfClockMap,
) -> Option<String> {
    let selector = filter?;
    let param = GpuFamily::Gv100.gpc_map_param()?;
    let live = rail_reset_card(gpus, filter, locks);
    if ClockMode::Sxm2Rail.check_write(param, map).is_ok() {
        return live.map(|g| g.bdf.clone());
    }
    // Only an exact, previously authorized empty slot may stand in for
    // a missing card. Never infer ownership from a reused PCI address.
    let recorded = store
        .profiles
        .values()
        .filter(|p| {
            p.family == GpuFamily::Gv100
                && p.has_stable_identity()
                && matches_profile_filter(p, gpus, filter)
        })
        .flat_map(|p| std::iter::once(&p.last_bdf).chain(&p.pending_retire_bdfs))
        .filter_map(|bdf| normalize_bdf(bdf));
    let offline = store
        .pending_reset_bdfs
        .iter()
        .filter(|e| {
            e.family == GpuFamily::Gv100 && matches_pending_reset_filter(e, gpus, Some(selector))
        })
        .filter_map(|e| normalize_bdf(&e.bdf))
        .chain(recorded)
        .filter(|bdf| unlocked_empty_slot(backend, gpus, locks, bdf));
    live.map(|g| g.bdf.clone())
        .into_iter()
        .chain(offline)
        .find(|bdf| {
            let mut remaining = map.clone();
            remaining.remove_exact(bdf)
                && ClockMode::Sxm2Rail.check_write(param, &remaining).is_ok()
        })
}

/// Even a filtered demotion rewrites the shared map. Reject incompatible
/// entries before taking responsibility for monitoring any selected card.
fn check_rail_takeover<B: TuneBackend>(
    backend: &B,
    reset_gpu: Option<&str>,
    store: &ProfileStore,
) -> io::Result<()> {
    let param = GpuFamily::Gv100
        .gpc_map_param()
        .ok_or_else(|| io::Error::other("missing GV100 GPC map"))?;
    let mut map = backend.read_sysfs_map(param)?;
    // A targeted reset removes the selected card's exact entry. Check
    // what remains, including wildcard selectors and every other board.
    if reset_gpu.is_some() {
        if let Some(bdf) = rail_reset_slot(
            backend,
            &backend.discover_gpus(),
            reset_gpu,
            &backend.manual_overrides(),
            store,
            &map,
        ) {
            map.remove_exact(&bdf);
        }
    }
    ClockMode::Sxm2Rail.check_write(param, &map).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "{e}; resolve incompatible manual overrides before takeover (docs/AUTO_TUNE.md)"
            ),
        )
    })
}

pub fn lock_takeover(
    state_path: &Path,
    mode: ClockMode,
    reset_gpu: Option<&str>,
) -> io::Result<(Option<StateLock>, StateLock)> {
    lock_writer(state_path, mode, |store| {
        check_rail_takeover(&LinuxBackend::new(false), reset_gpu, store)
    })
}

fn check_watch_scope<B: TuneBackend>(
    backend: &B,
    store: &ProfileStore,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
) -> io::Result<()> {
    // Reset deletes the profile before delivering map cleanup. Until then
    // the durable reset intent is the only evidence of the previous scope.
    if let Some(entry) = store.pending_reset_bdfs.iter().find(|entry| {
        entry.family == GpuFamily::Gv100 && !matches_pending_reset_filter(entry, gpus, filter)
    }) {
        return Err(io::Error::other(format!("unfinished Rail reset at {}; complete cleanup with the original scope before narrowing --gpu", entry.bdf)));
    }
    if let Some(p) = store.profiles.values().find(|p| {
        if p.family != GpuFamily::Gv100 || (!p.rail_watch_open && p.rail_p0 != RailP0::Deferred) {
            return false;
        }
        // A BDF filter may match last_bdf after the card moved. It is the
        // live recipient, not the historical slot, that needs coverage.
        if let Some(gpu) = gpus.iter().find(|g| g.id == p.id) {
            return !matches_gpu_filter(gpu, filter);
        }
        if p.rail_p0 == RailP0::Deferred {
            if filter.is_none() && watch_covers_successor(gpus, p, &store.pending_reset_bdfs) {
                return false;
            }
            return !can_defer_rail_p0(backend, gpus, p, &store.pending_reset_bdfs);
        }
        !matches_profile_filter(p, gpus, filter)
    }) {
        return Err(io::Error::other(format!(
            "previous Rail watch included {}; recover that scope with apply before narrowing --gpu",
            p.id
        )));
    }
    Ok(())
}

fn watch_exit_error(
    reason: impl std::fmt::Display,
    queue: &VecDeque<BoundFaultEvent>,
    error: io::Error,
) -> io::Error {
    let ids: BTreeSet<_> = queue.iter().map(|item| &item.gpu.id).collect();
    io::Error::other(format!("{reason}; cannot confirm pending fault persistence for {ids:?}: {error}; inspect the profiles before reuse"))
}

fn refresh_watch_scope<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    path: &Path,
    queue: &mut VecDeque<BoundFaultEvent>,
    filter: Option<&str>,
) -> io::Result<bool> {
    let gpus = backend.discover_gpus();
    // A returning peer can revoke this scope while an in-scope decision
    // is waiting for a profile-save retry. Persist it under the same locks
    // before relinquishing the log cursor, without delivering clocks.
    check_watch_scope(backend, store, &gpus, filter)
        .and_then(|()| arm_rail_watch(store, path, &gpus, filter, false))
        .map_err(
            |reason| match commit_before_exit(backend, path, queue, filter) {
                Ok(()) => reason,
                Err(e) => watch_exit_error(reason, queue, e),
            },
        )
}

/// Called with the profile lock held. A delivery fence can lose records
/// after the initial drain. Do not start a new interval until every selected
/// profile has a durable boot-P0 intent, including on the retry path.
fn process_watch_retries<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    path: &Path,
    queue: &mut VecDeque<BoundFaultEvent>,
    sync: &mut bool,
    filter: Option<&str>,
) -> io::Result<()> {
    let persist_gap = |backend: &B, store: &mut ProfileStore, sync: &mut bool| -> io::Result<()> {
        if revoke_lost_coverage(store, &backend.discover_gpus(), filter) {
            store.save_atomic(path)?;
            *sync = true;
        }
        Ok(())
    };
    let rail = backend.watch_owns_faults();
    let gap_before = rail && backend.kmsg_gap();
    if gap_before {
        persist_gap(backend, store, sync)?;
    }
    if !queue.is_empty() || *sync {
        process_retry_events(backend, store, Some(path), queue, sync, filter);
    }
    // The gap is sticky. Do not re-arm an already delivered P0 request.
    if rail && !gap_before && backend.kmsg_gap() {
        persist_gap(backend, store, sync)?;
    }
    Ok(())
}

pub fn run_watch_loop(
    state_path: &Path,
    dry_run: bool,
    filter_gpu: Option<&str>,
) -> io::Result<()> {
    let mode = ClockMode::detect(Path::new(SYSFS_PARAMS_DIR))?;
    watch_in_mode(state_path, dry_run, filter_gpu, mode)
}

/// Bind the profile path chosen by the CLI to the mode used to select it.
pub fn watch_in_mode(
    state_path: &Path,
    dry_run: bool,
    filter_gpu: Option<&str>,
    initial_mode: ClockMode,
) -> io::Result<()> {
    let mut backend = LinuxBackend::new(dry_run);
    check_owner(backend.clock_mode()?, initial_mode)?;
    if !dry_run {
        backend.ensure_kmsg()?;
    }

    let mut dry_store = if dry_run {
        Some(ProfileStore::load(state_path)?)
    } else {
        None
    };

    let mut last_cal_attempt = Instant::now() - Duration::from_secs(600);
    let cal_interval = Duration::from_secs(30);
    let mut retry_events: VecDeque<BoundFaultEvent> = VecDeque::new();
    let mut needs_sysfs_resync = false;
    let mut last_warning = None::<Instant>;
    let rail_watch = initial_mode == ClockMode::Sxm2Rail && !dry_run;
    let _session = rail_watch.then(StateLock::rail_session).transpose()?;
    backend.rail_watch = rail_watch;
    if rail_watch {
        let _lock = lock_writer(state_path, initial_mode, |store| {
            check_rail_takeover(&backend, None, store)?;
            check_watch_scope(&backend, store, &backend.discover_gpus(), filter_gpu)
        })?;
        let mut store = ProfileStore::load(state_path)?;
        needs_sysfs_resync = arm_rail_watch(
            &mut store,
            state_path,
            &backend.discover_gpus(),
            filter_gpu,
            true,
        )?;
    }

    loop {
        check_owner(backend.clock_mode()?, initial_mode)?;
        let exhausted = bench::exhausted_teardown_gpus();
        if !exhausted.is_empty() {
            if rail_watch {
                let saved = lock_operation(state_path, initial_mode).and_then(|_locks| {
                    commit_before_exit(&mut backend, state_path, &mut retry_events, filter_gpu)
                });
                if let Err(e) = saved {
                    return Err(watch_exit_error(
                        format_args!("CUDA teardown exhausted on {exhausted:?}"),
                        &retry_events,
                        e,
                    ));
                }
            }
            return Err(io::Error::other(format!(
                "unconfirmed CUDA context teardown exhausted retries on {}; exiting so service can restart cleanly",
                exhausted.join(", ")
            )));
        }
        let caught_up = !rail_watch
            || (backend.pending_kmsg.is_empty()
                && backend.kmsg.as_ref().is_some_and(KmsgTail::caught_up));
        if (!rail_watch || (caught_up && retry_events.is_empty() && !needs_sysfs_resync))
            && last_cal_attempt.elapsed() >= cal_interval
        {
            if let Some(store) = dry_store.as_mut() {
                let _ = calibrate_gpus(&mut backend, store, None, filter_gpu, false)?;
            } else {
                let _lock = lock_operation(state_path, initial_mode)?;
                let mut store = ProfileStore::load(state_path)?;
                let _ = calibrate_gpus(
                    &mut backend,
                    &mut store,
                    Some(state_path),
                    filter_gpu,
                    false,
                )?;
            }
            needs_sysfs_resync = false;
            last_cal_attempt = Instant::now();
        }

        // Drain, stamp every fault in the batch against the locked store's per-GPU reset
        // generation, and process retries under one `StateLock` snapshot so a concurrent `reset`
        // can never interleave between drain and stamping.
        if let Some(store) = dry_store.as_mut() {
            drain_and_stamp_faults(
                &mut backend,
                store,
                &mut retry_events,
                filter_gpu,
                initial_mode,
            );
            if !retry_events.is_empty() || needs_sysfs_resync {
                process_retry_events(
                    &mut backend,
                    store,
                    None,
                    &mut retry_events,
                    &mut needs_sysfs_resync,
                    filter_gpu,
                );
            }
        } else {
            let _lock = lock_operation(state_path, initial_mode)?;
            let mut store = ProfileStore::load(state_path)?;
            if rail_watch {
                needs_sysfs_resync |= refresh_watch_scope(
                    &mut backend,
                    &mut store,
                    state_path,
                    &mut retry_events,
                    filter_gpu,
                )?;
            }
            drain_and_stamp_faults(
                &mut backend,
                &store,
                &mut retry_events,
                filter_gpu,
                initial_mode,
            );
            if let Err(e) = process_watch_retries(
                &mut backend,
                &mut store,
                state_path,
                &mut retry_events,
                &mut needs_sysfs_resync,
                filter_gpu,
            ) {
                eprintln!("nvdriver-tune: failed to revoke Rail certification (retrying): {e}");
                drop(_lock);
                thread::sleep(Duration::from_secs(1));
                continue;
            }
        }

        if rail_watch {
            let tail = backend
                .kmsg
                .as_mut()
                .ok_or_else(|| io::Error::other("missing /dev/kmsg"))?;
            if !tail.caught_up()
                && last_warning.is_none_or(|t| t.elapsed() >= Duration::from_secs(60))
            {
                eprintln!(
                    "nvdriver-tune: Rail calibration paused: kernel log {}",
                    if tail.continuous() {
                        "backlog"
                    } else {
                        "coverage lost"
                    }
                );
                last_warning = Some(Instant::now());
            }
            if !tail.continuous() {
                tail.start_watch_interval();
            }
        }
        thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    enum SwapAt {
        Settle,
        HbmProbe,
        Probe,
        FollowingWrite,
    }

    struct MockBackend {
        unbound: Vec<String>,
        deliveries: BTreeSet<String>,
        mode: ClockMode,
        probes: Vec<(ClockDomain, u16)>,
        gpus: Vec<DiscoveredGpu>,
        overrides: ManualOverrides,
        pmu_volt: bool,
        busy_bdfs: Vec<String>,
        maps: BTreeMap<String, BdfClockMap>,
        hwmon: BTreeMap<String, HwmonSample>,
        /// Optional sequence of hwmon readings popped per `read_hwmon(bdf)` before falling back to `hwmon`.
        hwmon_seq: std::cell::RefCell<BTreeMap<String, VecDeque<HwmonSample>>>,
        /// Max passing HBM NDIV per BDF (anything strictly above fails).
        max_good_hbm: BTreeMap<String, u16>,
        /// Max passing GPC NDIV per BDF (anything strictly above fails).
        max_good_gpc: BTreeMap<String, u16>,
        /// If true, next `probe_hbm` yields busy.
        yield_on_hbm: bool,
        /// Optional forced HBM probe outcome override.
        forced_hbm_outcome: Option<ProbeOutcome>,
        /// Highest GPC NDIV the driver applies; higher requests read back at this clock.
        gpc_applied_cap: Option<u16>,
        /// Optional forced write failure on next `write_sysfs_map` for a param.
        fail_next_write: Option<(String, bool)>,
        sm_during_write: Option<(u16, bool)>,
        /// Optional forced read failure on `read_sysfs_map` for a param.
        fail_read_param: Option<String>,
        /// Number of actual `write_sysfs_map` calls per parameter.
        write_counts: BTreeMap<String, usize>,
        kmsg: Vec<FaultEvent>,
        deferred: bool,
        watching: bool,
        late_sm: bool,
        after_last_poll: Vec<FaultEvent>,
        yield_gpc: bool,
        inventory_on_write: Option<Vec<DiscoveredGpu>>,
        swap: Option<(SwapAt, Vec<DiscoveredGpu>)>,
        busy_after_unconfirmed: bool,
        late_busy_event: Option<FaultEvent>,
        reject_sm_recovery: bool,
        block_save_on_fault: Option<PathBuf>,
        gap_on_delivery: bool,
        gap: bool,
        boot_id: Option<String>,
        kmsg_clock_us: Option<u64>,
    }

    impl MockBackend {
        fn with_v100(bdf: &str, dsn: u64, max_hbm: u16, max_gpc: u16) -> Self {
            let mut max_good_hbm = BTreeMap::new();
            max_good_hbm.insert(bdf.to_string(), max_hbm);
            let mut max_good_gpc = BTreeMap::new();
            max_good_gpc.insert(bdf.to_string(), max_gpc);
            Self {
                unbound: Vec::new(),
                deliveries: BTreeSet::new(),
                mode: ClockMode::Standard,
                probes: Vec::new(),
                gpus: vec![DiscoveredGpu {
                    bdf: bdf.to_string(),
                    id: format!("dsn:{dsn:016x}"),
                    dsn: Some(dsn),
                    uuid: None,
                    minor: Some(0),
                    pci_device: 0x1db5,
                    family: GpuFamily::Gv100,
                }],
                overrides: ManualOverrides::default(),
                pmu_volt: true,
                busy_bdfs: Vec::new(),
                maps: BTreeMap::new(),
                hwmon: BTreeMap::new(),
                hwmon_seq: std::cell::RefCell::new(BTreeMap::new()),
                max_good_hbm,
                max_good_gpc,
                yield_on_hbm: false,
                forced_hbm_outcome: None,
                gpc_applied_cap: None,
                fail_next_write: None,
                sm_during_write: None,
                fail_read_param: None,
                write_counts: BTreeMap::new(),
                kmsg: Vec::new(),
                deferred: false,
                watching: false,
                late_sm: false,
                after_last_poll: Vec::new(),
                yield_gpc: false,
                inventory_on_write: None,
                swap: None,
                busy_after_unconfirmed: false,
                late_busy_event: None,
                reject_sm_recovery: false,
                block_save_on_fault: None,
                gap_on_delivery: false,
                gap: false,
                boot_id: Some("mock-boot-1".into()),
                kmsg_clock_us: Some(1_000_000),
            }
        }

        fn block_fault_save(&mut self) {
            if let Some(path) = self.block_save_on_fault.take() {
                std::fs::create_dir(path).unwrap();
            }
        }
    }

    impl TuneBackend for MockBackend {
        fn pci_slot_empty(&self, bdf: &str) -> bool {
            !self.unbound.iter().any(|s| s == bdf) && !self.gpus.iter().any(|g| g.bdf == bdf)
        }
        fn clock_mode(&self) -> io::Result<ClockMode> {
            Ok(self.mode)
        }

        fn discover_gpus(&self) -> Vec<DiscoveredGpu> {
            self.gpus.clone()
        }
        fn manual_overrides(&self) -> ManualOverrides {
            self.overrides.clone()
        }
        fn v100_pmu_volt_enabled(&self) -> bool {
            self.pmu_volt
        }
        fn read_hwmon(&self, bdf: &str) -> HwmonSample {
            if let Some(q) = self.hwmon_seq.borrow_mut().get_mut(bdf) {
                if let Some(sample) = q.pop_front() {
                    return sample;
                }
            }
            self.hwmon.get(bdf).copied().unwrap_or_default()
        }
        fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool {
            self.busy_bdfs.iter().any(|b| b == &gpu.bdf)
        }
        fn read_sysfs_map(&self, param: &str) -> io::Result<BdfClockMap> {
            if self.fail_read_param.as_deref() == Some(param) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated read error",
                ));
            }
            Ok(self.maps.get(param).cloned().unwrap_or_default())
        }
        fn write_sysfs_map(
            &mut self,
            param: &str,
            entries: &BdfClockMap,
        ) -> Result<(), SysfsWriteError> {
            self.mode
                .check_write(param, entries)
                .map_err(SysfsWriteError::rejected)?;
            let formatted = entries
                .format_checked()
                .map_err(SysfsWriteError::rejected)?;
            if let Some((target, reject)) = self.sm_during_write
                && param == "v100_p0_gpc_ndiv_map"
                && entries.exact_value(&self.gpus[0].bdf) == Some(target)
            {
                self.sm_during_write = None;
                self.kmsg.push(rail_event(
                    &self.gpus[0].bdf,
                    FaultKind::SmFault { xid: 13 },
                ));
                if reject {
                    self.fail_next_write = Some((param.into(), true));
                }
            }
            if let Some((ref target, confirmed)) = self.fail_next_write.clone() {
                if target == param {
                    self.fail_next_write = None;
                    let err = io::Error::other("simulated write error");
                    return Err(if confirmed {
                        SysfsWriteError::rejected(err)
                    } else {
                        SysfsWriteError::uncertain(err)
                    });
                }
            }
            *self.write_counts.entry(param.to_string()).or_insert(0) += 1;
            self.maps
                .insert(param.to_string(), BdfClockMap::parse(&formatted));
            if let Some(gpus) = self.inventory_on_write.take() {
                self.gpus = gpus;
            }
            Ok(())
        }
        fn drain_kmsg_events(&mut self) -> Vec<FaultEvent> {
            if self.gap_on_delivery && !self.deliveries.is_empty() {
                self.block_fault_save();
                self.gap = true;
                self.gap_on_delivery = false;
            }
            let events = std::mem::take(&mut self.kmsg);
            if !self.probes.is_empty() && self.late_busy_event.is_some() {
                // Arrives after the between-rung drain, before the busy exit.
                self.block_fault_save();
                self.kmsg.extend(self.late_busy_event.take());
            }
            events
        }
        fn kmsg_gap(&self) -> bool {
            self.gap
        }
        fn kmsg_deferred(&self) -> bool {
            self.deferred
        }
        fn watch_owns_faults(&self) -> bool {
            self.watching
        }
        fn rail_deliveries(&mut self) -> Option<&mut BTreeSet<String>> {
            self.watching.then_some(&mut self.deliveries)
        }
        fn requeue_kmsg_events(&mut self, mut events: Vec<FaultEvent>) {
            events.append(&mut self.kmsg);
            self.kmsg = events;
        }
        fn current_boot_id(&self) -> Option<String> {
            self.boot_id.clone()
        }
        fn current_kmsg_ts_us(&self) -> Option<u64> {
            self.kmsg_clock_us
        }
        fn settle_clock_change(&mut self, _gpu: &DiscoveredGpu, _domain: ClockDomain, _ndiv: u16) {
            if matches!(self.swap, Some((SwapAt::Settle, _))) {
                self.gpus = self.swap.take().unwrap().1;
            }
        }
        fn probe_hbm(
            &mut self,
            gpu: &DiscoveredGpu,
            ndiv: u16,
            _multi_gv100: bool,
        ) -> ProbeOutcome {
            self.probes.push((ClockDomain::Hbm, ndiv));
            if matches!(self.swap, Some((SwapAt::HbmProbe, _))) {
                self.gpus = self.swap.take().unwrap().1;
            }
            if let Some(ref forced) = self.forced_hbm_outcome {
                return forced.clone();
            }
            if self.yield_on_hbm {
                return ProbeOutcome::YieldedBusy;
            }
            let ceiling = self.max_good_hbm.get(&gpu.bdf).copied().unwrap_or(65);
            if ndiv <= ceiling {
                ProbeOutcome::Passed {
                    metric: f32::from(ndiv) * 11.5,
                }
            } else {
                ProbeOutcome::Failed {
                    reason: format!("ECC delta at NDIV {ndiv}"),
                }
            }
        }
        fn probe_gpc(
            &mut self,
            gpu: &DiscoveredGpu,
            ndiv: u16,
            _multi_gv100: bool,
        ) -> ProbeOutcome {
            self.probes.push((ClockDomain::Gpc, ndiv));
            if let Some((at, replacement)) = self.swap.take() {
                match at {
                    SwapAt::Probe => self.gpus = replacement,
                    SwapAt::FollowingWrite => self.inventory_on_write = Some(replacement),
                    SwapAt::Settle | SwapAt::HbmProbe => unreachable!(),
                }
            }
            if self.late_sm || self.yield_gpc || !self.after_last_poll.is_empty() {
                self.block_fault_save();
                if self.reject_sm_recovery {
                    self.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), true));
                }
                if self.late_sm {
                    self.kmsg
                        .push(rail_event(&gpu.bdf, FaultKind::UnconfirmedSm { xid: 13 }));
                }
                self.kmsg.append(&mut self.after_last_poll);
                if self.yield_gpc {
                    return ProbeOutcome::YieldedBusy;
                }
                return ProbeOutcome::SetupError {
                    reason: "late Xid on an unconfirmed trial".into(),
                };
            }
            if let Some(cap) = self.gpc_applied_cap.filter(|&cap| ndiv > cap) {
                if self.busy_after_unconfirmed {
                    self.busy_bdfs.push(gpu.bdf.clone());
                    if self.reject_sm_recovery {
                        self.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), true));
                    }
                }
                return ProbeOutcome::ClockNotApplied {
                    requested_mhz: gpu.family.gpc_ndiv_to_mhz(ndiv),
                    observed_mhz: Some(gpu.family.gpc_ndiv_to_mhz(cap) as u32),
                };
            }
            let ceiling = self.max_good_gpc.get(&gpu.bdf).copied().unwrap_or(172);
            if ndiv <= ceiling {
                ProbeOutcome::Passed {
                    metric: f32::from(ndiv) * 75.0,
                }
            } else {
                ProbeOutcome::Failed {
                    reason: format!("SM LRF Xid 48 at NDIV {ndiv}"),
                }
            }
        }
    }

    #[test]
    fn rail_never_owns_the_hbm_map_even_during_recovery_or_reset() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 31, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus[0].pci_device = 0x1db1;
        let gpu = b.gpus[0].clone();
        let mut store = ProfileStore::new();
        let mut p = GpuProfile::new_for_gpu(&gpu);
        p.hbm_ndiv = 82;
        p.pending_restore_hbm = Some(RestoreTarget::Set(78));
        p.pending_sync_hbm = true;
        p.pending_retire_bdfs.push("0000:02:00.0".into());
        p.gpc_ndiv = 190;
        store.profiles.insert(gpu.id.clone(), p);
        let hbm = "v100_hbm_ndiv_map";
        b.fail_read_param = Some(hbm.into());
        let gpus = b.gpus.clone();
        apply_profiles_to_sysfs(&mut b, &mut store, &gpus, &ManualOverrides::default(), true)
            .unwrap();
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(172));
        let profile = &store.profiles[&gpu.id];
        assert_eq!(profile.pending_restore_hbm, Some(RestoreTarget::Set(78)));
        assert!(profile.pending_sync_hbm);
        let fault = FaultEvent {
            bdf: Some(bdf.into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::HbmEccXid { xid: 48 },
        };
        assert!(!handle_fault_event(&mut b, &mut store, None, &fault, None).unwrap());
        assert_eq!(store.profiles[&gpu.id].hbm_ndiv, 82);
        assert_eq!(
            reset_profiles(&mut b, &mut store, None, Some(bdf)).unwrap(),
            1
        );
        clear_sysfs_entries_for_profiles(&mut b, &[(gpu.family, bdf.into())]).unwrap();
        assert!(!b.write_counts.contains_key(hbm));
    }

    #[test]
    fn rail_manual_profile_is_not_certified_or_unlocked_by_force() {
        let mut b = MockBackend::with_v100("0000:01:00.0", 12, 82, 190);
        b.mode = ClockMode::Sxm2Rail;
        b.overrides = crate::sysfs::parse_modprobe_overrides(
            "options nvidia_rs v100_p0_gpc_ndiv=172 v100_hbm_ndiv_map=0000:01:00.0=82",
        );
        let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
        p.hbm_min_bad_ndiv = 82;
        p.gpc_min_bad_ndiv = 184;
        let mut store = ProfileStore::new();
        store.profiles.insert(p.id.clone(), p.clone());
        let report = calibrate_gpus(&mut b, &mut store, None, None, true).unwrap();
        assert_eq!((report.skipped_locked, report.calibrated_gpus), (1, 0));
        assert!(b.probes.is_empty() && b.write_counts.is_empty());
        assert_eq!(store.profiles[&p.id], p);
    }

    #[test]
    fn rail_probe_tail_requires_idle_and_stops_on_unknown_or_sustained_load() {
        let mut tail = [Some(12), Some(12), Some(0)].into_iter();
        assert!(settle_probe_util(|| tail.next().unwrap(), || {}));
        let mut lost = [Some(12), None, Some(0)].into_iter();
        assert!(!settle_probe_util(|| lost.next().unwrap(), || {}));
        assert_eq!(lost.next(), Some(Some(0)));
        let mut waits = 0;
        assert!(!settle_probe_util(|| Some(6), || waits += 1));
        assert_eq!(waits, 12);
        assert!(settle_probe_util(|| Some(5), || panic!("already idle")));
    }

    #[test]
    fn rail_dynamic_clock_requires_a_new_probe_and_demotes_below_1290() {
        let bdf = "0000:01:00.0";
        let mut b = MockBackend::with_v100(bdf, 42, 82, 190);
        b.mode = ClockMode::Sxm2Rail;
        b.gpc_applied_cap = Some(163); // 1222 MHz, between rungs
        let mut store = ProfileStore::new();
        let report = calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
        assert_eq!(report.calibrated_gpus, 1);
        assert_eq!(
            b.probes,
            [172, 168, 164, 160].map(|n| (ClockDomain::Gpc, n))
        );
        let id = b.gpus[0].id.clone();
        let p = &store.profiles[&id];
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv, p.hbm_ndiv), (160, 0, 0));
        assert!(!p.rail_watch_open);
        let fault = FaultEvent {
            bdf: Some(bdf.into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::SmFault { xid: 13 },
        };
        assert!(handle_fault_event(&mut b, &mut store, None, &fault, None).unwrap());
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(152));
        assert!(!b.write_counts.contains_key("v100_hbm_ndiv_map"));
    }

    #[test]
    fn a_mode_change_invalidates_the_selected_profile_store() {
        use ClockMode::{Standard, Sxm2Rail};
        for (old, new) in [(Standard, Sxm2Rail), (Sxm2Rail, Standard)] {
            assert!(check_owner(old, old).is_ok());
            assert!(check_owner(new, old).is_err());
        }
    }

    #[test]
    fn rail_live_floor_fault_persists_boot_p0_even_if_delivery_fails() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 74);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        let id = b.gpus[0].id.clone();
        assert_eq!(
            calibrate_gpus(&mut b, &mut store, None, None, false)
                .unwrap()
                .calibrated_gpus,
            1
        );
        assert_eq!(store.profiles[&id].gpc_ndiv, 74);
        let event = FaultEvent {
            bdf: Some(bdf.into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::SmFault { xid: 13 },
        };
        b.fail_next_write = Some((param.into(), true));
        let path = std::env::temp_dir().join(format!("rail-floor-{}", sys::current_pid()));
        assert!(matches!(
            handle_fault_event_detailed(&mut b, &mut store, Some(&path), &event, None).unwrap(),
            FaultApplyOutcome::DurablePendingSync(_)
        ));
        let mut loaded = ProfileStore::load(&path).unwrap();
        let p = &loaded.profiles[&id];
        assert_eq!(p.status, ProfileStatus::Failed);
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv), (0, 74));
        assert_eq!(p.pending_restore_gpc, Some(RestoreTarget::Set(0)));
        reconcile_and_apply(&mut b, &mut loaded, Some(&path)).unwrap();
        assert_eq!(b.maps[param].exact_value(bdf), Some(0));
        b.maps.clear();
        reconcile_and_apply(&mut b, &mut loaded, None).unwrap();
        assert_eq!(b.maps[param].exact_value(bdf), Some(0));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rail_exhaustion_does_not_restore_auto_boost() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 0);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        let report = calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
        assert_eq!(report.calibrated_gpus, 0);
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
        b.maps.clear();
        reconcile_and_apply(&mut b, &mut store, None).unwrap();
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
        let p = store.profiles.get_mut(&b.gpus[0].id).unwrap();
        p.status = ProfileStatus::Probing;
        p.testing_domain = ClockDomain::Gpc;
        p.testing_ndiv = 74;
        b.maps.clear();
        reconcile_and_apply(&mut b, &mut store, None).unwrap();
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
    }

    #[test]
    fn sxm2_recovery_preserves_original_card_identity() {
        let mut b = MockBackend::with_v100("0000:01:00.0", 17, 82, 172);
        let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
        p.rail_hbm_nonce = Some(42);
        p.testing_domain = ClockDomain::Hbm;
        p.testing_ndiv = 78;
        let mut store = ProfileStore::new();
        store.profiles.insert(p.id.clone(), p);
        let before = store.clone();
        // A Standard owner cannot consume a Rail marker through its map.
        assert!(reconcile_and_apply(&mut b, &mut store, None).is_err());
        b.mode = ClockMode::Sxm2Rail;
        b.gpus[0].bdf = "0000:02:00.0".into();
        assert!(reconcile_and_apply(&mut b, &mut store, None).is_err());
        assert_eq!(store, before);
        assert!(b.write_counts.is_empty());
    }

    #[test]
    fn rail_defers_hbm_breadcrumb_and_recovers_gpc_only_for_selected_gpu() {
        let mut b = MockBackend::with_v100("0000:01:00.0", 17, 82, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus
            .extend(MockBackend::with_v100("0000:03:00.0", 18, 74, 172).gpus);
        let mut store = ProfileStore::new();
        for (gpu, domain, ndiv) in [
            (&b.gpus[0], ClockDomain::Hbm, 82),
            (&b.gpus[1], ClockDomain::Gpc, 168),
        ] {
            let mut p = GpuProfile::new_for_gpu(gpu);
            p.status = ProfileStatus::Probing;
            p.testing_domain = domain;
            p.testing_ndiv = ndiv;
            store.profiles.insert(p.id.clone(), p);
        }
        let before = store.clone();
        let report = calibrate_gpus(&mut b, &mut store, None, Some("01:00.0"), true).unwrap();
        assert_eq!(report.skipped_locked, 1);
        assert_eq!(store, before);
        assert!(b.probes.is_empty() && b.write_counts.is_empty());
        let r = reconcile_and_apply_filtered(&mut b, &mut store, None, Some("03:00.0")).unwrap();
        assert_eq!(r.reconciled_crashes, 1);
        let recovered = &store.profiles[&b.gpus[1].id];
        assert_eq!(recovered.gpc_min_bad_ndiv, 168);
        assert_eq!(recovered.gpc_ndiv, 0);
        assert_eq!(
            b.maps["v100_p0_gpc_ndiv_map"].exact_value(&b.gpus[1].bdf),
            Some(0)
        );
        assert_eq!(
            store.profiles[&b.gpus[0].id],
            before.profiles[&b.gpus[0].id]
        );
        assert!(!b.write_counts.contains_key("v100_hbm_ndiv_map"));
    }

    #[test]
    fn rail_verify_probes_only_the_measured_board_points_without_writes() {
        let bdf = "0000:03:00.0";
        for (dev, mhz, ndiv) in [
            (0x1db1, 999, 74),
            (0x1db1, 1053, 78),
            (0x1db1, 1080, 80),
            (0x1db1, 1107, 82),
            (0x1db5, 1107, 82),
            (0x1db5, 1080, 80),
        ] {
            let mut b = MockBackend::with_v100(bdf, 42, ndiv, 172);
            b.mode = ClockMode::Sxm2Rail;
            b.gpus[0].pci_device = dev;
            let sample = HwmonSample {
                mem_clock_mhz: Some(mhz),
                gpc_clock_mhz: Some(1222),
                ..HwmonSample::default()
            };
            b.hwmon.insert(bdf.into(), sample);
            verify_current(&mut b, bdf, true).unwrap();
            assert!(b.probes.is_empty());
            verify_current(&mut b, bdf, false).unwrap();
            assert_eq!(
                b.probes,
                [(ClockDomain::Hbm, ndiv), (ClockDomain::Gpc, 163)]
            );
            b.probes.clear();
            b.hwmon.get_mut(bdf).unwrap().gpc_clock_mhz = Some(1200);
            b.hwmon_seq
                .borrow_mut()
                .insert(bdf.into(), [sample, sample].into());
            assert!(verify_current(&mut b, bdf, false).is_err());
            assert_eq!(b.probes.len(), 2);
            b.probes.clear();
            b.hwmon.get_mut(bdf).unwrap().mem_clock_mhz = Some(877);
            b.hwmon_seq.borrow_mut().insert(bdf.into(), [sample].into());
            assert!(verify_current(&mut b, bdf, false).is_err());
            assert_eq!(b.probes, [(ClockDomain::Hbm, ndiv)]);
            assert!(b.write_counts.is_empty());
        }
    }

    #[test]
    fn sxm2_verify_rejects_replaced_card() {
        let bdf = "0000:03:00.0";
        for (stage, count) in [(SwapAt::Probe, 2), (SwapAt::HbmProbe, 1)] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            b.hwmon.insert(
                bdf.into(),
                HwmonSample {
                    mem_clock_mhz: Some(999),
                    gpc_clock_mhz: Some(1200),
                    ..HwmonSample::default()
                },
            );
            let id = b.gpus[0].id.clone();
            b.swap = Some((stage, MockBackend::with_v100(bdf, 44, 74, 172).gpus));
            assert!(verify_current(&mut b, &id, false).is_err());
            assert_eq!(b.probes.len(), count);
            assert!(b.write_counts.is_empty());
        }
    }

    #[test]
    fn rail_verify_refuses_busy_missing_or_unqualified_telemetry() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 42, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus[0].pci_device = 0x1db1;
        for mhz in [None, Some(1108), Some(1079), Some(1052), Some(905)] {
            b.hwmon.insert(
                bdf.into(),
                HwmonSample {
                    mem_clock_mhz: mhz,
                    gpc_clock_mhz: Some(1215),
                    ..HwmonSample::default()
                },
            );
            assert!(verify_current(&mut b, bdf, false).is_err());
        }
        b.hwmon.get_mut(bdf).unwrap().mem_clock_mhz = Some(999);
        b.busy_bdfs.push(bdf.into());
        assert!(verify_current(&mut b, bdf, false).is_err());
        assert!(b.probes.is_empty() && b.write_counts.is_empty());
    }

    #[test]
    fn marginal_v100_bins_down_to_stock_hbm_and_1290_core() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xdead_beef_0001, 65, 172);
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 1);

        let prof = store.profiles.get("dsn:0000deadbeef0001").unwrap();
        assert_eq!(prof.status, ProfileStatus::Calibrated);
        assert_eq!(prof.hbm_ndiv, 65);
        assert_eq!(prof.hbm_min_bad_ndiv, 67);
        assert_eq!(prof.gpc_ndiv, 172);
        assert_eq!(prof.gpc_min_bad_ndiv, 180);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(65)
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(172)
        );
    }

    #[test]
    fn golden_v100_follows_slot_move_and_retires_old_bdf_map_entry() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xaaaa_bbbb_0002, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        let prof = store.profiles.get("dsn:0000aaaabbbb0002").unwrap();
        assert_eq!(prof.hbm_ndiv, 82);
        assert_eq!(prof.gpc_ndiv, 190);

        // Move the physical GPU to a different PCIe slot while module remains loaded:
        // old BDF entry MUST be retired so a successor card in 81:00.0 never inherits 82/190!
        backend.gpus[0].bdf = "0000:b3:00.0".into();
        let rep = reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(rep.applied_gpus, 1);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:b3:00.0")),
            Some(82)
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:b3:00.0")),
            Some(190)
        );
    }

    #[test]
    fn yield_on_user_open_restores_gpc_isolation_and_does_not_blacklist() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1111_2222_3333, 82, 190);
        // Simulate forced recalibration of a card already running GPC 190.
        let mut gpc_map = BdfClockMap::default();
        gpc_map.set_exact("0000:81:00.0", 190).unwrap();
        backend.maps.insert("v100_p0_gpc_ndiv_map".into(), gpc_map);
        backend.yield_on_hbm = true;

        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        assert_eq!(rep.skipped_busy, 1);

        // GPC isolation (`172`) must be restored back to `190` on early HBM yield!
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(190)
        );
        let prof = store.profiles.get("dsn:0000111122223333").unwrap();
        assert_eq!(prof.status, ProfileStatus::Unprofiled);
        assert_eq!(prof.hbm_min_bad_ndiv, 0);
        assert_eq!(prof.testing_domain, ClockDomain::None);

        // Once user finishes and GPU goes idle, calibration succeeds at full 82/190.
        backend.yield_on_hbm = false;
        let rep2 = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep2.calibrated_gpus, 1);
        let prof2 = store.profiles.get("dsn:0000111122223333").unwrap();
        assert_eq!(prof2.hbm_ndiv, 82);
        assert_eq!(prof2.gpc_ndiv, 190);
    }

    #[test]
    fn exhausted_ladder_marks_failed_not_calibrated() {
        // Max good HBM is 0 -> even floor (65) fails!
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x5555, 0, 190);
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);

        let prof = store.profiles.get("dsn:0000000000005555").unwrap();
        assert_eq!(prof.status, ProfileStatus::Failed);
        assert_eq!(prof.hbm_ndiv, 0);
        assert_eq!(prof.hbm_min_bad_ndiv, 65);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
    }

    #[test]
    fn setup_error_and_clock_not_applied_do_not_blacklist_or_certify() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x6666, 82, 190);
        backend.forced_hbm_outcome = Some(ProbeOutcome::SetupError {
            reason: "cuInit failed: 100".into(),
        });
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        let prof = store.profiles.get("dsn:0000000000006666").unwrap();
        assert_eq!(prof.status, ProfileStatus::Unprofiled);
        assert_eq!(prof.hbm_min_bad_ndiv, 0);

        backend.forced_hbm_outcome = Some(ProbeOutcome::ClockNotApplied {
            requested_mhz: 1107.0,
            observed_mhz: Some(877),
        });
        let rep2 = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep2.calibrated_gpus, 0);
        let prof2 = store.profiles.get("dsn:0000000000006666").unwrap();
        assert_eq!(prof2.status, ProfileStatus::Unprofiled);
        assert_eq!(prof2.hbm_min_bad_ndiv, 0);
    }

    #[test]
    fn capped_gpc_clock_steps_down_to_the_rung_the_driver_applies() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x6667, 82, 190);
        backend.gpc_applied_cap = Some(172);
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 1);
        let prof = store.profiles.get("dsn:0000000000006667").unwrap();
        assert_eq!(prof.gpc_ndiv, 172);
        assert_eq!(prof.gpc_min_bad_ndiv, 0);
        assert_eq!(prof.pending_restore_gpc, None);
        assert_eq!(
            backend.maps["v100_p0_gpc_ndiv_map"].exact_value("0000:81:00.0"),
            Some(172)
        );
    }

    #[test]
    fn gpc_clock_between_rungs_is_neither_certified_nor_failed() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x6668, 82, 190);
        backend.gpc_applied_cap = Some(182);
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        let prof = store.profiles.get("dsn:0000000000006668").unwrap();
        assert_eq!(prof.status, ProfileStatus::Unprofiled);
        assert_eq!(prof.gpc_ndiv, 0);
        assert_eq!(prof.gpc_min_bad_ndiv, 0);
        assert_eq!(prof.pending_restore_gpc, None);
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            None
        );
    }

    #[test]
    fn gp100_ga100_and_bdf_only_devices_are_not_calibrated_or_restored() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1, 82, 190);
        backend.gpus = vec![
            DiscoveredGpu {
                bdf: "0000:01:00.0".into(),
                id: "dsn:00000000000000a1".into(),
                dsn: Some(0xa1),
                uuid: None,
                minor: Some(0),
                pci_device: 0x20b0,
                family: GpuFamily::Ga100,
            },
            DiscoveredGpu {
                bdf: "0000:02:00.0".into(),
                id: "dsn:00000000000000b1".into(),
                dsn: Some(0xb1),
                uuid: None,
                minor: Some(1),
                pci_device: 0x15f8,
                family: GpuFamily::Gp100,
            },
            DiscoveredGpu {
                bdf: "0000:03:00.0".into(),
                id: "bdf:0000:03:00.0".into(),
                dsn: None,
                uuid: None,
                minor: Some(2),
                pci_device: 0x1db5,
                family: GpuFamily::Gv100,
            },
        ];
        // Pre-populate a stale BDF-only profile to prove startup never applies it.
        let mut store = ProfileStore::new();
        let mut stale = GpuProfile::new_for_gpu(&backend.gpus[2]);
        stale.hbm_ndiv = 82;
        stale.status = ProfileStatus::Calibrated;
        store.profiles.insert(stale.id.clone(), stale);

        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        assert_eq!(rep.applied_gpus, 0);
        assert!(backend.maps.is_empty());
    }

    #[test]
    fn live_xid_and_gpu_id_xid48_and_backoff_demote_and_persist() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x4444_5555_6666, 82, 190);
        let mut store = ProfileStore::new();
        // Also test filtering by DSN ID!
        calibrate_gpus(
            &mut backend,
            &mut store,
            None,
            Some("dsn:0000444455556666"),
            false,
        )
        .unwrap();

        // Live SM Xid 48 demotes GPC 190 -> 184 immediately.
        let sm_ev = FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::SmFault { xid: 48 },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &sm_ev, None).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.gpc_ndiv, 184);
        assert_eq!(prof.gpc_min_bad_ndiv, 190);
        assert_eq!(prof.demotions, 1);

        // Live GPU-ID HBM Xid 48 (as emitted by `nv_rs_ecc_dbe_xid_log`) demotes HBM 82 -> 78.
        let gpu_id_ev = FaultEvent {
            bdf: None,
            gpu_id: Some(0x0000_8100),
            kmsg_ts_us: None,
            kind: FaultKind::HbmEccXid { xid: 48 },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &gpu_id_ev, None).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.hbm_min_bad_ndiv, 82);

        // Sole GV100 unattributed HBM adaptive backoff 78 -> 74 persists 74.
        let hbm_ev = FaultEvent {
            bdf: None,
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 78,
                to_ndiv: 74,
            },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &hbm_ev, None).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.hbm_ndiv, 74);
        assert_eq!(prof.hbm_min_bad_ndiv, 78);
        assert_eq!(prof.demotions, 3);
    }

    #[test]
    fn multi_gpu_unattributed_hbm_fault_does_not_guess_or_demote() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1001, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001002".into(),
            dsn: Some(0x1002),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        backend.max_good_hbm.insert("0000:82:00.0".into(), 82);
        backend.max_good_gpc.insert("0000:82:00.0".into(), 190);

        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // Unattributed backoff (bdf: None) on a 2-GV100 host MUST NOT guess or demote either GPU.
        let unattr = FaultEvent {
            bdf: None,
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        assert!(!handle_fault_event(&mut backend, &mut store, None, &unattr, None).unwrap());
        assert_eq!(
            store.profiles.get("dsn:0000000000001001").unwrap().hbm_ndiv,
            82
        );
        assert_eq!(
            store.profiles.get("dsn:0000000000001002").unwrap().hbm_ndiv,
            82
        );

        // Attributed backoff (bdf: Some) demotes ONLY the named GPU.
        let attr = FaultEvent {
            bdf: Some("0000:82:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &attr, None).unwrap());
        assert_eq!(
            store.profiles.get("dsn:0000000000001001").unwrap().hbm_ndiv,
            82
        );
        assert_eq!(
            store.profiles.get("dsn:0000000000001002").unwrap().hbm_ndiv,
            78
        );
    }

    #[test]
    fn apply_detects_autonomous_driver_backoff_and_skips_noop_rewrites() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x9999, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // No-op apply when hwmon matches 82 (1107 MHz): must NOT write sysfs map again!
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(1107),
                ..Default::default()
            },
        );
        let writes_before = backend
            .write_counts
            .get("v100_hbm_ndiv_map")
            .copied()
            .unwrap_or(0);
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(
            backend
                .write_counts
                .get("v100_hbm_ndiv_map")
                .copied()
                .unwrap_or(0),
            writes_before
        );

        // Now simulate driver autonomous backoff to NDIV 78 (1053 MHz) while watch was down:
        // startup apply must sync profile downward to 78 instead of re-applying 82!
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(1053),
                ..Default::default()
            },
        );
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let prof = store.profiles.get("dsn:0000000000009999").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(78)
        );
    }

    #[test]
    fn failed_sysfs_write_during_fault_demotion_persists_lower_ceiling_first() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x8888, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        let tmp_state = std::env::temp_dir().join(format!(
            "nvdriver_tune_demote_test_{}.conf",
            crate::sys::current_pid()
        ));
        store.save_atomic(&tmp_state).unwrap();

        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), true));
        let ev = FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::HbmEccXid { xid: 63 },
        };
        assert!(handle_fault_event(&mut backend, &mut store, Some(&tmp_state), &ev, None).is_err());

        // Even though the sysfs write failed, the demoted ceiling (78) + pending_sync_hbm
        // were persisted to disk first, so restart applies 78 rather than replaying 82!
        let mut reloaded = ProfileStore::load(&tmp_state).unwrap();
        let prof = reloaded.profiles.get("dsn:0000000000008888").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert!(prof.pending_sync_hbm);
        assert!(!prof.pending_sync_gpc);

        reconcile_and_apply(&mut backend, &mut reloaded, Some(&tmp_state)).unwrap();
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(78)
        );
        assert!(
            !reloaded
                .profiles
                .get("dsn:0000000000008888")
                .unwrap()
                .pending_sync_hbm
        );

        let _ = std::fs::remove_file(&tmp_state);
    }

    #[test]
    fn late_fault_does_not_certify_or_blacklist_an_unobserved_rung() {
        assert!(matches!(
            late_probe_fault(
                ProbeOutcome::Passed { metric: 1.0 },
                "HBM ECC".into(),
                false
            ),
            ProbeOutcome::SetupError { .. }
        ));
        let missed = ProbeOutcome::ClockNotApplied {
            requested_mhz: 1290.0,
            observed_mhz: Some(1215),
        };
        assert!(matches!(
            late_probe_fault(missed, "Xid".into(), true),
            ProbeOutcome::SetupError { .. }
        ));
        assert!(matches!(
            late_probe_fault(ProbeOutcome::Passed { metric: 1.0 }, "Xid".into(), true),
            ProbeOutcome::Failed { .. }
        ));
    }

    #[test]
    fn early_sm_fault_stays_queued_only_without_rail_confirmation() {
        let bdf = "0000:03:00.0";
        for (rail, confirmed) in [(true, false), (true, true), (false, false)] {
            let mut backend = LinuxBackend::new(true);
            backend.kmsg = None;
            let event = rail_event(bdf, FaultKind::SmFault { xid: 13 });
            backend.pending_kmsg.push_back(event);
            let outcome = backend.sm_probe_fault(bdf, true, rail, confirmed).unwrap();
            if rail && !confirmed {
                assert!(matches!(outcome, ProbeOutcome::SetupError { .. }));
                assert_eq!(
                    backend.pull_raw_kmsg(),
                    [rail_event(bdf, FaultKind::UnconfirmedSm { xid: 13 })]
                );
            } else {
                assert!(matches!(outcome, ProbeOutcome::Failed { .. }));
                assert!(backend.pull_raw_kmsg().is_empty());
            }
        }
    }

    #[test]
    fn mixed_ecc_and_sm_records_belong_to_the_observed_rail_trial() {
        let bdf = "0000:03:00.0";
        let ecc = rail_event(bdf, FaultKind::HbmEccXid { xid: 63 });
        let peer = rail_event("0000:04:00.0", FaultKind::SmFault { xid: 13 });
        let sm = rail_event(bdf, FaultKind::SmFault { xid: 13 });
        for confirmed in [true, false] {
            for mut records in [
                vec![ecc.clone(), peer.clone(), sm.clone(), sm.clone()],
                vec![sm.clone(), peer.clone(), ecc.clone(), sm.clone()],
            ] {
                let mut backend = LinuxBackend::new(true);
                backend.kmsg = None;
                backend.requeue_kmsg_events(records.clone());
                let outcome = backend.sm_probe_fault(bdf, true, true, confirmed).unwrap();
                if confirmed {
                    assert!(
                        matches!(outcome, ProbeOutcome::Failed { reason } if reason.contains("Xid 13"))
                    );
                    records.retain(|e| *e != sm);
                } else {
                    assert!(
                        matches!(outcome, ProbeOutcome::SetupError { reason } if reason.contains("Xid 13"))
                    );
                    for e in &mut records {
                        if *e == sm {
                            e.kind = FaultKind::UnconfirmedSm { xid: 13 };
                        }
                    }
                }
                assert_eq!(backend.pull_raw_kmsg(), records);
            }
        }
    }

    #[test]
    fn unconfirmed_sm_restores_boot_without_inventing_a_bad_rung() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.late_sm = true;
        let mut store = ProfileStore::new();
        let report = calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
        assert_eq!(report.calibrated_gpus, 0);
        let p = &store.profiles[&b.gpus[0].id];
        assert_eq!(
            (p.status, p.gpc_ndiv, p.gpc_min_bad_ndiv),
            (ProfileStatus::Failed, 0, 0)
        );
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
        assert_eq!(b.probes, [(ClockDomain::Gpc, 172)]);
    }

    fn rail_event(bdf: &str, kind: FaultKind) -> FaultEvent {
        FaultEvent {
            bdf: Some(bdf.into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind,
        }
    }

    #[test]
    fn standalone_unconfirmed_sm_survives_rejected_recovery_and_restart() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        for (prior, next) in [(160, 152), (0, 0)] {
            let path =
                std::env::temp_dir().join(format!("sm-restart-{}-{prior}", sys::current_pid()));
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            let gpu = b.gpus[0].clone();
            let mut store = ProfileStore::new();
            if prior != 0 {
                let mut p = GpuProfile::new_for_gpu(&gpu);
                p.gpc_ndiv = prior;
                p.status = ProfileStatus::Calibrated;
                store.profiles.insert(gpu.id.clone(), p);
            }
            b.late_sm = true;
            b.reject_sm_recovery = true;
            assert!(calibrate_gpus(&mut b, &mut store, Some(&path), None, true).is_err());
            assert_eq!(b.probes, [(ClockDomain::Gpc, 172)]);
            assert_eq!(b.maps[param].exact_value(bdf), Some(172));
            let mut saved = ProfileStore::load(&path).unwrap();
            let p = &saved.profiles[&gpu.id];
            assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv), (next, prior));
            assert_eq!((p.testing_domain, p.testing_ndiv), (ClockDomain::None, 0));
            assert!(p.pending_sync_gpc);
            let mut fresh = MockBackend::with_v100(bdf, 33, 74, 172);
            fresh.mode = ClockMode::Sxm2Rail;
            fresh.maps = b.maps;
            reconcile_and_apply(&mut fresh, &mut saved, Some(&path)).unwrap();
            assert_eq!(fresh.maps[param].exact_value(bdf), Some(next));
            let disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[&gpu.id];
            assert!(!p.pending_sync_gpc);
            assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv), (next, prior));
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn raw_sm_after_last_poll_survives_rejected_restore_and_restart() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path = std::env::temp_dir().join(format!("rail-raw-{}", sys::current_pid()));
        let peer = rail_event("0000:04:00.0", FaultKind::SmFault { xid: 13 });
        let ecc = rail_event(bdf, FaultKind::HbmEccXid { xid: 63 });
        let sm = rail_event(bdf, FaultKind::SmFault { xid: 13 });
        for (prior, next) in [(160, 152), (0, 0)] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            let mut store = ProfileStore::new();
            let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
            let id = p.id.clone();
            if prior != 0 {
                p.gpc_ndiv = prior;
                p.status = ProfileStatus::Calibrated;
            }
            store.profiles.insert(id.clone(), p);
            b.reject_sm_recovery = true;
            b.after_last_poll = vec![peer.clone(), sm.clone(), ecc.clone(), sm.clone()];
            assert!(calibrate_gpus(&mut b, &mut store, Some(&path), None, true).is_err());
            let mut disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[&id];
            assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv), (next, prior));
            assert!(p.pending_sync_gpc);
            assert_eq!(b.kmsg, [peer.clone(), ecc.clone()]);
            assert_eq!(b.maps[param].exact_value(bdf), Some(172));
            reconcile_and_apply(&mut b, &mut disk, Some(&path)).unwrap();
            assert_eq!(b.maps[param].exact_value(bdf), Some(next));
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn busy_yield_keeps_late_sm_but_load_alone_restores_the_prior() {
        rail_busy_yield(false);
    }

    #[test]
    fn early_busy_after_unconfirmed_rung_accounts_for_the_last_sm_record() {
        rail_busy_yield(true);
    }

    fn rail_busy_yield(early: bool) {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path = std::env::temp_dir().join(format!("rail-yield-{early}-{}", sys::current_pid()));
        for (sm, reject) in [(false, false), (true, false), (true, true)] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            let mut store = ProfileStore::new();
            let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
            let id = p.id.clone();
            p.gpc_ndiv = 160;
            p.status = ProfileStatus::Calibrated;
            store.profiles.insert(id.clone(), p);
            b.reject_sm_recovery = reject;
            let event = sm.then(|| rail_event(bdf, FaultKind::SmFault { xid: 13 }));
            if early {
                b.busy_after_unconfirmed = true;
                b.gpc_applied_cap = Some(160);
                b.late_busy_event = event;
            } else {
                b.yield_gpc = true;
                b.after_last_poll.extend(event);
            }
            let result = calibrate_gpus(&mut b, &mut store, Some(&path), None, true);
            assert_eq!(result.is_err(), reject);
            if !reject {
                assert_eq!(result.unwrap().skipped_busy, 1);
            }
            assert_eq!(b.probes, [(ClockDomain::Gpc, 172)]);
            let mut disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[&id];
            let expected = if sm { (152, 160) } else { (160, 0) };
            assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv), expected);
            assert_eq!(p.pending_sync_gpc, reject);
            assert!(!p.rail_watch_open);
            reconcile_and_apply(&mut b, &mut disk, Some(&path)).unwrap();
            assert_eq!(b.maps[param].exact_value(bdf), Some(expected.0));
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn rail_rejected_restore() {
        rail_delivery_failure(160, true);
        rail_delivery_failure(160, false);
    }

    #[test]
    fn rail_rejected_step() {
        rail_delivery_failure(168, true);
        rail_delivery_failure(172, true);
    }

    fn rail_delivery_failure(target: u16, reject: bool) {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path =
            std::env::temp_dir().join(format!("rail-reject-{target}-{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        let gpu = b.gpus[0].clone();
        let mut p = GpuProfile::new_for_gpu(&gpu);
        p.gpc_ndiv = 160;
        p.status = ProfileStatus::Calibrated;
        store.profiles.insert(gpu.id.clone(), p);
        b.maps
            .insert(param.into(), BdfClockMap::parse("0000:03:00.0=160"));
        b.yield_gpc = target == 160;
        b.gpc_applied_cap = Some(160);
        b.sm_during_write = Some((target, reject));
        let r = calibrate_gpus(&mut b, &mut store, Some(&path), None, true);
        assert_eq!(r.is_err(), reject);
        assert!(b.sm_during_write.is_none());
        if target == 172 {
            assert!(b.probes.is_empty());
        } else {
            assert_eq!(b.probes, [(ClockDomain::Gpc, 172)]);
        }
        let mut disk = ProfileStore::load(&path).unwrap();
        assert_eq!(disk.profiles[&gpu.id].testing_domain, ClockDomain::None);
        let mut restart = MockBackend::with_v100(bdf, 33, 74, 172);
        restart.mode = ClockMode::Sxm2Rail;
        restart.maps = b.maps;
        reconcile_and_apply(&mut restart, &mut disk, Some(&path)).unwrap();
        let expected = if reject { 0 } else { 152 };
        assert_eq!(restart.maps[param].exact_value(bdf), Some(expected));
        let saved = ProfileStore::load(&path).unwrap();
        let p = &saved.profiles[&gpu.id];
        assert_eq!(p.gpc_min_bad_ndiv, if reject { 0 } else { 160 });
        assert!(!p.rail_watch_open && !p.pending_sync_gpc);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn failed_sm_intent_save_leaves_only_boot_p0_eligible_on_restart() {
        failed_sm_intent_save(false);
    }

    #[test]
    fn early_busy_sm_save_failure_cannot_replay_or_blacklist_an_unconfirmed_rung() {
        failed_sm_intent_save(true);
    }

    fn failed_sm_intent_save(early: bool) {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        for prior in [160, 0] {
            let dir =
                std::env::temp_dir().join(format!("sm-{early}-{}-{prior}", sys::current_pid()));
            std::fs::create_dir(&dir).unwrap();
            let path = dir.join("profile");
            let blocked = dir.join(format!("profile.tmp.{}", sys::current_pid()));
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            let gpu = b.gpus[0].clone();
            let mut store = ProfileStore::new();
            let mut p = GpuProfile::new_for_gpu(&gpu);
            if prior != 0 {
                p.gpc_ndiv = prior;
                p.status = ProfileStatus::Calibrated;
            }
            store.profiles.insert(gpu.id.clone(), p);
            if early {
                b.gpc_applied_cap = Some(160);
                b.busy_after_unconfirmed = true;
                b.late_busy_event = Some(rail_event(bdf, FaultKind::SmFault { xid: 13 }));
            } else {
                b.late_sm = true;
            }
            b.block_save_on_fault = Some(blocked.clone());
            assert!(calibrate_gpus(&mut b, &mut store, Some(&path), None, true).is_err());
            assert_eq!(b.maps[param].exact_value(bdf), Some(172));
            assert_eq!(b.probes, [(ClockDomain::Gpc, 172)]);
            assert_eq!(store.profiles[&gpu.id].gpc_min_bad_ndiv, prior);
            let mut saved = ProfileStore::load(&path).unwrap();
            let p = &saved.profiles[&gpu.id];
            if !early {
                assert_eq!(
                    (p.testing_domain, p.testing_ndiv, p.gpc_ndiv),
                    (ClockDomain::Gpc, 172, prior)
                );
            }
            std::fs::remove_dir(blocked).unwrap();
            let mut fresh = MockBackend::with_v100(bdf, 33, 74, 172);
            fresh.mode = ClockMode::Sxm2Rail;
            fresh.maps = b.maps;
            reconcile_and_apply(&mut fresh, &mut saved, Some(&path)).unwrap();
            assert_eq!(fresh.maps[param].exact_value(bdf), Some(0));
            assert_eq!(fresh.write_counts[param], 1);
            let disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[&gpu.id];
            assert_eq!((p.gpc_ndiv, p.status), (0, ProfileStatus::Failed));
            if early {
                assert_eq!((p.gpc_min_bad_ndiv, p.demotions), (0, 0));
            }
            assert_eq!(p.testing_domain, ClockDomain::None);
            assert!(!p.pending_sync_gpc && !p.rail_watch_open);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn failed_profile_save_reports_the_restore_or_identity_error_too() {
        let dir = std::env::temp_dir().join(format!("rail-double-{}", sys::current_pid()));
        let path = dir.join("profile");
        for swap in [false, true] {
            std::fs::create_dir(&dir).unwrap();
            let mut b = MockBackend::with_v100("0000:03:00.0", 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            b.yield_gpc = true;
            b.block_save_on_fault = Some(dir.join(format!("profile.tmp.{}", sys::current_pid())));
            let expected = if swap {
                b.swap = Some((SwapAt::FollowingWrite, Vec::new()));
                "recipient changed"
            } else {
                b.reject_sm_recovery = true;
                "simulated write error"
            };
            let mut store = ProfileStore::new();
            let err = calibrate_gpus(&mut b, &mut store, Some(&path), None, true).unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
            assert!(err.to_string().contains("failed to save"), "{err}");
            assert_eq!(err.kind(), io::ErrorKind::Other);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn watch_retries_late_sm_against_the_certified_prior() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 168);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
        b.watching = true;
        b.late_sm = true;
        calibrate_gpus(&mut b, &mut store, None, None, true).unwrap();
        let id = b.gpus[0].id.clone();
        assert_eq!(store.profiles[&id].gpc_ndiv, 168);
        let mut queue = VecDeque::new();
        let mut sync = false;
        drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
        let dir = std::env::temp_dir().join(format!("rail-prior-{}", sys::current_pid()));
        std::fs::create_dir(&dir).unwrap();
        process_retry_events(&mut b, &mut store, Some(&dir), &mut queue, &mut sync, None);
        assert_eq!(queue.len(), 1);
        assert_eq!(store.profiles[&id].gpc_ndiv, 168);
        let path = dir.join("profile");
        process_retry_events(&mut b, &mut store, Some(&path), &mut queue, &mut sync, None);
        assert!(queue.is_empty());
        let saved = ProfileStore::load(&path).unwrap();
        let p = &saved.profiles[&id];
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv, p.demotions), (164, 168, 1));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn one_sm_demotion_per_delivered_ceiling_even_if_ack_is_missing() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
        let id = b.gpus[0].id.clone();
        let sm = rail_event(bdf, FaultKind::SmFault { xid: 13 });
        let mut queue = VecDeque::new();
        let mut sync = false;
        b.kmsg = vec![
            sm.clone(),
            rail_event(bdf, FaultKind::HbmEccXid { xid: 63 }),
            sm.clone(),
        ];
        drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
        process_retry_events(&mut b, &mut store, None, &mut queue, &mut sync, None);
        let p = &store.profiles[&id];
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv, p.demotions), (168, 172, 1));
        let path = std::env::temp_dir().join(format!("rail-ack-{}", sys::current_pid()));
        store.profiles.get_mut(&id).unwrap().pending_sync_gpc = true;
        store.save_atomic(&path).unwrap();
        b.kmsg.push(sm);
        drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
        commit_before_exit(&mut b, &path, &mut queue, None).unwrap();
        let saved = ProfileStore::load(&path).unwrap();
        let p = &saved.profiles[&id];
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv, p.demotions), (164, 168, 2));
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(168));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn sm_after_a_complete_delivery_drain_belongs_to_the_new_ceiling() {
        let bdf = "0000:03:00.0";
        for stale_ack in [false, true] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            let mut store = ProfileStore::new();
            calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
            b.watching = true;
            let id = b.gpus[0].id.clone();
            let mut queue = VecDeque::new();
            let mut sync = false;
            // Ordering is provided by the cursor even with clock skew.
            for (ts, expected) in [(900_000, 168), (999_999, 164)] {
                let mut event = rail_event(bdf, FaultKind::SmFault { xid: 13 });
                event.kmsg_ts_us = Some(ts);
                b.kmsg.push(event);
                drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
                process_retry_events(&mut b, &mut store, None, &mut queue, &mut sync, None);
                assert_eq!(store.profiles[&id].gpc_ndiv, expected);
                store.profiles.get_mut(&id).unwrap().pending_sync_gpc = stale_ack;
            }
            assert_eq!(store.profiles[&id].demotions, 2);
        }
    }

    #[test]
    fn uncertain_delivery_fences_queued_faults_without_blacklisting_the_new_cap() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        for uncertain in [false, true] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            let mut store = ProfileStore::new();
            calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
            b.watching = true;
            let id = b.gpus[0].id.clone();
            let sm = rail_event(bdf, FaultKind::SmFault { xid: 13 });
            let mut queue = VecDeque::new();
            let mut sync = false;
            b.kmsg.push(sm.clone());
            drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
            b.kmsg.push(sm);
            if uncertain {
                b.fail_next_write = Some((param.into(), false));
            }
            process_retry_events(&mut b, &mut store, None, &mut queue, &mut sync, None);
            assert_eq!(sync, uncertain);
            // Simulate an error returned after the driver accepted the write.
            b.maps.get_mut(param).unwrap().set_exact(bdf, 168).unwrap();
            drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
            assert!(matches!(
                queue[0].event.kind,
                FaultKind::UnknownDelivery { .. }
            ));
            process_retry_events(&mut b, &mut store, None, &mut queue, &mut sync, None);
            let p = &store.profiles[&id];
            assert_eq!(
                (p.gpc_min_bad_ndiv, p.gpc_ndiv, p.status),
                (172, 0, ProfileStatus::Failed)
            );
        }
    }

    #[test]
    fn interrupted_watch_cannot_replay_the_last_certified_ceiling() {
        let bdf = "0000:03:00.0";
        let path = std::env::temp_dir().join(format!("rail-restart-{}", sys::current_pid()));
        for ceiling in [74, 172] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, ceiling);
            b.mode = ClockMode::Sxm2Rail;
            b.watching = true;
            let mut store = ProfileStore::new();
            calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
            b.kmsg.push(rail_event(bdf, FaultKind::SmFault { xid: 13 }));
            let mut queue = VecDeque::new();
            drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
            assert_eq!(queue.len(), 1);
            drop(queue);
            let mut restart = ProfileStore::load(&path).unwrap();
            arm_rail_watch(&mut restart, &path, &b.gpus, None, true).unwrap();
            let mut persisted = ProfileStore::load(&path).unwrap();
            reconcile_and_apply(&mut b, &mut persisted, Some(&path)).unwrap();
            assert_eq!(
                persisted.profiles[&b.gpus[0].id].status,
                ProfileStatus::Failed
            );
            assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
            commit_before_exit(&mut b, &path, &mut VecDeque::new(), None).unwrap();
            assert!(ProfileStore::load(&path).unwrap().profiles[&b.gpus[0].id].rail_watch_open);
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn replacement_watch_retries_p0_without_waiting_for_a_log_backlog() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path = std::env::temp_dir().join(format!("rail-takeover-{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.watching = true;
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
        b.probes.clear();
        b.deferred = true;
        b.fail_next_write = Some((param.into(), true));
        let mut queue = VecDeque::new();
        let mut sync = arm_rail_watch(&mut store, &path, &b.gpus, Some(bdf), true).unwrap();
        assert!(sync);
        for (retry, live) in [(true, 172), (false, 0)] {
            store = ProfileStore::load(&path).unwrap();
            drain_and_stamp_faults(&mut b, &store, &mut queue, Some(bdf), ClockMode::Sxm2Rail);
            assert!(b.kmsg_deferred() && !b.kmsg_gap() && queue.is_empty());
            process_watch_retries(&mut b, &mut store, &path, &mut queue, &mut sync, Some(bdf))
                .unwrap();
            assert_eq!(sync, retry);
            assert_eq!(b.maps[param].exact_value(bdf), Some(live));
            let saved = ProfileStore::load(&path).unwrap();
            let p = &saved.profiles[&b.gpus[0].id];
            assert_eq!(
                (p.status, p.pending_sync_gpc),
                (ProfileStatus::Failed, retry)
            );
        }
        assert!(b.probes.is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn missing_selected_identity_is_armed_after_reset_and_on_discovery() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus.push(
            MockBackend::with_v100("0000:04:00.0", 44, 74, 172)
                .gpus
                .remove(0),
        );
        let path = std::env::temp_dir().join(format!("rail-arm-{}", sys::current_pid()));
        let mut store = ProfileStore::new();
        for startup in [true, false] {
            arm_rail_watch(&mut store, &path, &b.gpus, Some(bdf), startup).unwrap();
            let saved = ProfileStore::load(&path).unwrap();
            assert_eq!(saved.profiles.len(), 1);
            assert!(saved.profiles[&b.gpus[0].id].rail_watch_open);
            reset_profiles(&mut b, &mut store, Some(&path), Some(bdf)).unwrap();
            assert!(store.profiles.is_empty());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn interrupted_trial_is_recorded_before_boot_recovery_by_each_owner() {
        let bdf = "0000:03:00.0";
        let path = std::env::temp_dir().join(format!("rail-crash-{}", sys::current_pid()));
        for action in ["apply", "calibrate", "watch"] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            b.watching = action == "watch";
            let mut store = ProfileStore::new();
            let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
            p.rail_watch_open = true;
            p.gpc_ndiv = 160;
            p.status = ProfileStatus::Probing;
            p.testing_domain = ClockDomain::Gpc;
            p.testing_ndiv = 168;
            store.profiles.insert(p.id.clone(), p);
            store.save_atomic(&path).unwrap();
            if b.watching {
                arm_rail_watch(&mut store, &path, &b.gpus, None, true).unwrap();
            }
            if action == "apply" {
                reconcile_and_apply(&mut b, &mut store, Some(&path)).unwrap();
            } else {
                calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
            }
            let saved = ProfileStore::load(&path).unwrap();
            let p = &saved.profiles[&b.gpus[0].id];
            assert_eq!((p.gpc_min_bad_ndiv, p.gpc_ndiv, p.demotions), (168, 0, 1));
            assert_eq!(p.rail_watch_open, b.watching);
            assert!(b.probes.is_empty());
            assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn delivery_fence_gap_revokes_selected_profiles_before_interval_reset() {
        let bdf = "0000:03:00.0";
        let path = std::env::temp_dir().join(format!("fence-gap-{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus
            .extend(MockBackend::with_v100("0000:04:00.0", 44, 74, 172).gpus);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
        let sibling = store.profiles[&b.gpus[1].id].clone();
        b.watching = true;
        b.kmsg.push(rail_event(bdf, FaultKind::SmFault { xid: 13 }));
        let mut queue = VecDeque::new();
        let mut sync = false;
        drain_and_stamp_faults(&mut b, &store, &mut queue, Some(bdf), ClockMode::Sxm2Rail);
        assert!(!b.kmsg_gap());
        b.gap_on_delivery = true;
        process_watch_retries(&mut b, &mut store, &path, &mut queue, &mut sync, Some(bdf)).unwrap();
        assert!(b.kmsg_gap() && sync && queue.is_empty());
        let mut saved = ProfileStore::load(&path).unwrap();
        let p = &saved.profiles[&b.gpus[0].id];
        assert_eq!((p.status, p.gpc_ndiv), (ProfileStatus::Failed, 0));
        assert_eq!(p.pending_restore_gpc, Some(RestoreTarget::Set(0)));
        assert!(p.pending_sync_gpc);
        assert_eq!(saved.profiles[&sibling.id], sibling);
        b.gap = false;
        process_watch_retries(&mut b, &mut saved, &path, &mut queue, &mut sync, Some(bdf)).unwrap();
        assert!(!sync);
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn delivery_fence_gap_survives_failed_saves_and_retries_only_p0() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let dir = std::env::temp_dir().join(format!("gap-save-{}", sys::current_pid()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("profile");
        let blocked = dir.join(format!("profile.tmp.{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.watching = true;
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
        let mut queue = VecDeque::new();
        let mut sync = false;
        b.kmsg.push(rail_event(bdf, FaultKind::SmFault { xid: 13 }));
        drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
        b.gap_on_delivery = true;
        b.block_save_on_fault = Some(blocked.clone());
        let writes = b.write_counts[param];
        for _ in 0..2 {
            assert!(
                process_watch_retries(&mut b, &mut store, &path, &mut queue, &mut sync, None)
                    .is_err()
            );
            assert!(b.kmsg_gap() && queue.is_empty());
            store = ProfileStore::load(&path).unwrap();
            let p = &store.profiles[&b.gpus[0].id];
            assert!(p.rail_watch_open && p.gpc_ndiv > 0);
            assert_eq!(b.write_counts[param], writes + 1);
        }
        std::fs::remove_dir(blocked).unwrap();
        process_watch_retries(&mut b, &mut store, &path, &mut queue, &mut sync, None).unwrap();
        assert!(!sync);
        assert_eq!(b.write_counts[param], writes + 2);
        assert_eq!(b.maps[param].exact_value(bdf), Some(0));
        let saved = ProfileStore::load(&path).unwrap();
        let p = &saved.profiles[&b.gpus[0].id];
        assert_eq!(
            (p.status, p.gpc_ndiv, p.demotions),
            (ProfileStatus::Failed, 0, 1)
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fresh_rail_gap_keeps_boot_p0_across_restart_and_allows_first_calibration() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path = std::env::temp_dir().join(format!("rail-fresh-gap-{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.watching = true;
        let id = b.gpus[0].id.clone();
        let mut store = ProfileStore::new();
        arm_rail_watch(&mut store, &path, &b.gpus, None, true).unwrap();
        b.gap = true;
        b.fail_next_write = Some((param.into(), true));
        let mut sync = false;
        let mut queue = VecDeque::new();
        process_watch_retries(&mut b, &mut store, &path, &mut queue, &mut sync, None).unwrap();
        let mut disk = ProfileStore::load(&path).unwrap();
        let p = &disk.profiles[&id];
        assert!(sync && p.rail_watch_open && p.pending_sync_gpc);
        assert_eq!(p.pending_restore_gpc, Some(RestoreTarget::Set(0)));
        assert_eq!(p.status, ProfileStatus::Unprofiled);
        b.watching = false;
        b.gap = false;
        for _ in 0..2 {
            b.maps.clear();
            reconcile_and_apply(&mut b, &mut disk, Some(&path)).unwrap();
            assert_eq!(b.maps[param].exact_value(bdf), Some(0));
            disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[&id];
            assert!(!p.rail_watch_open && !p.pending_sync_gpc && p.pending_restore_gpc.is_none());
            assert_eq!(p.status, ProfileStatus::Unprofiled);
        }
        let r = calibrate_gpus(&mut b, &mut disk, Some(&path), None, false).unwrap();
        assert_eq!(r.calibrated_gpus, 1);
        assert_eq!(b.probes, [(ClockDomain::Gpc, 172)]);
        b.maps.clear();
        disk = ProfileStore::load(&path).unwrap();
        reconcile_and_apply(&mut b, &mut disk, Some(&path)).unwrap();
        assert_eq!(b.maps[param].exact_value(bdf), Some(172));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn fresh_rail_sm_fault_still_requires_explicit_recalibration() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        let sm = rail_event(bdf, FaultKind::SmFault { xid: 13 });
        assert!(handle_fault_event(&mut b, &mut store, None, &sm, None).unwrap());
        calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
        assert_eq!(store.profiles[&b.gpus[0].id].status, ProfileStatus::Failed);
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
        assert!(b.probes.is_empty());
    }

    #[test]
    fn coverage_loss_persists_boot_recovery_even_when_live_sync_fails() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        let path = std::env::temp_dir().join(format!("rail-gap-{}", sys::current_pid()));
        calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
        assert!(revoke_lost_coverage(&mut store, &b.gpus, None));
        store.save_atomic(&path).unwrap();
        b.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), true));
        let mut sync = true;
        process_retry_events(
            &mut b,
            &mut store,
            Some(&path),
            &mut VecDeque::new(),
            &mut sync,
            None,
        );
        assert!(sync);
        let mut reloaded = ProfileStore::load(&path).unwrap();
        let p = &reloaded.profiles[&b.gpus[0].id];
        assert_eq!(
            (p.status, p.gpc_ndiv, p.gpc_min_bad_ndiv),
            (ProfileStatus::Failed, 0, 0)
        );
        reconcile_and_apply(&mut b, &mut reloaded, Some(&path)).unwrap();
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pending_cap_is_not_blacklisted_before_delivery() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut b, &mut store, None, None, false).unwrap();
        let id = b.gpus[0].id.clone();
        let mut queue = VecDeque::new();
        let mut sync = false;
        b.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), true));
        for _ in 0..2 {
            b.kmsg.push(rail_event(bdf, FaultKind::SmFault { xid: 13 }));
            drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
            process_retry_events(&mut b, &mut store, None, &mut queue, &mut sync, None);
        }
        let p = &store.profiles[&id];
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv, p.demotions), (168, 172, 1));
        assert!(!sync);
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(168));
    }

    #[test]
    fn incomplete_shutdown_revokes_only_selected_rail_profile_across_restart() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus.push(
            MockBackend::with_v100("0000:04:00.0", 44, 74, 172)
                .gpus
                .remove(0),
        );
        let mut store = ProfileStore::new();
        let path = std::env::temp_dir().join(format!("rail-backlog-{}", sys::current_pid()));
        calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
        b.deferred = true;
        let writes = b.write_counts.clone();
        commit_before_exit(&mut b, &path, &mut VecDeque::new(), Some(bdf)).unwrap();
        assert_eq!(writes, b.write_counts);
        let mut saved = ProfileStore::load(&path).unwrap();
        let p = &saved.profiles[&b.gpus[0].id];
        assert_eq!(
            (p.status, p.gpc_ndiv, p.gpc_min_bad_ndiv),
            (ProfileStatus::Failed, 0, 0)
        );
        assert_eq!(p.pending_restore_gpc, Some(RestoreTarget::Set(0)));
        assert_eq!(saved.profiles[&b.gpus[1].id].gpc_ndiv, 172);
        for _ in 0..2 {
            b.maps.clear();
            reconcile_and_apply(&mut b, &mut saved, Some(&path)).unwrap();
            assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
            saved = ProfileStore::load(&path).unwrap();
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn teardown_rechecks_selector_and_lock_after_a_move() {
        let old = "0000:03:00.0";
        let new = "0000:04:00.0";
        let path = std::env::temp_dir().join(format!("rail-exit-move-{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(old, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut b, &mut store, Some(&path), None, false).unwrap();
        let id = b.gpus[0].id.clone();
        let mut queue = VecDeque::new();
        b.kmsg.push(rail_event(old, FaultKind::SmFault { xid: 13 }));
        drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
        b.gpus[0].bdf = new.into();
        commit_before_exit(&mut b, &path, &mut queue, Some(old)).unwrap();
        assert_eq!(
            ProfileStore::load(&path).unwrap().profiles[&id].gpc_min_bad_ndiv,
            0
        );
        b.overrides.mapped_bdfs.insert(
            "v100_p0_gpc_ndiv_map".into(),
            BdfClockMap::parse("0000:04:00.0=172"),
        );
        commit_before_exit(&mut b, &path, &mut queue, Some(&id)).unwrap();
        assert_eq!(
            ProfileStore::load(&path).unwrap().profiles[&id].gpc_min_bad_ndiv,
            0
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn teardown_commits_a_queued_rail_fault_without_live_delivery() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        let id = b.gpus[0].id.clone();
        let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
        p.status = ProfileStatus::Calibrated;
        p.gpc_ndiv = 172;
        store.profiles.insert(id.clone(), p);
        let mut queue = VecDeque::new();
        let mut sync = false;
        b.kmsg.push(FaultEvent {
            bdf: Some(bdf.into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::SmFault { xid: 13 },
        });
        drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
        let dir = std::env::temp_dir().join(format!("rail-retry-{}", sys::current_pid()));
        std::fs::create_dir(&dir).unwrap();
        // A directory cannot be replaced by the profile rename.
        process_retry_events(&mut b, &mut store, Some(&dir), &mut queue, &mut sync, None);
        assert_eq!(queue.len(), 1);
        assert!(commit_before_exit(&mut b, &dir, &mut queue, None).is_err());
        let path = dir.join("profile");
        store.save_atomic(&path).unwrap();
        b.kmsg.push(queue[0].event.clone());
        commit_before_exit(&mut b, &path, &mut queue, None).unwrap();
        assert_eq!(queue.len(), 2);
        assert!(b.kmsg.is_empty());
        assert!(b.write_counts.is_empty());
        let mut reloaded = ProfileStore::load(&path).unwrap();
        assert!(reloaded.profiles[&id].pending_sync_gpc);
        assert_eq!(reloaded.profiles[&id].gpc_min_bad_ndiv, 172);
        assert_eq!(reloaded.profiles[&id].gpc_ndiv, 168);
        assert!(reloaded.profiles[&id].rail_watch_open);
        reconcile_and_apply(&mut b, &mut reloaded, None).unwrap();
        assert_eq!(reloaded.profiles[&id].demotions, 1);
        assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(bdf), Some(0));
        reloaded.global_reset_gen = 1;
        reloaded.save_atomic(&path).unwrap();
        commit_before_exit(&mut b, &path, &mut queue, None).unwrap();
        assert_eq!(
            ProfileStore::load(&path).unwrap().profiles[&id].demotions,
            1
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn teardown_does_not_blacklist_a_new_slot_occupant_from_an_unread_xid() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.kmsg.push(rail_event(bdf, FaultKind::SmFault { xid: 13 }));
        b.gpus[0] = MockBackend::with_v100(bdf, 44, 74, 172).gpus.remove(0);
        let mut store = ProfileStore::new();
        let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
        p.gpc_ndiv = 168;
        p.status = ProfileStatus::Calibrated;
        store.profiles.insert(p.id.clone(), p);
        let path = std::env::temp_dir().join(format!("rail-reuse-{}", sys::current_pid()));
        store.save_atomic(&path).unwrap();
        commit_before_exit(&mut b, &path, &mut VecDeque::new(), None).unwrap();
        let saved = ProfileStore::load(&path).unwrap();
        let p = &saved.profiles[&b.gpus[0].id];
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv, p.demotions), (0, 0, 0));
        assert_eq!(p.pending_restore_gpc, Some(RestoreTarget::Set(0)));
        assert!(b.write_counts.is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn occupied_historical_slot_does_not_block_recovery_of_the_moved_card() {
        let old = "0000:03:00.0";
        let current = "0000:04:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        for present in [false, true] {
            let mut b = MockBackend::with_v100(current, 44, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            b.unbound.push(old.into());
            let mut store = ProfileStore::new();
            let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
            p.last_bdf = old.into();
            p.rail_watch_open = true;
            p.gpc_ndiv = 168;
            store.profiles.insert(p.id.clone(), p);
            if present {
                b.maps
                    .insert(param.into(), BdfClockMap::parse("0000:03:00.0=152"));
            }
            reconcile_and_apply(&mut b, &mut store, None).unwrap();
            assert_eq!(b.maps[param].exact_value(current), Some(0));
            assert_eq!(b.maps[param].exact_value(old), present.then_some(152));
            assert_eq!(
                store.profiles[&b.gpus[0].id].pending_retire_bdfs.is_empty(),
                !present
            );
        }
    }

    #[test]
    fn teardown_drains_an_initially_empty_retry_queue() {
        let bdf = "0000:03:00.0";
        let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.kmsg.push(FaultEvent {
            bdf: Some(bdf.into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::SmFault { xid: 13 },
        });
        let path = std::env::temp_dir().join(format!("rail-final-{}", sys::current_pid()));
        commit_before_exit(&mut b, &path, &mut VecDeque::new(), None).unwrap();
        let loaded = ProfileStore::load(&path).unwrap();
        let p = &loaded.profiles[&b.gpus[0].id];
        assert!(p.rail_watch_open);
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv), (0, 0));
        assert_eq!(p.pending_restore_gpc, Some(RestoreTarget::Set(0)));
        assert!(b.write_counts.is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn interrupted_reset_outlives_the_watch_profile_until_cleanup() {
        let a = "0000:03:00.0";
        let bdf = "0000:04:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let mut b = MockBackend::with_v100(a, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus
            .push(MockBackend::with_v100(bdf, 44, 74, 172).gpus.remove(0));
        let id = b.gpus[1].id.clone();
        let mut store = ProfileStore::new();
        let path = std::env::temp_dir().join(format!("rail-scope-reset-{}", sys::current_pid()));
        arm_rail_watch(&mut store, &path, &b.gpus, None, true).unwrap();
        assert_eq!(ProfileStore::load(&path).unwrap().schema_version, 3);
        b.maps
            .insert(param.into(), BdfClockMap::parse("0000:04:00.0=172"));
        b.fail_next_write = Some((param.into(), true));
        assert!(reset_profiles(&mut b, &mut store, Some(&path), Some(&id)).is_err());
        let mut saved = ProfileStore::load(&path).unwrap();
        assert!(!saved.profiles.contains_key(&id));
        assert_eq!(b.maps[param].exact_value(bdf), Some(172));
        assert!(check_watch_scope(&b, &saved, &b.gpus, Some(a)).is_err());
        assert!(check_watch_scope(&b, &saved, &b.gpus, None).is_ok());
        reset_profiles(&mut b, &mut saved, Some(&path), Some(&id)).unwrap();
        let clean = ProfileStore::load(&path).unwrap();
        assert_eq!(b.maps[param].exact_value(bdf), None);
        assert!(check_watch_scope(&b, &clean, &b.gpus, Some(a)).is_ok());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn narrower_watch_requires_explicit_recovery_of_excluded_cards() {
        let mut b = MockBackend::with_v100("0000:03:00.0", 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus.push(
            MockBackend::with_v100("0000:04:00.0", 44, 74, 172)
                .gpus
                .remove(0),
        );
        let mut store = ProfileStore::new();
        for gpu in &b.gpus {
            let mut p = GpuProfile::new_for_gpu(gpu);
            p.rail_watch_open = true;
            p.gpc_ndiv = 172;
            store.profiles.insert(p.id.clone(), p);
        }
        let filter = Some("0000:03:00.0");
        assert!(check_watch_scope(&b, &store, &b.gpus, filter).is_err());
        assert!(check_watch_scope(&b, &store, &b.gpus, None).is_ok());
        assert!(b.write_counts.is_empty());
        b.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), true));
        assert!(
            reconcile_and_apply_filtered(&mut b, &mut store, None, Some("0000:04:00.0")).is_err()
        );
        assert!(check_watch_scope(&b, &store, &b.gpus, filter).is_err());
        reconcile_and_apply_filtered(&mut b, &mut store, None, Some("0000:04:00.0")).unwrap();
        assert_eq!(store.profiles[&b.gpus[0].id].gpc_ndiv, 172);
        assert_eq!(
            b.maps["v100_p0_gpc_ndiv_map"].exact_value("0000:04:00.0"),
            Some(0)
        );
        assert!(check_watch_scope(&b, &store, &b.gpus, filter).is_ok());
    }

    #[test]
    fn returning_peer_preserves_queued_sm_before_narrow_watch_exits() {
        let live = "0000:03:00.0";
        let old = "0000:04:00.0";
        let dir = std::env::temp_dir().join(format!("rail-scope-exit-{}", sys::current_pid()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("profile");
        let mut b = MockBackend::with_v100(live, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let peer = MockBackend::with_v100(old, 44, 74, 172).gpus.remove(0);
        let mut store = ProfileStore::new();
        arm_rail_watch(&mut store, &path, std::slice::from_ref(&peer), None, true).unwrap();
        reconcile_and_apply(&mut b, &mut store, Some(&path)).unwrap();
        let previous = store.profiles[&peer.id].clone();
        assert_eq!(previous.rail_p0, RailP0::Deferred);
        let filter = Some(live);
        b.watching = true;
        arm_rail_watch(&mut store, &path, &b.gpus, filter, true).unwrap();
        let mut queue = VecDeque::new();
        b.kmsg
            .push(rail_event(live, FaultKind::SmFault { xid: 13 }));
        drain_and_stamp_faults(&mut b, &store, &mut queue, filter, ClockMode::Sxm2Rail);
        let tmp = dir.join(format!("profile.tmp.{}", sys::current_pid()));
        std::fs::create_dir(&tmp).unwrap();
        let mut sync = false;
        process_retry_events(
            &mut b,
            &mut store,
            Some(&path),
            &mut queue,
            &mut sync,
            filter,
        );
        assert_eq!(queue.len(), 1);
        std::fs::remove_dir(tmp).unwrap();
        b.gpus.push(peer);
        assert!(refresh_watch_scope(&mut b, &mut store, &path, &mut queue, filter).is_err());
        let disk = ProfileStore::load(&path).unwrap();
        let p = &disk.profiles[&b.gpus[0].id];
        assert_eq!(p.status, ProfileStatus::Failed);
        assert!(p.pending_rail_p0() && p.rail_watch_open);
        assert_eq!(disk.profiles[&previous.id], previous);
        assert!(b.write_counts.is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rail_ladder_rejects_replacement_during_delivery_settle_probe_restore_and_revert() {
        let bdf = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path = std::env::temp_dir().join(format!("rail-ladder-swap-{}", sys::current_pid()));
        for stage in ["candidate", "settle", "pass", "busy", "restore", "revert"] {
            let mut b =
                MockBackend::with_v100(bdf, 33, 74, if stage == "revert" { 0 } else { 172 });
            b.mode = ClockMode::Sxm2Rail;
            let gpu = b.gpus[0].clone();
            let mut store = ProfileStore::new();
            let mut p = GpuProfile::new_for_gpu(&gpu);
            p.status = ProfileStatus::Calibrated;
            p.gpc_ndiv = 160;
            p.hbm_ndiv = 74;
            store.profiles.insert(gpu.id.clone(), p);
            b.maps
                .insert(param.into(), BdfClockMap::parse("0000:03:00.0=160"));
            let replacement = MockBackend::with_v100(bdf, 44, 74, 172).gpus;
            b.yield_gpc = matches!(stage, "busy" | "restore");
            match stage {
                "candidate" => b.inventory_on_write = Some(replacement),
                "settle" => b.swap = Some((SwapAt::Settle, replacement)),
                "pass" | "busy" => b.swap = Some((SwapAt::Probe, replacement)),
                _ => b.swap = Some((SwapAt::FollowingWrite, replacement)),
            }
            let r = probe_domain_ladder(
                &mut b,
                &mut store,
                Some(&path),
                &gpu,
                ClockDomain::Gpc,
                param,
                &[172],
                ClockMode::Sxm2Rail,
                false,
                None,
            );
            assert!(r.is_err(), "{stage}");
            let disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[&gpu.id];
            assert!(p.pending_rail_p0() && p.rail_watch_open, "{stage}");
            assert_eq!(p.status, ProfileStatus::Failed);
            assert_eq!((p.hbm_ndiv, p.sm_gflops), (74, 0.0));
            assert_eq!(p.gpc_min_bad_ndiv, if stage == "revert" { 172 } else { 0 });
            assert_eq!(disk.profiles.len(), 1);
            assert_eq!(b.probes.is_empty(), matches!(stage, "candidate" | "settle"));
            let writes = 1 + usize::from(matches!(stage, "restore" | "revert"));
            assert_eq!(b.write_counts[param], writes);
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn p0_delivery_requires_the_same_rail_card_on_both_sides_of_the_write() {
        let bdf = "0000:03:00.0";
        let other = "0000:04:00.0";
        let path = std::env::temp_dir().join(format!("rail-swap-{}", sys::current_pid()));
        for deferred in [false, true] {
            let mut b = MockBackend::with_v100(bdf, 33, 74, 172);
            b.mode = ClockMode::Sxm2Rail;
            let original = b.gpus[0].clone();
            let id = &original.id;
            let mut store = ProfileStore::new();
            arm_rail_watch(&mut store, &path, &b.gpus, None, true).unwrap();
            if deferred {
                b.gpus.clear();
                reconcile_and_apply(&mut b, &mut store, Some(&path)).unwrap();
                b.gpus.push(original.clone());
            }
            let replacement = MockBackend::with_v100(bdf, 44, 74, 172).gpus;
            b.inventory_on_write = Some(if deferred { replacement } else { Vec::new() });
            assert!(reconcile_and_apply(&mut b, &mut store, Some(&path)).is_err());
            let mut disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[id];
            assert!(p.pending_rail_p0());
            assert_eq!(p.rail_watch_open, !deferred);
            assert_eq!(p.rail_p0 == RailP0::Deferred, deferred);
            let mut moved = original.clone();
            moved.bdf = other.into();
            b.gpus.push(moved);
            assert!(check_watch_scope(&b, &disk, &b.gpus, Some(bdf)).is_err());
            reconcile_and_apply_filtered(&mut b, &mut disk, Some(&path), Some(id)).unwrap();
            assert_eq!(b.maps["v100_p0_gpc_ndiv_map"].exact_value(other), Some(0));
            assert!(!disk.profiles[id].pending_sync_gpc && !disk.profiles[id].rail_watch_open);
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn unfiltered_watch_monitors_successor_without_inheriting_deferred_p0() {
        let live = "0000:03:00.0";
        let slot = "0000:04:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path = std::env::temp_dir().join(format!("rail-successor-{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(live, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let old = MockBackend::with_v100(slot, 44, 74, 172).gpus.remove(0);
        let mut store = ProfileStore::new();
        arm_rail_watch(&mut store, &path, std::slice::from_ref(&old), None, true).unwrap();
        reconcile_and_apply(&mut b, &mut store, Some(&path)).unwrap();
        let deferred = store.profiles[&old.id].clone();
        assert_eq!(deferred.rail_p0, RailP0::Deferred);
        b.gpus
            .extend(MockBackend::with_v100(slot, 55, 74, 172).gpus);
        for gpu in &b.gpus {
            let mut p = GpuProfile::new_for_gpu(gpu);
            p.status = ProfileStatus::Calibrated;
            p.gpc_ndiv = 160;
            store.profiles.insert(p.id.clone(), p);
        }
        b.maps.insert(
            param.into(),
            BdfClockMap::parse("0000:03:00.0=160,0000:04:00.0=160"),
        );
        b.watching = true;
        assert!(check_watch_scope(&b, &store, &b.gpus, Some(live)).is_err());
        check_watch_scope(&b, &store, &b.gpus, None).unwrap();
        assert!(!arm_rail_watch(&mut store, &path, &b.gpus, None, true).unwrap());
        let mut queue = VecDeque::new();
        let mut sync = refresh_watch_scope(&mut b, &mut store, &path, &mut queue, None).unwrap();
        assert!(!sync && b.write_counts.is_empty());
        for addr in [live, slot] {
            b.kmsg
                .push(rail_event(addr, FaultKind::SmFault { xid: 13 }));
            drain_and_stamp_faults(&mut b, &store, &mut queue, None, ClockMode::Sxm2Rail);
            process_watch_retries(&mut b, &mut store, &path, &mut queue, &mut sync, None).unwrap();
            assert!(queue.is_empty() && !sync);
            assert_eq!(b.maps[param].exact_value(addr), Some(152));
            if addr == live {
                assert_eq!(b.maps[param].exact_value(slot), Some(160));
            }
            assert_eq!(
                ProfileStore::load(&path).unwrap().profiles[&old.id],
                deferred
            );
        }
        assert!(!can_defer_rail_p0(&b, &b.gpus, &deferred, &[]));
        let successor = b.gpus[1].clone();
        b.gpus.push(successor);
        assert!(check_watch_scope(&b, &store, &b.gpus, None).is_err());
        b.gpus.pop();
        b.gpus[1].dsn = None;
        b.gpus[1].id = format!("bdf:{slot}");
        assert!(check_watch_scope(&b, &store, &b.gpus, None).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn absent_rail_watch_releases_only_a_proven_empty_safe_slot() {
        let live = "0000:03:00.0";
        let old = "0000:04:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let path = std::env::temp_dir().join(format!("rail-absent-{}", sys::current_pid()));
        let mut b = MockBackend::with_v100(live, 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        b.gpus.extend(MockBackend::with_v100(old, 44, 74, 172).gpus);
        let mut store = ProfileStore::new();
        arm_rail_watch(&mut store, &path, &b.gpus, None, true).unwrap();
        let mut removed = b.gpus.pop().unwrap();
        let id = removed.id.clone();
        let sibling = store.profiles[&b.gpus[0].id].clone();
        let p = store.profiles.get_mut(&id).unwrap();
        p.status = ProfileStatus::Demoted;
        p.gpc_ndiv = 160;
        p.gpc_min_bad_ndiv = 164;
        p.hbm_ndiv = 74;
        p.hbm_min_bad_ndiv = 78;
        p.demotions = 2;
        store.save_atomic(&path).unwrap();
        let target = Some(id.as_str());
        let apply = |b: &mut MockBackend, closed: bool| {
            let mut store = ProfileStore::load(&path).unwrap();
            reconcile_and_apply_filtered(b, &mut store, Some(&path), target).unwrap();
            let disk = ProfileStore::load(&path).unwrap();
            let p = &disk.profiles[&id];
            assert_eq!(p.rail_watch_open, !closed);
            assert_eq!(
                check_watch_scope(b, &disk, &b.gpus, Some(live)).is_ok(),
                closed
            );
            assert_eq!(
                (p.status, p.gpc_ndiv, p.gpc_min_bad_ndiv),
                (ProfileStatus::Failed, 0, 164)
            );
            assert_eq!((p.hbm_ndiv, p.hbm_min_bad_ndiv, p.demotions), (74, 78, 2));
            assert!(p.pending_sync_gpc);
            assert_eq!(p.pending_restore_gpc, Some(RestoreTarget::Set(0)));
            assert_eq!(disk.profiles[&sibling.id], sibling);
            assert!(b.write_counts.is_empty());
        };
        b.unbound.push(old.into());
        apply(&mut b, false);
        b.unbound.clear();
        b.gpus.extend(MockBackend::with_v100(old, 55, 74, 172).gpus);
        apply(&mut b, false);
        b.gpus.pop();
        b.fail_read_param = Some(param.into());
        apply(&mut b, false);
        b.fail_read_param = None;
        b.overrides
            .mapped_bdfs
            .insert(param.into(), BdfClockMap::parse("04:00.0=0"));
        apply(&mut b, false);
        b.overrides.mapped_bdfs.clear();
        for raw in ["bad", "0000:04:00.0=160", "0000:04:00.0=0,04:00.0=152"] {
            b.maps.insert(param.into(), BdfClockMap::parse(raw));
            apply(&mut b, false);
        }
        let other = BdfClockMap::parse("0000:03:00.0=160");
        b.maps.insert(param.into(), other.clone());
        apply(&mut b, true);
        assert_eq!(b.maps[param], other);
        let mut disk = ProfileStore::load(&path).unwrap();
        assert_eq!(disk.profiles[&id].rail_p0, RailP0::Deferred);
        assert!(!arm_rail_watch(&mut disk, &path, &b.gpus, None, false).unwrap());
        assert!(!disk.profiles[&id].rail_watch_open);
        let absent = &disk.profiles[&id];
        let mut invalid = absent.clone();
        invalid.id = format!("pci:{old}");
        assert!(!can_defer_rail_p0(&b, &b.gpus, &invalid, &[]));
        invalid = absent.clone();
        invalid.pending_retire_bdfs.push("0000:06:00.0".into());
        assert!(!can_defer_rail_p0(&b, &b.gpus, &invalid, &[]));
        let mut resetting = disk.clone();
        resetting.record_pending_reset(GpuFamily::Gv100, old, target);
        assert!(check_watch_scope(&b, &resetting, &b.gpus, Some(live)).is_err());
        b.unbound.push(old.into());
        assert!(check_watch_scope(&b, &disk, &b.gpus, Some(live)).is_err());
        assert!(check_watch_scope(&b, &disk, &b.gpus, None).is_err());
        b.unbound.clear();
        removed.bdf = "0000:05:00.0".into();
        b.gpus.push(removed);
        assert!(check_watch_scope(&b, &disk, &b.gpus, Some(live)).is_err());
        assert!(check_watch_scope(&b, &disk, &b.gpus, None).is_ok());
        let mut just_removed = disk.clone();
        just_removed.profiles.remove(&sibling.id);
        assert!(check_watch_scope(&b, &just_removed, &b.gpus, Some(old)).is_err());
        reconcile_and_apply_filtered(&mut b, &mut disk, Some(&path), target).unwrap();
        assert_eq!(b.maps[param].exact_value("0000:05:00.0"), Some(0));
        assert_eq!(b.maps[param].exact_value(live), Some(160));
        assert!(!ProfileStore::load(&path).unwrap().profiles[&id].pending_sync_gpc);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rail_reset_of_moved_card_clears_incompatible_live_slot_on_first_attempt() {
        let current = "0000:04:00.0";
        let old = "0000:03:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let mut b = MockBackend::with_v100(current, 44, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut p = GpuProfile::new_for_gpu(&b.gpus[0]);
        p.last_bdf = old.into();
        let mut store = ProfileStore::new();
        store.profiles.insert(p.id.clone(), p);
        b.maps.insert(
            param.into(),
            BdfClockMap::parse("0000:03:00.0=160,0000:04:00.0=190,0000:05:00.0=152"),
        );
        let path = std::env::temp_dir().join(format!("rail-moved-{}", sys::current_pid()));
        store.save_atomic(&path).unwrap();
        check_rail_takeover(&b, Some(current), &store).unwrap();
        assert_eq!(
            reset_profiles(&mut b, &mut store, Some(&path), Some(current)).unwrap(),
            1
        );
        assert!(ProfileStore::load(&path)
            .unwrap()
            .pending_reset_bdfs
            .is_empty());
        assert_eq!(b.maps[param], BdfClockMap::parse("0000:05:00.0=152"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rail_takeover_refuses_an_incompatible_sibling_without_modifying_it() {
        let mut b = MockBackend::with_v100("0000:03:00.0", 33, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let param = "v100_p0_gpc_ndiv_map";
        b.maps.insert(
            param.into(),
            BdfClockMap::parse("0000:03:00.0=172,0000:04:00.0=190"),
        );
        let store = ProfileStore::new();
        assert!(check_rail_takeover(&b, None, &store).is_err());
        assert!(check_rail_takeover(&b, Some("0000:03:00.0"), &store).is_err());
        assert_eq!(b.maps[param].exact_value("0000:04:00.0"), Some(190));
        assert!(b.write_counts.is_empty());
        b.gpus.push(
            MockBackend::with_v100("0000:04:00.0", 44, 74, 172)
                .gpus
                .remove(0),
        );
        let reset = Some("0000:04:00.0");
        check_rail_takeover(&b, reset, &store).unwrap();
        reset_profiles(&mut b, &mut ProfileStore::new(), None, reset).unwrap();
        assert_eq!(b.maps[param].exact_value("0000:04:00.0"), None);
        assert_eq!(b.maps[param].exact_value("0000:03:00.0"), Some(172));
    }

    #[test]
    fn rail_offline_reset_requires_saved_ownership_and_empty_slot() {
        let bdf = "0000:04:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let mut b = MockBackend::with_v100(bdf, 44, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let id = b.gpus[0].id.clone();
        let path = std::env::temp_dir().join(format!("rail-offline-{}", sys::current_pid()));
        let mut store = ProfileStore::new();
        b.maps.insert(
            param.into(),
            BdfClockMap::parse("0000:03:00.0=160,0000:04:00.0=190"),
        );
        b.fail_next_write = Some((param.into(), true));
        assert!(reset_profiles(&mut b, &mut store, Some(&path), Some(&id)).is_err());
        let mut saved = ProfileStore::load(&path).unwrap();
        b.gpus[0] = MockBackend::with_v100(bdf, 45, 74, 172).gpus.remove(0);
        assert!(check_rail_takeover(&b, Some(&id), &saved).is_err());
        b.gpus.clear();
        assert!(check_rail_takeover(&b, Some(&id), &ProfileStore::new()).is_err());
        b.unbound.push(bdf.into());
        assert!(check_rail_takeover(&b, Some(&id), &saved).is_err());
        assert!(reset_profiles(&mut b, &mut saved, Some(&path), Some(&id)).is_err());
        assert_eq!(b.maps[param].exact_value(bdf), Some(190));
        b.unbound.clear();
        check_rail_takeover(&b, Some(&id), &saved).unwrap();
        reset_profiles(&mut b, &mut saved, Some(&path), Some(&id)).unwrap();
        assert_eq!(b.maps[param], BdfClockMap::parse("0000:03:00.0=160"));
        assert!(ProfileStore::load(&path)
            .unwrap()
            .pending_reset_bdfs
            .is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn first_offline_reset_can_use_a_stable_profile_at_an_empty_slot() {
        let bdf = "0000:04:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        let mut b = MockBackend::with_v100(bdf, 44, 74, 172);
        b.mode = ClockMode::Sxm2Rail;
        let mut store = ProfileStore::new();
        let p = GpuProfile::new_for_gpu(&b.gpus.remove(0));
        let id = p.id.clone();
        store.profiles.insert(id.clone(), p);
        b.maps
            .insert(param.into(), BdfClockMap::parse("0000:04:00.0=190"));
        b.unbound.push(bdf.into());
        assert!(check_rail_takeover(&b, Some(&id), &store).is_err());
        b.unbound.clear();
        check_rail_takeover(&b, Some(&id), &store).unwrap();
        assert_eq!(
            reset_profiles(&mut b, &mut store, None, Some(&id)).unwrap(),
            1
        );
        assert!(b.maps[param].is_empty());
    }

    #[test]
    fn retry_after_sysfs_write_failure_syncs_without_double_demoting() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x8899, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), true));
        let mut retry_events = VecDeque::from([BoundFaultEvent {
            gpu: backend.gpus[0].clone(),
            observed_gpc: None,
            event: FaultEvent {
                bdf: Some("0000:81:00.0".into()),
                gpu_id: None,
                kmsg_ts_us: None,
                kind: FaultKind::HbmEccXid { xid: 63 },
            },
            observed_reset_gen: store.effective_reset_gen("dsn:0000000000008899"),
        }]);
        let mut needs_resync = false;

        // First call commits 82 -> 78 durably, fails sysfs write, and marks `needs_resync = true`
        // WITHOUT putting the FaultEvent back on `retry_events`.
        process_retry_events(
            &mut backend,
            &mut store,
            None,
            &mut retry_events,
            &mut needs_resync,
            None,
        );
        assert!(retry_events.is_empty());
        assert!(needs_resync);
        assert_eq!(
            store.profiles.get("dsn:0000000000008899").unwrap().hbm_ndiv,
            78
        );

        // Second call retries ONLY sysfs sync and leaves the GPU at 78 (not double-demoted to 74!).
        process_retry_events(
            &mut backend,
            &mut store,
            None,
            &mut retry_events,
            &mut needs_resync,
            None,
        );
        assert!(!needs_resync);
        let prof = store.profiles.get("dsn:0000000000008899").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.demotions, 1);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(78)
        );
    }

    #[test]
    fn durable_pending_retire_bdf_survives_failed_map_write_and_retries() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x9901, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // Card moves to 0000:b3:00.0, and the first map write fails.
        backend.gpus[0].bdf = "0000:b3:00.0".into();
        backend.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), true));
        assert!(reconcile_and_apply(&mut backend, &mut store, None).is_err());

        // `pending_retire_bdfs` MUST retain all unfinished old slots across repeated moves.
        assert_eq!(
            store
                .profiles
                .get("dsn:0000000000009901")
                .unwrap()
                .pending_retire_bdfs,
            vec!["0000:81:00.0".to_string()]
        );

        // Move a second time before the first retirement finishes: BOTH old slots must be retained!
        backend.gpus[0].bdf = "0000:c4:00.0".into();
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert!(store
            .profiles
            .get("dsn:0000000000009901")
            .unwrap()
            .pending_retire_bdfs
            .is_empty());
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:b3:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:c4:00.0")),
            Some(190)
        );
    }

    #[test]
    fn queued_fault_drained_before_probe_prevents_writing_blacklisted_candidate() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x9902, 82, 190);
        // Queue an attributed backoff 82 -> 78 before calibration starts.
        backend.kmsg.push(FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        });
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // Candidate 82 must have been skipped (blacklisted by the queued fault); 78 selected.
        let prof = store.profiles.get("dsn:0000000000009902").unwrap();
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert_eq!(prof.hbm_ndiv, 78);
    }

    #[test]
    fn respects_manual_modprobe_overrides_and_pmu_volt_cap() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7777_8888_9999, 82, 190);
        backend.pmu_volt = false;
        backend.overrides.global_params.push("v100_hbm_ndiv".into());
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        assert!(!backend.maps.contains_key("v100_hbm_ndiv_map"));
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(172)
        );
    }

    #[test]
    fn confirmed_write_rejection_clears_crash_breadcrumb() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7777, 82, 190);
        let mut store = ProfileStore::new();
        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), true));

        assert!(calibrate_gpus(&mut backend, &mut store, None, None, false).is_err());
        let prof = store.profiles.get("dsn:0000000000007777").unwrap();
        assert_eq!(prof.testing_domain, ClockDomain::None);
        assert_eq!(prof.testing_ndiv, 0);
        assert_eq!(prof.hbm_min_bad_ndiv, 0);
    }

    #[test]
    fn uncertain_write_failure_retains_crash_breadcrumb() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7778, 82, 190);
        let mut store = ProfileStore::new();
        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), false));

        assert!(calibrate_gpus(&mut backend, &mut store, None, None, false).is_err());
        let prof = store.profiles.get("dsn:0000000000007778").unwrap();
        assert_eq!(prof.testing_domain, ClockDomain::Hbm);
        assert_eq!(prof.testing_ndiv, 82);
    }

    #[test]
    fn crash_recovery_pending_sync_without_map_entry_applies_target_without_blacklisting() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7779, 82, 190);
        // Simulate process death after saving NDIV 82 breadcrumb and BEFORE writing sysfs map:
        // live sysfs map has no entry for 0000:81:00.0, and hwmon reports stock 877 MHz.
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(877),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );
        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.status = ProfileStatus::Probing;
        prof.testing_domain = ClockDomain::Hbm;
        prof.testing_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);

        let rep = reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(rep.reconciled_crashes, 1);
        let prof = store.profiles.get("dsn:0000000000007779").unwrap();
        // Must apply 78 (NOT falsely treat stock 877 MHz as backoff from 78 and blacklist 78!).
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert!(!prof.pending_sync_hbm);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(78)
        );
    }

    #[test]
    fn gpc_restore_fallback_applies_disabled_pmu_cap_and_preserves_enabled_pmu() {
        // Case 1: PMU voltage disabled -> fallback from blacklisted Set(190) must cap 184 -> 172.
        let mut backend_off = MockBackend::with_v100("0000:81:00.0", 0x777a, 82, 190);
        backend_off.pmu_volt = false;
        let mut store_off = ProfileStore::new();
        let mut prof_off = GpuProfile::new_for_gpu(&backend_off.gpus[0]);
        prof_off.gpc_ndiv = 184;
        prof_off.gpc_min_bad_ndiv = 190;
        prof_off.pending_restore_gpc = Some(RestoreTarget::Set(190));
        store_off.profiles.insert(prof_off.id.clone(), prof_off);

        reconcile_and_apply(&mut backend_off, &mut store_off, None).unwrap();
        assert_eq!(
            backend_off
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(172)
        );
        assert_eq!(
            store_off
                .profiles
                .get("dsn:000000000000777a")
                .unwrap()
                .pending_restore_gpc,
            None
        );

        // Case 2: PMU voltage enabled -> fallback preserves uncapped 184.
        let mut backend_on = MockBackend::with_v100("0000:81:00.0", 0x777b, 82, 190);
        backend_on.pmu_volt = true;
        let mut store_on = ProfileStore::new();
        let mut prof_on = GpuProfile::new_for_gpu(&backend_on.gpus[0]);
        prof_on.gpc_ndiv = 184;
        prof_on.gpc_min_bad_ndiv = 190;
        prof_on.pending_restore_gpc = Some(RestoreTarget::Set(190));
        store_on.profiles.insert(prof_on.id.clone(), prof_on);

        reconcile_and_apply(&mut backend_on, &mut store_on, None).unwrap();
        assert_eq!(
            backend_on
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(184)
        );
    }

    #[test]
    fn reset_normalizes_historical_bdfs_before_successor_occupancy_check() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xaaaa, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:000000000000bbbb".into(),
            dsn: Some(0xbbbb),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 78).unwrap();
        hbm_map.set_exact("0000:82:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.hbm_ndiv = 78;
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.hbm_ndiv = 82;
        // Noncanonical historical BDFs pointing at GPU A's current slot `0000:81:00.0`.
        prof_b.last_bdf = "0000:81:0.0".into();
        prof_b.pending_retire_bdfs = vec!["0000:81:0.0".into()];
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);

        let cleared = reset_profiles(&mut backend, &mut store, None, Some("0000:82:00.0")).unwrap();
        assert_eq!(cleared, 1);
        assert!(store.profiles.contains_key("dsn:000000000000aaaa"));
        assert!(!store.profiles.contains_key("dsn:000000000000bbbb"));
        // GPU A's override at 0000:81:00.0 MUST remain untouched; GPU B's at 0000:82:00.0 cleared.
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(78)
        );
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:82:00.0")),
            None
        );
    }

    #[test]
    fn reset_commits_durable_intent_before_sysfs_and_recovers_after_failed_cleanup() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_reset_durable_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xcccc, 82, 190);
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.status = ProfileStatus::Calibrated;
        prof.hbm_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);
        store.save_atomic(&state_path).unwrap();

        // Fail the sysfs write during reset: profile deletion + durable reset intent MUST already
        // be persisted on disk so the watcher cannot replay the old profile.
        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), false));
        assert!(reset_profiles(
            &mut backend,
            &mut store,
            Some(&state_path),
            Some("0000:81:00.0"),
        )
        .is_err());

        let reloaded = ProfileStore::load(&state_path).unwrap();
        assert!(reloaded.profiles.is_empty());
        assert_eq!(
            reloaded.pending_reset_bdfs,
            vec![PendingReset {
                family: GpuFamily::Gv100,
                bdf: "0000:81:00.0".to_string(),
                gpu_ids: vec!["dsn:000000000000cccc".to_string()],
            }]
        );

        // Next reconcile/apply cycle completes live cleanup and clears durable reset intent.
        let mut store2 = reloaded;
        reconcile_and_apply(&mut backend, &mut store2, Some(&state_path)).unwrap();
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            None
        );
        let after = ProfileStore::load(&state_path).unwrap();
        let prof_after = after.profiles.get("dsn:000000000000cccc").unwrap();
        assert_eq!(prof_after.status, ProfileStatus::Unprofiled);
        assert_eq!(prof_after.hbm_ndiv, 0);
        assert!(after.pending_reset_bdfs.is_empty());

        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn filtered_cleanup_preserves_successors_persisted_rail_zero() {
        let slot = "0000:81:00.0";
        let param = "v100_p0_gpc_ndiv_map";
        for reset in [false, true] {
            let mut b = MockBackend::with_v100("0000:82:00.0", 1, 82, 172);
            b.mode = ClockMode::Sxm2Rail;
            b.gpus.extend(MockBackend::with_v100(slot, 2, 82, 172).gpus);
            let mut a = GpuProfile::new_for_gpu(&b.gpus[0]);
            let id = a.id.clone();
            a.pending_retire_bdfs.push(slot.into());
            let mut successor = GpuProfile::new_for_gpu(&b.gpus[1]);
            successor.status = ProfileStatus::Failed;
            successor.gpc_min_bad_ndiv = 74;
            let mut store = ProfileStore::new();
            store.profiles.insert(id.clone(), a);
            store.profiles.insert(successor.id.clone(), successor);
            store.record_pending_reset(GpuFamily::Gv100, slot, Some(&id));
            b.maps
                .entry(param.into())
                .or_default()
                .set_exact(slot, 0)
                .unwrap();
            if reset {
                reset_profiles(&mut b, &mut store, None, Some(&id)).unwrap();
            } else {
                reconcile_and_apply_filtered(&mut b, &mut store, None, Some(&id)).unwrap();
                assert!(store.profiles[&id].pending_retire_bdfs.is_empty());
            }
            assert_eq!(b.maps[param].exact_value(slot), Some(0));
        }
    }

    #[test]
    fn filtered_watch_keeps_slot_retirement_pending_until_successor_replaces_stale_entry() {
        // V100 A moved from 0000:81:00.0 -> 0000:82:00.0; V100 B now sits at 0000:81:00.0 with
        // saved GPC ceiling 172, while A's stale 190 entry is still live at 0000:81:00.0.
        let mut backend = MockBackend::with_v100("0000:82:00.0", 0x1001, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:81:00.0".into(),
            id: "dsn:0000000000001002".into(),
            dsn: Some(0x1002),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        let mut gpc_map = BdfClockMap::default();
        gpc_map.set_exact("0000:81:00.0", 190).unwrap();
        backend.maps.insert("v100_p0_gpc_ndiv_map".into(), gpc_map);

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.gpc_ndiv = 190;
        prof_a.pending_retire_bdfs = vec!["0000:81:00.0".into()];
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.gpc_ndiv = 172;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);

        // Filtered apply targeting ONLY A must NOT clear A's retirement marker while 190 remains
        // live at B's slot (since B was filtered out and did not deliver 172).
        reconcile_and_apply_filtered(&mut backend, &mut store, None, Some("dsn:0000000000001001"))
            .unwrap();
        assert_eq!(
            store
                .profiles
                .get("dsn:0000000000001001")
                .unwrap()
                .pending_retire_bdfs,
            vec!["0000:81:00.0".to_string()]
        );

        // Unfiltered apply delivers B's 172 and clears A's retirement marker.
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert!(store
            .profiles
            .get("dsn:0000000000001001")
            .unwrap()
            .pending_retire_bdfs
            .is_empty());
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(172)
        );
    }

    #[test]
    fn allowed_pending_gpc_restore_applies_disabled_pmu_cap_and_preserves_zero() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1003, 82, 190);
        backend.pmu_volt = false;
        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        // Allowed (not blacklisted) Set(184) persisted while PMU volt was enabled; now PMU is off.
        prof.pending_restore_gpc = Some(RestoreTarget::Set(184));
        store.profiles.insert(prof.id.clone(), prof);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(172)
        );

        // Explicit Set(0) stays distinct from Remove and is preserved verbatim.
        store
            .profiles
            .get_mut("dsn:0000000000001003")
            .unwrap()
            .pending_restore_gpc = Some(RestoreTarget::Set(0));
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(0)
        );
    }

    #[test]
    fn deferred_hbm_backoff_recheck_preserves_original_selector_order_and_wildcard_precedence() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1004, 82, 190);
        // Live map has exact 78 followed by domainless wildcard 82 (so effective request is 82).
        let orig_map = BdfClockMap::parse("0000:81:00.0=78,81:00.0=82");
        backend
            .maps
            .insert("v100_hbm_ndiv_map".into(), orig_map.clone());
        // First read sees 1053 MHz (NDIV 78 -> genuine backoff from effective 82 -> 78),
        // recheck sees 999 MHz (NDIV 74 -> defer!).
        let sample = |mhz| HwmonSample {
            mem_clock_mhz: Some(mhz),
            gpc_clock_mhz: Some(1290),
            gpu_util_pct: Some(0),
            mem_util_pct: Some(0),
            temp_c: Some(40),
            power_mw: Some(50_000),
        };
        backend.hwmon_seq.borrow_mut().insert(
            "0000:81:00.0".into(),
            VecDeque::from([sample(1053), sample(999)]),
        );

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.hbm_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        // Map must NOT be rewritten or reordered; effective value remains 82 and sync stays pending.
        assert_eq!(
            backend
                .write_counts
                .get("v100_hbm_ndiv_map")
                .copied()
                .unwrap_or(0),
            0
        );
        assert_eq!(backend.maps.get("v100_hbm_ndiv_map"), Some(&orig_map));
        assert_eq!(orig_map.effective_value("0000:81:00.0"), Some(82));
        assert!(
            store
                .profiles
                .get("dsn:0000000000001004")
                .unwrap()
                .pending_sync_hbm
        );
    }

    #[test]
    fn hidden_exact_hbm_entry_does_not_trigger_false_backoff_when_effective_entry_matches_live() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1010, 82, 190);
        // Kernel selects the LAST matching entry (81:00.0=78); live 1053 MHz matches 78.
        let orig_map = BdfClockMap::parse("0000:81:00.0=82,81:00.0=78");
        backend.maps.insert("v100_hbm_ndiv_map".into(), orig_map);
        backend.hwmon_seq.borrow_mut().insert(
            "0000:81:00.0".into(),
            VecDeque::from([HwmonSample {
                mem_clock_mhz: Some(1053),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            }]),
        );

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.hbm_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p = store.profiles.get("dsn:0000000000001010").unwrap();
        assert_eq!(p.hbm_ndiv, 82, "82 must not be falsely demoted");
        assert_eq!(p.hbm_min_bad_ndiv, 0, "82 must not be falsely blacklisted");
    }

    #[test]
    fn deferred_successor_hbm_write_keeps_retirement_and_reset_intents_pending() {
        // GPU B sits at A's former slot (0000:81:00.0) where stale map entry 82 still lives.
        // B has saved hbm_ndiv=78 + pending_sync_hbm=true, reads 999 MHz (74), then rechecks at
        // 945 MHz (70) -> defers its HBM write! Stale 82 remains, so BOTH pending_retire_bdfs AND
        // pending_reset_bdfs MUST remain pending.
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1011, 82, 190);
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);
        let sample = |mhz| HwmonSample {
            mem_clock_mhz: Some(mhz),
            gpc_clock_mhz: Some(1290),
            gpu_util_pct: Some(0),
            mem_util_pct: Some(0),
            temp_c: Some(40),
            power_mw: Some(50_000),
        };
        backend.hwmon_seq.borrow_mut().insert(
            "0000:81:00.0".into(),
            VecDeque::from([sample(999), sample(945)]),
        );

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001012".into(),
            dsn: Some(0x1012),
            uuid: None,
            minor: None,
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        prof_a.pending_retire_bdfs = vec!["0000:81:00.0".into()];
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_b.hbm_ndiv = 78;
        prof_b.pending_sync_hbm = true;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);
        store.record_pending_reset(GpuFamily::Gv100, "0000:81:00.0", None);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            Some(82)
        );
        assert_eq!(
            store
                .profiles
                .get("dsn:0000000000001012")
                .unwrap()
                .pending_retire_bdfs,
            vec!["0000:81:00.0".to_string()]
        );
        assert_eq!(store.pending_reset_bdfs.len(), 1);
    }

    #[test]
    fn shared_hbm_identical_forced_write_is_suppressed_when_another_gpu_defers() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1013, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001014".into(),
            dsn: Some(0x1014),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        hbm_map.set_exact("0000:82:00.0", 78).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);

        let sample = |mhz| HwmonSample {
            mem_clock_mhz: Some(mhz),
            gpc_clock_mhz: Some(1290),
            gpu_util_pct: Some(0),
            mem_util_pct: Some(0),
            temp_c: Some(40),
            power_mw: Some(50_000),
        };
        // A backs off 82 -> 78 (1053 MHz), then rechecks at 999 MHz (74) -> defers!
        backend.hwmon_seq.borrow_mut().insert(
            "0000:81:00.0".into(),
            VecDeque::from([sample(1053), sample(999)]),
        );
        // B is healthy at 1053 MHz (78) with pending_sync_hbm -> would force an identical write.
        backend
            .hwmon_seq
            .borrow_mut()
            .insert("0000:82:00.0".into(), VecDeque::from([sample(1053)]));

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.hbm_ndiv = 82;
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.hbm_ndiv = 78;
        prof_b.pending_sync_hbm = true;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(
            backend
                .write_counts
                .get("v100_hbm_ndiv_map")
                .copied()
                .unwrap_or(0),
            0,
            "identical shared HBM write must be suppressed when A defers"
        );
        assert!(
            store
                .profiles
                .get("dsn:0000000000001013")
                .unwrap()
                .pending_sync_hbm
        );
        assert!(
            store
                .profiles
                .get("dsn:0000000000001014")
                .unwrap()
                .pending_sync_hbm,
            "B's pending_sync_hbm must be retained when its forced identical write is suppressed"
        );
    }

    #[test]
    fn second_reset_retries_pending_durable_cleanup_even_when_slot_is_empty() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_reset_retry_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1005, 82, 190);
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.hbm_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);
        store.save_atomic(&state_path).unwrap();

        // First reset deletes profile & saves pending_reset_bdfs, then fails sysfs clear.
        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), false));
        assert!(reset_profiles(
            &mut backend,
            &mut store,
            Some(&state_path),
            Some("0000:81:00.0"),
        )
        .is_err());

        // Card is now offline/empty slot; second reset by hardware ID MUST still retry pending cleanup!
        backend.gpus.clear();
        let mut store2 = ProfileStore::load(&state_path).unwrap();
        let cleared2 = reset_profiles(
            &mut backend,
            &mut store2,
            Some(&state_path),
            Some("dsn:0000000000001005"),
        )
        .unwrap();
        assert_eq!(cleared2, 0);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            None
        );
        let final_store = ProfileStore::load(&state_path).unwrap();
        assert!(final_store.pending_reset_bdfs.is_empty());
        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn filtered_single_gpu_recovery_does_not_force_rewrite_identical_shared_hbm_map() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1006, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001007".into(),
            dsn: Some(0x1007),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        // Shared HBM map ALREADY has 0000:81:00.0=78 and unselected 0000:82:00.0=82.
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 78).unwrap();
        hbm_map.set_exact("0000:82:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.hbm_ndiv = 78;
        prof_a.pending_sync_hbm = true;
        store.profiles.insert(prof_a.id.clone(), prof_a);

        // Filtered apply for GPU A sees map is unchanged and shared with unselected GPU B ->
        // must NOT force-write the identical shared HBM map!
        reconcile_and_apply_filtered(&mut backend, &mut store, None, Some("0000:81:00.0")).unwrap();
        assert_eq!(
            backend
                .write_counts
                .get("v100_hbm_ndiv_map")
                .copied()
                .unwrap_or(0),
            0
        );
        assert!(
            !store
                .profiles
                .get("dsn:0000000000001006")
                .unwrap()
                .pending_sync_hbm
        );
    }

    #[test]
    fn deferred_pre_reset_fault_is_discarded_after_reset_advances_reset_gen() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_pre_reset_fault_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1008, 82, 190);
        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.status = ProfileStatus::Calibrated;
        prof.hbm_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);
        store.save_atomic(&state_path).unwrap();

        // Simulate a deferred pre-commit fault captured via `drain_and_stamp_faults` at `gen == 0`.
        backend.kmsg.push(FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: Some(500_000),
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        });
        let mut retry_events = VecDeque::new();
        drain_and_stamp_faults(
            &mut backend,
            &store,
            &mut retry_events,
            None,
            ClockMode::Standard,
        );
        assert_eq!(retry_events.len(), 1);
        assert_eq!(retry_events[0].observed_reset_gen, 0);
        let mut needs_resync = false;

        // Operator runs `reset` in the interval before retry executes.
        reset_profiles(
            &mut backend,
            &mut store,
            Some(&state_path),
            Some("0000:81:00.0"),
        )
        .unwrap();
        let mut reloaded = ProfileStore::load(&state_path).unwrap();
        assert!(reloaded.effective_reset_gen("dsn:0000000000001008") > 0);
        assert!(reloaded.profiles.is_empty());

        // Watcher retry MUST discard the pre-reset fault instead of recreating a demoted profile!
        process_retry_events(
            &mut backend,
            &mut reloaded,
            Some(&state_path),
            &mut retry_events,
            &mut needs_resync,
            None,
        );
        assert!(retry_events.is_empty());
        assert!(!needs_resync);
        assert!(reloaded.profiles.is_empty());
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            None
        );

        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn per_gpu_reset_gen_isolates_sibling_gpus_and_survives_recalibration() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_per_gpu_reset_gen_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1020, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001021".into(),
            dsn: Some(0x1021),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.status = ProfileStatus::Calibrated;
        prof_a.hbm_ndiv = 82;
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.status = ProfileStatus::Calibrated;
        prof_b.hbm_ndiv = 82;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);
        store.save_atomic(&state_path).unwrap();

        // Drain a batch containing faults for BOTH GPU A and GPU B at generation 0.
        backend.kmsg.push(FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: Some(500_000),
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        });
        backend.kmsg.push(FaultEvent {
            bdf: Some("0000:82:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: Some(500_000),
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        });
        let mut retry_events = VecDeque::new();
        drain_and_stamp_faults(
            &mut backend,
            &store,
            &mut retry_events,
            None,
            ClockMode::Standard,
        );
        assert_eq!(retry_events.len(), 2);

        // Reset ONLY GPU B, then immediately recreate B's calibrated profile (simulating
        // scheduled calibration running before retry processing).
        reset_profiles(
            &mut backend,
            &mut store,
            Some(&state_path),
            Some("dsn:0000000000001021"),
        )
        .unwrap();
        let mut reloaded = ProfileStore::load(&state_path).unwrap();
        let mut rebuilt_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        rebuilt_b.status = ProfileStatus::Calibrated;
        rebuilt_b.hbm_ndiv = 82;
        reloaded.profiles.insert(rebuilt_b.id.clone(), rebuilt_b);
        reloaded.save_atomic(&state_path).unwrap();

        let mut needs_resync = false;
        process_retry_events(
            &mut backend,
            &mut reloaded,
            Some(&state_path),
            &mut retry_events,
            &mut needs_resync,
            None,
        );
        // GPU A was NOT reset -> its fault MUST still apply (82 -> 78).
        assert_eq!(
            reloaded.profiles["dsn:0000000000001020"].hbm_ndiv, 78,
            "resetting GPU B must not discard GPU A's deferred fault"
        );
        // GPU B WAS reset -> its pre-reset fault MUST be discarded even though B was recalibrated!
        assert_eq!(
            reloaded.profiles["dsn:0000000000001021"].hbm_ndiv, 82,
            "pre-reset fault for GPU B must not demote B's freshly recalibrated profile"
        );

        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn crash_recovery_step_down_applies_78_without_blacklisting_over_stock_clock() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1030, 78, 190);
        // Live sysfs still holds 82 from the interrupted probe, while hardware is still at stock 877 MHz.
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(877),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.status = ProfileStatus::Probing;
        prof.testing_domain = ClockDomain::Hbm;
        prof.testing_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p = store.profiles.get("dsn:0000000000001030").unwrap();
        assert_eq!(p.hbm_min_bad_ndiv, 82, "only crashed 82 may be blacklisted");
        assert_eq!(p.hbm_ndiv, 78, "78 must be applied, not falsely demoted");
        assert_eq!(p.pending_restore_hbm, None);
        assert!(
            p.pending_confirm_hbm,
            "78 must remain pending confirmation until live hardware reaches 1053 MHz"
        );
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(78)
        );

        // A second apply BEFORE the driver's quiescent tick still sees stock 877 MHz ->
        // MUST NOT blacklist 78 or demote to 65!
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p2 = store.profiles.get("dsn:0000000000001030").unwrap();
        assert_eq!(p2.hbm_min_bad_ndiv, 82);
        assert_eq!(p2.hbm_ndiv, 78);
        assert!(p2.pending_confirm_hbm);

        // Once hardware actually reaches 1053 MHz (NDIV 78), confirmation clears.
        backend.hwmon.get_mut("0000:81:00.0").unwrap().mem_clock_mhz = Some(1053);
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p3 = store.profiles.get("dsn:0000000000001030").unwrap();
        assert!(!p3.pending_confirm_hbm);
        assert_eq!(p3.hbm_ndiv, 78);
    }

    #[test]
    fn unpadded_dsn_selector_clears_profile_and_missing_boot_id_preserves_other_boundaries() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_unpadded_dsn_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1050, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001051".into(),
            dsn: Some(0x1051),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        hbm_map.set_exact("0000:82:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.hbm_ndiv = 82;
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.hbm_ndiv = 82;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);
        store.save_atomic(&state_path).unwrap();

        // Reset GPU B with a known boot ID first -> records B's kmsg timestamp boundary.
        backend.kmsg_clock_us = Some(3_000_000);
        assert_eq!(
            reset_profiles(
                &mut backend,
                &mut store,
                Some(&state_path),
                Some("dsn:1051"),
            )
            .unwrap(),
            1,
            "unpadded dsn:1051 must clear the padded dsn:0000000000001051 profile"
        );
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:82:00.0")),
            None
        );

        // Now simulate missing boot_id during targeted reset of GPU A (`dsn:1050`):
        // MUST clear A's profile & advance A's reset_gen WITHOUT erasing B's timestamp boundary!
        backend.boot_id = None;
        let mut store2 = ProfileStore::load(&state_path).unwrap();
        assert_eq!(
            reset_profiles(
                &mut backend,
                &mut store2,
                Some(&state_path),
                Some("dsn:1050"),
            )
            .unwrap(),
            1
        );
        let reloaded = ProfileStore::load(&state_path).unwrap();
        assert!(reloaded.profiles.is_empty());
        assert_eq!(
            reloaded.effective_reset_ts_us("dsn:0000000000001051", Some("mock-boot-1")),
            Some(3_000_000),
            "missing boot_id on GPU A reset must not erase GPU B's kmsg boundary"
        );
        assert_eq!(
            reloaded.effective_reset_ts_us("dsn:0000000000001050", None),
            None,
            "timestamp boundary must never match when boot_id is None"
        );

        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn shared_hbm_deferral_does_not_rewrite_map_on_noop_selector_order() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1031, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001032".into(),
            dsn: Some(0x1032),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        // B already has exact=78 followed by wildcard=78 (effective 78); staging B=78 must be a no-op!
        let orig_map = BdfClockMap::parse("0000:81:00.0=82,0000:82:00.0=78,82:00.0=78");
        backend
            .maps
            .insert("v100_hbm_ndiv_map".into(), orig_map.clone());
        let sample = |mhz| HwmonSample {
            mem_clock_mhz: Some(mhz),
            gpc_clock_mhz: Some(1290),
            gpu_util_pct: Some(0),
            mem_util_pct: Some(0),
            temp_c: Some(40),
            power_mw: Some(50_000),
        };
        backend.hwmon_seq.borrow_mut().insert(
            "0000:81:00.0".into(),
            VecDeque::from([sample(1053), sample(999)]),
        );
        backend
            .hwmon_seq
            .borrow_mut()
            .insert("0000:82:00.0".into(), VecDeque::from([sample(1053)]));

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.hbm_ndiv = 82;
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.hbm_ndiv = 78;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(
            backend
                .write_counts
                .get("v100_hbm_ndiv_map")
                .copied()
                .unwrap_or(0),
            0,
            "no-op selector reorder for B must not trigger a shared HBM write while A defers"
        );
        assert_eq!(backend.maps.get("v100_hbm_ndiv_map"), Some(&orig_map));
    }

    #[test]
    fn unfiltered_reset_advances_global_gen_even_when_empty_and_rejects_unread_pre_reset_kmsg() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_kmsg_boundary_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1033, 82, 190);
        backend.gpus.clear();
        backend.kmsg_clock_us = Some(2_000_000);
        let mut store = ProfileStore::new();
        store.save_atomic(&state_path).unwrap();

        // Unfiltered reset with NO profiles, NO discovered GPUs, NO pending intents MUST still
        // advance `global_reset_gen` and persist the kmsg timestamp boundary.
        let cleared = reset_profiles(&mut backend, &mut store, Some(&state_path), None).unwrap();
        assert_eq!(cleared, 0);
        let mut reloaded = ProfileStore::load(&state_path).unwrap();
        assert!(reloaded.global_reset_gen > 0);
        assert_eq!(
            reloaded.effective_reset_ts_us("dsn:0000000000001033", Some("mock-boot-1")),
            Some(2_000_000)
        );

        // GPU returns online; an UNREAD pre-reset kmsg fault (ts=1_500_000 <= 2_000_000) must be
        // rejected by BOTH watcher drain AND pre-probe flush, while a post-reset fault (2_500_000)
        // must still be accepted.
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:81:00.0".into(),
            id: "dsn:0000000000001033".into(),
            dsn: Some(0x1033),
            uuid: None,
            minor: Some(0),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        let stale_ev = FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: Some(1_500_000),
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        backend.kmsg.push(stale_ev.clone());
        let mut retry_events = VecDeque::new();
        drain_and_stamp_faults(
            &mut backend,
            &reloaded,
            &mut retry_events,
            None,
            ClockMode::Standard,
        );
        assert!(
            retry_events.is_empty(),
            "unread pre-reset kmsg fault must be dropped at drain"
        );

        // Pre-probe flush must also reject the unread pre-reset kmsg fault.
        backend.kmsg.push(stale_ev);
        flush_kmsg_before_probe(&mut backend, &mut reloaded, Some(&state_path), None).unwrap();
        assert!(reloaded.profiles.is_empty());

        // Post-reset fault (ts=2_500_000 > 2_000_000) MUST still be processed.
        let fresh_ev = FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kmsg_ts_us: Some(2_500_000),
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        assert!(handle_fault_event(
            &mut backend,
            &mut reloaded,
            Some(&state_path),
            &fresh_ev,
            None
        )
        .unwrap());
        assert_eq!(reloaded.profiles["dsn:0000000000001033"].hbm_ndiv, 78);

        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn shared_slot_resets_retain_both_hardware_ids_and_reject_malformed_selector() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_shared_slot_reset_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1040, 82, 190);
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.hbm_ndiv = 82;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.save_atomic(&state_path).unwrap();

        // Reset A fails sysfs write -> saves pending reset with A's ID.
        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), false));
        assert!(reset_profiles(
            &mut backend,
            &mut store,
            Some(&state_path),
            Some("dsn:0000000000001040"),
        )
        .is_err());

        // B moves into the same slot 0000:81:00.0; reset B also fails sysfs write -> BOTH A and B
        // hardware IDs MUST remain attached to the slot's PendingReset.
        backend.gpus[0].id = "dsn:0000000000001041".into();
        backend.gpus[0].dsn = Some(0x1041);
        let mut store_b = ProfileStore::load(&state_path).unwrap();
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_b.hbm_ndiv = 78;
        store_b.profiles.insert(prof_b.id.clone(), prof_b);
        store_b.save_atomic(&state_path).unwrap();

        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), false));
        assert!(reset_profiles(
            &mut backend,
            &mut store_b,
            Some(&state_path),
            Some("dsn:0000000000001041"),
        )
        .is_err());

        // Malformed selector with comma MUST NOT corrupt `profiles.conf`.
        let mut store_mal = ProfileStore::load(&state_path).unwrap();
        assert_eq!(
            reset_profiles(
                &mut backend,
                &mut store_mal,
                Some(&state_path),
                Some("dsn:1234,5678"),
            )
            .unwrap(),
            0
        );
        let mut store_retry = ProfileStore::load(&state_path).unwrap();
        assert_eq!(store_retry.pending_reset_bdfs.len(), 1);
        assert_eq!(
            store_retry.pending_reset_bdfs[0].gpu_ids,
            vec![
                "dsn:0000000000001040".to_string(),
                "dsn:0000000000001041".to_string(),
            ]
        );

        // B goes offline; retrying reset by B's hardware ID MUST match and clear the map entry.
        backend.gpus.clear();
        assert_eq!(
            reset_profiles(
                &mut backend,
                &mut store_retry,
                Some(&state_path),
                Some("dsn:0000000000001041"),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.exact_value("0000:81:00.0")),
            None
        );
        let final_store = ProfileStore::load(&state_path).unwrap();
        assert!(final_store.pending_reset_bdfs.is_empty());

        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn pending_confirm_hbm_requires_two_sided_match_and_detects_stopped_backoff() {
        // 1. Two-sided confirmation: hardware still at old NDIV 82 (1107 MHz) after crash recovery
        //    submitted NDIV 78 (1053 MHz) MUST NOT clear `pending_confirm_hbm`.
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1060, 82, 190);
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(1107),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.status = ProfileStatus::Probing;
        prof.testing_domain = ClockDomain::Hbm;
        prof.testing_ndiv = 82;
        store.profiles.insert(prof.id.clone(), prof);

        // Run 1: crash recovery submits 78 and stamps pre-apply baseline = 82.
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p1 = store.profiles.get("dsn:0000000000001060").unwrap();
        assert_eq!(p1.hbm_ndiv, 78);
        assert!(p1.pending_confirm_hbm);
        assert_eq!(p1.pending_confirm_hbm_baseline, 82);

        // Run 2: hardware is STILL at 1107 MHz (54 MHz above 1053 MHz) -> must stay pending!
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p2 = store.profiles.get("dsn:0000000000001060").unwrap();
        assert!(
            p2.pending_confirm_hbm,
            "1107 MHz must not clear pending_confirm_hbm for target 78 (1053 MHz)"
        );
        assert_eq!(p2.hbm_ndiv, 78);

        // Run 3: if 82 backed off to 74 (999 MHz) before 78 ran, baseline was >= target (82), so
        // re-baseline to 74 without blacklisting 78. Then if a DBE cancels queued 78 and drops
        // 74 -> stock 65 (877 MHz), 65 < 74 cannot be attributed to 78 -> re-baseline to 65
        // without blacklisting 78!
        backend.hwmon.get_mut("0000:81:00.0").unwrap().mem_clock_mhz = Some(999);
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p3a = store.profiles.get("dsn:0000000000001060").unwrap();
        assert!(p3a.pending_confirm_hbm);
        assert_eq!(p3a.hbm_min_bad_ndiv, 82);
        assert_eq!(p3a.hbm_ndiv, 78);
        assert_eq!(p3a.pending_confirm_hbm_baseline, 74);

        backend.hwmon.get_mut("0000:81:00.0").unwrap().mem_clock_mhz = Some(877);
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p3 = store.profiles.get("dsn:0000000000001060").unwrap();
        assert!(p3.pending_confirm_hbm);
        assert_eq!(p3.hbm_min_bad_ndiv, 82);
        assert_eq!(p3.hbm_ndiv, 78);
        assert_eq!(p3.pending_confirm_hbm_baseline, 65);

        // Run 4: now that baseline is 65 (< 78), observing 74 (999 MHz, 65 < 74 < 78) proves the
        // driver applied 78 and backed off to 74 while the tuner was stopped -> MUST end
        // confirmation protection and demote 78 -> 74.
        backend.hwmon.get_mut("0000:81:00.0").unwrap().mem_clock_mhz = Some(999);
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p4 = store.profiles.get("dsn:0000000000001060").unwrap();
        assert!(!p4.pending_confirm_hbm);
        assert_eq!(p4.hbm_min_bad_ndiv, 78);
        assert_eq!(p4.hbm_ndiv, 74);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(74)
        );
    }

    #[test]
    fn pending_confirm_hbm_isolates_cross_boot_baseline_suppressed_write_and_probe_pass() {
        // 1. Cross-boot interrupted apply: Boot A saved baseline 82; Boot B wrote 78 to the map
        //    while live clock is stock 65 (877 MHz) and crashed before saving Boot B's baseline.
        //    The next apply in Boot B MUST NOT compare stock 65 against Boot A's baseline 82!
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1061, 78, 190);
        backend.boot_id = Some("boot-b".into());
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 78).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(877),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.status = ProfileStatus::Demoted;
        prof.hbm_ndiv = 78;
        prof.hbm_min_bad_ndiv = 82;
        prof.stamp_pending_confirm_hbm(82, Some("boot-a".into()));
        store.profiles.insert(prof.id.clone(), prof);

        // Must establish Boot B's observed baseline (65) without demoting or blacklisting 78.
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p_b = store.profiles.get("dsn:0000000000001061").unwrap();
        assert!(p_b.pending_confirm_hbm);
        assert_eq!(p_b.hbm_ndiv, 78);
        assert_eq!(p_b.hbm_min_bad_ndiv, 82);
        assert_eq!(p_b.pending_confirm_hbm_baseline, 65);
        assert_eq!(p_b.pending_confirm_hbm_boot_id.as_deref(), Some("boot-b"));

        // Staying at stock 877 MHz later in Boot B (even after monotonic time advances, e.g. a
        // light job keeping quiescent apply queued) MUST keep confirmation pending without
        // blacklisting 78.
        backend.kmsg_clock_us = Some(60_000_000);
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let p_still = store.profiles.get("dsn:0000000000001061").unwrap();
        assert!(p_still.pending_confirm_hbm);
        assert_eq!(p_still.hbm_ndiv, 78);
        assert_eq!(p_still.hbm_min_bad_ndiv, 82);

        // 2. Filtered recovery that skips an identical shared-map write MUST NOT record a fresh
        //    submission baseline/boot_id when no sysfs write occurred.
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001062".into(),
            dsn: Some(0x1062),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        backend
            .maps
            .get_mut("v100_hbm_ndiv_map")
            .unwrap()
            .set_exact("0000:82:00.0", 82)
            .unwrap();
        let mut store_suppressed = ProfileStore::new();
        let mut prof_sup = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_sup.status = ProfileStatus::Probing;
        prof_sup.testing_domain = ClockDomain::Hbm;
        prof_sup.testing_ndiv = 82;
        store_suppressed
            .profiles
            .insert(prof_sup.id.clone(), prof_sup);
        let writes_before = *backend.write_counts.get("v100_hbm_ndiv_map").unwrap_or(&0);
        reconcile_and_apply_filtered(
            &mut backend,
            &mut store_suppressed,
            None,
            Some("0000:81:00.0"),
        )
        .unwrap();
        assert_eq!(
            *backend.write_counts.get("v100_hbm_ndiv_map").unwrap_or(&0),
            writes_before,
            "identical shared-map write must stay suppressed"
        );
        let p_sup = store_suppressed
            .profiles
            .get("dsn:0000000000001061")
            .unwrap();
        assert!(p_sup.pending_confirm_hbm);
        assert_eq!(p_sup.pending_confirm_hbm_baseline, 0);
        assert_eq!(p_sup.pending_confirm_hbm_boot_id, None);

        // 3. Passed HBM probe MUST clear `pending_confirm_hbm` and its baseline/boot metadata.
        backend.gpus.truncate(1);
        let mut store_cal = ProfileStore::new();
        let mut prof_cal = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_cal.status = ProfileStatus::Demoted;
        prof_cal.hbm_ndiv = 78;
        prof_cal.stamp_pending_confirm_hbm(65, Some("boot-b".into()));
        store_cal.profiles.insert(prof_cal.id.clone(), prof_cal);
        // Set hwmon to 1107 MHz so apply_saved_profiles inside calibrate_gpus does not clear it
        // first; the passed HBM probe itself must clear `pending_confirm_hbm`.
        backend.hwmon.get_mut("0000:81:00.0").unwrap().mem_clock_mhz = Some(1107);
        calibrate_gpus(&mut backend, &mut store_cal, None, None, true).unwrap();
        let p_cal = store_cal.profiles.get("dsn:0000000000001061").unwrap();
        assert_eq!(p_cal.hbm_ndiv, 78);
        assert!(!p_cal.pending_confirm_hbm);
        assert_eq!(p_cal.pending_confirm_hbm_baseline, 0);
        assert_eq!(p_cal.pending_confirm_hbm_boot_id, None);
    }

    #[test]
    fn hbm_acknowledgment_survives_gpc_write_failure_and_ignores_sibling_map_mutation() {
        let state_path = std::env::temp_dir().join(format!(
            "nvdriver_tune_partial_ack_test_{}.conf",
            crate::sys::current_pid()
        ));
        let _ = std::fs::remove_file(&state_path);

        // 1. HBM restore succeeds, then GPC map write fails -> HBM restore MUST be cleared,
        //    HBM confirmation baseline stamped, and persisted to disk while GPC restore stays
        //    pending so retry does not re-issue the acknowledged HBM write.
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1063, 78, 190);
        let mut hbm_map = BdfClockMap::default();
        hbm_map.set_exact("0000:81:00.0", 82).unwrap();
        backend.maps.insert("v100_hbm_ndiv_map".into(), hbm_map);
        let mut gpc_map = BdfClockMap::default();
        gpc_map.set_exact("0000:81:00.0", 190).unwrap();
        backend.maps.insert("v100_p0_gpc_ndiv_map".into(), gpc_map);
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(877),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );
        backend.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), false));

        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof.status = ProfileStatus::Demoted;
        prof.hbm_ndiv = 78;
        prof.hbm_min_bad_ndiv = 82;
        prof.pending_restore_hbm = Some(RestoreTarget::Set(78));
        prof.pending_confirm_hbm = true;
        prof.gpc_ndiv = 184;
        prof.pending_restore_gpc = Some(RestoreTarget::Set(184));
        store.profiles.insert(prof.id.clone(), prof);

        assert!(reconcile_and_apply(&mut backend, &mut store, Some(&state_path)).is_err());
        let persisted = ProfileStore::load(&state_path).unwrap();
        let p = persisted.profiles.get("dsn:0000000000001063").unwrap();
        assert_eq!(
            p.pending_restore_hbm, None,
            "HBM restore must be acknowledged"
        );
        assert!(p.pending_confirm_hbm);
        assert_eq!(p.pending_confirm_hbm_baseline, 65);
        assert_eq!(
            p.pending_restore_gpc,
            Some(RestoreTarget::Set(184)),
            "failed GPC restore must remain pending"
        );

        // 2. Sibling GPU mutation on shared HBM map: GPU A already has 78 in the map while GPU B
        //    changes 82 -> 78 -> committing the shared map targets only B, NOT A.
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001064".into(),
            dsn: Some(0x1064),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        backend
            .maps
            .get_mut("v100_hbm_ndiv_map")
            .unwrap()
            .set_exact("0000:82:00.0", 82)
            .unwrap();
        backend.hwmon.insert(
            "0000:82:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(877),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );
        let mut store_shared = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.status = ProfileStatus::Demoted;
        prof_a.hbm_ndiv = 78;
        prof_a.pending_restore_hbm = Some(RestoreTarget::Set(78));
        prof_a.pending_confirm_hbm = true;
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.status = ProfileStatus::Demoted;
        prof_b.hbm_ndiv = 78;
        prof_b.pending_restore_hbm = Some(RestoreTarget::Set(78));
        prof_b.pending_confirm_hbm = true;
        store_shared.profiles.insert(prof_a.id.clone(), prof_a);
        store_shared.profiles.insert(prof_b.id.clone(), prof_b);

        reconcile_and_apply(&mut backend, &mut store_shared, None).unwrap();
        let pa = store_shared.profiles.get("dsn:0000000000001063").unwrap();
        let pb = store_shared.profiles.get("dsn:0000000000001064").unwrap();
        assert_eq!(
            pa.pending_confirm_hbm_baseline, 0,
            "GPU A was not targeted by sibling GPU B's map change"
        );
        assert_eq!(pa.pending_confirm_hbm_boot_id, None);
        assert_eq!(
            pb.pending_confirm_hbm_baseline, 65,
            "GPU B's effective entry changed so B must be stamped"
        );
        assert_eq!(
            pb.pending_confirm_hbm_boot_id.as_deref(),
            Some("mock-boot-1")
        );

        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn order_independent_map_hash_and_fast_post_write_backoff_preserve_baseline() {
        // 1. Reordering GPU B's exact `82` past wildcard `82:00.0=78` preserves the kernel's
        //    order-independent map hash, so the kernel treats the commit as an explicit request
        //    for unchanged GPU A as well -> GPU A MUST be stamped.
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1065, 78, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001066".into(),
            dsn: Some(0x1066),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        let map = BdfClockMap::parse("0000:81:00.0=78,0000:82:00.0=82,82:00.0=78");
        backend.maps.insert("v100_hbm_ndiv_map".into(), map);
        let sample_stock = HwmonSample {
            mem_clock_mhz: Some(877),
            gpc_clock_mhz: Some(1290),
            gpu_util_pct: Some(0),
            mem_util_pct: Some(0),
            temp_c: Some(40),
            power_mw: Some(50_000),
        };
        backend.hwmon.insert("0000:81:00.0".into(), sample_stock);
        backend.hwmon.insert("0000:82:00.0".into(), sample_stock);

        let mut store = ProfileStore::new();
        let mut prof_a = GpuProfile::new_for_gpu(&backend.gpus[0]);
        prof_a.status = ProfileStatus::Demoted;
        prof_a.hbm_ndiv = 78;
        prof_a.pending_restore_hbm = Some(RestoreTarget::Set(78));
        prof_a.pending_confirm_hbm = true;
        let mut prof_b = GpuProfile::new_for_gpu(&backend.gpus[1]);
        prof_b.status = ProfileStatus::Calibrated;
        prof_b.hbm_ndiv = 82;
        store.profiles.insert(prof_a.id.clone(), prof_a);
        store.profiles.insert(prof_b.id.clone(), prof_b);

        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let pa = store.profiles.get("dsn:0000000000001065").unwrap();
        assert_eq!(
            pa.pending_confirm_hbm_baseline, 65,
            "order-independent kernel hash matched, so GPU A must be stamped"
        );
        assert_eq!(
            pa.pending_confirm_hbm_boot_id.as_deref(),
            Some("mock-boot-1")
        );

        // 2. If `65 -> 78 -> 74` completes between the pre-submit read (877 MHz) and the
        //    post-submit read (999 MHz), baseline MUST remain 65 (not 74) so the next apply
        //    demotes 78 -> 74.
        let mut backend2 = MockBackend::with_v100("0000:81:00.0", 0x1067, 78, 190);
        let mut map2 = BdfClockMap::default();
        map2.set_exact("0000:81:00.0", 82).unwrap();
        backend2.maps.insert("v100_hbm_ndiv_map".into(), map2);
        backend2.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(999),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );
        backend2.hwmon_seq.borrow_mut().insert(
            "0000:81:00.0".into(),
            VecDeque::from([
                HwmonSample {
                    mem_clock_mhz: Some(877),
                    gpc_clock_mhz: Some(1290),
                    gpu_util_pct: Some(0),
                    mem_util_pct: Some(0),
                    temp_c: Some(40),
                    power_mw: Some(50_000),
                },
                HwmonSample {
                    mem_clock_mhz: Some(999),
                    gpc_clock_mhz: Some(1290),
                    gpu_util_pct: Some(0),
                    mem_util_pct: Some(0),
                    temp_c: Some(40),
                    power_mw: Some(50_000),
                },
            ]),
        );

        let mut store2 = ProfileStore::new();
        let mut prof2 = GpuProfile::new_for_gpu(&backend2.gpus[0]);
        prof2.status = ProfileStatus::Probing;
        prof2.testing_domain = ClockDomain::Hbm;
        prof2.testing_ndiv = 82;
        store2.profiles.insert(prof2.id.clone(), prof2);

        reconcile_and_apply(&mut backend2, &mut store2, None).unwrap();
        let p_fast = store2.profiles.get("dsn:0000000000001067").unwrap();
        assert_eq!(p_fast.pending_confirm_hbm_baseline, 65);

        // Next apply reads 999 MHz (74) -> 65 < 74 < 78 -> demotes 78 -> 74.
        reconcile_and_apply(&mut backend2, &mut store2, None).unwrap();
        let p_demoted = store2.profiles.get("dsn:0000000000001067").unwrap();
        assert!(!p_demoted.pending_confirm_hbm);
        assert_eq!(p_demoted.hbm_ndiv, 74);
        assert_eq!(p_demoted.hbm_min_bad_ndiv, 78);

        // 3. If the pre-write map ALREADY requested 74 (queued) while live was 65, and that
        //    queued 74 completes between pre-submit (65) and post-submit (74) when writing 78,
        //    baseline MUST be 74 (not 65) so the next apply reading 74 does NOT blacklist 78!
        let mut backend3 = MockBackend::with_v100("0000:81:00.0", 0x1068, 78, 190);
        let mut map3 = BdfClockMap::default();
        map3.set_exact("0000:81:00.0", 74).unwrap();
        backend3.maps.insert("v100_hbm_ndiv_map".into(), map3);
        backend3.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(999),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );
        backend3.hwmon_seq.borrow_mut().insert(
            "0000:81:00.0".into(),
            VecDeque::from([
                HwmonSample {
                    mem_clock_mhz: Some(877),
                    gpc_clock_mhz: Some(1290),
                    gpu_util_pct: Some(0),
                    mem_util_pct: Some(0),
                    temp_c: Some(40),
                    power_mw: Some(50_000),
                },
                HwmonSample {
                    mem_clock_mhz: Some(999),
                    gpc_clock_mhz: Some(1290),
                    gpu_util_pct: Some(0),
                    mem_util_pct: Some(0),
                    temp_c: Some(40),
                    power_mw: Some(50_000),
                },
            ]),
        );
        let mut store3 = ProfileStore::new();
        let mut prof3 = GpuProfile::new_for_gpu(&backend3.gpus[0]);
        prof3.status = ProfileStatus::Probing;
        prof3.testing_domain = ClockDomain::Hbm;
        prof3.testing_ndiv = 82;
        store3.profiles.insert(prof3.id.clone(), prof3);

        reconcile_and_apply(&mut backend3, &mut store3, None).unwrap();
        let p3_after = store3.profiles.get("dsn:0000000000001068").unwrap();
        assert_eq!(p3_after.pending_confirm_hbm_baseline, 74);

        reconcile_and_apply(&mut backend3, &mut store3, None).unwrap();
        let p3_next = store3.profiles.get("dsn:0000000000001068").unwrap();
        assert!(p3_next.pending_confirm_hbm);
        assert_eq!(p3_next.hbm_ndiv, 78);
        assert_eq!(p3_next.hbm_min_bad_ndiv, 82);

        // 4. Raw sysfs map with a malformed token (`,garbage`): stripping `,garbage` changes the
        //    kernel hash without targeting the GPU when its effective entry stays 78, so Pass 1
        //    cleans the map while keeping `pending_restore_hbm` retryable (and unstamped), and
        //    Pass 2 delivers the clean identical rewrite and stamps the baseline.
        let mut backend4 = MockBackend::with_v100("0000:81:00.0", 0x1069, 78, 190);
        backend4.maps.insert(
            "v100_hbm_ndiv_map".into(),
            BdfClockMap::parse("0000:81:00.0=78,garbage"),
        );
        backend4.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(877),
                gpc_clock_mhz: Some(1290),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                temp_c: Some(40),
                power_mw: Some(50_000),
            },
        );
        let mut store4 = ProfileStore::new();
        let mut prof4 = GpuProfile::new_for_gpu(&backend4.gpus[0]);
        prof4.status = ProfileStatus::Demoted;
        prof4.hbm_ndiv = 78;
        prof4.pending_restore_hbm = Some(RestoreTarget::Set(78));
        prof4.pending_confirm_hbm = true;
        store4.profiles.insert(prof4.id.clone(), prof4);

        reconcile_and_apply(&mut backend4, &mut store4, None).unwrap();
        assert!(!backend4.maps["v100_hbm_ndiv_map"].has_malformed_tokens);
        let p4_pass1 = store4.profiles.get("dsn:0000000000001069").unwrap();
        assert_eq!(p4_pass1.pending_restore_hbm, Some(RestoreTarget::Set(78)));
        assert_eq!(p4_pass1.pending_confirm_hbm_baseline, 0);

        reconcile_and_apply(&mut backend4, &mut store4, None).unwrap();
        let p4_pass2 = store4.profiles.get("dsn:0000000000001069").unwrap();
        assert_eq!(p4_pass2.pending_restore_hbm, None);
        assert_eq!(p4_pass2.pending_confirm_hbm_baseline, 65);
    }
}
