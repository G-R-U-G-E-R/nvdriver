//! Explicit SXM2 HBM calibration (SD-271). One driver owner, one session,
//! one CUDA process per rung. The parent never loads CUDA or NVML: even an
//! idle CUDA process may retain device files and BAR mappings until exit.
use super::*;
use std::fs;
use std::io::Write;
use std::process::{Child, Command, ExitStatus, Stdio};

// Test the wire contract against the real no_std state machine without
// linking the driver into the installed tuner.
#[cfg(test)]
#[path = "../../../../nvidia/src/gpu/gv100_sxm2/trial.rs"]
mod driver;

const READY: u64 = 1;
const NEXT: u64 = 2;
const PROBE: u64 = 3;
const COMMIT: u64 = 4;
const DONE: u64 = 5;
const ABORT: u64 = 6;

fn endpoint(b: &LinuxBackend, g: &DiscoveredGpu) -> io::Result<PathBuf> {
    crate::gpu::hwmon_path(&b.sys_pci_root, &g.bdf)
        .map(|dir| dir.join("sxm2_hbm_trial"))
        .ok_or_else(|| io::Error::other("no hwmon device"))
}

fn read(path: &Path) -> io::Result<u64> {
    fs::read_to_string(path)?
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|v| v >> 16 != 0 && (READY..=ABORT).contains(&((v >> 8) & 255)))
        .ok_or_else(|| io::Error::other("invalid driver HBM trial status"))
}

pub fn policy_name(b: &LinuxBackend, g: &DiscoveredGpu) -> &'static str {
    match endpoint(b, g)
        .and_then(|path| read(&path))
        .map(|v| (v >> 8) & 255)
    {
        Ok(READY) => "trial-ready",
        Ok(DONE) => "trial-confirmed",
        Ok(_) => "trial-pending",
        Err(_) => "boot-only",
    }
}

fn word(token: u64, phase: u64, n: u16) -> u64 {
    token | phase << 8 | u64::from(n)
}

fn send(path: &Path, command: u64) -> io::Result<()> {
    let payload = format!("{command}\n");
    let mut f = fs::OpenOptions::new().write(true).open(path)?;
    if f.write(payload.as_bytes())? != payload.len() {
        return Err(io::Error::other("short HBM command; delivery unknown"));
    }
    Ok(())
}

fn selectors(b: &LinuxBackend) -> io::Result<Vec<String>> {
    let raw = read_param(&b.params_dir, "gv100_hbm_trial_bdf")?;
    let mut list = Vec::new();
    for token in raw.split(',') {
        if list.len() == 4
            || normalize_bdf(token).as_deref() != Some(token)
            || list.iter().any(|s| s == token)
        {
            return Err(io::Error::other(
                "expected 1-4 distinct canonical HBM trial BDFs",
            ));
        }
        list.push(token.to_owned());
    }
    Ok(list)
}

fn selected(b: &LinuxBackend, target: &str) -> io::Result<DiscoveredGpu> {
    check_owner(b.clock_mode()?, ClockMode::Sxm2Rail)?;
    let gpus = b.discover_gpus();
    let mut found = gpus.iter().filter(|g| matches_gpu_filter(g, Some(target)));
    let g = found
        .next()
        .ok_or_else(|| io::Error::other("GPU not found"))?;
    if found.next().is_some()
        || !g.has_trial_identity()
        || g.sxm2_points().is_empty()
        || gpus
            .iter()
            .filter(|other| {
                other.id == g.id
                    || other.bdf == g.bdf
                    || g.uuid
                        .as_deref()
                        .zip(other.uuid.as_deref())
                        .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
            })
            .count()
            != 1
        || b.manual_overrides().is_locked(
            g.family.hbm_global_param(),
            g.family.hbm_map_param(),
            &g.bdf,
        )
        || !selectors(b)?.contains(&g.bdf)
    {
        return Err(io::Error::other(
            "requires a hardware-identified, opted-in SXM2 GPU without a manual HBM override",
        ));
    }
    Ok(g.clone())
}

fn quiet(b: &mut LinuxBackend, g: &DiscoveredGpu, n: u16) -> io::Result<()> {
    if selected(b, &g.id)? != *g
        || b.is_gpu_busy(g)
        || rail_clocks(g, b.read_hwmon(&g.bdf)).map(|p| p.0) != Some(n)
        || !b.drain_kmsg_events().is_empty()
        || b.kmsg_gap()
        || b.kmsg_deferred()
    {
        return Err(io::Error::other(
            "identity, idle state, clock or continuous fault log not confirmed",
        ));
    }
    Ok(())
}

fn worker_target(b: &mut LinuxBackend, args: &[String]) -> io::Result<(DiscoveredGpu, u64)> {
    let [id, bdf, status] = args else {
        return Err(io::Error::other("invalid probe arguments"));
    };
    let status = status.parse::<u64>().map_err(io::Error::other)?;
    let n = u16::from(status as u8);
    b.ensure_kmsg()?;
    let g = selected(b, id)?;
    let path = endpoint(b, &g)?;
    if &g.bdf != bdf
        || !g.sxm2_points().contains(&n)
        || read(&path)? != status
        || (status >> 8) & 255 != if n == 65 { READY } else { PROBE }
    {
        return Err(io::Error::other("stale probe request"));
    }
    quiet(b, &g, n)?;
    Ok((g, status))
}

/// Internal read-only child. The parent keeps its own uninterrupted kmsg cursor.
pub fn probe_worker(args: Vec<String>) -> io::Result<f32> {
    let mut b = LinuxBackend::new(false);
    let (g, status) = worker_target(&mut b, &args)?;
    let n = u16::from(status as u8);
    let path = endpoint(&b, &g)?;
    let multi = b
        .discover_gpus()
        .iter()
        .filter(|g| g.family == GpuFamily::Gv100)
        .count()
        > 1;
    let outcome = b.probe_hbm(&g, n, multi);
    match outcome {
        ProbeOutcome::Passed { metric }
            if metric.is_finite() && metric > 0.0 && read(&path)? == status =>
        {
            quiet(&mut b, &g, n)?;
            Ok(metric)
        }
        other => Err(io::Error::other(format!("NDIV {n} unverified: {other:?}"))),
    }
}

/// Separate NVML-only worker: no CUDA workload or mailbox command.
pub fn ecc_worker(args: Vec<String>) -> io::Result<()> {
    let mut b = LinuxBackend::new(false);
    let (g, status) = worker_target(&mut b, &args)?;
    if status as u8 != 65
        || !bench::NvmlApi::open().is_some_and(|nvml| nvml.ecc_clean(&g.bdf))
        || read(&endpoint(&b, &g)?)? != status
    {
        return Err(io::Error::other(
            "missing or nonzero ECC, or lost factory session",
        ));
    }
    quiet(&mut b, &g, 65)
}

fn child_output(session: &mut Session<'_>, status: u64, worker: &str) -> io::Result<Vec<u8>> {
    let g = session.gpu;
    let mut child = Command::new("/proc/self/exe")
        .args([worker, &g.id, &g.bdf, &status.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    session.await_exit(&mut child, Duration::from_secs(10), Child::try_wait)?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(io::Error::other("HBM worker failed"));
    }
    Ok(output.stdout)
}

fn child_probe(session: &mut Session<'_>, status: u64) -> io::Result<f32> {
    String::from_utf8_lossy(&child_output(session, status, "__sxm2_probe")?)
        .trim()
        .parse()
        .map_err(io::Error::other)
}

struct Session<'a> {
    path: PathBuf,
    token: u64,
    armed: bool,
    confirmed: Option<u16>,
    gpu: &'a DiscoveredGpu,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // Never repeat NEXT or COMMIT. A concurrent acknowledgment or a
        // missing endpoint leaves expiration to the driver's own timer.
        if self.armed
            && let Ok(v) = read(&self.path)
            && v & !0xffff == self.token
            && matches!((v >> 8) & 255, NEXT | PROBE | COMMIT)
        {
            let _ = send(&self.path, word(self.token, ABORT, u16::from(v as u8)));
        }
    }
}

impl<'a> Session<'a> {
    fn from_ready(gpu: &'a DiscoveredGpu, path: PathBuf, ready: u64) -> Self {
        Self {
            path,
            token: ready & !0xffff,
            armed: false,
            confirmed: None,
            gpu,
        }
    }

    /// Once the probe owns device handles, even ABORT must wait for reaping.
    /// A signal delivery alone is not proof that the worker has exited.
    fn await_exit(
        &mut self,
        child: &mut Child,
        timeout: Duration,
        mut poll: impl FnMut(&mut Child) -> io::Result<Option<ExitStatus>>,
    ) -> io::Result<()> {
        let armed = std::mem::take(&mut self.armed);
        let start = Instant::now();
        let error = loop {
            match poll(child) {
                Ok(Some(_)) => {
                    self.armed = armed;
                    return Ok(());
                }
                Err(e) => break e,
                Ok(None) if start.elapsed() >= timeout => {
                    break io::Error::new(io::ErrorKind::TimedOut, "HBM worker timed out");
                }
                Ok(None) => thread::sleep(Duration::from_millis(25)),
            }
        };
        // A failed kill can race a normal exit. In either case only a
        // positive wait result lets Drop cancel the pending step.
        let kill_error = child.kill().err();
        let cleanup = Instant::now();
        loop {
            if let Ok(Some(_)) = poll(child) {
                self.armed = armed;
                return Err(error);
            }
            if cleanup.elapsed() >= Duration::from_secs(1) {
                return Err(io::Error::new(
                    error.kind(),
                    format!(
                        "{error}; HBM worker {} exit unconfirmed (kill error: {kill_error:?}); no ABORT sent; stop GPU operations and check driver recovery",
                        child.id()
                    ),
                ));
            }
            thread::sleep(Duration::from_millis(25));
        }
    }

    fn exchange(&mut self, b: &mut LinuxBackend, previous: u16, next: u16) -> io::Result<u64> {
        let commit = previous == next;
        let from = word(
            self.token,
            if previous == 65 { READY } else { PROBE },
            previous,
        );
        let command = word(self.token, if commit { COMMIT } else { NEXT }, previous);
        let expected = word(self.token, if commit { DONE } else { PROBE }, next);
        quiet(b, self.gpu, previous)?;
        if read(&self.path)? != from {
            return Err(io::Error::other("HBM session changed"));
        }
        send(&self.path, command)?;
        self.armed = true;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(4) {
            let v = read(&self.path)?;
            // DONE is terminal even if hwmon, the fault stream or the final
            // profile write subsequently fails. Never send ABORT from here.
            if commit && v == expected {
                self.armed = false;
                self.confirmed = Some(next);
            }
            if v == expected
                && rail_clocks(self.gpu, b.read_hwmon(&self.gpu.bdf)).map(|p| p.0) == Some(next)
            {
                quiet(b, self.gpu, next)?;
                if read(&self.path)? != expected {
                    return Err(io::Error::other(
                        "HBM acknowledgment changed during verification",
                    ));
                }
                return Ok(v);
            }
            if v != command && v != expected {
                return Err(io::Error::other("stale or cancelled HBM acknowledgment"));
            }
            thread::sleep(Duration::from_millis(50));
        }
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "no verified HBM acknowledgment",
        ))
    }
}

fn candidates(g: &DiscoveredGpu, store: &ProfileStore, force: bool) -> io::Result<Vec<u16>> {
    let saved = store.profiles.get(&g.id);
    if !store.pending_reset_bdfs.is_empty()
        || store.profiles.values().any(|p| {
            p.rail_watch_open
                || p.testing_domain != ClockDomain::None
                || p.pending_restore_hbm.is_some()
                // ready_card checks actual PCI absence for deferred peers.
                || ((p.pending_restore_gpc.is_some() || p.pending_sync_gpc)
                    && (p.id == g.id || p.rail_p0 != RailP0::Deferred))
                || p.pending_sync_hbm
                || p.pending_confirm_hbm
                || !p.pending_retire_bdfs.is_empty()
                || (p.id != g.id && p.last_bdf == g.bdf)
        })
        || saved.is_some_and(|p| !p.matches_rail_gpu(g) || (p.hbm_ndiv != 0 && !force))
    {
        return Err(io::Error::other(
            "existing selection, changed identity or unfinished recovery; inspect status",
        ));
    }
    let points: Vec<_> = g
        .sxm2_points()
        .iter()
        .copied()
        .take_while(|&n| saved.is_none_or(|p| p.is_hbm_allowed(n)))
        .collect();
    if points.len() < 2 {
        return Err(io::Error::other("no allowed HBM promotion"));
    }
    Ok(points)
}

fn save_hbm_progress(
    original: &ProfileStore,
    completed: &ProfileStore,
    path: &Path,
    check: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    if let Err(failure) = completed.save_atomic_checked(path, check) {
        // The new file is visible but the directory sync failed. Restore
        // only the marker, never repeat a hardware command.
        if failure.committed_rename
            && let Err(marker) = original.save_atomic(path)
        {
            return Err(io::Error::other(format!(
                "profile sync failed: {}; recovery marker persistence uncertain: {marker}",
                failure.io_error
            )));
        }
        return Err(failure.io_error);
    }
    Ok(())
}

fn run_ladder(
    g: &DiscoveredGpu,
    token: u64,
    store: &mut ProfileStore,
    path: &Path,
    points: &[u16],
    mut probe: impl FnMut(&ProfileStore, u16, u16, bool) -> io::Result<f32>,
) -> io::Result<()> {
    let mut previous = 65;
    for &n in points {
        let p = store
            .profiles
            .entry(g.id.clone())
            .or_insert_with(|| GpuProfile::new_for_gpu(g));
        p.testing_domain = ClockDomain::Hbm;
        p.testing_ndiv = n;
        p.rail_hbm_nonce = Some(token >> 16);
        p.uuid.clone_from(&g.uuid);
        store.save_atomic(path)?;
        let bw = probe(store, previous, n, Some(&n) == points.last())?;
        if !bw.is_finite() || bw <= 0.0 {
            return Err(io::Error::other("invalid bandwidth"));
        }
        // Keep the durable in-flight marker and the last verified selection
        // in memory until the replacement has been made durable as well.
        let mut completed = store.clone();
        let p = completed
            .profiles
            .get_mut(&g.id)
            .expect("inserted hardware profile");
        p.hbm_ndiv = n;
        p.hbm_bw_gbps = bw;
        clear_hbm_marker(p);
        p.updated_epoch = now_epoch();
        // Keep the independent GPC calibration state and manual ceiling intact.
        save_hbm_progress(store, &completed, path, || Ok(()))?;
        *store = completed;
        println!("{} verified_hbm_ndiv={n} hbm_gbps={bw:.1}", g.bdf);
        previous = n;
    }
    Ok(())
}

fn clear_hbm_marker(p: &mut GpuProfile) {
    p.testing_domain = ClockDomain::None;
    p.testing_ndiv = 0;
    p.rail_hbm_nonce = None;
}

/// A READY word can still belong to the interrupted verifier at factory,
/// before its first NEXT. Never infer a new session from the clock alone.
struct FactoryEvidence {
    card: DiscoveredGpu,
    list: Vec<String>,
    endpoint: PathBuf,
    ready: u64,
}

impl FactoryEvidence {
    fn check(&self, b: &mut LinuxBackend) -> io::Result<()> {
        if selectors(b)? != self.list {
            return Err(io::Error::other("trial selection changed"));
        }
        // A nonce must identify one driver endpoint. A peer can already be
        // DONE; do not require a complete batch of factory-ready cards.
        for g in b.discover_gpus() {
            if g.bdf != self.card.bdf
                && self.list.contains(&g.bdf)
                && read(&endpoint(b, &g)?)? >> 16 == self.ready >> 16
            {
                return Err(io::Error::other("duplicate HBM session nonce"));
            }
        }
        quiet(b, &self.card, 65)?;
        if endpoint(b, &self.card)? != self.endpoint || read(&self.endpoint)? != self.ready {
            return Err(io::Error::other("factory HBM session changed"));
        }
        Ok(())
    }

    fn admit(b: &mut LinuxBackend, store: &ProfileStore, target: &str) -> io::Result<Self> {
        check_rail_takeover(b, None, store)?;
        let card = selected(b, target)?;
        let p = store
            .profiles
            .get(&card.id)
            .filter(|p| {
                p.matches_rail_gpu(&card)
                    && p.testing_domain == ClockDomain::Hbm
                    && card.sxm2_points().contains(&p.testing_ndiv)
                    // Standard probes set Probing and own map-based recovery.
                    && p.status != ProfileStatus::Probing
                    && !p.pending_sync_hbm
                    && !p.pending_confirm_hbm
                    && p.pending_restore_hbm.is_none()
            })
            .ok_or_else(|| io::Error::other("no matching interrupted Rail HBM trial"))?;
        let (endpoint, ready) = factory_ready(b, &card)?;
        if p.rail_hbm_nonce == Some(ready >> 16) {
            return Err(io::Error::other(
                "original HBM session; need a fresh factory READY",
            ));
        }
        let evidence = Self {
            card,
            list: selectors(b)?,
            endpoint,
            ready,
        };
        b.ensure_kmsg()?;
        evidence.check(b)?;
        Ok(evidence)
    }
}

/// Acknowledge one recovered card. The driver owns the rollback and the
/// one-shot permit. Neither this command nor its ECC child submits a step.
pub fn acknowledge_hbm(b: &mut LinuxBackend, path: &Path, target: &str) -> io::Result<()> {
    if b.dry_run {
        let evidence = FactoryEvidence::admit(b, &ProfileStore::load(path)?, target)?;
        println!(
            "{} dry-run: factory READY; no ECC worker or acknowledgement",
            evidence.card.bdf
        );
        return Ok(());
    }
    let _session = StateLock::rail_session()?;
    let (owner, _profile) = lock_verification(path, ClockMode::Sxm2Rail)?;
    let owner = owner.ok_or_else(|| io::Error::other("missing Rail owner"))?;
    acknowledge_locked(b, path, target, &owner, |e| {
        let mut session = Session::from_ready(&e.card, e.endpoint.clone(), e.ready);
        child_output(&mut session, e.ready, "__sxm2_ecc").map(|_| ())
    })
}

fn acknowledge_locked(
    b: &mut LinuxBackend,
    path: &Path,
    target: &str,
    owner: &StateLock,
    check_ecc: impl FnOnce(&FactoryEvidence) -> io::Result<()>,
) -> io::Result<()> {
    let (original, evidence) = owner.bind_rail_store(path, |store| {
        let evidence = FactoryEvidence::admit(b, store, target)?;
        check_ecc(&evidence)?;
        evidence.check(b)?;
        Ok((store.clone(), evidence))
    })?;
    let mut completed = original.clone();
    let p = completed
        .profiles
        .get_mut(&evidence.card.id)
        .expect("admitted profile");
    let interrupted = p.testing_ndiv;
    let legacy = p.rail_hbm_nonce.is_none();
    if legacy {
        // Establish a baseline only. A second call on this lease must fail.
        p.rail_hbm_nonce = Some(evidence.ready >> 16);
    } else {
        // Quarantine the unknown step, even if a terminal DONE once reached
        // hardware. Never promote it or discard the last saved measurement.
        p.record_bad_hbm(interrupted);
        clear_hbm_marker(p);
    }
    save_hbm_progress(&original, &completed, path, || {
        if ProfileStore::load(path)? != original {
            return Err(io::Error::other("profile changed during HBM recovery"));
        }
        evidence.check(b)
    })?;
    if legacy {
        return Err(io::Error::other(
            "legacy HBM session baseline saved; marker retained until a fresh factory READY",
        ));
    }
    println!(
        "{} factory_hbm_ndiv=65 interrupted_ndiv={interrupted} recovery=acknowledged",
        evidence.card.bdf
    );
    Ok(())
}

pub fn calibrate(
    b: &mut LinuxBackend,
    state_path: &Path,
    target: &str,
    force: bool,
) -> io::Result<()> {
    // Admission and binding share both writer locks and the same log cursor.
    let path = (!b.dry_run).then_some(state_path);
    let _locks = path
        .map(|path| {
            lock_writer(path, ClockMode::Sxm2Rail, |store| {
                admit_trial(b, store, target, force)
            })
        })
        .transpose()?;
    let mut store = ProfileStore::load(state_path)?;
    if target == "all" {
        return batch(b, &mut store, path, force, child_probe);
    }
    calibrate_with_probe(b, &mut store, path, target, force, child_probe)
}

fn admit_trial(
    b: &mut LinuxBackend,
    store: &ProfileStore,
    target: &str,
    force: bool,
) -> io::Result<()> {
    check_rail_takeover(b, None, store)?;
    b.ensure_kmsg()?;
    if target == "all" {
        let list = selectors(b)?;
        let cards = ready_batch(b, store, &list, force)?;
        check_boundary(b, &list, &cards, 0, true)
    } else {
        let (g, _, _, _) = ready_card(b, store, target, force)?;
        quiet(b, &g, 65)
    }
}

fn confirmed_error(g: &DiscoveredGpu, ndiv: u16, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!(
            "{}: driver confirmed HBM NDIV {ndiv} (DONE); no factory restore requested; check live clocks and profile before reuse: {error}",
            g.bdf
        ),
    )
}

fn with_confirmations(cards: &[(DiscoveredGpu, u64, u16)], error: io::Error) -> io::Error {
    cards
        .iter()
        .rev()
        .fold(error, |e, (g, _, n)| confirmed_error(g, *n, e))
}

fn check_boundary(
    b: &mut LinuxBackend,
    list: &[String],
    cards: &[(DiscoveredGpu, u64, u16)],
    completed: usize,
    live: bool,
) -> io::Result<()> {
    let mut validate = || -> io::Result<()> {
        if selectors(b)? != list {
            return Err(io::Error::other("trial selection changed"));
        }
        for (j, (g, token, limit)) in cards.iter().enumerate() {
            let (phase, n) = if j < completed {
                (DONE, *limit)
            } else {
                (READY, 65)
            };
            if selected(b, &g.id)? != *g || read(&endpoint(b, g)?)? != word(*token, phase, n) {
                return Err(io::Error::other(format!(
                    "{}: identity or HBM session changed",
                    g.bdf
                )));
            }
            if live {
                quiet(b, g, n)?;
            }
        }
        Ok(())
    };
    validate().map_err(|error| with_confirmations(&cards[..completed], error))
}

fn ready_card(
    b: &LinuxBackend,
    store: &ProfileStore,
    target: &str,
    force: bool,
) -> io::Result<(DiscoveredGpu, Vec<u16>, PathBuf, u64)> {
    let g = selected(b, target)?;
    let points = candidates(&g, store, force)?;
    check_deferred_peers(b, store)?;
    let (path, ready) = factory_ready(b, &g)?;
    Ok((g, points, path, ready))
}

fn factory_ready(b: &LinuxBackend, g: &DiscoveredGpu) -> io::Result<(PathBuf, u64)> {
    let path = endpoint(b, g)?;
    let ready = read(&path)?;
    if ready != word(ready & !0xffff, READY, 65) {
        return Err(io::Error::other(format!(
            "{}: driver not ready at factory HBM",
            g.bdf
        )));
    }
    Ok((path, ready))
}

fn ready_batch(
    b: &LinuxBackend,
    store: &ProfileStore,
    list: &[String],
    force: bool,
) -> io::Result<Vec<(DiscoveredGpu, u64, u16)>> {
    let mut cards = Vec::new();
    for bdf in list {
        let (g, points, _, status) = ready_card(b, store, bdf, force)?;
        let token = status & !0xffff;
        let limit = *points
            .last()
            .ok_or_else(|| io::Error::other("missing HBM limit"))?;
        if cards.iter().any(|(_, other, _)| *other == token) {
            return Err(io::Error::other(format!(
                "{bdf}: missing unique ready session"
            )));
        }
        cards.push((g, token, limit));
    }
    Ok(cards)
}

/// A P0 request for an absent peer is never an acknowledgement. Recheck
/// before each rung as well as admission; hotplug is outside the store lock.
fn check_deferred_peers(b: &LinuxBackend, store: &ProfileStore) -> io::Result<()> {
    let mut peers = store
        .profiles
        .values()
        .filter(|p| p.rail_p0 == RailP0::Deferred)
        .peekable();
    if peers.peek().is_some() {
        let gpus = b.discover_gpus();
        if peers.any(|p| !can_defer_rail_p0(b, &gpus, p, &store.pending_reset_bdfs)) {
            return Err(io::Error::other(
                "deferred Rail recovery requires apply before HBM trials",
            ));
        }
    }
    Ok(())
}

// Revalidate after the store sync and between cards: the profile locks
// do not stop the driver from cancelling a session or removing a card.
fn batch(
    b: &mut LinuxBackend,
    store: &mut ProfileStore,
    path: Option<&Path>,
    force: bool,
    mut probe: impl FnMut(&mut Session<'_>, u64) -> io::Result<f32>,
) -> io::Result<()> {
    let list = selectors(b)?;
    let cards = ready_batch(b, store, &list, force)?;
    if path.is_some() {
        b.ensure_kmsg()?;
    }
    for i in 0..=cards.len() {
        let live = path.is_some();
        let completed = if live { i } else { 0 };
        check_boundary(b, &list, &cards, completed, live)?;
        if let Some((g, token, _)) = cards.get(i) {
            calibrate_with_probe(b, store, path, &g.id, force, |session, status| {
                if session.gpu != g || status & !0xffff != *token {
                    return Err(io::Error::other("GPU replaced before probe"));
                }
                probe(session, status)
            })
            .map_err(|e| {
                // The current session reports its own DONE, if observed.
                let error = io::Error::new(e.kind(), format!("{}: {e}", g.bdf));
                with_confirmations(&cards[..completed], error)
            })?;
        }
    }
    Ok(())
}

fn calibrate_with_probe(
    b: &mut LinuxBackend,
    store: &mut ProfileStore,
    path: Option<&Path>,
    target: &str,
    force: bool,
    mut probe: impl FnMut(&mut Session<'_>, u64) -> io::Result<f32>,
) -> io::Result<()> {
    let (g, points, endpoint, ready) = ready_card(b, store, target, force)?;
    let token = ready & !0xffff;
    let Some(path) = path else {
        println!(
            "{} dry-run HBM NDIV {points:?} busy={} no probes or writes",
            g.bdf,
            b.is_gpu_busy(&g)
        );
        return Ok(());
    };
    if b.dry_run {
        return Err(io::Error::other("dry-run cannot start trials"));
    }
    b.ensure_kmsg()?;
    quiet(b, &g, 65)?;
    let mut session = Session::from_ready(&g, endpoint, ready);
    run_ladder(
        &g,
        token,
        store,
        path,
        &points,
        |snapshot, previous, n, last| {
            check_deferred_peers(b, snapshot)?;
            let status = if n == 65 {
                ready
            } else {
                session.exchange(b, previous, n)?
            };
            let bw = probe(&mut session, status)?;
            quiet(b, &g, n)?;
            if read(&session.path)? != status || !bw.is_finite() || bw <= 0.0 {
                return Err(io::Error::other("unconfirmed HBM result"));
            }
            if last {
                check_deferred_peers(b, snapshot)?;
                session.exchange(b, n, n)?;
            }
            Ok(bw)
        },
    )
    .map_err(|error| match session.confirmed {
        Some(ndiv) => confirmed_error(&g, ndiv, error),
        None => error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend(dir: &Path) -> (LinuxBackend, std::os::unix::net::UnixDatagram) {
        use std::os::fd::OwnedFd;
        fs::create_dir(dir).unwrap();
        let mut b = LinuxBackend::new(false);
        let (rx, tx) = std::os::unix::net::UnixDatagram::pair().unwrap();
        rx.set_nonblocking(true).unwrap();
        b.kmsg = Some(KmsgTail::simulated(OwnedFd::from(rx).into()));
        b.sys_pci_root = dir.join("pci");
        b.proc_root = dir.join("proc");
        b.modprobe_dir = dir.join("modprobe");
        b.params_dir = dir.join("params");
        (b, tx)
    }

    fn add_card(b: &LinuxBackend, bdf: &str, device: u16, minor: u32) -> PathBuf {
        use std::os::unix::fs::symlink;
        let pci = b.sys_pci_root.join(bdf);
        let hw = pci.join("hwmon/hwmon0");
        let info = b.proc_root.join("driver/nvidia/gpus").join(bdf);
        for d in [&hw, &info, &b.params_dir, &b.modprobe_dir] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(
            info.join("information"),
            format!(
                "GPU UUID: GPU-01234567-0123-4567-89ab-01234567890{minor}\nDevice Minor: {minor}\n"
            ),
        )
        .unwrap();
        symlink("nvidia_rs", pci.join("driver")).unwrap();
        fs::write(pci.join("vendor"), "10de").unwrap();
        fs::write(pci.join("device"), format!("{device:x}")).unwrap();
        fs::write(b.params_dir.join("gv100_native_pmgr"), "Y").unwrap();
        fs::write(
            b.modprobe_dir.join("gpu.conf"),
            "options nvidia_rs v100_p0_gpc_ndiv=172\n",
        )
        .unwrap();
        for (file, value) in [
            ("mem_clock_mhz", "877"),
            ("gpc_clock_mhz", "1230"),
            ("temp1_input", "46000"),
            ("gpu_util_pct", "0"),
        ] {
            fs::write(hw.join(file), value).unwrap();
        }
        hw
    }

    fn interrupted_card(b: &LinuxBackend, path: &Path) -> (DiscoveredGpu, PathBuf) {
        let bdf = "0000:01:00.0";
        let hw = add_card(b, bdf, 0x1db1, 0);
        fs::write(b.params_dir.join("gv100_hbm_trial_bdf"), bdf).unwrap();
        fs::write(b.params_dir.join("v100_p0_gpc_ndiv_map"), "").unwrap();
        let g = selected(b, bdf).unwrap();
        let mut store = ProfileStore::new();
        let mut p = GpuProfile::new_for_gpu(&g);
        p.rail_hbm_nonce = Some(1);
        p.testing_domain = ClockDomain::Hbm;
        p.testing_ndiv = 78;
        p.hbm_ndiv = 74;
        p.hbm_bw_gbps = 712.5;
        p.hbm_min_bad_ndiv = 82;
        p.gpc_ndiv = 152;
        p.sm_gflops = 9555.0;
        p.gpc_min_bad_ndiv = 160;
        p.status = ProfileStatus::Demoted;
        p.demotions = 2;
        store.profiles.insert(g.id.clone(), p);
        store.save_atomic(path).unwrap();
        fs::write(
            hw.join("sxm2_hbm_trial"),
            word(2 << 16, READY, 65).to_string(),
        )
        .unwrap();
        (g, hw)
    }

    #[test]
    fn sxm2_acknowledgement_unblocks_peers_without_certifying_an_interrupted_step() {
        let dir = std::env::temp_dir().join(format!("sxm2-ack-{}", sys::current_pid()));
        let (mut b, _tx) = backend(&dir);
        let path = dir.join("profile");
        let (g, hw) = interrupted_card(&b, &path);
        let peer = "0000:02:00.0";
        let other = add_card(&b, peer, 0x1db5, 1);
        fs::write(
            b.params_dir.join("gv100_hbm_trial_bdf"),
            format!("{},{peer}", g.bdf),
        )
        .unwrap();
        let sibling = selected(&b, peer).unwrap();
        let mut store = ProfileStore::load(&path).unwrap();
        store
            .profiles
            .insert(sibling.id.clone(), GpuProfile::new_for_gpu(&sibling));
        store.save_atomic(&path).unwrap();
        assert!(candidates(&sibling, &store, true).is_err());
        let mailbox = hw.join("sxm2_hbm_trial");
        let ready = read(&mailbox).unwrap();
        let other_file = other.join("sxm2_hbm_trial");
        fs::write(&other_file, ready.to_string()).unwrap();
        assert!(FactoryEvidence::admit(&mut b, &store, &g.id).is_err());
        fs::write(&other_file, word(3 << 16, READY, 65).to_string()).unwrap();
        b.dry_run = true;
        acknowledge_hbm(&mut b, &path, &g.id).unwrap();
        assert_eq!(ProfileStore::load(&path).unwrap(), store);
        b.dry_run = false;
        let owner = StateLock::owner_in(&dir).unwrap();
        let _profile = StateLock::acquire(&path).unwrap();
        acknowledge_locked(&mut b, &path, &g.id, &owner, |e| {
            assert_eq!(e.card, g);
            assert_eq!(e.ready, ready);
            Ok(())
        })
        .unwrap();
        let disk = ProfileStore::load(&path).unwrap();
        let p = store.profiles.get_mut(&g.id).unwrap();
        p.testing_domain = ClockDomain::None;
        p.testing_ndiv = 0;
        p.rail_hbm_nonce = None;
        p.hbm_min_bad_ndiv = 78;
        store.schema_version = crate::profile::SCHEMA_VERSION;
        assert_eq!(disk, store);
        assert_eq!(candidates(&g, &disk, true).unwrap(), [65, 70, 74]);
        assert_eq!(
            candidates(&sibling, &disk, false).unwrap(),
            sibling.sxm2_points()
        );
        assert!(FactoryEvidence::admit(&mut b, &disk, &g.bdf).is_err());
        assert_eq!(read(&mailbox).unwrap(), ready);
        assert_eq!(read(&other_file).unwrap(), word(3 << 16, READY, 65));
        assert_eq!(
            read_param(&b.params_dir, "v100_p0_gpc_ndiv_map").unwrap(),
            ""
        );
        assert!(!b.params_dir.join("v100_hbm_ndiv_map").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sxm2_legacy_marker_needs_two_distinct_factory_sessions_and_preserves_pending_work() {
        let dir = std::env::temp_dir().join(format!("sxm2-legacy-{}", sys::current_pid()));
        let (mut b, _tx) = backend(&dir);
        let path = dir.join("profile");
        let (g, hw) = interrupted_card(&b, &path);
        let mut store = ProfileStore::load(&path).unwrap();
        let p = store.profiles.get_mut(&g.id).unwrap();
        p.rail_hbm_nonce = None;
        p.testing_ndiv = 65;
        p.rail_watch_open = true;
        p.gpc_ndiv = 0;
        p.rail_p0 = RailP0::Required;
        p.pending_restore_gpc = Some(RestoreTarget::Set(0));
        p.pending_sync_gpc = true;
        p.pending_retire_bdfs.push("0000:03:00.0".into());
        store.record_pending_reset(g.family, "0000:04:00.0", None);
        store.save_atomic(&path).unwrap();
        let ack = |b: &mut LinuxBackend| {
            let owner = StateLock::owner_in(&dir)?;
            let _profile = StateLock::acquire(&path)?;
            acknowledge_locked(b, &path, &g.bdf, &owner, |_| Ok(()))
        };
        assert!(ack(&mut b)
            .unwrap_err()
            .to_string()
            .contains("baseline saved"));
        assert!(ack(&mut b).is_err());
        let before = ProfileStore::load(&path).unwrap();
        assert_eq!(before.profiles[&g.id].rail_hbm_nonce, Some(2));
        assert_eq!(before.profiles[&g.id].testing_ndiv, 65);
        fs::write(
            hw.join("sxm2_hbm_trial"),
            word(3 << 16, READY, 65).to_string(),
        )
        .unwrap();
        ack(&mut b).unwrap();
        let p = store.profiles.get_mut(&g.id).unwrap();
        p.testing_domain = ClockDomain::None;
        p.testing_ndiv = 0;
        p.hbm_min_bad_ndiv = 65;
        store.schema_version = 3;
        assert_eq!(ProfileStore::load(&path).unwrap(), store);
        assert!(candidates(&g, &store, true).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sxm2_recovery_refuses_stale_or_missing_factory_evidence_before_ecc() {
        let dir = std::env::temp_dir().join(format!("sxm2-stale-{}", sys::current_pid()));
        let (mut b, _tx) = backend(&dir);
        let path = dir.join("profile");
        let (g, hw) = interrupted_card(&b, &path);
        let original = fs::read(&path).unwrap();
        let reject = |b: &mut LinuxBackend| {
            let owner = StateLock::owner_in(&dir).unwrap();
            let _profile = StateLock::acquire(&path).unwrap();
            assert!(
                acknowledge_locked(b, &path, &g.bdf, &owner, |_| panic!("started ECC")).is_err()
            );
            assert_eq!(fs::read(&path).unwrap(), original);
        };
        let file = hw.join("sxm2_hbm_trial");
        fs::remove_file(&file).unwrap();
        reject(&mut b);
        for value in [
            0,
            word(1 << 16, READY, 65),
            word(2 << 16, READY, 70),
            word(2 << 16, NEXT, 65),
            word(2 << 16, PROBE, 70),
            word(2 << 16, COMMIT, 78),
            word(2 << 16, DONE, 78),
            word(2 << 16, ABORT, 65),
        ] {
            fs::write(&file, value.to_string()).unwrap();
            reject(&mut b);
            assert_eq!(fs::read_to_string(&file).unwrap(), value.to_string());
        }
        fs::write(&file, word(2 << 16, READY, 65).to_string()).unwrap();
        for (attr, bad) in [
            (hw.join("mem_clock_mhz"), "999"),
            (hw.join("temp1_input"), "70000"),
            (hw.join("temp1_input"), "0"),
            (hw.join("gpu_util_pct"), "6"),
            (hw.join("gpc_clock_mhz"), ""),
            (b.params_dir.join("gv100_native_pmgr"), "N"),
            (b.params_dir.join("gv100_hbm_trial_bdf"), "0000:02:00.0"),
            (
                b.modprobe_dir.join("gpu.conf"),
                "options nvidia_rs v100_hbm_ndiv=0",
            ),
        ] {
            let saved = fs::read(&attr).unwrap();
            fs::write(&attr, bad).unwrap();
            reject(&mut b);
            fs::write(&attr, saved).unwrap();
        }
        let mut invalid = g.clone();
        for uuid in [
            "GPU-unknown".to_owned(),
            format!("GPU-{:08}-0000-0000-0000-{:012}", 0, 0),
        ] {
            invalid.uuid = Some(uuid);
            assert!(!invalid.has_trial_identity());
        }
        // A later DSN must not silently adopt a UUID-keyed trial.
        let mut cfg = vec![0u8; 0x10c];
        cfg[0x100] = 3;
        cfg[0x104] = 1;
        fs::write(b.sys_pci_root.join(&g.bdf).join("config"), cfg).unwrap();
        reject(&mut b);
        StateLock::owner_in(&dir)
            .unwrap()
            .bind_rail_store(&dir.join("other"), |_| Ok(()))
            .unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sxm2_recovery_rechecks_after_ecc_and_before_rename() {
        let dir = std::env::temp_dir().join(format!("sxm2-recheck-{}", sys::current_pid()));
        for failure in ["ecc", "swap", "token", "log", "gap", "save", "rename"] {
            let (mut b, tx) = backend(&dir);
            let path = dir.join("profile");
            let (g, hw) = interrupted_card(&b, &path);
            let original = fs::read(&path).unwrap();
            let owner = StateLock::owner_in(&dir).unwrap();
            let _profile = StateLock::acquire(&path).unwrap();
            let tmp = dir.join(format!("profile.tmp.{}", sys::current_pid()));
            let change = || {
                fs::write(
                    hw.join("sxm2_hbm_trial"),
                    word(3 << 16, READY, 65).to_string(),
                )
            };
            if failure == "rename" {
                let store = ProfileStore::load(&path).unwrap();
                let e = FactoryEvidence::admit(&mut b, &store, &g.id).unwrap();
                assert!(save_hbm_progress(&store, &ProfileStore::new(), &path, || {
                    assert!(tmp.is_file());
                    change()?;
                    e.check(&mut b)
                })
                .is_err());
                assert!(!tmp.exists());
            } else {
                let info = b
                    .proc_root
                    .join("driver/nvidia/gpus")
                    .join(&g.bdf)
                    .join("information");
                let mut called = false;
                let result = acknowledge_locked(&mut b, &path, &g.id, &owner, |_| {
                    called = true;
                    match failure {
                        "ecc" => Err(io::Error::other("unknown ECC")),
                        "swap" => fs::write(
                            info,
                            "GPU UUID: GPU-01234567-0123-4567-89ab-012345678901\nDevice Minor: 0\n",
                        ),
                        "token" => change(),
                        "log" => tx
                            .send(b"3,10,5,-;NVRM: Xid (PCI:0000:01:00.0): 13, test")
                            .map(|_| ()),
                        "gap" => tx.send(b"\xff").map(|_| ()),
                        "save" => fs::create_dir(&tmp),
                        _ => unreachable!(),
                    }
                });
                assert!(called && result.is_err(), "{failure}");
            }
            assert_eq!(fs::read(&path).unwrap(), original);
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn sxm2_rejected_trials_leave_the_boot_store_unclaimed() {
        let dir = std::env::temp_dir().join(format!("sxm2-admit-{}", sys::current_pid()));
        let (mut b, _tx) = backend(&dir);
        let first = "0000:01:00.0";
        let second = "0000:02:00.0";
        let hw = add_card(&b, first, 0x1db1, 0);
        let peer = add_card(&b, second, 0x1db5, 1);
        fs::write(b.params_dir.join("v100_p0_gpc_ndiv_map"), "").unwrap();
        fs::write(
            b.params_dir.join("gv100_hbm_trial_bdf"),
            [first, second].join(","),
        )
        .unwrap();
        let bind = |b: &mut LinuxBackend, name: &str, target: &str| {
            let path = dir.join(name);
            let owner = StateLock::owner_in(&dir)?;
            let _profile = StateLock::acquire(&path)?;
            owner.bind_rail_store(&path, |store| admit_trial(b, store, target, false))
        };
        assert!(bind(&mut b, "wrong", first).is_err());
        let file = hw.join("sxm2_hbm_trial");
        fs::write(&file, word(1 << 16, DONE, 82).to_string()).unwrap();
        assert!(bind(&mut b, "wrong", first).is_err());
        fs::write(&file, word(1 << 16, READY, 65).to_string()).unwrap();
        assert!(bind(&mut b, "wrong", "0000:03:00.0").is_err());
        assert!(bind(&mut b, "wrong", "all").is_err());
        fs::write(
            peer.join("sxm2_hbm_trial"),
            word(2 << 16, READY, 65).to_string(),
        )
        .unwrap();
        fs::write(peer.join("temp1_input"), "70000").unwrap();
        assert!(bind(&mut b, "wrong", "all").is_err());
        fs::write(peer.join("temp1_input"), "46000").unwrap();
        bind(&mut b, "intended", "all").unwrap();
        assert!(bind(&mut b, "wrong", first).is_err());
        assert!(!dir.join("wrong").exists() && !dir.join("intended").exists());
        assert_eq!(read(&file).unwrap(), word(1 << 16, READY, 65));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sxm2_deferred_watch_requires_fresh_pci_absence_even_with_force() {
        let dir = std::env::temp_dir().join(format!("sxm2-defer-{}", sys::current_pid()));
        let (mut b, _tx) = backend(&dir);
        let live = "0000:01:00.0";
        let old = "0000:02:00.0";
        let hw = add_card(&b, live, 0x1db1, 0);
        add_card(&b, old, 0x1db5, 1);
        fs::remove_file(b.modprobe_dir.join("gpu.conf")).unwrap();
        let map = b.params_dir.join("v100_p0_gpc_ndiv_map");
        fs::write(&map, "02:00.0=152,0000:02:00.0=0").unwrap();
        fs::write(b.params_dir.join("gv100_hbm_trial_bdf"), live).unwrap();
        fs::write(
            hw.join("sxm2_hbm_trial"),
            word(1 << 16, READY, 65).to_string(),
        )
        .unwrap();
        let path = dir.join("profile");
        let mut store = ProfileStore::new();
        arm_rail_watch(&mut store, &path, &b.discover_gpus(), Some(old), true).unwrap();
        let slot = b.sys_pci_root.join(old);
        fs::remove_dir_all(&slot).unwrap();
        assert!(ready_card(&b, &store, live, true).is_err());
        reconcile_and_apply(&mut b, &mut store, Some(&path)).unwrap();
        let mut disk = ProfileStore::load(&path).unwrap();
        let id = disk
            .profiles
            .values()
            .find(|p| p.last_bdf == old)
            .unwrap()
            .id
            .clone();
        assert_eq!(disk.profiles[&id].rail_p0, RailP0::Deferred);
        ready_card(&b, &disk, live, false).unwrap();
        fs::create_dir(&slot).unwrap();
        assert!(ready_card(&b, &disk, live, true).is_err());
        fs::remove_dir(&slot).unwrap();
        fs::write(&map, "02:00.0=152").unwrap();
        assert!(ready_card(&b, &disk, live, true).is_err());
        fs::write(&map, "").unwrap();
        let p = disk.profiles.get_mut(&id).unwrap();
        p.testing_domain = ClockDomain::Hbm;
        p.testing_ndiv = 70;
        assert!(ready_card(&b, &disk, live, true).is_err());
        add_card(&b, "0000:03:00.0", 0x1db5, 1);
        fs::remove_file(b.modprobe_dir.join("gpu.conf")).unwrap();
        assert!(ready_card(&b, &store, live, true).is_err());
        assert_eq!(fs::read_to_string(map).unwrap(), "");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sxm2_child_errors_reap_before_cancel_or_leave_expiry_to_the_driver() {
        let g = card(0x1db1);
        let path = std::env::temp_dir().join(format!("sxm2-exit-{}", sys::current_pid()));
        let token = 1 << 16;
        for (fail_poll, uncertain) in [(false, false), (true, false), (true, true)] {
            fs::write(&path, format!("{}\n", word(token, PROBE, 70))).unwrap();
            let mut session = Session {
                path: path.clone(),
                token,
                armed: true,
                confirmed: None,
                gpu: &g,
            };
            // A real, blocked process with no GPU access. The parent keeps
            // stdin open until the wait path has requested termination.
            let mut child = Command::new("/bin/sh")
                .args(["-c", "read line"])
                .stdin(Stdio::piped())
                .spawn()
                .unwrap();
            let mut first = true;
            let error = session
                .await_exit(&mut child, Duration::ZERO, |child| {
                    if uncertain || (fail_poll && std::mem::take(&mut first)) {
                        Err(io::Error::other("injected wait error"))
                    } else {
                        child.try_wait()
                    }
                })
                .unwrap_err();
            assert_eq!(error.to_string().contains("exit unconfirmed"), uncertain);
            if !uncertain {
                assert!(child.try_wait().unwrap().is_some());
            }
            drop(session);
            child.wait().unwrap();
            let expected = if uncertain { PROBE } else { ABORT };
            assert_eq!(read(&path).unwrap(), word(token, expected, 70));
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn sxm2_completed_cards_are_identified_on_every_boundary_failure() {
        let dir = std::env::temp_dir().join(format!("sxm2-boundary-{}", sys::current_pid()));
        let (mut b, _tx) = backend(&dir);
        let list = ["0000:01:00.0".to_owned(), "0000:02:00.0".to_owned()];
        let hw = add_card(&b, &list[0], 0x1db1, 0);
        let other = add_card(&b, &list[1], 0x1db5, 1);
        fs::write(b.params_dir.join("gv100_hbm_trial_bdf"), list.join(",")).unwrap();
        let cards = [
            (selected(&b, &list[0]).unwrap(), 1 << 16, 74),
            (selected(&b, &list[1]).unwrap(), 2 << 16, 82),
        ];
        let file = hw.join("sxm2_hbm_trial");
        fs::write(&file, word(1 << 16, DONE, 74).to_string()).unwrap();
        fs::write(hw.join("mem_clock_mhz"), "999").unwrap();
        fs::write(
            other.join("sxm2_hbm_trial"),
            word(2 << 16, READY, 65).to_string(),
        )
        .unwrap();
        check_boundary(&mut b, &list, &cards, 1, true).unwrap();
        for fault in 0..3 {
            match fault {
                0 => fs::write(hw.join("temp1_input"), "70000").unwrap(),
                1 => fs::remove_file(&file).unwrap(),
                _ => fs::remove_file(b.sys_pci_root.join(&list[0]).join("driver")).unwrap(),
            }
            let err = check_boundary(&mut b, &list, &cards, 1, true).unwrap_err();
            let text = err.to_string();
            assert!(text.contains("0000:01:00.0: driver confirmed HBM NDIV 74 (DONE)"));
            assert!(text.contains("no factory restore requested"));
            assert!(!text.contains("NDIV 82"));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sxm2_four_cards_preflight_and_stop_on_identity_change() {
        four_card_batch(None);
    }

    #[test]
    fn sxm2_completed_cards_are_identified_on_a_later_probe_error() {
        four_card_batch(Some(2));
    }

    fn four_card_batch(fail_at: Option<usize>) {
        let dir =
            std::env::temp_dir().join(format!("sxm2-four-{}-{fail_at:?}", sys::current_pid()));
        let (mut b, _tx) = backend(&dir);
        let list = [
            "0000:03:00.0",
            "0000:04:00.0",
            "0000:01:00.0",
            "0000:02:00.0",
        ];
        fs::create_dir_all(&b.params_dir).unwrap();
        fs::write(b.params_dir.join("gv100_hbm_trial_bdf"), list.join(",")).unwrap();
        let mut store = ProfileStore::new();
        let path = dir.join("profile");
        let mut endpoints = Vec::new();
        for (i, &bdf) in list.iter().enumerate() {
            let hw = add_card(&b, bdf, if i < 2 { 0x1db1 } else { 0x1db5 }, i as u32);
            let file = hw.join("sxm2_hbm_trial");
            fs::write(&file, word((i as u64 + 1) << 16, READY, 65).to_string()).unwrap();
            endpoints.push(file);
        }
        batch(&mut b, &mut store, None, false, |_, _| panic!("dry run")).unwrap();
        assert!(store.profiles.is_empty());
        fs::write(&endpoints[3], word(1 << 16, READY, 65).to_string()).unwrap();
        assert!(batch(&mut b, &mut store, Some(&path), false, |_, _| panic!(
            "duplicate nonce"
        ))
        .is_err());
        assert!(!path.exists());
        fs::write(&endpoints[3], word(4 << 16, READY, 65).to_string()).unwrap();
        let steps = [65, 70, 74, 78, 80, 82];
        let mut plans = [steps.as_slice(); 4];
        if fail_at.is_some() {
            // Different per-card limits catch accidental reuse of the last divider.
            let first = selected(&b, list[0]).unwrap();
            let mut profile = GpuProfile::new_for_gpu(&first);
            profile.record_bad_hbm(78);
            store.profiles.insert(first.id, profile);
            plans[0] = &steps[..3];
        }
        let completed = fail_at.unwrap_or(list.len());
        let mut seen = Vec::new();
        thread::scope(|s| {
            let owner = s.spawn(|| {
                for (i, file) in endpoints.iter().take(completed).enumerate() {
                    let slot = driver::Mailbox::new();
                    let mut lease = driver::Lease::open(&slot, (i as u64 + 1) << 16).unwrap();
                    let mut current = 65u8;
                    let points = plans[i];
                    for &target in points.iter().skip(1).chain(points.last()) {
                        let start = Instant::now();
                        let command = loop {
                            let v = read(file).unwrap();
                            if v != slot.status() {
                                break v;
                            }
                            assert!(start.elapsed() < Duration::from_secs(5));
                            thread::sleep(Duration::from_millis(2));
                        };
                        assert!(slot.submit(command, 1));
                        assert!(lease.observe(current, 2));
                        if lease.advancing(current, 2) {
                            assert!(lease.applied(current, target as u8, 3));
                            current = target as u8;
                            fs::write(
                                file.with_file_name("mem_clock_mhz"),
                                format!("{}", target * 27 / 2),
                            )
                            .unwrap();
                        }
                        let tmp = file.with_file_name("reply");
                        fs::write(&tmp, format!("{}\n", slot.status())).unwrap();
                        fs::rename(tmp, file).unwrap();
                    }
                    assert!(!slot.pending());
                }
            });
            let result = batch(&mut b, &mut store, Some(&path), false, |session, status| {
                if fail_at.is_some_and(|i| session.gpu.bdf == list[i]) {
                    assert_eq!(status as u8, 65);
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "probe failed"));
                }
                seen.push((session.gpu.bdf.clone(), status as u8));
                Ok(800.0)
            });
            owner.join().unwrap();
            if let Some(i) = fail_at {
                let err = result.unwrap_err();
                assert_eq!(err.kind(), io::ErrorKind::TimedOut);
                let text = err.to_string();
                assert_eq!(text.matches("(DONE)").count(), i);
                for (bdf, plan) in list[..i].iter().zip(plans) {
                    let n = plan.last().unwrap();
                    assert!(text.contains(&format!("{bdf}: driver confirmed HBM NDIV {n} (DONE)")));
                }
                assert!(text.ends_with(&format!("{}: probe failed", list[i])));
                assert!(list[i + 1..].iter().all(|bdf| !text.contains(bdf)));
                let saved = ProfileStore::load(&path).unwrap();
                let failed = &saved.profiles[&selected(&b, list[i]).unwrap().id];
                assert_eq!(
                    (failed.testing_domain, failed.testing_ndiv),
                    (ClockDomain::Hbm, 65)
                );
            } else {
                result.unwrap();
            }
        });
        assert_eq!(
            store.profiles.len(),
            completed + usize::from(fail_at.is_some())
        );
        let mut probes = seen.into_iter();
        for (&bdf, plan) in list.iter().zip(plans).take(completed) {
            let g = selected(&b, bdf).unwrap();
            assert_eq!(store.profiles[&g.id].hbm_ndiv, *plan.last().unwrap());
            for &step in plan {
                assert_eq!(probes.next(), Some((bdf.to_owned(), step as u8)));
            }
        }
        assert!(probes.next().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sxm2_linux_backend_and_driver_agree_on_steps_commit_and_abort() {
        for (device, abort, fail_save, hot_after_done) in [
            (0x1db1, false, false, false),
            (0x1db5, false, false, false),
            (0x1db1, true, false, false),
            (0x1db5, false, true, false),
            (0x1db1, false, false, true),
        ] {
            let dir = std::env::temp_dir()
                .join(format!("sxm2-link-{}-{device}-{abort}", sys::current_pid()));
            let (mut b, _tx) = backend(&dir);
            let bdf = "0000:01:00.0";
            let hw = add_card(&b, bdf, device, 0);
            fs::write(b.params_dir.join("gv100_hbm_trial_bdf"), bdf).unwrap();
            let g = selected(&b, bdf).unwrap();
            let path = endpoint(&b, &g).unwrap();
            let state = dir.join("profile");
            let mut store = ProfileStore::new();
            let slot = driver::Mailbox::new();
            let mut lease = driver::Lease::open(&slot, 0xfedc_ba98_7654_0000).unwrap();
            let publish = || {
                let tmp = hw.join("reply");
                fs::write(&tmp, format!("{}\n", slot.status())).unwrap();
                fs::rename(tmp, &path).unwrap();
            };
            publish();
            assert_eq!(policy_name(&b, &g), "trial-ready");
            let selector = b.params_dir.join("gv100_hbm_trial_bdf");
            for bad in ["*", "01:00.0", "0000:01:00.0,", "0000:01:00.0,0000:01:00.0"] {
                fs::write(&selector, bad).unwrap();
                assert!(selected(&b, bdf).is_err());
            }
            fs::write(&selector, bdf).unwrap();
            calibrate_with_probe(&mut b, &mut store, None, bdf, false, |_, _| {
                panic!("dry run launched a probe")
            })
            .unwrap();
            assert!(store.profiles.is_empty());
            assert_eq!(read(&path).unwrap(), slot.status());
            let points = g.sxm2_points();
            let mut seen = Vec::new();
            thread::scope(|s| {
                let owner = s.spawn(|| {
                    let mut current = 65u8;
                    for &target in points.iter().skip(1).chain(points.last()) {
                        let start = Instant::now();
                        let command = loop {
                            let v = read(&path).unwrap();
                            if v != slot.status() {
                                break v;
                            }
                            assert!(start.elapsed() < Duration::from_secs(5), "missing command");
                            thread::sleep(Duration::from_millis(2));
                        };
                        assert!(slot.submit(command, 1));
                        if lease.cancelled(current, 2) {
                            return true;
                        }
                        assert!(lease.observe(current, 2));
                        if lease.advancing(current, 2) {
                            assert!(lease.applied(current, target as u8, 3));
                            current = target as u8;
                            fs::write(hw.join("mem_clock_mhz"), format!("{}", target * 27 / 2))
                                .unwrap();
                        } else if hot_after_done {
                            fs::write(hw.join("temp1_input"), "70000").unwrap();
                        } else if fail_save {
                            // Block just the final temporary file, after the
                            // breadcrumb and COMMIT were both observed.
                            fs::create_dir(dir.join(format!("profile.tmp.{}", sys::current_pid())))
                                .unwrap();
                        }
                        publish();
                    }
                    false
                });
                let result = calibrate_with_probe(
                    &mut b,
                    &mut store,
                    Some(&state),
                    bdf,
                    false,
                    |session, status| {
                        assert_eq!(session.gpu, &g);
                        assert_eq!(status, slot.status());
                        let n = u16::from(status as u8);
                        seen.push(n);
                        if abort && n == 70 {
                            return Err(io::Error::other("probe failed"));
                        }
                        Ok(800.0)
                    },
                );
                assert_eq!(owner.join().unwrap(), abort);
                assert_eq!(
                    result.is_err(),
                    abort || fail_save || hot_after_done,
                    "{result:?}"
                );
                if fail_save || hot_after_done {
                    let message = result.unwrap_err().to_string();
                    assert!(
                        message.contains("confirmed HBM NDIV 82 (DONE)"),
                        "{message}"
                    );
                    assert!(message.contains("no factory restore requested"));
                    assert_eq!(read(&path).unwrap(), slot.status());
                    assert_eq!((slot.status() >> 8) & 255, DONE);
                }
            });
            let saved = ProfileStore::load(&state).unwrap();
            let p = &saved.profiles[&g.id];
            if fail_save || hot_after_done || abort {
                assert_eq!(p.rail_hbm_nonce, Some(0xfedc_ba98_7654));
                fs::write(b.params_dir.join("v100_p0_gpc_ndiv_map"), "").unwrap();
                assert!(FactoryEvidence::admit(&mut b, &saved, bdf).is_err());
            } else {
                assert_eq!(p.rail_hbm_nonce, None);
            }
            if fail_save || hot_after_done {
                assert_eq!(p, &store.profiles[&g.id]);
                assert_eq!((p.hbm_ndiv, p.testing_ndiv), (80, 82));
                assert_eq!(p.testing_domain, ClockDomain::Hbm);
                assert!(candidates(&g, &saved, true).is_err());
            } else if abort {
                assert_eq!(seen, [65, 70]);
                assert_eq!((p.hbm_ndiv, p.testing_ndiv), (65, 70));
            } else {
                assert_eq!(seen, points);
                assert_eq!(p.hbm_ndiv, *points.last().unwrap());
                assert_eq!(policy_name(&b, &g), "trial-confirmed");
            }
            lease.close();
            fs::remove_dir_all(dir).unwrap();
        }
    }

    fn card(device: u16) -> DiscoveredGpu {
        DiscoveredGpu {
            id: "dsn:0000000000000001".into(),
            bdf: "0000:01:00.0".into(),
            dsn: Some(1),
            uuid: None,
            minor: Some(0),
            pci_device: device,
            family: GpuFamily::Gv100,
        }
    }

    #[test]
    fn sxm2_hbm_crash_preserves_previous_measurement_and_blocks_force() {
        let g = card(0x1db1);
        let mut store = ProfileStore::new();
        let mut p = GpuProfile::new_for_gpu(&g);
        p.gpc_ndiv = 160;
        p.gpc_min_bad_ndiv = 164;
        store.profiles.insert(g.id.clone(), p);
        let path = std::env::temp_dir().join(format!("trial-crash-{}", sys::current_pid()));
        let points = candidates(&g, &store, false).unwrap();
        assert_eq!(points, [65, 70, 74, 78, 80, 82]);
        let result = run_ladder(&g, 1 << 16, &mut store, &path, &points, |_, _, n, _| {
            let disk = ProfileStore::load(&path).unwrap();
            assert_eq!(disk.profiles[&g.id].testing_ndiv, n);
            assert_eq!(disk.profiles[&g.id].rail_hbm_nonce, Some(1));
            if n == 78 {
                return Err(io::Error::other("interrupted"));
            }
            Ok(750.0)
        });
        assert!(result.is_err());
        let disk = ProfileStore::load(&path).unwrap();
        let p = &disk.profiles[&g.id];
        assert_eq!(
            (p.hbm_ndiv, p.testing_ndiv, p.testing_domain),
            (74, 78, ClockDomain::Hbm)
        );
        assert_eq!((p.gpc_ndiv, p.gpc_min_bad_ndiv), (160, 164));
        assert!(candidates(&g, &disk, true).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn sxm2_hbm_bad_step_is_specific_to_one_card_not_its_pci_id() {
        let g = card(0x1db1);
        let mut peer = g.clone();
        peer.id = "dsn:0000000000000002".into();
        peer.dsn = Some(2);
        peer.bdf = "0000:02:00.0".into();
        let mut store = ProfileStore::new();
        let mut p = GpuProfile::new_for_gpu(&g);
        p.record_bad_hbm(78);
        store.profiles.insert(g.id.clone(), p);
        assert_eq!(candidates(&g, &store, true).unwrap(), [65, 70, 74]);
        assert_eq!(
            candidates(&peer, &store, false).unwrap(),
            [65, 70, 74, 78, 80, 82]
        );
        assert!(card(0x1db4).sxm2_points().is_empty());
    }

    #[test]
    fn sxm2_hbm_blacklist_caps_successful_run_and_never_certifies_gpc() {
        let g = card(0x1db5);
        let mut store = ProfileStore::new();
        let mut p = GpuProfile::new_for_gpu(&g);
        p.record_bad_hbm(82);
        store.profiles.insert(g.id.clone(), p);
        let path = std::env::temp_dir().join(format!("trial-good-{}", sys::current_pid()));
        let points = candidates(&g, &store, true).unwrap();
        assert_eq!(points, [65, 70, 74, 78, 80]);
        run_ladder(&g, 1 << 16, &mut store, &path, &points, |_, _, n, last| {
            assert_eq!(last, n == 80);
            Ok(f32::from(n) * 10.0)
        })
        .unwrap();
        let disk = ProfileStore::load(&path).unwrap();
        let p = &disk.profiles[&g.id];
        assert_eq!(
            (p.hbm_ndiv, p.hbm_min_bad_ndiv, p.testing_ndiv),
            (80, 82, 0)
        );
        assert_eq!(p.status, ProfileStatus::Unprofiled);
        assert!(candidates(&card(0x1db1), &disk, true).is_err());
        fs::remove_file(path).unwrap();
    }
}
