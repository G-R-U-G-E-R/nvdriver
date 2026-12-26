//! Sysfs module-parameter map I/O, modprobe override detection, and idle-GPU checks.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use crate::gpu::{parse_bdf_parts, GpuFamily};

pub const SYSFS_PARAMS_DIR: &str = "/sys/module/nvidia_rs/parameters";
pub const MODPROBE_DIR: &str = "/etc/modprobe.d";
/// Kernel `module_param_string(..., 256)` max payload length (excluding NUL).
pub const MAX_MAP_BYTES: usize = 255;

/// A PCI BDF selector matching the kernel's `hbm_clock::parse_bdf_entry_bytes` semantics.
///
/// `domain = Some(d)` matches only PCI domain `d` (`dddd:bb:dd.f`);
/// `domain = None` is a domainless wildcard (`bb:dd.f`) that matches any PCI domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BdfSelector {
    pub domain: Option<u16>,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

impl BdfSelector {
    pub fn parse(raw: &str) -> Option<Self> {
        let (domain, bus, dev, func) = parse_bdf_parts(raw)?;
        Some(Self {
            domain,
            bus,
            dev,
            func,
        })
    }

    pub fn parse_exact(canonical_bdf: &str) -> Option<Self> {
        let sel = Self::parse(canonical_bdf)?;
        sel.domain?;
        Some(sel)
    }

    /// True if this selector matches `canonical_bdf` under the kernel's rules.
    pub fn matches_bdf(&self, canonical_bdf: &str) -> bool {
        let Some((Some(dom), bus, dev, func)) = parse_bdf_parts(canonical_bdf) else {
            return false;
        };
        self.domain.is_none_or(|d| d == dom)
            && self.bus == bus
            && self.dev == dev
            && self.func == func
    }

    /// True if this selector is an explicit-domain entry for the exact same address.
    pub fn is_exact_bdf(&self, canonical_bdf: &str) -> bool {
        let Some((Some(dom), bus, dev, func)) = parse_bdf_parts(canonical_bdf) else {
            return false;
        };
        self.domain == Some(dom) && self.bus == bus && self.dev == dev && self.func == func
    }

    /// Formats the selector preserving whether it is domain-specific or domainless.
    pub fn format(&self) -> String {
        match self.domain {
            Some(dom) => format!(
                "{dom:04x}:{:02x}:{:02x}.{:x}",
                self.bus, self.dev, self.func
            ),
            None => format!("{:02x}:{:02x}.{:x}", self.bus, self.dev, self.func),
        }
    }
}

/// Ordered kernel `*_ndiv_map` entry list preserving explicit vs domainless selectors and
/// last-match precedence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BdfClockMap {
    pub entries: Vec<(BdfSelector, u16)>,
    /// True if `parse` dropped any non-empty malformed comma-separated token (e.g. `,bad`) that
    /// the kernel hashes (`hash_bdf_clock_map_bytes_for_domain`) but `format_checked` does not
    /// re-emit.
    pub has_malformed_tokens: bool,
}

/// Trims ASCII whitespace only, matching the kernel's `trim_ascii` so non-ASCII spaces such as
/// U+00A0 (no-break space) that the kernel rejects are not normalized into active entries.
fn ascii_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_ascii_whitespace())
}

impl BdfClockMap {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Parses a kernel `*_ndiv_map` string like `"0000:81:00.0=82, 82:00.0 = 65"` in order,
    /// splitting on commas only (matching `hbm_clock::parse_bdf_clock_override_bytes`) and
    /// preserving explicit-domain vs domainless wildcard selectors.
    pub fn parse(raw: &str) -> Self {
        let mut entries = Vec::new();
        let mut has_malformed_tokens = false;
        for token in ascii_trim(raw).split(',') {
            let tok = ascii_trim(token);
            if tok.is_empty() {
                continue;
            }
            let Some((k, v)) = tok.split_once('=') else {
                has_malformed_tokens = true;
                continue;
            };
            let key = ascii_trim(k);
            if key.is_empty()
                || !key
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
            {
                has_malformed_tokens = true;
                continue;
            }
            let Some(sel) = BdfSelector::parse(key) else {
                has_malformed_tokens = true;
                continue;
            };
            // Match kernel `hbm_clock::parse_dec_u32`: accept ASCII decimal digits only (reject `+82`).
            let v_trimmed = ascii_trim(v);
            if v_trimmed.is_empty() || !v_trimmed.bytes().all(|b| b.is_ascii_digit()) {
                has_malformed_tokens = true;
                continue;
            }
            if let Ok(val) = v_trimmed.parse::<u16>() {
                entries.push((sel, val));
            } else {
                has_malformed_tokens = true;
            }
        }
        Self {
            entries,
            has_malformed_tokens,
        }
    }

    /// Evaluates the effective kernel override for `canonical_bdf` (last-match wins,
    /// matching `hbm_clock::parse_bdf_clock_override_bytes`).
    pub fn effective_value(&self, canonical_bdf: &str) -> Option<u16> {
        let mut matched = None;
        for (sel, val) in &self.entries {
            if sel.matches_bdf(canonical_bdf) {
                matched = Some(*val);
            }
        }
        matched
    }

    /// True if writing `written` (formatted via `format_checked`, which emits only parsed entries)
    /// produces the same canonical kernel map hash as raw `self` for `canonical_bdf`'s PCI domain
    /// (matching `hbm_clock::hash_bdf_clock_map_bytes_for_domain`).
    ///
    /// Returns `false` if `self` contained malformed tokens that the kernel hashed but writing
    /// `written` strips.
    pub fn same_kernel_hbm_hash_for_bdf(&self, written: &Self, canonical_bdf: &str) -> bool {
        if self.has_malformed_tokens {
            return false;
        }
        let default_dom = parse_bdf_parts(canonical_bdf)
            .and_then(|p| p.0)
            .unwrap_or(0);
        let canonical = |map: &Self| {
            let mut items: Vec<(u16, u8, u8, u8, u8)> = map
                .entries
                .iter()
                .map(|(sel, val)| {
                    (
                        sel.domain.unwrap_or(default_dom),
                        sel.bus,
                        sel.dev,
                        sel.func,
                        (*val).min(255) as u8,
                    )
                })
                .collect();
            items.sort_unstable();
            items
        };
        canonical(self) == canonical(written)
    }

    /// Returns the last explicit-domain entry for `canonical_bdf` (ignoring domainless wildcards).
    pub fn exact_value(&self, canonical_bdf: &str) -> Option<u16> {
        let mut matched = None;
        for (sel, val) in &self.entries {
            if sel.is_exact_bdf(canonical_bdf) {
                matched = Some(*val);
            }
        }
        matched
    }

    /// Sets an explicit-domain entry for `canonical_bdf` while preserving all other entries
    /// (including domainless wildcards for other domains) and kernel last-match precedence.
    pub fn set_exact(&mut self, canonical_bdf: &str, val: u16) -> io::Result<()> {
        let target = BdfSelector::parse_exact(canonical_bdf).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid canonical PCI BDF: {canonical_bdf}"),
            )
        })?;
        // Check if a domainless wildcard matching this BDF exists anywhere in the map.
        let has_matching_wildcard = self
            .entries
            .iter()
            .any(|(sel, _)| sel.domain.is_none() && sel.matches_bdf(canonical_bdf));
        if has_matching_wildcard {
            // Avoid a no-op selector reorder when the effective value for `canonical_bdf`
            // already equals `val`, preventing unnecessary shared-map generation bumps.
            if self.effective_value(canonical_bdf) == Some(val) {
                return Ok(());
            }
            // Remove any prior exact entry for `target` and append at the end so this exact
            // entry wins over the wildcard for `canonical_bdf` without altering other domains.
            self.entries.retain(|(sel, _)| *sel != target);
            self.entries.push((target, val));
            return Ok(());
        }
        // No wildcard affects this BDF: deduplicate exact entries and update in place if present.
        let mut updated = false;
        let mut next = Vec::with_capacity(self.entries.len() + 1);
        for (sel, existing) in self.entries.drain(..) {
            if sel == target {
                if !updated {
                    next.push((target, val));
                    updated = true;
                }
            } else {
                next.push((sel, existing));
            }
        }
        if !updated {
            next.push((target, val));
        }
        self.entries = next;
        Ok(())
    }

    /// Removes explicit-domain entries for `canonical_bdf` without altering other entries or
    /// domainless wildcards. Returns `true` if any entry was removed.
    pub fn remove_exact(&mut self, canonical_bdf: &str) -> bool {
        let before = self.entries.len();
        self.entries
            .retain(|(sel, _)| !sel.is_exact_bdf(canonical_bdf));
        self.entries.len() != before
    }

    /// Appends all entries from `other` (preserving last-match order across modprobe files).
    pub fn extend_from(&mut self, other: Self) {
        self.entries.extend(other.entries);
    }

    /// Formats the map preserving exact selectors and last-match order.
    /// Returns an error if the formatted string would exceed the kernel's 255-byte limit
    /// rather than truncating or changing any selector's matching semantics.
    pub fn format_checked(&self) -> io::Result<String> {
        let mut out = String::new();
        for (sel, val) in &self.entries {
            let piece = format!("{}={val}", sel.format());
            let sep = usize::from(!out.is_empty());
            if out.len() + sep + piece.len() > MAX_MAP_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "clock map exceeds kernel {MAX_MAP_BYTES}-byte limit ({} entries)",
                        self.entries.len()
                    ),
                ));
            }
            if !out.is_empty() {
                out.push(',');
            }
            out.push_str(&piece);
        }
        Ok(out)
    }
}

/// Classification of a sysfs map write failure so crash-breadcrumb recovery can distinguish
/// confirmed rejection (candidate never reached the driver) from an uncertain/interrupted write.
#[derive(Debug)]
pub struct SysfsWriteError {
    pub confirmed_not_applied: bool,
    pub io_error: io::Error,
}

impl SysfsWriteError {
    pub fn rejected(io_error: io::Error) -> Self {
        Self {
            confirmed_not_applied: true,
            io_error,
        }
    }

    pub fn uncertain(io_error: io::Error) -> Self {
        Self {
            confirmed_not_applied: false,
            io_error,
        }
    }
}

/// Manual user overrides discovered in `/etc/modprobe.d/*.conf`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManualOverrides {
    /// Set of parameter names explicitly configured by the administrator (e.g. `"v100_hbm_ndiv"`).
    pub global_params: Vec<String>,
    /// Per-parameter explicit BDF / wildcard locks from `*_map=` options.
    pub mapped_bdfs: BTreeMap<String, BdfClockMap>,
}

impl ManualOverrides {
    /// True if the administrator explicitly pinned `param` globally or via a matching map entry
    /// (including domainless wildcards such as `81:00.0=74`).
    pub fn is_locked(
        &self,
        global_param: Option<&str>,
        map_param: Option<&str>,
        bdf: &str,
    ) -> bool {
        if let Some(gp) = global_param {
            if self.global_params.iter().any(|p| p == gp) {
                return true;
            }
        }
        if let Some(mp) = map_param {
            if self
                .mapped_bdfs
                .get(mp)
                .is_some_and(|m| m.effective_value(bdf).is_some())
            {
                return true;
            }
        }
        false
    }
}

/// Parses `options nvidia_rs ...` lines from a modprobe config snippet.
pub fn parse_modprobe_overrides(text: &str) -> ManualOverrides {
    let mut out = ManualOverrides::default();
    parse_modprobe_into(text, &mut out);
    out
}

fn parse_modprobe_into(text: &str, out: &mut ManualOverrides) {
    let mut logical = String::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(cont) = line.strip_suffix('\\') {
            logical.push_str(cont);
            logical.push(' ');
            continue;
        }
        logical.push_str(line);
        parse_modprobe_logical_line(&logical, out);
        logical.clear();
    }
    if !logical.is_empty() {
        parse_modprobe_logical_line(&logical, out);
    }
}

/// Parses an unsigned integer parameter using Linux kernel `kstrtouint(s, 0, ...)` syntax
/// (decimal, `0x`/`0X` hexadecimal, or leading-`0` octal).
fn parse_kernel_uint(val: &str) -> Option<u32> {
    if let Some(hex) = val.strip_prefix("0x").or_else(|| val.strip_prefix("0X")) {
        (!hex.is_empty()).then(|| u32::from_str_radix(hex, 16).ok())?
    } else if let Some(oct) = val.strip_prefix('0').filter(|s| !s.is_empty()) {
        u32::from_str_radix(oct, 8).ok()
    } else {
        val.parse::<u32>().ok()
    }
}

/// Splits module options like the kernel's `next_arg`: whitespace inside `"..."` stays part of
/// the same argument.
fn split_module_args(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = None;
    let mut in_quote = false;
    for (i, c) in line.char_indices() {
        // isspace() in the kernel also takes \v
        if (c.is_ascii_whitespace() || c == '\x0b') && !in_quote {
            if let Some(s) = start.take() {
                out.push(&line[s..i]);
            }
            continue;
        }
        if start.is_none() {
            start = Some(i);
        }
        if c == '"' {
            in_quote = !in_quote;
        }
    }
    if let Some(s) = start {
        out.push(&line[s..]);
    }
    out
}

fn parse_modprobe_logical_line(line: &str, out: &mut ManualOverrides) {
    let mut tokens = split_module_args(line).into_iter();
    if tokens.next() != Some("options") {
        return;
    }
    let Some(module) = tokens.next() else {
        return;
    };
    if module != "nvidia_rs" && module != "nvidia-rs" {
        return;
    }
    for tok in tokens {
        let Some((raw_key, raw_val)) = tok.split_once('=') else {
            continue;
        };
        // the kernel's parameq treats '-' and '_' in parameter names as equal
        let key = raw_key.replace('-', "_");
        let key = key.as_str();
        let val = raw_val.trim_matches(['"', '\'']);
        match key {
            "v100_hbm_ndiv" | "p100_hbm_ndiv" | "ga100_hbm_ndiv" => {
                // Any explicit admin setting in modprobe.d — including `0` / `0x0` (stock HBM
                // clocks, as documented in the README) — locks HBM auto-tuning.
                if parse_kernel_uint(val).is_some() && !out.global_params.iter().any(|p| p == key) {
                    out.global_params.push(key.to_string());
                }
            }
            "v100_p0_gpc_ndiv" => {
                // `511` (`AUTO_VBIOS_GPC_NDIV`) is the kernel default; `0` / `0x0` explicitly
                // disables normal P0 GPC boost (boot 555 MHz), so any value != 511 locks tuning.
                // The kernel applies the last assignment, so a later `511` clears the lock.
                if let Some(n) = parse_kernel_uint(val) {
                    out.global_params.retain(|p| p != key);
                    if n != 511 {
                        out.global_params.push(key.to_string());
                    }
                }
            }
            "v100_hbm_ndiv_map"
            | "v100_p0_gpc_ndiv_map"
            | "p100_hbm_ndiv_map"
            | "ga100_hbm_ndiv_map" => {
                let parsed = BdfClockMap::parse(val);
                if !parsed.is_empty() {
                    out.mapped_bdfs
                        .entry(key.to_string())
                        .or_default()
                        .extend_from(parsed);
                }
            }
            _ => {}
        }
    }
}

/// Loads all manual `nvidia_rs` parameter overrides from `modprobe_dir` (`/etc/modprobe.d`).
pub fn load_modprobe_overrides(modprobe_dir: &Path) -> ManualOverrides {
    let mut combined = ManualOverrides::default();
    let Ok(entries) = fs::read_dir(modprobe_dir) else {
        return combined;
    };
    let mut paths: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("conf"))
        .collect();
    paths.sort();
    for path in paths {
        if let Ok(text) = fs::read_to_string(&path) {
            parse_modprobe_into(&text, &mut combined);
        }
    }
    combined
}

/// Reads a sysfs parameter string under `params_dir`, propagating I/O errors.
pub fn read_param(params_dir: &Path, name: &str) -> io::Result<String> {
    fs::read_to_string(params_dir.join(name)).map(|s| s.trim().to_string())
}

/// A fixed rail has a live GPC ceiling but no live HBM ladder. Changing even
/// one HBM selector may permanently return that card to stock for this boot.
/// An older driver without either switch uses the original interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClockMode {
    #[default]
    Standard,
    Sxm2Rail,
}

impl ClockMode {
    pub fn detect(params: &Path) -> io::Result<Self> {
        let mut enabled = None;
        for name in ["gv100_sxm2_rail", "gv100_native_pmgr"] {
            let raw = match read_param(params, name) {
                Ok(v) => v,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            let value = match raw.to_ascii_lowercase().as_str() {
                "1" | "true" | "y" => true,
                "0" | "false" | "n" => false,
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, name)),
            };
            if enabled.replace(value).is_some_and(|old| old != value) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "conflicting GV100 clock owners",
                ));
            }
        }
        Ok(if enabled == Some(true) {
            Self::Sxm2Rail
        } else {
            Self::Standard
        })
    }

    pub fn is_rail(self, family: GpuFamily) -> bool {
        self == Self::Sxm2Rail && family == GpuFamily::Gv100
    }

    pub fn pmu_volt(self, requested: bool) -> bool {
        self == Self::Standard && requested
    }

    /// Also used for stale BDF retirement and reset, which may have no live GPU.
    pub fn protect_hbm(self, locks: &mut ManualOverrides) {
        if self == Self::Sxm2Rail {
            let global = "v100_hbm_ndiv";
            if !locks.global_params.iter().any(|k| k == global) {
                locks.global_params.push(global.into());
            }
        }
    }

    pub fn check_write(self, param: &str, map: &BdfClockMap) -> io::Result<()> {
        if self == Self::Sxm2Rail && Some(param) == GpuFamily::Gv100.hbm_map_param() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "SXM2 HBM is boot-selected; the driver owns runtime rollback",
            ));
        }
        if self == Self::Sxm2Rail
            && Some(param) == GpuFamily::Gv100.gpc_map_param()
            && (map.has_malformed_tokens
                || map
                    .entries
                    .iter()
                    .any(|(_, v)| *v != 0 && !(18..=GpuFamily::Gv100.safe_gpc_ndiv()).contains(v)))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid SXM2 GPC map",
            ));
        }
        Ok(())
    }
}

/// Writes a sysfs parameter string under `params_dir`, classifying whether a failure
/// occurred before the driver accepted the write (`confirmed_not_applied`).
///
/// When `value` is empty (clearing the last map entry), sends `"\n"` so the kernel's sysfs
/// `store` handler is invoked (a 0-byte `write_all` is a no-op that leaves the old value intact);
/// non-empty payloads are written verbatim so 255-byte maps fit within `module_param_string`.
pub fn write_param_classified(
    params_dir: &Path,
    name: &str,
    value: &str,
) -> Result<(), SysfsWriteError> {
    let mut file = OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(params_dir.join(name))
        .map_err(SysfsWriteError::rejected)?;
    let payload: &[u8] = if value.is_empty() {
        b"\n"
    } else {
        value.as_bytes()
    };
    file.write_all(payload).map_err(|e| {
        if matches!(
            e.kind(),
            io::ErrorKind::InvalidInput
                | io::ErrorKind::PermissionDenied
                | io::ErrorKind::NotFound
                | io::ErrorKind::ReadOnlyFilesystem
        ) {
            SysfsWriteError::rejected(e)
        } else {
            SysfsWriteError::uncertain(e)
        }
    })
}

/// Reads the boolean `v100_pmu_volt` module parameter (defaults to `true` if absent).
pub fn read_v100_pmu_volt(params_dir: &Path) -> bool {
    !matches!(
        read_param(params_dir, "v100_pmu_volt").ok().as_deref(),
        Some("0" | "N" | "n" | "false" | "False")
    )
}

/// Identifies `nvidia-persistenced` by its resolved executable path rather than the mutable,
/// 15-character-truncated `/proc/<pid>/comm` string.
pub fn is_nvidia_persistenced(proc_pid_dir: &Path) -> bool {
    let Ok(exe) = fs::read_link(proc_pid_dir.join("exe")) else {
        return false;
    };
    let Some(exe_str) = exe.to_str() else {
        return false;
    };
    let exe_clean = exe_str.strip_suffix(" (deleted)").unwrap_or(exe_str);
    matches!(
        exe_clean,
        "/usr/bin/nvidia-persistenced"
            | "/usr/sbin/nvidia-persistenced"
            | "/bin/nvidia-persistenced"
            | "/sbin/nvidia-persistenced"
            | "/usr/local/bin/nvidia-persistenced"
            | "/usr/local/sbin/nvidia-persistenced"
    )
}

/// Scans `/proc/<pid>/fd/*` to see if any active workload process (excluding `ignore_pid`
/// and `nvidia-persistenced`) currently holds `/dev/nvidia<minor>` or
/// `/dev/nvidia-rs-rmapi-gpu<minor>` open.
///
/// Fails safe (returns `true` = busy) if `proc_root` cannot be read or any process's `fd`
/// directory is denied by permissions, so unknown process state is never treated as idle.
pub fn is_gpu_open_by_other_process(proc_root: &Path, minor: u32, ignore_pid: u32) -> bool {
    let target_compat = format!("/dev/nvidia{minor}");
    let target_native = format!("/dev/nvidia-rs-rmapi-gpu{minor}");
    let Ok(entries) = fs::read_dir(proc_root) else {
        return true;
    };
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == ignore_pid {
            continue;
        }
        // `nvidia-persistenced` holds device nodes open solely to keep driver state loaded
        // while GPUs are idle; identify it by executable path (not truncated/mutable `comm`).
        if is_nvidia_persistenced(&entry.path()) {
            continue;
        }
        let fds = match fs::read_dir(entry.path().join("fd")) {
            Ok(d) => d,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => return true,
        };
        for fd in fds.flatten() {
            let Ok(link) = fs::read_link(fd.path()) else {
                continue;
            };
            if let Some(s) = link.to_str() {
                if s == target_compat || s == target_native {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn rail_detection_and_write_guards_fail_closed() {
        let dir = std::env::temp_dir().join(format!("nvdriver-mode-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let rail = dir.join("gv100_sxm2_rail");
        let alias = dir.join("gv100_native_pmgr");
        assert_eq!(ClockMode::detect(&dir).unwrap(), ClockMode::Standard);
        fs::write(&alias, "Y\n").unwrap();
        assert_eq!(ClockMode::detect(&dir).unwrap(), ClockMode::Sxm2Rail);
        fs::write(&rail, "1").unwrap();
        let mode = ClockMode::detect(&dir).unwrap();
        assert_eq!(mode, ClockMode::Sxm2Rail);
        let map = BdfClockMap::parse("0000:01:00.0=172");
        assert!(mode.check_write("v100_p0_gpc_ndiv_map", &map).is_ok());
        assert!(mode.check_write("v100_hbm_ndiv_map", &map).is_err());
        for raw in ["01:00.0=173", "01:00.0=1", "01:00.0=160,bad"] {
            let map = BdfClockMap::parse(raw);
            assert!(mode.check_write("v100_p0_gpc_ndiv_map", &map).is_err());
        }
        fs::write(&rail, "N").unwrap();
        assert!(ClockMode::detect(&dir).is_err());
        fs::write(&alias, "0").unwrap();
        assert_eq!(ClockMode::detect(&dir).unwrap(), ClockMode::Standard);
        fs::write(&alias, "unknown").unwrap();
        assert!(ClockMode::detect(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn bdf_map_preserves_domain_selectors_and_last_match_precedence() {
        // Domainless `81:00.0=74` matches both domain 0 and domain 1; explicit `0000:81:00.0=82`
        // overrides only domain 0 while leaving domain 1 at 74. ASCII spaces around `=` are
        // accepted, while `+82` and Unicode NBSP (`\u{00a0}`) are rejected (matching the kernel).
        let mut map = BdfClockMap::parse(
            "81:00.0 = 74, 0000:B3:00.0 = 65, 0000:82:00.0 = +82, 0000:83:00.0 =\u{00a0}70, 0000:84:00.0\u{00a0} = 74, +0000:85:00.0 = 74",
        );
        assert_eq!(map.effective_value("0000:81:00.0"), Some(74));
        assert_eq!(map.effective_value("0001:81:00.0"), Some(74));
        assert_eq!(map.effective_value("0000:b3:00.0"), Some(65));
        assert_eq!(map.effective_value("0001:b3:00.0"), None);
        assert_eq!(map.effective_value("0000:82:00.0"), None);
        assert_eq!(map.effective_value("0000:83:00.0"), None);
        assert_eq!(map.effective_value("0000:84:00.0"), None);
        assert_eq!(map.effective_value("0000:85:00.0"), None);
        assert_eq!(map.format_checked().unwrap(), "81:00.0=74,0000:b3:00.0=65");

        map.set_exact("0000:81:00.0", 82).unwrap();
        assert_eq!(map.effective_value("0000:81:00.0"), Some(82));
        assert_eq!(map.effective_value("0001:81:00.0"), Some(74));
        assert_eq!(
            map.format_checked().unwrap(),
            "81:00.0=74,0000:b3:00.0=65,0000:81:00.0=82"
        );
    }

    #[test]
    fn clearing_empty_map_writes_newline_payload() {
        let base = std::env::temp_dir().join(format!(
            "nvdriver_tune_sysfs_clear_test_{}",
            crate::sys::current_pid()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let param_file = base.join("v100_hbm_ndiv_map");
        fs::write(&param_file, "0000:81:00.0=82").unwrap();

        write_param_classified(&base, "v100_hbm_ndiv_map", "").unwrap();
        let raw = fs::read_to_string(&param_file).unwrap();
        assert!(raw.starts_with('\n'));
        assert!(BdfClockMap::parse(raw.trim()).is_empty());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn bdf_map_rejects_oversized_map_without_truncating() {
        let mut map = BdfClockMap::default();
        for bus in 0x10u8..0x30u8 {
            map.set_exact(&format!("0000:{bus:02x}:00.0"), 78).unwrap();
        }
        let err = map.format_checked().unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn modprobe_overrides_detect_explicit_admin_locks_including_gpc_and_hbm_zero_and_wildcards() {
        let conf = r#"
# Admin config
options nvidia_rs runtime_engines=1 \
    v100_p0_gpc_ndiv=511 v100_hbm_ndiv_map="81:00.0=74"
"#;
        let ov = parse_modprobe_overrides(conf);
        assert!(ov.global_params.is_empty());
        // Domainless wildcard locks both domain 0 and domain 1!
        assert!(ov.is_locked(
            Some("v100_hbm_ndiv"),
            Some("v100_hbm_ndiv_map"),
            "0000:81:00.0"
        ));
        assert!(ov.is_locked(
            Some("v100_hbm_ndiv"),
            Some("v100_hbm_ndiv_map"),
            "0001:81:00.0"
        ));
        assert!(!ov.is_locked(
            Some("v100_hbm_ndiv"),
            Some("v100_hbm_ndiv_map"),
            "0000:82:00.0"
        ));

        // Explicit `v100_p0_gpc_ndiv=0` and `v100_hbm_ndiv=0`/`0x0` (stock HBM) MUST lock tuning.
        let conf_zero = "options nvidia_rs v100_p0_gpc_ndiv=0 v100_hbm_ndiv=0\n";
        let ov_zero = parse_modprobe_overrides(conf_zero);
        assert!(ov_zero.is_locked(Some("v100_p0_gpc_ndiv"), None, "0000:82:00.0"));
        assert!(ov_zero.is_locked(Some("v100_hbm_ndiv"), None, "0000:82:00.0"));

        let conf_hex_zero =
            "options nvidia_rs v100_hbm_ndiv=0x0 p100_hbm_ndiv=0X0 ga100_hbm_ndiv=00\n";
        let ov_hex_zero = parse_modprobe_overrides(conf_hex_zero);
        assert!(ov_hex_zero.is_locked(Some("v100_hbm_ndiv"), None, "0000:82:00.0"));
        assert!(ov_hex_zero.is_locked(Some("p100_hbm_ndiv"), None, "0000:82:00.0"));
        assert!(ov_hex_zero.is_locked(Some("ga100_hbm_ndiv"), None, "0000:82:00.0"));

        let conf2 = "options nvidia_rs v100_hbm_ndiv=80 v100_p0_gpc_ndiv=172\n";
        let ov2 = parse_modprobe_overrides(conf2);
        assert!(ov2.is_locked(Some("v100_hbm_ndiv"), None, "0000:82:00.0"));
        assert!(ov2.is_locked(Some("v100_p0_gpc_ndiv"), None, "0000:82:00.0"));
    }

    #[test]
    fn modprobe_overrides_keep_quoted_map_values_with_spaces() {
        let conf = "options nvidia_rs v100_hbm_ndiv_map=\"0000:81:00.0=82, 0000:82:00.0=78\" runtime_engines=1\n";
        let ov = parse_modprobe_overrides(conf);
        assert!(ov.is_locked(None, Some("v100_hbm_ndiv_map"), "0000:81:00.0"));
        assert!(ov.is_locked(None, Some("v100_hbm_ndiv_map"), "0000:82:00.0"));
        assert!(!ov.is_locked(None, Some("v100_hbm_ndiv_map"), "0000:83:00.0"));

        let ov =
            parse_modprobe_overrides("options nvidia_rs runtime_engines=1\x0bv100_hbm_ndiv=0\n");
        assert!(ov.is_locked(Some("v100_hbm_ndiv"), None, "0000:81:00.0"));
    }

    #[test]
    fn modprobe_overrides_treat_dashes_in_param_names_as_underscores() {
        let conf = "options nvidia_rs v100-hbm-ndiv=82 v100-p0-gpc-ndiv=190 v100-hbm-ndiv-map=81:00.0=74\n";
        let ov = parse_modprobe_overrides(conf);
        assert!(ov.is_locked(Some("v100_hbm_ndiv"), None, "0000:82:00.0"));
        assert!(ov.is_locked(Some("v100_p0_gpc_ndiv"), None, "0000:82:00.0"));
        assert!(ov.is_locked(None, Some("v100_hbm_ndiv_map"), "0000:81:00.0"));
    }

    #[test]
    fn modprobe_overrides_use_the_last_gpc_assignment() {
        let key = Some("v100_p0_gpc_ndiv");
        for (args, locked) in [
            ("v100-p0-gpc-ndiv=190 v100_p0_gpc_ndiv=511", false),
            ("v100_p0_gpc_ndiv=511 v100-p0-gpc-ndiv=190", true),
            ("v100_p0_gpc_ndiv=190 v100_p0_gpc_ndiv=bad", true),
        ] {
            let ov = parse_modprobe_overrides(&format!("options nvidia_rs {args}\n"));
            assert_eq!(ov.is_locked(key, None, "0000:82:00.0"), locked, "{args}");
        }

        // A later file wins over an earlier one.
        let dir = std::env::temp_dir().join(format!("nvdriver-tune-gpc-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("a.conf"),
            "options nvidia_rs v100_p0_gpc_ndiv=190\n",
        )
        .unwrap();
        fs::write(
            dir.join("b.conf"),
            "options nvidia_rs v100_p0_gpc_ndiv=511\n",
        )
        .unwrap();
        let ov = load_modprobe_overrides(&dir);
        fs::remove_dir_all(&dir).unwrap();
        assert!(!ov.is_locked(key, None, "0000:82:00.0"));
    }

    #[test]
    fn persistenced_identified_by_exe_not_truncated_comm() {
        let base = std::env::temp_dir().join(format!(
            "nvdriver_tune_proc_test_{}",
            crate::sys::current_pid()
        ));
        let _ = fs::remove_dir_all(&base);
        let p_daemon = base.join("100");
        let p_spoof = base.join("101");
        fs::create_dir_all(p_daemon.join("fd")).unwrap();
        fs::create_dir_all(p_spoof.join("fd")).unwrap();

        // Real daemon: comm is truncated to 15 chars (`nvidia-persiste`), exe is trusted path.
        fs::write(p_daemon.join("comm"), "nvidia-persiste\n").unwrap();
        symlink("/usr/bin/nvidia-persistenced", p_daemon.join("exe")).unwrap();
        symlink("/dev/nvidia0", p_daemon.join("fd/3")).unwrap();
        assert!(!is_gpu_open_by_other_process(&base, 0, 9999));

        // Unrelated process holding `/dev/nvidia0` even if comm is spoofed -> busy!
        fs::write(p_spoof.join("comm"), "nvidia-persistenced\n").unwrap();
        symlink("/tmp/evil-workload", p_spoof.join("exe")).unwrap();
        symlink("/dev/nvidia0", p_spoof.join("fd/4")).unwrap();
        assert!(is_gpu_open_by_other_process(&base, 0, 9999));

        let _ = fs::remove_dir_all(&base);
    }
}
