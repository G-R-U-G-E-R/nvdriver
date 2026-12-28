# Automatic Per-GPU Calibration & Fault Ratchet (`nvdriver-tune`)

`nvdriver-tune` is a pure-Rust, zero-dependency companion binary (`src/tools/nvdriver-tune`) installed alongside `nvidia_rs` by `./install.sh` (disable with `AUTO_TUNE=0 ./install.sh` or `NVDRIVER_AUTO_TUNE=0 ./install.sh`).

## How it works without hampering UX

1. **Instant boot (0 ms delay):**
   - Known GPUs with hardware-bound identity (PCIe DSN or GPU UUID) have their saved per-card ceilings applied immediately to `/sys/module/nvidia_rs/parameters/*_ndiv_map` at service start, skipping no-op writes and syncing downward if the driver already performed an autonomous HBM backoff.
   - New/unprofiled GPUs start at the kernel's safe all-bin defaults (`877.5 MHz` HBM / `1290 MHz` core on V100) so workloads can run right away.
   - GP100, GA100, other families without live clock apply + readback, and BDF-only devices without DSN/UUID remain inventory-only so untested or slot-swapped ceilings are never saved or restored.
2. **Idle-only, yield-on-use calibration (~10–15 s once per physical card):**
   - Identifies each card by hardware **PCIe Device Serial Number (DSN)** (falling back to GPU UUID; BDF-only devices are shown in `status` without persisting silicon ceilings), so profiles stay attached to the physical silicon even if cards move across PCIe slots (retiring the old slot's sysfs entry).
   - Only calibrates a GPU when its `/dev/nvidia<N>` minor is known, **zero active workload processes** hold it open (`nvidia-persistenced` is recognized via its system executable path), and live hwmon reports GPU utilization `<= 5%` and temperature `< 80 °C`. Missing telemetry is treated as busy, never idle.
   - Embeds two PTX 6.0 microkernels (loaded via `dlopen("libcuda.so.1")` with zero link-time CUDA or `nvcc` dependency) using bounded event-polling synchronization:
     - **HBM streaming write+verify (`hbm_stream_verify`):** steps down the GV100 HBM ladder (`82 → 78 → 74 → 70 → 67 → 65`), verifying live hwmon `mem_clock_mhz` matches the requested rung before certifying, plus data integrity, NVML ECC deltas (per-counter validity), and `/dev/kmsg` Xid/backoff events.
     - **SM LRF + FMA stress (`sm_lrf_fma_stress`):** steps down the P0 GPC ladder (`190 → 184 → 180 → 172` when `v100_pmu_volt=1`, capped at `172` when `v100_pmu_volt=0`), verifying live hwmon `gpc_clock_mhz` reached the requested rung and checking a bounded contractive FMA recurrence against the CPU reference.
   - Yields immediately if any user process opens the GPU or temperature reaches `80 °C` (or becomes unavailable), restoring the prior map entry without blacklisting the rung and keeping explicit recovery state if restoration fails.
3. **Crash-safe breadcrumb state machine:**
   - Before raising a clock rung during calibration, `nvdriver-tune` atomically writes (`open parent dir` + `write` + `fsync` + `rename` + `dir fsync`) `testing_domain` and `testing_ndiv` to `/var/lib/nvdriver/profiles.conf`.
   - If a severely marginal card causes a panic/reset mid-probe, on the next boot `nvdriver-tune` reconciles the breadcrumb, permanently blacklists that rung and above for that hardware ID, and drops to the next lower allowed rung (or marks `failed` and removes any override if the floor rung itself crashed).
4. **Live `/dev/kmsg` fault ratchet:**
   - In `watch` mode (run by `nvdriver-tune.service` at `Nice=19` / `IOSchedulingClass=idle`), `nvdriver-tune` requires `/dev/kmsg` access and tails `NVRM: Xid` (`PCI:` and `GPU:0x...` forms for Xids `13`, `48`, `63`, `64`, `94`, `95`) plus `GV100 HBM2 adaptive backoff` / PLL lock failures.
   - On multi-GPU systems, unattributed HBM backoff/PLL logs without a PCI BDF are never guessed from clocks or shared NDIVs.
   - When an attributed GPU faults under a real workload, `nvdriver-tune` persists the demotion durably to `/var/lib/nvdriver/profiles.conf` first and then steps that card down live via sysfs.
5. **Respects manual overrides and opt-out:**
   - Explicit non-default settings in `/etc/modprobe.d/*.conf` (including `v100_p0_gpc_ndiv=0`, non-zero `*_hbm_ndiv`, and explicit or domainless wildcard `*_map=...` entries) are detected and left untouched.
   - Set `NVDRIVER_AUTO_TUNE=0` in the environment, in `/etc/default/nvdriver-tune` (canonical `KEY=VALUE` lines with optional matching quotes; no inline comments), or run `AUTO_TUNE=0 ./install.sh` / `NVDRIVER_AUTO_TUNE=0 ./install.sh` to opt out. The installer persists explicit opt-outs to `/etc/default/nvdriver-tune`, preserves them on plain reinstalls, and stops and verifies `nvdriver-tune.service` is disabled (aborting if an existing unit cannot be disabled).

## Fixed-rail GV100 SXM2 drivers

When the loaded driver exposes `gv100_sxm2_rail=Y` (or its `gv100_native_pmgr`
alias), `status` prints `mode=sxm2-rail`. Conflicting or malformed switches
stop tuning. Drivers without these switches retain the standard policy.

- **HBM is selected at boot by default.** The tuner never writes the GV100 HBM map in
  this mode, even during `apply`, `reset`, slot cleanup, fault recovery or
  `calibrate --force`. The driver owns rollback. `live_hbm_ndiv` comes from
  hwmon; `hbm_ndiv` is the stored profile value, not evidence of a live clock.
  Both supported SXM2 devices (1db1 and 1db5) accept readbacks of 877/878,
  945, 999, 1053, 1080 and 1107 MHz. A factory reading does not identify *why* the
  card is at factory. Check the kernel log before changing the boot profile.
- **GPC is a ceiling.** A manual global `v100_p0_gpc_ndiv=172` locks GPC for
  all cards. The tuner respects this even with `--force`. For automatic GPC
  calibration use the driver default `511` and omit per-card overrides for
  the cards the tuner should manage. Use only one GPC writer per card.
  The descending NDIV ladder is `172,168,164,160,152,144,128,112,96,80,74`.
  A lower measured clock can prompt a fresh probe but cannot certify a rung
  or blacklist a higher one on its own. Rail profile `status` describes GPC;
  the HBM-only result is recorded independently. Probe temperature must stay below 70 °C; active workloads, missing
  telemetry, unavailable fault monitoring, missing/nonzero ECC counters or
  memory changes prevent successful verification. Between probes the tuner
  allows up to 1.2 s for utilization from its own CUDA work to fall to 5%
  or less. A new client or missing telemetry interrupts the wait.
- The default state file is `/var/lib/nvdriver/profiles-sxm2.conf`. Keep
  explicit `--state-file` or `NVDRIVER_TUNE_STATE` paths distinct between
  modes. Rail commands take a host-local read/write lock at
  `/run/nvdriver-tune/.rail-owner/owner.lock` (0600 in a private 0700
  directory) before the selected profile lock. Share `/run` across instances.
  The first Rail writer (including `ack-hbm-recovery`) pins the profile path for
  the boot. Use the same path for recovery, including after a service stop.
  Do not remove the lock or replace the state file to switch stores while
  clocks remain live. Migrate only after recovery at the original path and
  a planned clean boot.
  Before `watch`, `apply`, `reset` or `calibrate`, inspect the entire loaded
  `v100_p0_gpc_ndiv_map`, including unselected GPUs. Every entry must parse
  and be 0 or 18–172. A targeted `reset --gpu` may remove an incompatible
  unlocked exact entry for the selected card if the remaining map is valid.
  Otherwise stop tuning, identify the owner of the
  manual setting, and have that owner correct it through their configuration
  procedure. Verify the complete live map before retrying with the original
  profile. The tuner will not silently rewrite an unrelated override.
  Restart `watch` after changing driver mode. A log gap revokes the selected
  Rail ceilings and requests boot P0. A gap alone leaves a fresh GPC
  profile `unprofiled`: it remains eligible for its first idle calibration
  without `--force`. `rail_p0 = required` keeps the explicit zero selection
  across boots until a successful probe. An SM fault or interrupted GPC
  probe still requires explicit recalibration. Watch keeps the same cursor
  and waits for a new complete drain. It reports
  sustained backlog or lost coverage at most once per minute.
- A Rail watcher marks each selected profile `rail_watch_open` before
  consuming faults. A lifetime `session.lock` in the same private directory
  excludes a second watcher and standalone `apply` or `calibrate` while
  watch runs. After interruption (including service stop or exhausted
  teardown), the next watcher, `apply` or `calibrate` records any interrupted
  GPC trial and persists boot P0 before applying clocks. A replacement
  watcher retries that delivery even while the log is backlogged. Inspect the GPU and
  use explicit recalibration before trusting a higher ceiling again.
  A replacement watcher cannot exclude a GPU with an open marker or
  unfinished reset cleanup. Retry any failed reset with the original
  selector and state file before changing the watch scope. Before
  narrowing `--gpu`, run `apply` on the previous scope using the original
  state file, and confirm the boot-P0 recovery succeeded.
  For a permanently removed card, `apply` can close its watch without
  deleting the profile. It must confirm an empty PCI slot, an absent
  hardware identity, no outstanding slot cleanup, no manual GPC lock and
  no effective nonzero GPC entry (including wildcard selectors). An
  unbound device is not an empty slot. `rail_p0 = deferred` keeps the
  undelivered zero request and fault history. If a distinct, uniquely
  identified GV100 later occupies the slot, unfiltered `watch` can monitor
  that card under its own ID while the original P0 stays deferred. A narrower
  watch and HBM trials still require the empty-slot check for an absent
  deferred card. If the card returns, include it in recovery before narrowing
  the scope again. An unfinished HBM trial still blocks HBM calibration.
  The GPC map uses PCI addresses. The tuner checks the recipient's identity
  around each calibration write and probe. A detected swap stops the ladder
  and queues P0 for the original card without certifying the replacement.
  The checks are not atomic with hotplug. An accepted write (including zero)
  can remain at the old slot. Inspect both cards and the effective map before
  recovery. Do not remove an entry blindly: doing so can enable auto boost.
  SM records already readable at a successful or uncertain map write
  also require boot P0: they cannot prove the new rung failed.
- **Rollback:** Retain the Rail-aware executable and original state file.
  An unfinished HBM trial with a saved session requires schema 4. An open
  watch or a `rail_p0` selection requires at least schema 3; this tuner also
  reads earlier schema 2 files with the watch marker. Older binaries that
  do not recognize `rail_p0` cannot perform that recovery.
  Stop watch, finish pending resets, and use the Rail-aware `apply` on the
  previous scope. Verify boot P0 for each affected card and check for open
  watch markers or pending writes. A successful delivery can still leave
  `rail_p0 = required` and schema 3. Clock recovery does not convert the
  file. There is no state-preserving downgrade to a schema-2-only tuner.
  Keep the original file and a compatible tuner for recovery, including
  after a planned clean boot. Do not probe a higher clock to change the
  schema, edit the header or copy Rail state to the standard profile path.
- On exhausted CUDA teardown or a scope change that forces it to exit,
  watch saves queued Rail SM demotions for later
  delivery, without further GPU access. It tries the profile write up to three
  times. If persistence cannot be confirmed, it exits with an explicit error
  identifying the affected cards; inspect their profiles before reuse.
  A live SM fault on the lowest
  Rail rung revokes certification and explicitly requests boot P0 (NDIV
  parameter 0); this does not certify the boot clock as fault-free.
  During standalone GPC calibration, an SM fault before clock confirmation
  (including an Xid drained after the last poll or while yielding to load)
  demotes the prior certified ceiling or requests boot P0 if there was none.
  The tuner saves the recovery target before delivery so a failed sysfs
  write can be retried by `apply` without blaming the unconfirmed request.
  Between steps, a failed or unconfirmed request can still be live. The
  standalone tuner uses `rail_watch_open` for that interval, until the next
  probe marker, recovery decision or successful restore. A rejected candidate
  or failed restore keeps the fence open for faults arriving during delivery.
  If saving the SM decision fails, the next Rail owner requests boot P0. The between-step
  marker does not blacklist an unconfirmed request. A crash during a probe
  still leaves the ordinary GPC crash record. If both restore and profile
  persistence fail, the diagnostic includes both errors.
  A gap detected during a delivery retry also revokes the selected ceilings
  before watch starts another log interval.
  A CUDA or checksum failure without an in-flight clock confirmation stops
  the Rail probe without blacklisting the request. When ECC and SM errors
  arrive together, the SM error counts against the confirmed GPC step only.

For a manually configured GPU, `verify` tests the **current** HBM and GPC
using the existing CUDA probes. It requires one idle GPU with a stable ID.
It takes the tuner lock but does not apply or save a profile. `--dry-run`
only reports the selected hardware and clock readings. A changing GPC can
produce an inconclusive result even if the device is healthy. A disabled
`verify` exits unsuccessfully. The tuner checks the original recipient before
and after both probes and at the final clock readback. A changed identity,
kernel-log gap or final clock mismatch precludes verification.

```sh
nvdriver-tune status --gpu 0000:03:00.0
nvdriver-tune verify --gpu 0000:03:00.0 --dry-run
sudo nvdriver-tune verify --gpu 0000:03:00.0
```

### Experimental Native PMGR memory trials (SD-271)

`calibrate --hbm-only --gpu BDF|ID` is a separate, explicit mode of the same
tuner. It requires the read-only module selector `gv100_hbm_trial_bdf` set to
one to four distinct, comma-separated canonical BDFs, matching passive PG503
ROMs, and `hbm_policy=trial-ready`. `calibrate --hbm-only --gpu all` runs the
explicit list in order under one session lock. It checks every slot before
the first probe and between cards. A fault stops the batch. Earlier confirmed
cards keep their selection; remaining cards stay at factory. No wildcard is accepted.
An explicit global HBM override (even zero) or a matching map entry locks the
card. Manual GPC ceilings are allowed. A stock or older Rail driver cannot
accept these requests. Preview with `calibrate --hbm-only --gpu BDF --dry-run`.

Before pinning a new Rail store, a live HBM command checks the selector,
profile, factory-ready endpoint, telemetry and log for every selected card
under the writer locks. An admission refusal leaves the store unclaimed.
Once admitted, the path remains pinned for recovery even if a later check fails.

Use only in an isolated maintenance window with all clients stopped, including
peer GPUs, watch and dashboard clock writers. Reclocking can wedge the machine.
The driver starts at factory. Both supported boards use the same ascending
NDIV sequence: `65, 70, 74, 78, 80, 82`. The last point is the GV100 driver
ceiling, not a stability guarantee. The tuner stops before the first known
bad step in that GPU's DSN/UUID profile. For example, a recorded failure at
78 limits that card to 74 without affecting another card of the same model.
An earlier successful result at 74 alone does **not** blacklist 78. Check the
dry run before recalibrating. Use matching driver and tuner builds.

Each step runs the regular CUDA HBM streaming verifier in a fresh process
which must exit before the next request. On timeout or a wait error the
parent requests termination and waits up to one more second for exit. If
exit cannot be confirmed it sends no further command, including ABORT.
The driver lease still expires. Stop GPU operations and verify recovery.
The Rail governor remains active.
The tuner confirms the last step of a successful run. A failed trial stops
the batch; it does not automatically confirm the preceding step. Short
probes cannot rule out corrected ECC errors under longer workloads.

The privileged `sxm2_hbm_trial` hwmon attribute carries one decimal u64:
session nonce in bits 63:16, phase in 15:8, **observed** NDIV in 7:0.
The driver publishes ready (1), probe (3) and confirmed (5). The tuner can
request only the next step (2), confirm (4), or cancel (6). A write alone
does not certify a clock. The driver rechecks VF, voltage, clocks, temperature
and ECC; the tuner requires matching live telemetry, continuous kmsg and clean
NVML ECC. An unconfirmed step expires after 20 seconds on the runtime worker.
Before confirmation, cancellation or failure requests factory restoration at
the next safe idle window. Busy hardware, a stuck worker or a lost transport
can prevent recovery. A timeout does not establish whether COMMIT arrived.
Stop and check recovery before reusing the machine.

**DONE is terminal.** A subsequent telemetry, fault-log or profile error still
returns failure, with the confirmed divider and a warning that no factory
restore was requested. The card can remain at that divider even with an
unfinished testing marker on disk. Check the live clock, ECC, kernel log and
profile before reuse. Do not retry COMMIT or delete a recovery marker. A batch
failure does not cancel earlier confirmed selections. If validation between
cards or a later card's calibration fails, the error lists each previously
confirmed card and its divider along with the failure.

The profile keeps the last passed NDIV and bandwidth and a durable marker for
an interrupted candidate. `--force` never clears that marker or a blacklist.
The last passed point is not necessarily active. Only the final confirmation
keeps a selection for this runtime. Neither `watch` nor `apply` replays memory
points. `reset` changes saved state, not the live PLL or the one-shot permit.

### Acknowledge factory recovery of one SXM2 card

An unfinished HBM marker blocks further HBM trials in this store, including
on peers. `status` shows `interrupted_hbm_ndiv` (zero if absent). After
diagnosis, use the original state file, the same card and slot, and a fresh
driver session, normally after a planned clean boot. Check the kernel log,
stop watch and GPU clients and confirm the worker is healthy first. Run each
command separately and check its result:

```sh
sudo timeout 15s nvdriver-tune ack-hbm-recovery --gpu 0000:03:00.0 --dry-run
sudo timeout 20s nvdriver-tune ack-hbm-recovery --gpu 0000:03:00.0
```

This operation only updates the profile. It cannot change clocks, cancel a
trial, confirm a candidate, renew a permit or start calibration. `--gpu all`,
`--hbm-only` and `--force` are refused. The preview skips the NVML check
and does not acknowledge recovery. The live command holds the Rail session,
owner and profile locks. It requires an opted-in, uniquely identified idle
card, GPU temperature above zero and below 70 °C, valid clock readings,
continuous fault monitoring and zero volatile corrected and uncorrected ECC
from an isolated NVML worker. It rechecks identity, selection, idle state,
log and factory session after worker exit and just before profile rename.
Keep the system isolated; the file rename cannot exclude external hotplug.

The endpoint must report READY/65 with a different nonce from the one saved
before the probe (`rail_hbm_nonce`), and hwmon must show 877 or 878 MHz.
DONE, ABORT, a missing endpoint or the old READY do not qualify. A legacy
Rail marker without a nonce needs two distinct factory sessions: the first
valid live invocation records only a baseline and exits with an error. Leave
the marker intact until a fresh session. Do not edit the file or reset the GPU.

`recovery=acknowledged` retires only that HBM marker and conservatively
excludes the interrupted step and higher steps, including after a lost DONE
save. An interruption at 65 or 70 leaves no promotion on that card. This is
a safety limit, not a diagnosis of bad memory. The last saved HBM measurement,
stricter limits, GPC history, watch and recovery obligations and peer profiles
are retained. Other pending work still blocks trials. On a timeout or unknown
outcome, stop and inspect the driver and profile before any further operation.

## CLI commands

```sh
nvdriver-tune status                        # Inspect discovered GPUs, live telemetry, and saved profiles
sudo nvdriver-tune apply                    # Apply saved profiles to live sysfs maps immediately
sudo nvdriver-tune calibrate [--gpu BDF|ID] # Calibrate unprofiled idle GPU(s) (add --force to re-bin)
sudo nvdriver-tune watch [--gpu BDF|ID]     # Daemon mode (used by nvdriver-tune.service)
sudo nvdriver-tune reset [--gpu BDF|ID]     # Clear saved profile(s) and live sysfs overrides
```
