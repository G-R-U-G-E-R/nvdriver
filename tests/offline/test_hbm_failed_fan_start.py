"""Record the memory clock writes of a GV100 open, from the HBM start through its teardown."""

from pathlib import Path
import unittest

if __package__:
    from ._pmu_bringup_harness import BRINGUP_RS, ROOT, compile_and_run
else:
    from _pmu_bringup_harness import BRINGUP_RS, ROOT, compile_and_run

FUNCTIONS = ("runtime_hbm_startup", "runtime_hbm_teardown", "log_hbm_outcome")


def item(source: str, marker: str) -> str:
    start = source.index(marker)
    return source[start:source.index("\n}", start) + 2]


def clock_model() -> list[str]:
    core = (ROOT / "src/nvidia/src/gpu/hbm_clock.rs").read_text(encoding="utf-8")
    core = "\n".join(line.removeprefix("    ") for line in core[core.index("mod tests {"):].splitlines())
    return [item(core, marker) for marker in (
        "struct MockGv100 {", "impl MockGv100 {", "impl RegisterIo for MockGv100 {")]


class HbmFailedFanStartTests(unittest.TestCase):
    def test_memory_clock_writes(self):
        bringup = BRINGUP_RS.read_text(encoding="utf-8")
        chunks = [item(bringup, f"fn {name}(") for name in FUNCTIONS]
        admission = item(bringup, "fn runtime_prepare_ce_and_video(")
        admission = admission.split(") -> bool {", 1)[1].split("\n    if nvlink_ready", 1)[0]
        chunks.append(
            "#[allow(unused_variables)]\n"
            "fn hbm_work_allowed_with_fan(hbm_session: &HbmSession, regs: &LockedGpuRegisters, fan_alive: bool, "
            "runtime_result: &mut Result<(), bar1_bringup::RuntimeHoldError>) -> bool {"
            + "\n    let hbm_verified = hbm_session.is_clock_verified(UNKNOWN.get()) && regs.retained_gv100_hbm().is_none();" + admission + "\n    true\n}\n"
            "fn hbm_work_allowed(hbm_session: &HbmSession, regs: &LockedGpuRegisters, "
            "runtime_result: &mut Result<(), bar1_bringup::RuntimeHoldError>) -> bool {\n"
            "    hbm_work_allowed_with_fan(hbm_session, regs, true, runtime_result)\n}"
        )
        # Reuse the core's model of the memory clock registers.
        chunks += clock_model()
        harness = Path(__file__).with_suffix(".rs").read_text(encoding="utf-8")
        compile_and_run(
            harness.replace("/* PRODUCTION */", "\n\n".join(chunks)),
            "hbm_failed_fan_start",
            test_args=("--test-threads=1",),
        )

    def test_slot_reservation_and_reuse(self):
        # A failed PERF report can skip the successful-stop reclaim in
        # rmapi_node_gpu_remove_dev. The PCI join still runs in that case.
        pci_driver = (ROOT / "kernel-open/nvidia/pci_driver.c").read_text(encoding="utf-8")
        remove = item(pci_driver, "static void nv_rs_remove(")
        self.assertLess(remove.index("nv_rs_gpu_owner_runtime_stop(owner)"),
                        remove.index("nv_rs_rmapi_node_release_power_slot(gpu_id)"))
        rm = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text(encoding="utf-8")
        joined = item(rm, "void nv_rs_rmapi_node_release_power_slot(")
        report = joined.index("nv_rs_rmapi_hbm_slot_reclaim(nv_rs_rmapi_state, gpu_id, true);")
        self.assertLess(joined.index("nv_rs_rmapi_lock_acquire();"), report)
        self.assertLess(report, joined.index("mutex_unlock(&nv_rs_rmapi_lock);"))
        source = (ROOT / "src/nvidia/kernel/rmapi_node.rs").read_text(encoding="utf-8")
        start = source.index("struct HbmInstabilitySlot")
        end = source.index("#[inline]\npub(crate) fn take_hbm_instability_reasons", start)
        fixture = Path(__file__).with_name("test_hbm_slot.rs").read_text(encoding="utf-8")
        helpers = [item(source, marker) for marker in (
            'pub unsafe extern "C" fn nv_rs_rmapi_hbm_slot_reclaim(',
            "pub(crate) fn hbm_clock_unknown(",
            "pub(crate) fn set_hbm_clock_unknown(",
        )]
        helpers += [source[source.index("pub(crate) fn hbm_sched_pause_mask("):
                           source.index("/// Hands every running channel group", start)]]
        helpers += clock_model()
        # Exercise the actual PCI retention table and its verified-reset
        # decision together with the RM guards. No hardware reset is issued.
        pci = (ROOT / "src/nvidia/kernel/gpu.rs").read_text(encoding="utf-8")
        helpers += ["#[derive(Clone, Copy)]\n" + item(pci, "pub(crate) struct PendingPmuVoltRestore {"),
                    pci[pci.index("#[derive(Clone, Copy)]\npub(crate) struct Sxm2Checkpoint"):pci.index("fn real_gv100_module_get(")],
                    pci[pci.index("struct Gv100RetentionGuard;"):pci.index("unsafe fn read_or_cached_gv100_silicon_uuid(")]]
        helpers += [item(pci, marker) for marker in (
            "fn retire_waiting_after_late_uuid_if_verified_reset(",
            "fn retire_waiting_gv100_recovery_after_verified_reset_with_hooks(",
            "fn reserve_gv100_recovery_payload_with_hooks(",
            "fn handoff_gv100_recovery_payload_at_removal_with_hooks(",
            "fn with_sxm2_recovery<",
            "pub(crate) fn fixture_waiting_gv100_recovery(",
        )]
        bringup = BRINGUP_RS.read_text(encoding="utf-8")
        rail = BRINGUP_RS.with_name("gv100_rail.rs").read_text(encoding="utf-8")
        helpers += [item(bringup, "pub(crate) fn restore_hbm_pfifo_sched("),
                    item(bringup, "fn drain_hbm_work<"), item(rail, "fn drain_pg503("),
                    item(rail, "fn release_scheduler(")]
        compile_and_run(fixture.replace("/* SLOTS */", source[start:end] + "\n".join(helpers)),
                        "hbm_slot", test_args=("--test-threads=1",))

    def test_the_published_state_ends_also_when_the_runtime_did_not_start(self):
        runtime = item(BRINGUP_RS.read_text(encoding="utf-8"), "fn run_runtime_engines(")
        # Both owners can fail before the hold loop, including CE setup.
        hold = runtime.index("let mut hold =")
        gate = runtime.index("if ce_ready {", hold)
        self.assertLess(gate, runtime.index("crate::bar1_bringup::run_runtime_hold(", hold))
        for marker in ("if !sxm2::run(", "hold(io, &mut tick, hbm_verified, runtime_result, Some(tick_aux))"):
            with self.subTest(owner=marker):
                start = runtime.index(marker, gate)
                indent = runtime[runtime.rindex("\n", 0, start):start]
                end = runtime.index("return;", start) if marker.startswith("if") else len(runtime)
                self.assertIn(indent + "crate::rmapi_node::end_live_state(", runtime[start:end])
                self.assertIn("crate::rmapi_node::clear_live_ecc(io.registers.pci_token())", runtime[start:end])
        # The runtime, and with it the first client, starts only if the clock check of this start passed.
        check = runtime.index("let ce_ready = runtime_prepare_ce_and_video(")
        self.assertIn("hbm_verified,", runtime[check:gate])
        self.assertLess(runtime.index("let hbm_verified = tick_aux.hbm_session.is_clock_verified("),
                         runtime.index("hold(io, &mut tick, hbm_verified,"))
        self.assertLess(runtime.index("let verified = sxm2::ready_for_clients(io);"),
                         runtime.index("hold(io, &mut |regs, _| tick(regs), verified,"))
        self.assertIn("&& io.registers.retained_gv100_hbm().is_none();", runtime)
        self.assertIn("let precharged = goes_on && io.registers.device_id().is_ok_and(|id| runtime_hbm_precharge(io, id, true));", BRINGUP_RS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
