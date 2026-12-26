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


class HbmFailedFanStartTests(unittest.TestCase):
    def test_memory_clock_writes(self):
        bringup = BRINGUP_RS.read_text(encoding="utf-8")
        chunks = [item(bringup, f"fn {name}(") for name in FUNCTIONS]
        # Reuse the core's model of the memory clock registers.
        core = (ROOT / "src/nvidia/src/gpu/hbm_clock.rs").read_text(encoding="utf-8")
        core = "\n".join(line.removeprefix("    ") for line in core[core.index("mod tests {"):].splitlines())
        chunks += [item(core, marker) for marker in (
            "struct MockGv100 {", "impl MockGv100 {", "impl RegisterIo for MockGv100 {")]
        harness = Path(__file__).with_suffix(".rs").read_text(encoding="utf-8")
        compile_and_run(
            harness.replace("/* PRODUCTION */", "\n\n".join(chunks)),
            "hbm_failed_fan_start",
            test_args=("--test-threads=1",),
        )

    def test_the_published_state_ends_also_when_the_runtime_did_not_start(self):
        runtime = item(BRINGUP_RS.read_text(encoding="utf-8"), "fn run_runtime_engines(")
        # Both owners can fail before the hold loop, including CE setup.
        hold = runtime.index("let mut hold =")
        gate = runtime.index("if ce_ready {", hold)
        self.assertLess(gate, runtime.index("crate::bar1_bringup::run_runtime_hold(", hold))
        for marker in ("if !sxm2::run(", "hold(io, &mut on_tick, runtime_result)"):
            with self.subTest(owner=marker):
                start = runtime.index(marker, gate)
                indent = runtime[runtime.rindex("\n", 0, start):start]
                end = runtime.index("runtime_video_unload(", start)
                self.assertIn(indent + "crate::rmapi_node::end_live_state(", runtime[start:end])


if __name__ == "__main__":
    unittest.main()
