"""Verify that optimized Python checks every desktop initramfs writer."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[2] / "tools/vm"


class DesktopInitramfsTests(unittest.TestCase):
    def test_writer_failures_propagate_under_optimized_python(self):
        invoke = (
            "from pathlib import Path\n"
            "from run_desktop_drm_guest import write_initramfs\n"
            "write_initramfs(Path('root'), Path('image.gz'))\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "root").mkdir()
            for writer in ("find", "cpio", "gzip"):
                with self.subTest(writer=writer):
                    commands = root / writer
                    commands.mkdir()
                    cpio = commands / "cpio"
                    cpio.write_text("#!/bin/sh\ncat >/dev/null\nprintf archive\n")
                    cpio.chmod(0o755)
                    failure = commands / writer
                    failure.write_text("#!/bin/sh\nexit 17\n")
                    failure.chmod(0o755)
                    host_path = os.environ.get("PATH") or os.defpath
                    abs_entries = [os.path.abspath(p) if p else os.getcwd() for p in host_path.split(os.pathsep)]
                    path = os.pathsep.join([str(commands), *abs_entries])
                    env = dict(os.environ, PATH=path, PYTHONPATH=str(TOOLS))
                    with subprocess.Popen(
                        [sys.executable, "-O", "-c", invoke],
                        cwd=root,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=True,
                    ) as proc:
                        try:
                            _, stderr = proc.communicate(timeout=30)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except OSError:
                                proc.kill()
                            proc.communicate()
                            raise
                        returncode = proc.returncode
                    self.assertNotEqual(returncode, 0)
                    self.assertIn(f"'{writer}'", stderr)
                    self.assertIn("exit status 17", stderr)


if __name__ == "__main__":
    unittest.main()
