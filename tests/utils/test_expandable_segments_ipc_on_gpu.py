# Copyright 2026 Individual Contributor: AMD
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for the ROCm ``expandable_segments`` IPC + RCCL broadcast hang.

Background (https://github.com/amd-fuweiy/rocm_bug_reproducer/tree/main/vmm_ipc_host_access_rccl_hang):
an RCCL broadcast between two GPUs never completes after each GPU's peer process has imported a
HIP VMM buffer (PyTorch ``expandable_segments:True``) over IPC with ``hipMemSetAccess`` granting
**Host** access. The same import with **Device**-only access works. verl hits this in its
disaggregated weight sync: the NCCL checkpoint engine broadcasts weights, then hands them to the
colocated rollout worker through ``reduce_tensor`` / ``rebuild_cuda_tensor``.

The hang needs all of the following; each test below pins one slice of that space:

1. ``expandable_segments:True`` in the process that exports the IPC buffer.
2. An IPC import of that buffer (``rebuild_cuda_tensor``) that grants Host access.
3. Two exporter/importer pairs on two GPUs, neither of them GPU 0.
4. Large buffers (512 MiB or more).
5. An RCCL broadcast running after both imports.

Each case runs ``expandable_segments_ipc_harness.py`` (4 processes on 2 GPUs) in a subprocess and
checks its verdict: ``PASS``, ``HANG`` (a wait exceeded the harness timeout) or ``FAIL`` (a
process crashed; always an error here, never an expected outcome).

These tests need ROCm and at least 3 GPUs (the hang does not reproduce when a pair is on GPU 0).
Every hanging case costs the full harness timeout, so run them in a ROCm-only job, not with the
default unit tests. Set ``VERL_TEST_EXPANDABLE_IPC_GPUS=a,b`` to choose the two non-zero GPUs.
"""

import os
import re
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HARNESS = Path(__file__).with_name("expandable_segments_ipc_harness.py")
HANG_TIMEOUT_S = 30
# the harness waits up to HANG_TIMEOUT_S + 180 s per process; leave room on top for startup
SUBPROCESS_TIMEOUT_S = 900

_IS_ROCM = bool(getattr(torch.version, "hip", None))
_NGPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0

pytestmark = [
    pytest.mark.skipif(not _IS_ROCM, reason="the VMM IPC hang is specific to ROCm (HIP VMM / ROCr)"),
    pytest.mark.skipif(_NGPUS < 3, reason="needs >= 3 GPUs: the hang needs a GPU pair that excludes GPU 0"),
    pytest.mark.skipif(sys.platform != "linux", reason="the raw HIP import uses pidfd_open / pidfd_getfd"),
]


def _non_zero_gpu_pair() -> tuple[int, int]:
    override = os.environ.get("VERL_TEST_EXPANDABLE_IPC_GPUS")
    if override:
        pair = tuple(int(x) for x in override.split(","))
        assert len(pair) == 2 and 0 not in pair and pair[0] != pair[1], (
            f"VERL_TEST_EXPANDABLE_IPC_GPUS must be two distinct non-zero GPU indices, got {override!r}"
        )
        return pair
    return 1, 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_harness(*args: str) -> str:
    """Run the harness and return its verdict, ``"PASS"`` or ``"HANG"``.

    A crashed process (``FAIL``), a missing verdict or a driver timeout fails the test outright:
    only a hang is an outcome the tests reason about.
    """
    cmd = [sys.executable, str(HARNESS), "--port", str(_free_port()), "--timeout", str(HANG_TIMEOUT_S), *args]
    # own session so a timed-out driver can take its child processes down with it
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, env=dict(os.environ)
    )
    try:
        output, _ = proc.communicate(timeout=SUBPROCESS_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        output, _ = proc.communicate()
        pytest.fail(f"harness driver did not finish in {SUBPROCESS_TIMEOUT_S}s\n{output[-4000:]}")
    finally:
        # a hung run can leave exporter/importer processes behind
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    match = re.search(r"^RESULT (PASS|HANG|FAIL)\b", output, flags=re.MULTILINE)
    if match is None or match.group(1) == "FAIL":
        pytest.fail(f"harness did not produce a PASS/HANG verdict (exit {proc.returncode})\n{output[-4000:]}")
    verdict = match.group(1)
    print(output[-2000:])  # shown by pytest on failure
    return verdict


def _assert_verdict(verdict: str, expected: str, what: str) -> None:
    assert verdict == expected, f"{what}: expected {expected}, got {verdict}"


# --------------------------------------------------------------------------------------------
# 1. The regression test: the combination verl hits in production.
# --------------------------------------------------------------------------------------------
def test_torch_ipc_import_does_not_hang_rccl_broadcast():
    """expandable_segments + torch's own IPC import + two non-zero GPU pairs + 1 GiB buffers + broadcast.

    Fails (HANG) on ROCr builds that contain rocm-systems commit 048600644d until the Host-access
    import of an imported VMM handle uses the owning agent instead of ``gpu_agents()[0]``.
    """
    gpus = ",".join(map(str, _non_zero_gpu_pair()))
    verdict = _run_harness("--gpus", gpus, "--expandable", "True", "--importer", "torch")
    _assert_verdict(verdict, "PASS", "RCCL broadcast after a torch IPC import with expandable_segments")


# --------------------------------------------------------------------------------------------
# 2-5. Controls: each arm of the report's run.sh, so a failure points at the cause.
# --------------------------------------------------------------------------------------------
def test_legacy_ipc_path_is_unaffected():
    """expandable_segments:False uses the legacy hipIpcMemHandle path, which does not hang."""
    gpus = ",".join(map(str, _non_zero_gpu_pair()))
    verdict = _run_harness("--gpus", gpus, "--expandable", "False", "--importer", "torch")
    _assert_verdict(verdict, "PASS", "legacy hipIpcMemHandle path")


@pytest.mark.xfail(
    raises=AssertionError,
    strict=False,
    reason="ROCr hangs when an imported VMM handle gets Host access (rocm-systems 048600644d); "
    "passes (XPASS) once ROCr maps through the owning agent",
)
def test_raw_hip_host_access_import_does_not_hang():
    """Same hang through raw HIP calls, so the cause is ROCr and not PyTorch's import code."""
    gpus = ",".join(map(str, _non_zero_gpu_pair()))
    verdict = _run_harness("--gpus", gpus, "--expandable", "True", "--importer", "hip-host")
    _assert_verdict(verdict, "PASS", "raw HIP import with {Device, Host} access")


def test_raw_hip_device_only_import_passes():
    """The only change from the hanging case is dropping the Host descriptor."""
    gpus = ",".join(map(str, _non_zero_gpu_pair()))
    verdict = _run_harness("--gpus", gpus, "--expandable", "True", "--importer", "hip-device")
    _assert_verdict(verdict, "PASS", "raw HIP import with {Device} access only")


def test_rocr_visible_devices_mitigation_passes():
    """Importer with ROCR_VISIBLE_DEVICES=<its GPU> makes gpu_agents()[0] the owning GPU."""
    gpus = ",".join(map(str, _non_zero_gpu_pair()))
    verdict = _run_harness("--gpus", gpus, "--expandable", "True", "--importer", "hip-host", "--rocr-visible")
    _assert_verdict(verdict, "PASS", "raw HIP Host-access import with ROCR_VISIBLE_DEVICES set")


# --------------------------------------------------------------------------------------------
# Negative controls: removing any one necessary condition makes the hang go away.
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case",
    ["pair_on_gpu0", "small_buffers", "single_importer"],
)
def test_hang_needs_every_condition(case):
    """Each case removes one condition and must PASS, so the regression test is not passing by luck."""
    first, _second = _non_zero_gpu_pair()
    pair = f"{first},{_second}"
    args = {
        # condition 3: only one foreign GPU when one pair sits on GPU 0
        "pair_on_gpu0": ["--gpus", f"0,{first}"],
        # condition 4: buffers well under 512 MiB
        "small_buffers": ["--gpus", pair, "--bucket-mib", "256", "--ipc-mib", "256"],
        # condition 3: an importer on one rank only
        "single_importer": ["--gpus", pair, "--importer-ranks", "0"],
    }[case]
    verdict = _run_harness(*args, "--expandable", "True", "--importer", "torch")
    _assert_verdict(verdict, "PASS", f"negative control {case}")
