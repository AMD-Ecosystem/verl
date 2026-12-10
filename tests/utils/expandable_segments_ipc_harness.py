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
"""Subprocess harness for ``test_expandable_segments_ipc_on_gpu.py``.

RCCL broadcast hangs after a VMM IPC buffer is imported with CPU (Host) access.

This is not a test module (pytest does not collect it). It is adapted from the reproducer in
https://github.com/amd-fuweiy/rocm_bug_reproducer/tree/main/vmm_ipc_host_access_rccl_hang
(``vmm_ipc_host_access_rccl_hang.py``). The only functional addition is ``--importer-ranks``, which
lets a test run with an importer on only some of the ranks.

Topology: 2 GPUs, up to 4 processes. On each GPU:

  exporter  rank r of a 2-rank torch.distributed (RCCL) group. Allocates its broadcast buffers,
            joins the group, then allocates an IPC buffer (a HIP VMM allocation when
            ``expandable_segments:True``) and exports it to the importer on the same GPU
            (torch ``reduce_tensor``).
  importer  opens that buffer, then copies every received bucket out of it.

Rank 0 broadcasts ``--buckets`` buckets; after each one the exporter copies the bucket into the IPC
buffer and waits for its importer's ack. Each process sees one GPU through HIP_VISIBLE_DEVICES (how
Ray launches workers), so ROCr still enumerates every GPU on the node.

  --importer torch       torch rebuild_cuda_tensor (torch maps with hipMemSetAccess {Device, Host})
  --importer hip-host    raw HIP VMM import, hipMemSetAccess {Device, Host}
  --importer hip-device  raw HIP VMM import, hipMemSetAccess {Device}
  --rocr-visible         importer also gets ROCR_VISIBLE_DEVICES=<its GPU>
  --importer-ranks 0     only rank 0 gets an importer process (default: "0,1")

Prints one line: RESULT PASS | HANG | FAIL (a process crashed). Exit code 0 | 3 | 1.
"""

import argparse
import ctypes
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.abspath(__file__)
HIP_MEM_LOCATION_TYPE_DEVICE, HIP_MEM_LOCATION_TYPE_HOST = 1, 2
HIP_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
HIP_MEM_HANDLE_TYPE_POSIX_FD = 1
HIP_MEMCPY_DEVICE_TO_DEVICE = 3
SYS_PIDFD_OPEN, SYS_PIDFD_GETFD = 434, 438
EXIT_HANG, EXIT_CRASH = 3, 1


def log(a, msg):
    print(f"[{a.role}{a.rank} pid={os.getpid()} t={time.time() - a.t0:6.2f}] {msg}", flush=True)


def parse_ranks(text):
    return sorted({int(x) for x in text.split(",") if x.strip() != ""})


def watchdog(a, timeout, what):
    def fire():
        log(a, f"HANG: {what} did not return in {timeout}s")
        os._exit(EXIT_HANG)

    t = threading.Timer(timeout, fire)
    t.daemon = True
    t.start()
    return t


def wait_file(path, timeout):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout:
            raise TimeoutError(path)
        time.sleep(0.02)


def touch(path):
    with open(path + ".tmp", "w"):
        pass
    os.rename(path + ".tmp", path)


def run_exporter(a):
    import torch
    import torch.distributed as dist
    from torch.multiprocessing.reductions import reduce_tensor

    importer_ranks = parse_ranks(a.importer_ranks)
    torch.cuda.set_device(0)
    nbytes = a.bucket_mib << 20
    send_buf = torch.zeros(nbytes, dtype=torch.uint8, device="cuda")
    recv_buf = torch.zeros(nbytes, dtype=torch.uint8, device="cuda")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{a.port}",
        rank=a.rank,
        world_size=2,
        device_id=torch.device("cuda", 0),
    )
    dist.all_reduce(torch.zeros(1, device="cuda"))
    log(a, "group ready")

    ipc_buf = torch.empty(a.ipc_mib << 20, dtype=torch.uint8, device="cuda")
    with open(f"{a.dir}/handle{a.rank}.tmp", "wb") as f:
        pickle.dump(reduce_tensor(ipc_buf)[1], f)
    os.rename(f"{a.dir}/handle{a.rank}.tmp", f"{a.dir}/handle{a.rank}")
    for r in importer_ranks:
        wait_file(f"{a.dir}/imported{r}", a.timeout)
    log(a, f"importers on ranks {importer_ranks} hold their buffer; broadcasting")

    wd = watchdog(a, a.timeout, "broadcast + torch.cuda.synchronize")
    for i in range(a.buckets):
        dist.broadcast(recv_buf, src=0)
        torch.cuda.synchronize()
        log(a, f"bucket {i} received")
        send_buf, recv_buf = recv_buf, send_buf
        m = min(nbytes, ipc_buf.numel())
        ipc_buf[:m].copy_(send_buf[:m], non_blocking=True)
        torch.cuda.synchronize()
        if a.rank in importer_ranks:
            touch(f"{a.dir}/bucket{a.rank}_{i}")
            wait_file(f"{a.dir}/ack{a.rank}_{i}", a.timeout)
    wd.cancel()
    log(a, "done")
    os._exit(0)


class HipVmmImport:
    """Open torch's expandable-segment IPC handle with raw HIP VMM calls.

    Handle bytes (torch 2.16, version 3): version u8, 'e', pid i32, pad 4, segment_size u64,
    num_handles u64, handle_type u64, then num_handles exporter fds (i32). Version 2 (torch 2.12)
    has no handle_type field.
    """

    def __init__(self, handle, offset, nbytes, with_host):
        assert handle[1:2] == b"e", f"not an expandable-segment handle: {handle[:2]!r}"
        (pid,) = struct.unpack_from("<i", handle, 2)
        seg, n = struct.unpack_from("<QQ", handle, 10)
        fds = struct.unpack_from(f"<{n}i", handle, 34 if handle[0] >= 3 else 26)
        with open("/proc/self/maps") as maps:
            hip_path = next(line.split()[-1] for line in maps if "libamdhip64" in line)
        hip = ctypes.CDLL(hip_path)
        libc = ctypes.CDLL(None, use_errno=True)

        def chk(rc, what):
            if rc != 0:
                raise RuntimeError(f"{what} failed: hipError {rc}")

        pidfd = libc.syscall(SYS_PIDFD_OPEN, pid, 0)
        assert pidfd >= 0, f"pidfd_open errno {ctypes.get_errno()}"
        va = ctypes.c_void_p()
        chk(
            hip.hipMemAddressReserve(
                ctypes.byref(va),
                ctypes.c_size_t(seg * n),
                ctypes.c_size_t(0),
                ctypes.c_void_p(0),
                ctypes.c_ulonglong(0),
            ),
            "hipMemAddressReserve",
        )
        for i, remote_fd in enumerate(fds):
            fd = libc.syscall(SYS_PIDFD_GETFD, pidfd, remote_fd, 0)
            assert fd >= 0, f"pidfd_getfd errno {ctypes.get_errno()}"
            h = ctypes.c_void_p()
            chk(
                hip.hipMemImportFromShareableHandle(ctypes.byref(h), ctypes.c_void_p(fd), HIP_MEM_HANDLE_TYPE_POSIX_FD),
                "hipMemImportFromShareableHandle",
            )
            os.close(fd)
            chk(
                hip.hipMemMap(
                    ctypes.c_void_p(va.value + i * seg),
                    ctypes.c_size_t(seg),
                    ctypes.c_size_t(0),
                    h,
                    ctypes.c_ulonglong(0),
                ),
                "hipMemMap",
            )

        class AccessDesc(ctypes.Structure):  # hipMemAccessDesc
            _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int), ("flags", ctypes.c_int)]

        descs = [AccessDesc(HIP_MEM_LOCATION_TYPE_DEVICE, 0, HIP_MEM_ACCESS_FLAGS_PROT_READWRITE)]
        if with_host:
            descs.append(AccessDesc(HIP_MEM_LOCATION_TYPE_HOST, 0, HIP_MEM_ACCESS_FLAGS_PROT_READWRITE))
        arr = (AccessDesc * len(descs))(*descs)
        chk(
            hip.hipMemSetAccess(ctypes.c_void_p(va.value), ctypes.c_size_t(seg * n), arr, ctypes.c_size_t(len(descs))),
            "hipMemSetAccess",
        )
        self.hip, self.ptr, self.nbytes = hip, va.value + offset, nbytes

    def copy_to(self, dst):
        rc = self.hip.hipMemcpy(
            ctypes.c_void_p(dst.data_ptr()),
            ctypes.c_void_p(self.ptr),
            ctypes.c_size_t(dst.numel()),
            ctypes.c_int(HIP_MEMCPY_DEVICE_TO_DEVICE),
        )
        if rc != 0:
            raise RuntimeError(f"hipMemcpy failed: hipError {rc}")


def run_importer(a):
    import torch
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    torch.cuda.set_device(0)
    wait_file(f"{a.dir}/handle{a.rank}", a.timeout)
    with open(f"{a.dir}/handle{a.rank}", "rb") as f:
        args = list(pickle.load(f))
    hipimp = buf = None
    if a.importer == "torch":
        args[6] = 0  # device index in this process
        buf = rebuild_cuda_tensor(*args)
        nbytes = buf.numel()
    else:
        hipimp = HipVmmImport(args[7], args[9], args[8], with_host=(a.importer == "hip-host"))
        nbytes = hipimp.nbytes
    torch.cuda.synchronize()
    log(a, f"opened IPC buffer ({nbytes >> 20} MiB) via {a.importer}")
    touch(f"{a.dir}/imported{a.rank}")

    dst = torch.empty(min(nbytes, a.bucket_mib << 20), dtype=torch.uint8, device="cuda")
    wd = watchdog(a, a.timeout + 30, "copy out of the IPC buffer + torch.cuda.synchronize")
    for i in range(a.buckets):
        wait_file(f"{a.dir}/bucket{a.rank}_{i}", a.timeout + 30)
        if hipimp is not None:
            hipimp.copy_to(dst)
        else:
            dst.copy_(buf[: dst.numel()])
        torch.cuda.synchronize()
        touch(f"{a.dir}/ack{a.rank}_{i}")
    wd.cancel()
    log(a, "done")
    os._exit(0)


def driver(a):
    gpus = [int(x) for x in a.gpus.split(",")]
    assert len(gpus) == 2, "--gpus takes exactly two GPU indices"
    importer_ranks = parse_ranks(a.importer_ranks)
    assert set(importer_ranks) <= {0, 1}, "--importer-ranks takes ranks 0 and/or 1"
    d = tempfile.mkdtemp(prefix="vmm_ipc_hang_")
    env = dict(os.environ)
    for k in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
    ):
        env.pop(k, None)
    env["PYTORCH_ALLOC_CONF"] = f"expandable_segments:{a.expandable}"

    procs = []
    for rank, gpu in enumerate(gpus):
        for role in ("exporter", "importer"):
            if role == "importer" and rank not in importer_ranks:
                continue
            penv = dict(env, HIP_VISIBLE_DEVICES=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu))
            if role == "importer" and a.rocr_visible:
                penv.update(ROCR_VISIBLE_DEVICES=str(gpu), HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0")
            cmd = [
                sys.executable,
                HERE,
                "--role",
                role,
                "--rank",
                str(rank),
                "--dir",
                d,
                "--port",
                str(a.port),
                "--t0",
                str(a.t0),
                "--timeout",
                str(a.timeout),
                "--bucket-mib",
                str(a.bucket_mib),
                "--ipc-mib",
                str(a.ipc_mib),
                "--buckets",
                str(a.buckets),
                "--importer",
                a.importer,
                "--importer-ranks",
                a.importer_ranks,
            ]
            procs.append((f"{role}{rank}", subprocess.Popen(cmd, env=penv)))

    rc = {}
    for name, p in procs:
        try:
            rc[name] = p.wait(timeout=a.timeout + 180)
        except subprocess.TimeoutExpired:
            p.kill()
            rc[name] = "killed"
    for _, p in procs:
        if p.poll() is None:
            p.kill()
    tag = (
        f"expandable_segments={a.expandable} importer={a.importer} rocr_visible={a.rocr_visible} "
        f"importer_ranks={a.importer_ranks} gpus={a.gpus} bucket={a.bucket_mib}MiB ipc={a.ipc_mib}MiB"
    )
    print(f"exit codes: {rc}", flush=True)
    if any(v not in (0, EXIT_HANG) for v in rc.values()):
        # one crashed process leaves its peers blocked in the collective: not a HANG verdict
        print(f"RESULT FAIL (a process crashed) {tag}", flush=True)
        return EXIT_CRASH
    if any(v == EXIT_HANG for v in rc.values()):
        print(f"RESULT HANG {tag}", flush=True)
        return EXIT_HANG
    print(f"RESULT PASS {tag}", flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gpus", default="1,2", help="two GPU indices, neither of them GPU 0 for the hang")
    p.add_argument(
        "--expandable",
        default="True",
        choices=["True", "False"],
        help="PYTORCH_ALLOC_CONF=expandable_segments:<value> in every process",
    )
    p.add_argument("--importer", default="torch", choices=["torch", "hip-host", "hip-device"])
    p.add_argument("--rocr-visible", action="store_true", help="importer runs with ROCR_VISIBLE_DEVICES=<its GPU>")
    p.add_argument(
        "--importer-ranks",
        default="0,1",
        help="comma-separated ranks that get an importer process (ranks without one only export)",
    )
    p.add_argument("--bucket-mib", type=int, default=1024)
    p.add_argument("--ipc-mib", type=int, default=1024)
    p.add_argument("--buckets", type=int, default=3)
    p.add_argument("--timeout", type=int, default=30, help="seconds before a wait counts as a hang")
    p.add_argument("--port", type=int, default=29631)
    p.add_argument("--role", default="driver", help=argparse.SUPPRESS)
    p.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--dir", help=argparse.SUPPRESS)
    p.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    a.t0 = a.t0 or time.time()
    if a.role == "driver":
        sys.exit(driver(a))
    try:
        (run_exporter if a.role == "exporter" else run_importer)(a)
    except Exception as e:  # report and exit non-zero so the driver sees a crash, not a hang
        log(a, f"ERROR {type(e).__name__}: {e}")
        sys.stdout.flush()
        os._exit(EXIT_CRASH)


if __name__ == "__main__":
    main()
