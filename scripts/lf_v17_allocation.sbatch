#!/bin/bash
#SBATCH --job-name=lf-v17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --signal=B:USR1@300
# Submit this script ONCE with a foreground campaign driver and its arguments.
# See docs/LF_V17_CALIBRATION_3090X8.md for prerequisites and driver contract.
set -euo pipefail
if (( $# == 0 )); then
    echo "usage: $0 DRIVER [args ...]" >&2
    exit 64
fi
# Keep the batch PID, so advance warning reaches the driver. No separate
# allocation per phase. The short preflight exits before the driver starts.
exec python3 -c '
import fcntl
import os
import re
import stat
import subprocess
import sys

def fail(message):
    raise SystemExit("lf_v17: " + message)

slurm = bool(os.environ.get("SLURM_JOB_ID"))
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
uuid_pattern = r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
if len(visible) != 8 or len(set(visible)) != 8 or any(not x for x in visible):
    fail("expected exactly eight distinct assigned CUDA_VISIBLE_DEVICES")
if not slurm:
    directory = os.environ.get("LF_GPU_LOCK_DIR", "")
    if not os.path.isabs(directory) or not all(re.fullmatch(uuid_pattern, u) for u in visible):
        fail("outside Slurm require a shared absolute LF_GPU_LOCK_DIR and full GPU UUIDs")
    # Use lab-provisioned regular lock files. Never remove or recreate them.
    for uuid in sorted(visible):
        fd = os.open(os.path.join(directory, uuid + ".lock"),
                     os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            fail("invalid lock file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fail("GPU already reserved by another cooperating job")
        os.set_inheritable(fd, True)
    # Advisory locks alone cannot detect users who ignore the lab convention.
    ids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                   "--format=csv,noheader,nounits"], text=True)
    if set(visible).intersection(line.strip() for line in ids.splitlines()):
        fail("active compute process on an assigned device")
# Query through CUDA under the active mask, in a separate process so no CUDA
# context or allocations survive preflight.
subprocess.run([sys.executable, "-c", """
import torch
if torch.cuda.device_count() != 8:
    raise SystemExit("expected eight CUDA devices")
for i in range(8):
    p = torch.cuda.get_device_properties(i)
    if not p.name.endswith("RTX 3090") or p.total_memory < 23 * (1 << 30):
        raise SystemExit("unexpected GPU model or capacity")
"""], check=True)
os.execvp(sys.argv[1], sys.argv[1:])
' "$@"
