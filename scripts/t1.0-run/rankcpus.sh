#!/bin/sh
# Print KF_RANK_CPUS for the visible GPUs: rank i gets the CPUs local to GPU i (sysfs local_cpulist of its PCI device)
# that this container may use (cgroup cpuset), as a comma list; ';' between ranks. tppo2 launch() pins each rank to
# its list (it reads plain comma lists, so ranges are expanded here). Every list equal is fine on a one-socket host.
allowed=$(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || cat /sys/fs/cgroup/cpuset/cpuset.effective_cpus 2>/dev/null)
python3 - "$allowed" <<'PY'
import subprocess
import sys


def expand(text):
    out = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


allowed = expand(sys.argv[1]) if sys.argv[1].strip() else set()
buses = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                       capture_output=True, text=True, check=True).stdout.split()
lists = []
for bus in buses:
    domain, rest = bus.lower().split(":", 1)        # 00000000:01:00.0 -> /sys/bus/pci/devices/0000:01:00.0
    try:
        local = expand(open(f"/sys/bus/pci/devices/{domain[-4:]}:{rest}/local_cpulist").read())
    except OSError:
        local = set()
    cpus = (local & allowed) if local and allowed else (local or allowed)
    lists.append(",".join(str(c) for c in sorted(cpus)))
print(";".join(lists))
PY
