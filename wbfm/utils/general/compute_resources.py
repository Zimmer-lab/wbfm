"""CPU and memory available to this process on a workstation or SLURM allocation."""
import os
from pathlib import Path

import psutil


def usable_cpus():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    return max(1, min(cpus, int(os.environ.get('SLURM_CPUS_PER_TASK') or cpus)))


def available_memory(cpus):
    available = psutil.virtual_memory().available
    # Slurm exports MiB. Account for other processes already using the job allocation where cgroups expose it.
    slurm_mb = int(os.environ.get('SLURM_MEM_PER_NODE') or 0) or cpus * int(os.environ.get('SLURM_MEM_PER_CPU') or 0)
    if slurm_mb:
        available = min(available, slurm_mb * 1024**2)
    membership = Path('/proc/self/cgroup')
    if membership.exists():
        for entry in membership.read_text().splitlines():
            _, controllers, path = entry.split(':', 2)
            if controllers == '':
                root, limit, usage = Path('/sys/fs/cgroup'), 'memory.max', 'memory.current'
            elif 'memory' in controllers.split(','):
                root, limit, usage = Path('/sys/fs/cgroup/memory'), 'memory.limit_in_bytes', 'memory.usage_in_bytes'
            else:
                continue
            folder = root / path.lstrip('/')
            while True:
                try:
                    maximum = (folder / limit).read_text().strip()
                    if maximum.isdigit():
                        available = min(available, int(maximum) - int((folder / usage).read_text()))
                except OSError:
                    pass
                if folder == root:
                    break
                folder = folder.parent
    return max(0, available)
