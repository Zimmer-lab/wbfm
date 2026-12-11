"""
Tests on real projects of the lab's cluster storage. On the cluster they are under /scratch; on workstations that mount
the cluster storage, under /lisc/data/scratch. Tests skip (naming the path) where neither is available.
"""
from pathlib import Path

import pytest

_MOUNT_PREFIXES = ('', '/lisc/data')


def cluster_path(path: str) -> str:
    """The first existing location of a cluster path (given as /scratch/...), or skip the test."""
    for prefix in _MOUNT_PREFIXES:
        candidate = Path(prefix + path)
        if candidate.exists():
            return str(candidate)
    pytest.skip(f"Cluster data not available on this machine: {path}")
