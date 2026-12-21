"""Locate the configured output database without importing instrument drivers."""
import os
from pathlib import Path


def output_database():
    if "PYLAB_LOCAL_SPECIFIC" in os.environ and "PYLAB_OUT_SPECIFIC" in os.environ:
        values = [os.environ["PYLAB_OUT_SPECIFIC"]]
    elif "PYLAB_DB_OUT" in os.environ:
        values = [os.environ["PYLAB_DB_OUT"]]
    else:
        values = [v for k, v in os.environ.items() if k.startswith("PYLAB_DB_OUT_")]
    if not values:
        return None
    if any(not Path(v).is_absolute() for v in values):
        raise ValueError("Set PYLAB_DB_OUT to an absolute database path")
    roots = {Path(v).resolve(strict=True) for v in values}
    if len(roots) != 1:
        raise ValueError("Multiple output databases found. Set PYLAB_DB_OUT explicitly.")
    root = roots.pop()
    if not root.is_dir():
        raise NotADirectoryError(root)
    return root
