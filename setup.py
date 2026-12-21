"""Never copy a previous build's files into a new wheel."""
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import setup

with TemporaryDirectory(dir=".", prefix=".pfl-") as build_dir:
    setup(options={"build": {"build_base": Path(build_dir).name}})
