"""The build backend of axyvora-ml (``[build-system]`` in pyproject.toml): setuptools, on a clean copy.

setuptools puts everything it finds in ``build/lib`` into the wheel, including what an earlier build left
there. ``pip install .`` after ``git pull``, or after ``git checkout`` of an older release, then installed
modules that the checked-out version does not have. Here setuptools builds each wheel in a new temporary
folder, from a copy of the files it needs: the wheel holds this source tree and nothing else, a read-only
source folder can be installed, and two installs from one folder do not disturb each other.

Editable installs and source archives are setuptools' own: they read the tree in place.
"""

import contextlib
import os
import shutil
import tempfile

from setuptools import build_meta as _setuptools
from setuptools.build_meta import (  # noqa: F401 - hooks used as they are
    build_editable,
    build_sdist,
    get_requires_for_build_editable,
    get_requires_for_build_sdist,
    prepare_metadata_for_build_editable,
)

INPUTS = ("pyproject.toml", "README.md", "LICENSE", "NOTICE")


@contextlib.contextmanager
def _clean_copy():
    source = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="axyvora-build-") as tmp:
        for name in INPUTS:
            shutil.copyfile(name, os.path.join(tmp, name))
        # only the package: src/ itself is created here, so it is writable when the source is not
        for folder, subfolders, files in os.walk(os.path.join("src", "axyvora")):
            subfolders[:] = [d for d in subfolders if d != "__pycache__"]
            os.makedirs(os.path.join(tmp, folder))
            for name in files:
                shutil.copyfile(os.path.join(folder, name), os.path.join(tmp, folder, name))
        os.chdir(tmp)
        try:
            yield
        finally:
            os.chdir(source)


def get_requires_for_build_wheel(config_settings=None):
    with _clean_copy():
        return _setuptools.get_requires_for_build_wheel(config_settings)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    metadata_directory = os.path.abspath(metadata_directory)
    with _clean_copy():
        return _setuptools.prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    wheel_directory = os.path.abspath(wheel_directory)
    metadata_directory = metadata_directory and os.path.abspath(metadata_directory)
    with _clean_copy():
        return _setuptools.build_wheel(wheel_directory, config_settings, metadata_directory)
