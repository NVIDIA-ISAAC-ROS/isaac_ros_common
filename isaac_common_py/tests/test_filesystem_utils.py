# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from isaac_common_py.filesystem_utils import create_workdir


def test_create_workdir_relative_base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = Path('runs') / 'example'
    latest = base / 'latest'

    for version in ('v1', 'v2'):
        workdir = create_workdir(base, version)
        assert workdir == base / version
        assert latest.is_symlink()
        assert latest.samefile(workdir)
