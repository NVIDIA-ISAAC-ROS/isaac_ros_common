# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import subprocess
import sys

import pytest
import yaml


@pytest.mark.parametrize('output', ['version_info.yaml', 'build/nested/version_info.yaml'])
def test_version_output_path(tmp_path, output):
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'isaac_ros_version_embed.py'
    source = tmp_path / 'package'
    source.mkdir()
    (source / 'package.xml').write_text('<package><version>1.2.3</version></package>')

    subprocess.run(
        [sys.executable, str(script), '--source-dir', str(source), '--output', output],
        cwd=tmp_path, check=True,
    )

    info = yaml.safe_load((tmp_path / output).read_text())
    assert info['version'] == '1.2.3'
    assert info['build_datetime']
