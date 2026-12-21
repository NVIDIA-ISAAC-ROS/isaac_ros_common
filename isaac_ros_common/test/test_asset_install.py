# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise incremental asset builds without ROS or downloaded assets."""

import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


class AssetInstallTest(unittest.TestCase):
    """Skipped and failed installations must remain eligible for the next build."""

    def test_incremental_install(self):
        helper = Path(os.environ.get(
            'ASSET_CMAKE_HELPER',
            Path(__file__).parents[1] / 'cmake/isaac_ros_common-extras-assets.cmake')).resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            (source / 'asset_scripts').mkdir(parents=True)
            recipe = source / 'recipe'
            recipe.write_text('v1')
            installer = source / 'asset_scripts/install_fixture.sh'
            installer.write_text('''#!/bin/sh
set -eu
if [ "${1:-}" = --print-install-paths ]; then
  printf '%s %s' "$FIXTURE_ROOT/asset-a" "$FIXTURE_ROOT/asset-b"
  exit 0
fi
if [ -n "${ISAAC_ROS_SKIP_ASSET_INSTALL:-}" ]; then exit 0; fi
if [ -e "$FIXTURE_ROOT/fail" ]; then exit 1; fi
echo installed >> "$FIXTURE_ROOT/calls"
cp "$FIXTURE_ROOT/source/recipe" "$FIXTURE_ROOT/asset-a"
cp "$FIXTURE_ROOT/source/recipe" "$FIXTURE_ROOT/asset-b"
''')
            installer.chmod(0o755)
            (source / 'CMakeLists.txt').write_text(f'''
cmake_minimum_required(VERSION 3.22)
project(asset_fixture NONE)
function(ament_index_register_resource)
endfunction()
include("{helper}")
install_isaac_ros_asset(install_fixture DEPENDS "${{CMAKE_CURRENT_SOURCE_DIR}}/recipe")
''')
            env = dict(os.environ, FIXTURE_ROOT=str(root))
            env.pop('ISAAC_ROS_SKIP_ASSET_INSTALL', None)
            build_dir = root / 'build'

            def run(args, extra=None, success=True):
                result = subprocess.run(args, env=env | (extra or {}), capture_output=True,
                                        text=True, timeout=30)
                self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

            def build(**kwargs):
                run(['cmake', '--build', str(build_dir)], **kwargs)

            def check_install(version, calls):
                self.assertEqual((root / 'asset-a').read_text(), version)
                self.assertEqual((root / 'asset-b').read_text(), version)
                self.assertEqual(len((root / 'calls').read_text().splitlines()), calls)

            run(['cmake', '-S', str(source), '-B', str(build_dir), '-G', 'Unix Makefiles'])
            build()
            build()
            check_install('v1', 1)

            # A skipped refresh must not bless the existing outputs for the new recipe.
            time.sleep(1.1)
            recipe.write_text('v2')
            build(extra={'ISAAC_ROS_SKIP_ASSET_INSTALL': '1'})
            check_install('v1', 1)
            build()
            build()
            check_install('v2', 2)

            # Missing outputs and failed installations must also retry without reconfiguration.
            (root / 'asset-b').unlink()
            build(extra={'ISAAC_ROS_SKIP_ASSET_INSTALL': '1'})
            self.assertFalse((root / 'asset-b').exists())
            (root / 'fail').touch()
            build(success=False)
            (root / 'fail').unlink()
            build()
            build()
            check_install('v2', 3)


if __name__ == '__main__':
    unittest.main()
