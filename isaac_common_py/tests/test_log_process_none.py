# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys

from isaac_common_py import subprocess_utils


def test_silent_output_after_exit(tmp_path):
    log_file = tmp_path / 'output.log'
    with subprocess.Popen(
        [sys.executable, '-c', "print('first'); print(); print('last', end='')"],
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        process.wait(timeout=10)
        output = subprocess_utils.log_process_none(process, log_file)

    assert output == ['first', '', 'last']
    assert log_file.read_text() == 'first\n\nlast'


def test_silent_command_returns_merged_output(tmp_path):
    log_file = tmp_path / 'merged.log'
    output = subprocess_utils.run_command(
        mnemonic='Local command',
        command=[sys.executable, '-u', '-c',
                 "import sys; print('one'); print('two', file=sys.stderr)"],
        log_file=log_file,
        print_mode='none',
    )

    assert output == ['one', 'two']
    assert log_file.read_text().splitlines() == output
