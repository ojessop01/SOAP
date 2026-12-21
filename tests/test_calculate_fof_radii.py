import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_help_message():
    result = subprocess.run(
        [sys.executable, f"{REPO_ROOT}/misc/calculate_fof_radii.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--reset-ids" in result.stdout
