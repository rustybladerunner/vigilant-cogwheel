"""Runs the taste guard with the suite: taste/ stays untracked, and no tracked file
names anything from the local taste/banned.txt (skipped when that list is absent)."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_taste_guard_passes():
    result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'taste_guard.py')],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
