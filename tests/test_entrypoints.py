from pathlib import Path
import subprocess
import sys


ROOT=Path(__file__).parents[1]


def test_cli_entry_points_import_and_parse_help():
    for script in ('train.py', 'evaluate.py', 'profile.py', 'generate_report.py'):
        result=subprocess.run([sys.executable, str(ROOT/'scripts'/script), '--help'],
                              cwd=ROOT, capture_output=True, text=True, check=True)
        assert 'usage:' in result.stdout.lower()
