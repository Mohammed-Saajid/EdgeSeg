# Avoid shadowing Python's standard-library profile module when scripts are imported.
if __name__ == '__main__':
    import subprocess
    import sys
    from pathlib import Path
    raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).with_name('train.py')),*sys.argv[1:],'--profile']))
else:
    # cProfile imports profile; expose the standard library implementation.
    import sysconfig
    from pathlib import Path
    _path = Path(sysconfig.get_path('stdlib')) / 'profile.py'
    exec(compile(_path.read_bytes(),str(_path),'exec'))
