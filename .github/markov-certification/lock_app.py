"""Generate a wheel-hash lock against the untouched certified Linux research lock.
Run only in Python 3.12 / Ubuntu 24.04 with package-index access. No installs here.
"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path.cwd()
BASE = ROOT / 'requirements-repro-py312.txt'
DIRECT = ROOT / 'requirements-app.txt'
OUT = ROOT / 'requirements-app.lock.txt'

def run(*args):
    subprocess.run([sys.executable, '-m', 'pip', *args], check=True)

def main():
    if sys.version_info[:2] != (3, 12) or sys.platform != 'linux':
        raise SystemExit('Use the certified Linux Python 3.12 environment')
    base = {}
    for line in BASE.read_text().splitlines():
        m = re.match(r'^([\w.-]+)==([^\s;]+)', line)
        if m:
            base[canonicalize_name(m[1])] = m[2]
    if not base:
        raise SystemExit('No certified base pins found')
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        constraints = d / 'constraints.txt'
        constraints.write_text(''.join(f'{n}=={v}\n' for n,v in sorted(base.items())))
        report = d/'report.json'
        run('install','--dry-run','--ignore-installed','--only-binary=:all:','--report',str(report),'-c',str(constraints),'-r',str(DIRECT))
        resolved = {canonicalize_name(x['metadata']['name']): x['metadata']['version'] for x in json.loads(report.read_text())['install']}
        added = {n:v for n,v in resolved.items() if n not in base}
        for n,v in resolved.items():
            if n in base and base[n]!=v: raise RuntimeError(f'Base lock drift: {n}')
        wheels = d/'wheels'; wheels.mkdir()
        if added:
            run('download','--no-deps','--only-binary=:all:','--dest',str(wheels),*(f'{n}=={v}' for n,v in sorted(added.items())))
        hashes = {}
        for wheel in wheels.glob('*.whl'):
            n,v,*_ = parse_wheel_filename(wheel.name)
            n=canonicalize_name(n)
            if n not in added or str(v)!=added[n]: raise RuntimeError(f'Unexpected wheel: {wheel.name}')
            hashes[n]=hashlib.sha256(wheel.read_bytes()).hexdigest()
        if hashes.keys()!=added.keys(): raise RuntimeError('Incomplete wheel set')
        content = '# Additional Linux Python 3.12 wheels; install alongside the unchanged research lock.\n'+''.join(f'{n}=={added[n]} --hash=sha256:{hashes[n]}\n' for n in sorted(added))
        OUT.write_text(content)
    print(f'Generated candidate lock: {OUT} ({len(added)} additional packages). Verify in a fresh environment.')

if __name__=='__main__': main()
