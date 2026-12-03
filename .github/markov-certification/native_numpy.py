"""Test a lower NumPy in a separate environment; never change native certified locks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

out=Path("native-evidence").resolve()
out.mkdir(exist_ok=True)
base=Path("requirements-repro-py312-"+("windows" if sys.platform=="win32" else "macos")+".txt")
version="2.4.6"
def run(*args):
    with (out/"experiment.log").open("a",encoding="utf-8") as f:
        f.write("\nCOMMAND "+repr(args)+"\n"); f.flush()
        p=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
        for line in p.stdout:
            f.write(line); print(line,end="",flush=True)
        if p.wait(): raise RuntimeError("Experiment command failed: "+repr(args))
if "--certify-adopted" in sys.argv:
    import numpy
    assert numpy.__version__ == version
    assert sum(line.startswith("numpy=="+version+" ") for line in base.read_text().splitlines()) == 1
    (out/"native-certified.lock.txt").write_bytes(base.read_bytes())
    os.environ["LOKY_MAX_CPU_COUNT"]="1"
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    run(sys.executable,"-m","pip","check")
    run(sys.executable,"-c","from app.research import walk_forward, bayesian, hmm_and_strategy, market_history, assert_certified; h=market_history(); r,s=hmm_and_strategy(); assert_certified({'overview':{'validated_rows':len(h),'tickers':int(h.Name.nunique()),'excluded_rows':93612-len(h)},'bayesian':{'close_to_close':bayesian('close_to_close')},'regimes':r,'strategy':s}); walk_forward(True); print('Native certified: all ten fingerprints and HMM/RL results match')")
    (out/"result.json").write_text(json.dumps({"status":"passed","numpy":version,"adopted":True,"lock_sha256":hashlib.sha256(base.read_bytes()).hexdigest()}))
    manifest = "".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS.txt")
    (out/"SHA256SUMS.txt").write_text(manifest)
    sys.exit(0)
try:
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        run(sys.executable,"-m","venv",str(d/"venv"))
        py=str(d/"venv"/("Scripts/python.exe" if sys.platform=="win32" else "bin/python"))
        run(py,"-m","pip","install","--only-binary=:all:","pip==26.3")
        run(py,"-m","pip","download","--no-deps","--only-binary=:all:","--dest",str(d),"numpy=="+version)
        wheels=list(d.glob("numpy-*.whl"))
        assert len(wheels)==1
        replacement="numpy=="+version+" --hash=sha256:"+hashlib.sha256(wheels[0].read_bytes()).hexdigest()
        lines=base.read_text().splitlines()
        assert sum(x.startswith("numpy==") for x in lines)==1
        candidate=out/"native-experimental.lock.txt"
        candidate.write_text("\n".join(replacement if x.startswith("numpy==") else x for x in lines)+"\n")
        run(py,"-m","pip","install","--require-hashes","--only-binary=:all:","-r",str(candidate))
        run(py,"-m","pip","check")
        run(py,"-m","pytest","tests","-q")
        os.environ["LOKY_MAX_CPU_COUNT"]="1"
        os.environ["OPENBLAS_NUM_THREADS"]="1"
        run(py,"-c","from app.research import walk_forward, bayesian, hmm_and_strategy, market_history, assert_certified; h=market_history(); r,s=hmm_and_strategy(); assert_certified({'overview':{'validated_rows':len(h),'tickers':int(h.Name.nunique()),'excluded_rows':93612-len(h)},'bayesian':{'close_to_close':bayesian('close_to_close')},'regimes':r,'strategy':s}); walk_forward(True); print('Native candidate: all ten fingerprints and HMM/RL results match')")
        (out/"result.json").write_text(json.dumps({"status":"passed","numpy":version,"adopted":False}))
except Exception as e:
    (out/"result.json").write_text(json.dumps({"status":"failed","numpy":version,"adopted":False,"error":str(e)}))
    raise
