"""Explicit, offline preparation; expensive fitting is never triggered by a browser."""
import argparse
import json
import os
from .research import ARTIFACT, build


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-walk-forward', action='store_true', help='Compatibility flag; full verification is always required')
    args=parser.parse_args()
    os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
    payload=build(True)
    ARTIFACT.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=ARTIFACT.parent, delete=False) as f:
        tmp=__import__('pathlib').Path(f.name)
        try:
            json.dump(payload, f, allow_nan=False, separators=(',',':'))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(ARTIFACT)
    finally:
        tmp.unlink(missing_ok=True)
    print('Prepared',ARTIFACT)

if __name__=='__main__': main()
