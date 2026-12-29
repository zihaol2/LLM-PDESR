"""Verify all frozen observations; this is not a search process."""
from pathlib import Path
import sys
import hashlib
import json
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]

def main():
    import numpy as np
    records = json.loads((ROOT / 'datasets/manifest.json').read_text(encoding='utf-8'))['files']
    assert len(records) == 57 and len({r['task_id'] for r in records}) == 19
    assert all(r['task_id'] != 'ODE053' for r in records)
    for row in records:
        path = ROOT / row['path']
        assert path.resolve().is_relative_to(ROOT / 'datasets')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row['sha256']:
            raise RuntimeError('Data hash mismatch: ' + row['path'])
        with np.load(path, allow_pickle=False) as data:
            t = data['t']
            assert t.ndim == 1 and np.all(np.diff(t) > 0)
            shapes = {k: list(data[k].shape) for k in data.files}
        print(row['task_id'], row['split'], 'SHA256 OK', shapes)
    print('VERIFIED: 19 benchmarks, 57 original Train/Val/Test files; ODE053 excluded.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
