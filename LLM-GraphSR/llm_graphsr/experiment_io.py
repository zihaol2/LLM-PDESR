"""Portable experiment files and environment configuration; no dataset loading."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

PROJECT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for attempt in range(40):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.025)


def load_env(path=None):
    """Read a local .env without eval, interpolation, shell execution or overrides."""
    path = Path(path) if path else PROJECT / '.env'
    if not path.exists():
        return
    for raw in path.read_text(encoding='utf-8-sig').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:].lstrip()
        if '=' not in line:
            raise ValueError('Invalid .env assignment')
        name, value = line.split('=', 1)
        name, value = name.strip(), value.strip()
        if not re.fullmatch(r'[A-Za-z_]\w*', name):
            raise ValueError('Invalid .env variable name')
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        else:
            value = value.split(' #', 1)[0].rstrip()
        os.environ.setdefault(name, value)


def benchmarks():
    return {row['id']: row for row in read(PROJECT / 'configs/benchmarks.json')['cases']}


def source_digest():
    package = PROJECT / 'llm_graphsr'
    files = {p.relative_to(package).as_posix(): sha(p) for p in package.rglob('*.py')
             if 'evaluation' not in p.relative_to(package).parts}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def append_error(root, record):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'errors.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


def run_folders(root):
    return sorted({p.parent for p in Path(root).rglob('run.json')})


def usage(folder):
    records = [read(p) for p in sorted((Path(folder) / 'llm').glob('*/api/*_record.json'))]
    result = dict(logical_calls=len(records), accepted=sum(r.get('status') == 'accepted' for r in records),
                  failed_logical=sum(r.get('status') != 'accepted' for r in records),
                  http_attempts=sum(r.get('http_attempts', 0) for r in records),
                  http_failures=sum(r.get('failed_attempts', 0) for r in records),
                  retries=sum(r.get('retry_count', 0) for r in records),
                  usage_missing_attempts=sum((r.get('usage') or {}).get('usage_missing_attempts', 0) for r in records))
    for name in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'total_tokens'):
        result[name] = sum((r.get('usage') or {}).get(name, 0) or 0 for r in records)
    result['token_is_lower_bound'] = result['usage_missing_attempts'] > 0
    result['returned_models'] = sorted({a['returned_model'] for r in records for a in r.get('attempts', []) if a.get('returned_model')})
    return result
