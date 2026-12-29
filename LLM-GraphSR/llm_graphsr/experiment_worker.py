"""A fresh search process: Train/Val only, immutable identity, durable completion."""
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

from .experiment_io import PROJECT, read, dump, sha, benchmarks, source_digest, usage, load_env


@contextmanager
def run_lock(folder):
    """OS locks are released even after process termination; no stale PID guesses."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stream = (folder / '.run.lock').open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0, 2)
            if stream.tell() == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('Another process owns this run') from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError('Another process owns this run') from exc
        yield
    finally:
        stream.close()


def search_guard(allowed_npz, offline):
    allowed = {Path(p).resolve() for p in allowed_npz}
    private = (PROJECT / 'evaluation').resolve()
    evaluator = (PROJECT / 'llm_graphsr/evaluation').resolve()
    stats = dict(blocked_private_reads=0, blocked_network=0)

    def hook(event, args):
        if offline and event in ('socket.connect', 'socket.getaddrinfo', 'subprocess.Popen'):
            stats['blocked_network'] += 1
            raise PermissionError('Network and child processes are disabled for wo_llm discovery')
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            mode = args[1] if len(args) > 1 else 'r'
            writing = isinstance(mode, str) and any(c in mode for c in 'wax+')
            if not writing and (path.is_relative_to(private) or path.is_relative_to(evaluator)
                                or path.suffix.lower() == '.npz' and path.is_relative_to(PROJECT / 'datasets') and path not in allowed):
                stats['blocked_private_reads'] += 1
                raise PermissionError('Discovery cannot read evaluation references or non-Train/Val observations')

    sys.addaudithook(hook)
    return stats


def execute(job):
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    import numpy as np
    from .config import SearchConfig, configured
    from . import core as C, search
    from .llm.model_adapter import resolve

    load_env()
    row = benchmarks()[job['task']]
    paper = read(job['config_path'])['settings']
    options = {k: v for k, v in paper.items() if k in SearchConfig.__dataclass_fields__}
    options.update(use_llm=job['setting'] != 'wo_llm', decode_roles=False,
                   seed=job['seed'], model=job['model'], base_url=job['base_url'], noise_sigma=0.0,
                   allow_explicit_time=row['allow_explicit_time'])
    if job['smoke']:
        options.update(rounds=1, linear_fits_per_field_round=2, nonlinear_fits_per_field_round=2,
                       reduce_fits_per_field_round=1, final_refit_candidates=1, final_refit_max_nfev=20)
    config = SearchConfig(**options)
    adapter = resolve(job['model'], job['base_url'], job['profile'], job['model_options'])
    identity = dict(protocol='Fair19 v6', task_id=row['id'], setting=job['setting'],
                    model=job['model'], seed=job['seed'], smoke=job['smoke'],
                    settings=config.settings(), paper_config_sha256=sha(job['config_path']),
                    api_adapter=adapter, source_sha256=source_digest(),
                    observations={s: dict(path=row[s + '_npz'], sha256=row[s + '_sha256']) for s in ('train', 'val')},
                    prior_sha256=row['domain_context_sha256'] if job['setting'] == 'd1v1' else hashlib.sha256(b'').hexdigest())
    folder = Path(job['run_dir']).resolve()
    with run_lock(folder):
        identity_path = folder / 'identity.json'
        if identity_path.exists() and read(identity_path) != identity:
            raise RuntimeError('Run identity changed; choose a new --output-dir instead of reusing this run')
        if not identity_path.exists():
            if any((folder / name).exists() for name in ('checkpoint.json', 'final_result.json')):
                raise RuntimeError('Refusing output without a matching run identity')
            dump(identity_path, identity)
        final_path = folder / 'final_result.json'
        seal_path = folder / 'frozen_before_test.json'
        state_path = folder / 'run.json'
        previous = read(state_path) if state_path.exists() else {}
        if final_path.exists() and seal_path.exists():
            if sha(final_path) != read(seal_path)['final_result_sha256']:
                raise RuntimeError('Frozen equation hash changed')
            if previous.get('status', '').startswith('completed'):
                print('SKIP_COMPLETED', row['id'], flush=True)
                return 0
        started = time.time()
        state = dict(task_id=row['id'], setting=job['setting'], model=job['model'], seed=job['seed'],
                     slice=row['slice'], family=row['task_type'], smoke=job['smoke'],
                     status='running', started_unix=previous.get('started_unix', started),
                     settings=config.settings(), api_adapter=adapter)
        dump(state_path, state)
        paths = [PROJECT / row[s + '_npz'] for s in ('train', 'val')]
        for split, path in zip(('train', 'val'), paths):
            if sha(path) != row[split + '_sha256']:
                raise RuntimeError('Frozen ' + split + ' hash mismatch')
        audit = search_guard(paths, offline=job['setting'] == 'wo_llm')
        prior = row['domain_context'] if job['setting'] == 'd1v1' else ''
        case = dict(id=row['id'], fields=row['fields'], coordinates=row['coordinates'],
                    allow_explicit_time=row['allow_explicit_time'], noise_sigma=0.0,
                    prior=prior, prior_level='D1V1' if job['setting'] == 'd1v1' else 'D0V1',
                    prior_sha256=hashlib.sha256(prior.encode()).hexdigest())
        for split in ('train', 'val'):
            case[split + '_npz'] = str((PROJECT / row[split + '_npz']).resolve())
            case[split + '_sha256'] = row[split + '_sha256']
        try:
            random.seed(job['seed'])
            np.random.seed(job['seed'])
            with configured(config, folder / 'feature_cache'):
                for name, value in paper.items():
                    if name not in SearchConfig.__dataclass_fields__ and name not in ('llm_enabled','prior_level','model','base_url'):
                        C.SETTINGS[name] = value
                C.SETTINGS['api_adapter'] = adapter
                effective_settings = copy.deepcopy(C.SETTINGS)
                effective_settings.pop('cache_dir', None)
                state['settings'] = effective_settings
                dump(state_path, state)
                dump(folder / 'search_config.json', dict(case={**case, **{s + '_npz': row[s + '_npz'] for s in ('train','val')}}, settings=effective_settings, api_adapter=adapter))
                if config.use_llm:
                    from .llm.client import credentials
                    credentials()
                result = search.run(case, folder)
            assert result['completed_rounds'] == config.rounds
            digest = sha(final_path)
            if seal_path.exists():
                assert read(seal_path)['final_result_sha256'] == digest
            else:
                dump(seal_path, dict(final_result_sha256=digest, frozen_unix=time.time(), completed_rounds=config.rounds))
            used = usage(folder)
            if job['setting'] == 'wo_llm':
                assert used['http_attempts'] == used['total_tokens'] == 0
            state.update(status='completed_with_api_failures' if used['failed_logical'] else 'completed',
                         completed_unix=time.time(), current_session_seconds=time.time() - started,
                         search_seconds=result['seconds'], final_result_sha256=digest, usage=used,
                         search_access=audit, completed_rounds=config.rounds)
            dump(state_path, state)
            print('FROZEN', row['id'], 'seconds', result['seconds'], 'usage', used, flush=True)
            return 0
        except BaseException:
            state.update(status='failed', error_traceback=traceback.format_exc(), failed_unix=time.time(),
                         usage=usage(folder), search_access=audit)
            dump(state_path, state)
            raise


def main(path):
    job = read(path)
    try:
        return execute(job)
    except BaseException:
        error = dict(traceback=traceback.format_exc(), time=time.time())
        folder = Path(job['run_dir'])
        dump(folder / 'worker_error.json', error)
        state_path = folder / 'run.json'
        previous = read(state_path) if state_path.exists() else None
        if previous is None:
            case = benchmarks()[job['task']]
            previous = dict(task_id=job['task'], setting=job['setting'], model=job['model'], seed=job['seed'],
                            smoke=job['smoke'], slice=case['slice'], family=case['task_type'])
        if not previous.get('status', '').startswith('completed'):
            previous.update(status='failed', error_traceback=error['traceback'], failed_unix=error['time'])
            dump(state_path, previous)
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
