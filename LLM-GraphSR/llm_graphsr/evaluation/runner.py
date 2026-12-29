"""Independent post-freeze F.1/F.2 and clean Test evaluation; never performs fits."""
import math
from pathlib import Path
import statistics
import sys
import time
import traceback

from ..experiment_io import PROJECT, read, dump, sha


def evaluate(folder):
    folder = Path(folder).resolve()
    final_path = folder / 'final_result.json'
    state = read(folder / 'run.json')
    if not state['status'].startswith('completed'):
        raise RuntimeError('Search has not completed and frozen a final equation')
    seal = read(folder / 'frozen_before_test.json')
    digest = sha(final_path)
    if digest != seal['final_result_sha256'] or digest != state['final_result_sha256']:
        raise RuntimeError('Final equation hash does not match the frozen search')
    reference_path = PROJECT / 'evaluation/references.json'
    reference_digest = sha(reference_path)
    evaluation_path = folder / 'evaluation.json'
    if evaluation_path.exists():
        old = read(evaluation_path)
        if old['final_result_sha256'] != digest or old['reference_config_sha256'] != reference_digest:
            raise RuntimeError('Completed evaluation does not match the frozen result/reference')
        print('SKIP_EVALUATED', state['task_id'], flush=True)
        return old
    references = {x['id']: x for x in read(reference_path)['cases']}
    row = references[state['task_id']]
    case = dict(id=row['id'], fields=row['fields'], coordinates=row['coordinates'], noise_sigma=0.0)
    result = read(final_path)
    from . import matcher
    from .exact_pruning import install
    from .equivalence import dual
    pruning = []
    install(matcher, pruning)
    components = {f: matcher.component(case, eq, row['reference'][f]) for f, eq in result['equations'].items()}
    # Exclusive claim is written BEFORE Test is opened. An interrupted evaluation
    # cannot silently read Test a second time on a later invocation.
    claim = folder / 'evaluation_started.json'
    with claim.open('x', encoding='utf-8') as stream:
        import json
        json.dump(dict(final_result_sha256=digest, started_unix=time.time()), stream)
    started = time.perf_counter()
    try:
        import numpy as np
        from ..chain_numerics import ChainData
        from ..fitting import prediction
        from ..config import SearchConfig, configured
        with configured(SearchConfig(use_llm=False, decode_roles=False, noise_sigma=0.0), folder / 'feature_cache'):
            test = ChainData(case, prepare=False, path_override=PROJECT / row['test_npz'], split_name='test')
            if test.observation_sha256 != row['test_sha256']:
                raise RuntimeError('Frozen Test hash mismatch')
            tests = {}
            for field, model in result['frozen_models'].items():
                try:
                    error = prediction(test, model) - test.y[field]
                    if not np.isfinite(error).all():
                        raise ValueError('Nonfinite frozen Test prediction')
                    mse = float(np.mean(error ** 2))
                    nrmse = float(np.sqrt(mse / max(test.scale[field], 1e-30)))
                    if not math.isfinite(nrmse):
                        raise ValueError('Nonfinite Test NRMSE')
                    tests[field] = dict(status='valid', MSE=mse, NRMSE=nrmse)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    tests[field] = dict(status='domain_invalid', MSE=None, NRMSE=None, error=type(exc).__name__ + ': ' + str(exc))
        valid = [x['NRMSE'] for x in tests.values() if x['NRMSE'] is not None]
        all_valid = len(valid) == len(row['fields'])
        record = dict(task_id=row['id'], method=state['model'], setting=state['setting'], seed=state['seed'],
                      smoke=state['smoke'], Case_J=statistics.mean(x['J'] for x in components.values()),
                      SR=statistics.mean(x['mechanism_recall'] for x in components.values()),
                      Exact=all(x['fully_recovered'] for x in components.values()), components=components,
                      Test=tests, Test_NRMSE=statistics.mean(valid) if all_valid else None,
                      Test_valid=all_valid, valid_components=len(valid), component_count=len(row['fields']),
                      equations=result['equations'], final_result_sha256=digest,
                      reference_config_sha256=reference_digest, test_sha256=row['test_sha256'],
                      test_used_for_selection=False, evaluation_count=1, exact_pruning=pruning,
                      evaluation_seconds=time.perf_counter() - started)
        record = dual(record)
        assert sha(final_path) == digest
        dump(evaluation_path, record)
        print('EVALUATED', row['id'], 'F1', record['F1'], 'paper', record['paper'], 'Test', record['Test_NRMSE'], flush=True)
        return record
    except BaseException:
        dump(folder / 'evaluation_error.json', dict(traceback=traceback.format_exc(), started_claim_exists=True))
        raise


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -m llm_graphsr.evaluation.runner RUN_DIR')
    evaluate(sys.argv[1])
