"""Equal-component then equal-task summaries of frozen evaluations, with coverage."""
import csv
import json
from pathlib import Path
import statistics

from .experiment_io import read, dump, run_folders, benchmarks, finite


def collect(root):
    root = Path(root).resolve()
    cases = benchmarks()
    rows = []
    for folder in run_folders(root):
        state = read(folder / 'run.json')
        evaluation = read(folder / 'evaluation.json') if (folder / 'evaluation.json').exists() else None
        row = dict(task_id=state['task_id'], setting=state['setting'], model=state['model'], seed=state['seed'],
                   smoke=state.get('smoke', False), slice=state['slice'], family=state['family'], status=state['status'],
                   source=folder.relative_to(root).as_posix(), search_seconds=state.get('search_seconds'),
                   usage=state.get('usage', {}), F1=None, paper=None, Test_NRMSE=None,
                   Test_valid=False, valid_components=0, equations=None)
        if evaluation:
            row.update({name: evaluation[name] for name in ('F1', 'paper', 'Test_NRMSE', 'Test_valid', 'valid_components', 'equations')})
        rows.append(row)
    grouping = {}
    for row in rows:
        key = (row['setting'], row['model'], row['seed'], row['smoke'])
        grouping.setdefault(key, []).append(row)
    groups = []
    slice_filters = {
        'IG-12': lambda r: r['slice'] == 'IG', 'OG-7': lambda r: r['slice'] == 'OG',
        'All-19': lambda r: True, 'PDE-13': lambda r: r['family'] == 'PDE',
        'ODE-6': lambda r: r['family'] == 'ODE',
        'IG-PDE (9)': lambda r: r['slice'] == 'IG' and r['family'] == 'PDE',
        'OG-PDE (4)': lambda r: r['slice'] == 'OG' and r['family'] == 'PDE',
        'IG-ODE (3)': lambda r: r['slice'] == 'IG' and r['family'] == 'ODE',
        'OG-ODE (3)': lambda r: r['slice'] == 'OG' and r['family'] == 'ODE',
    }
    for (setting, model, seed, smoke), model_rows in grouping.items():
        for label, include in slice_filters.items():
            selected = [r for r in model_rows if include(r)]
            if not selected:
                continue
            ids = [r['task_id'] for r in selected]
            if len(ids) != len(set(ids)):
                raise RuntimeError('Duplicate task for one model/setting/seed; collect separate output roots')
            expected = sum(include(dict(slice=c['slice'], family=c['task_type'])) for c in cases.values())
            done = [r for r in selected if r['F1'] is not None]
            valid = [r['Test_NRMSE'] for r in done if r['Test_valid'] and finite(r['Test_NRMSE'])]
            usage = {name: sum(r['usage'].get(name, 0) for r in selected) for name in
                     ('logical_calls', 'http_attempts', 'http_failures', 'retries', 'total_tokens', 'usage_missing_attempts')}
            group = dict(setting=setting, model=model, seed=seed, smoke=smoke, slice=label,
                         expected_tasks=expected, observed_tasks=len(selected), evaluated_tasks=len(done),
                         complete=len(done) == expected, valid_test_tasks=len(valid), usage=usage,
                         Test_NRMSE_mean=statistics.mean(valid) if valid else None,
                         Test_NRMSE_median=statistics.median(valid) if valid else None,
                         search_seconds=sum(r['search_seconds'] or 0 for r in selected))
            for mode in ('F1', 'paper'):
                group[mode] = dict(J=statistics.mean(r[mode]['Case_J'] for r in done) if done else None,
                                   SR=statistics.mean(r[mode]['SR'] for r in done) if done else None,
                                   Exact=sum(r[mode]['Exact'] for r in done), denominator=len(done))
            groups.append(group)
    root.mkdir(parents=True, exist_ok=True)
    dump(root / 'summary.json', dict(tasks=rows, groups=groups, averaging='Components equally within task; tasks equally within slice. Missing Test is excluded, never zero. Partial coverage is explicit.'))
    task_columns = ['task_id','slice','family','setting','model','seed','smoke','status','source',
                    'F1_J_percent','F1_SR_percent','F1_Exact','paper_J_percent','paper_SR_percent','paper_Exact',
                    'Test_NRMSE','Test_valid','valid_components','search_seconds','logical_calls','http_attempts',
                    'http_failures','retries','total_tokens','usage_missing_attempts','equations']
    with (root / 'per_task_results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=task_columns)
        writer.writeheader()
        for r in rows:
            flat = {k: r[k] for k in task_columns if k in r}
            flat.update({k: r['usage'].get(k, 0) for k in task_columns if k in ('logical_calls','http_attempts','http_failures','retries','total_tokens','usage_missing_attempts')})
            for mode in ('F1','paper'):
                metric = r[mode]
                flat[mode + '_J_percent'] = 100 * metric['Case_J'] if metric else None
                flat[mode + '_SR_percent'] = 100 * metric['SR'] if metric else None
                flat[mode + '_Exact'] = metric['Exact'] if metric else None
            flat['equations'] = json.dumps(r['equations'], ensure_ascii=False) if r['equations'] else None
            writer.writerow(flat)
    columns = ['setting','model','seed','smoke','slice','expected_tasks','observed_tasks','evaluated_tasks','complete',
               'mode','J_percent','SR_percent','Exact','valid_test_tasks','Test_NRMSE_mean','Test_NRMSE_median',
               'search_minutes','total_tokens','usage_missing_attempts','http_attempts','http_failures','retries']
    with (root / 'group_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for group in groups:
            for mode in ('F1','paper'):
                metric = group[mode]
                flat = {k: group[k] for k in columns if k in group}
                flat.update(mode=mode, J_percent=100*metric['J'] if metric['J'] is not None else None,
                            SR_percent=100*metric['SR'] if metric['SR'] is not None else None,
                            Exact=metric['Exact'], search_minutes=group['search_seconds']/60)
                flat.update({k: group['usage'][k] for k in ('total_tokens','usage_missing_attempts','http_attempts','http_failures','retries')})
                writer.writerow(flat)
    print('COLLECTED', len(rows), 'runs;', root / 'summary.json')
    return dict(tasks=rows, groups=groups)
