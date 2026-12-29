"""Portable benchmark commands; search and Test evaluation use separate processes."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .experiment_io import PROJECT, read, dump, load_env, benchmarks, run_folders, append_error


def threads():
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    return env


def evaluate_one(folder):
    return subprocess.run([sys.executable, '-B', '-m', 'llm_graphsr.evaluation.runner', str(folder)],
                          cwd=PROJECT, env=threads(), check=False).returncode


def evaluate_main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate frozen final equations; never search or refit.')
    parser.add_argument('--results-dir', type=Path, default=Path('outputs'))
    args = parser.parse_args(argv)
    failures = 0
    folders = run_folders(args.results_dir)
    if not folders:
        parser.error('No run.json files found under --results-dir')
    for folder in folders:
        state = read(folder / 'run.json')
        if not state['status'].startswith('completed'):
            print('SKIP_UNFINISHED', state['task_id'])
            continue
        if evaluate_one(folder):
            failures += 1
            append_error(args.results_dir, dict(phase='evaluation', run=str(folder), time=time.time(),
                                              error='Independent evaluation failed; inspect evaluation_error.json / evaluation_started.json'))
    return int(failures > 0)


def collect_main(argv=None):
    parser = argparse.ArgumentParser(description='Collect existing evaluations into CSV and JSON.')
    parser.add_argument('--results-dir', type=Path, default=Path('outputs'))
    args = parser.parse_args(argv)
    from .collect import collect
    collect(args.results_dir)
    return 0


def run_main(argv=None):
    parser = argparse.ArgumentParser(description='Fair19 v6 equation discovery with the original LM5/Frontend runtime.')
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument('--task', choices=list(benchmarks()))
    tasks.add_argument('--tasks', choices=('all','ig12','og7'), default='all')
    parser.add_argument('--setting', choices=('wo_llm','d0v1','d1v1'), default='d1v1')
    models = parser.add_mutually_exclusive_group()
    models.add_argument('--model')
    models.add_argument('--models', nargs='+')
    parser.add_argument('--seed', type=int, default=4204)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--workers', type=int, default=3, choices=(1,2,3))
    parser.add_argument('--config', type=Path, default=PROJECT / 'configs/paper.json')
    parser.add_argument('--base-url')
    parser.add_argument('--api-profile', choices=('auto','paper','openai','reasoning'), default='auto')
    parser.add_argument('--model-config', type=Path, help='JSON map of model names to parameter-profile overrides')
    parser.add_argument('--no-evaluate', action='store_true', help='Freeze equations only; evaluate later in a separate process')
    parser.add_argument('--smoke', action='store_true', help='Explicit one-round reduced-budget wo_llm check; not paper results')
    args = parser.parse_args(argv)
    load_env()
    cases = benchmarks()
    selected = [args.task] if args.task else [cid for cid, c in cases.items() if args.tasks == 'all' or c['slice'] == ('IG' if args.tasks == 'ig12' else 'OG')]
    if args.smoke and (args.setting != 'wo_llm' or len(selected) != 1):
        parser.error('--smoke requires --setting wo_llm and a single --task')
    if args.setting == 'wo_llm':
        if args.models or args.model:
            parser.error('wo_llm has no model; omit --model/--models')
        names = ['graphsr']
    else:
        names = args.models or [args.model or os.environ.get('LLM_GRAPHSR_MODEL') or os.environ.get('OPENAI_MODEL')]
        if not all(names):
            parser.error('Specify --model/--models or set OPENAI_MODEL')
        if not (os.environ.get('LLM_GRAPHSR_API_KEY') or os.environ.get('OPENAI_API_KEY')):
            parser.error('Set OPENAI_API_KEY or LLM_GRAPHSR_API_KEY before an online run')
    if len(set(names)) != len(names):
        parser.error('Duplicate model names')
    output = args.output_dir.resolve()
    if output == PROJECT or PROJECT.is_relative_to(output):
        parser.error('--output-dir must be a separate experiment directory')
    for name in ('datasets','evaluation','configs','llm_graphsr','scripts','tests'):
        if output.is_relative_to(PROJECT / name):
            parser.error('--output-dir cannot be inside source/config/data directories')
    model_options = read(args.model_config) if args.model_config else {}
    if not isinstance(model_options, dict):
        parser.error('--model-config must contain a JSON object keyed by model name')
    base_url = args.base_url or os.environ.get('LLM_GRAPHSR_BASE_URL') or os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1'
    profile = os.environ.get('LLM_GRAPHSR_API_PROFILE', args.api_profile) if args.api_profile == 'auto' else args.api_profile
    from .llm.model_adapter import resolve
    for model in names:
        resolve(model, base_url, profile, model_options.get(model))
    priority = {'T3D':100, 'OG-PDE3':95, 'ODE062':90, 'TSC1':80, 'T05':75, 'TSC2':70, 'T2D':65}
    selected.sort(key=lambda cid: -priority.get(cid, 10))
    queue = []
    for model in names:
        slug = re.sub(r'[^A-Za-z0-9_.-]', '_', model)[:70] + '-' + hashlib.sha256(model.encode()).hexdigest()[:8]
        for cid in selected:
            folder = output / args.setting / slug / str(args.seed) / cid
            job = dict(task=cid, setting=args.setting, model=model, seed=args.seed, smoke=args.smoke,
                       base_url=base_url, profile=profile, model_options=model_options.get(model, {}),
                       config_path=str(args.config.resolve()), run_dir=str(folder))
            queue.append(job)
    active = []
    finished = failures = 0
    total = len(queue)
    output.mkdir(parents=True, exist_ok=True)
    try:
        while queue or active:
            while queue and len(active) < args.workers:
                index = next((i for i, job in enumerate(queue) if job['task'] != 'T3D' or not any(x['job']['task'] == 'T3D' for x in active)), None)
                if index is None:
                    break
                job = queue.pop(index)
                folder = Path(job['run_dir'])
                dump(folder / 'job_spec.json', job)
                stream = (folder / 'console.log').open('a', encoding='utf-8')
                process = subprocess.Popen([sys.executable, '-B', '-u', '-m', 'llm_graphsr.experiment_worker', str(folder / 'job_spec.json')],
                                           cwd=PROJECT, env=threads(), stdout=stream, stderr=subprocess.STDOUT)
                active.append(dict(job=job, process=process, stream=stream, started=time.time()))
                print('START', job['model'], job['task'], 'pid', process.pid, flush=True)
            for item in list(active):
                code = item['process'].poll()
                if code is None:
                    continue
                item['stream'].close()
                active.remove(item)
                job = item['job']
                folder = Path(job['run_dir'])
                if code == 0 and not args.no_evaluate:
                    code = evaluate_one(folder)
                finished += 1
                failures += int(code != 0)
                if code:
                    detail = read(folder / 'worker_error.json') if (folder / 'worker_error.json').exists() else dict(error='Search/evaluation child failed; inspect run directory')
                    append_error(output, dict(task_id=job['task'], model=job['model'], time=time.time(), **detail))
                print('PROGRESS', f'{finished}/{total}', job['model'], job['task'], 'exit', code,
                      'wall_seconds', round(time.time() - item['started'], 2), flush=True)
            if active:
                time.sleep(.2)
    except KeyboardInterrupt:
        for item in active:
            item['process'].terminate()
        for item in active:
            item['process'].wait()
            item['stream'].close()
        print('Stopped. Completed runs are preserved. Repeat the same command to resume.', flush=True)
        return 130
    from .collect import collect
    collect(output)
    return int(failures > 0)
