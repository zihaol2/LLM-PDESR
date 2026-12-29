# LLM-GraphSR

Reproduce the Fair19 equation-discovery experiments with the frozen v6 numerical
search and its actual runtime: bounded LM5 probes for roots with at least two
internal parameters, original static probes for zero/one-parameter roots,
expression normalization, and ordered mechanism-history feedback. No scientific
understanding calls or historical experiment results are included.

## Contents

```text
llm_graphsr/       numerical search, original discovery runtime, HTTP client
configs/          Fair19 Train/Val declarations, paper budgets, API profiles
datasets/         19 tasks x train.npz / val.npz / test.npz (57 original files)
evaluation/       sealed equations and Test declarations; evaluation only
scripts/          run.py, evaluate.py, collect_results.py, verify_data.py
tests/            offline unit and integration checks (no API)
```

The task IDs are `T01 T02 T03 T04 T05 T2D T3D TSC1 TSC2 ODE007 ODE037
ODE062 OG-PDE1 OG-PDE2 OG-PDE3 OG-PDE4 OG-ODE1 OG-ODE2 OG-ODE3`.
`ODE053` is excluded. OG-PDE2 uses the paper's positive v3 observations.
Field names and all observation values are preserved. Each NPZ stores separate
field arrays and coordinate vectors; PDE time is the last axis. See the printed
shapes from `verify_data.py` and the declarations in `configs/benchmarks.json`.

## Install

Use Python 3.12 or newer; this release is validated with Python 3.12. Run all
commands from the extracted project root.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install "setuptools>=68" wheel
python -m pip install --no-deps --no-build-isolation -e .
```

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install "setuptools>=68" wheel
python -m pip install --no-deps --no-build-isolation -e .
```

NumPy/SciPy/SymPy/NetworkX/Requests versions are pinned. Optional transitive
dependency pins from the validated environment are in `requirements-lock.txt`.

## Offline verification and quick run

These commands do not require a key or make an LLM request:

```bash
python -B scripts/verify_data.py
python -B -m unittest discover -s tests -v
python -B scripts/run.py --task ODE007 --setting wo_llm --smoke --workers 1 --output-dir outputs/smoke
```

The smoke run uses one round and smaller fit budgets, is explicitly marked
`smoke=true`, and is **not** a paper experiment. It uses the bundled frozen data,
the same LM5/Frontend runtime, and a separate Test-evaluation process.

## API configuration

Use environment variables or copy `.env.example` to a local `.env` and replace
its placeholders. The real `.env` is ignored by Git. Keys are never stored in
request payload files or result configuration.

PowerShell:

```powershell
$env:OPENAI_API_KEY = "YOUR_KEY"
$env:OPENAI_BASE_URL = "https://api.openai.com/v1"
$env:OPENAI_MODEL = "YOUR_AVAILABLE_MODEL"
python -B scripts/run.py --task T01 --setting d1v1 --model $env:OPENAI_MODEL
```

Bash:

```bash
export OPENAI_API_KEY="YOUR_KEY"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="YOUR_AVAILABLE_MODEL"
python -B scripts/run.py --task T01 --setting d1v1 --model "$OPENAI_MODEL"
```

An OpenAI-compatible service can be selected with
`--base-url https://YOUR_HOST/v1`. Its model names are chosen by that service.
`LLM_GRAPHSR_API_KEY`, `LLM_GRAPHSR_BASE_URL`, and `LLM_GRAPHSR_MODEL` are
alternative environment names and take precedence over their `OPENAI_*` counterparts.
No model-list or authentication request is made automatically.

Parameter profiles:

| `--api-profile` | Output-budget parameter | Temperature |
|---|---|---|
| `paper` | `max_tokens` | paper value 0.6 |
| `openai` | `max_completion_tokens` | 0.6 |
| `reasoning` | `max_completion_tokens` | omitted |
| `auto` | conservative model-name/endpoint selection | recorded explicitly |

On the official endpoint, `auto` conservatively selects the reasoning profile
for `o1/o3/o4` and `gpt-5` or later numbered families, otherwise the OpenAI profile.
On custom endpoints it selects the paper profile; override individual models
when that service requires different parameters.
This is not a guarantee that every future model supports a profile. Use an
explicit profile or `--model-config YOUR_MODELS.json` for model-specific choices;
the JSON map format is shown in `configs/models.example.json`. It can override
`token_parameter`, `send_temperature`, `json_mode`, and limited `extra_body`
fields. Unsupported-parameter errors are recorded rather than silently changing
the experiment. The requested temperature and the effective payload/profile
are both retained. Omitting temperature for a model is a documented protocol
deviation, not an assertion that its sampling is identical to temperature 0.6.

The client uses Chat Completions, a 60-second hard wall-clock deadline, at most
three retries with 2/4/8-second backoff, and durable per-attempt accounting.
Authentication/non-transient HTTP failures are not blindly retried. Reasoning
tokens are a completion-token subitem and are not added twice. Missing usage is
marked as a lower bound, never fabricated.

## Paper experiments

Default budgets come from `configs/paper.json`: seed 4204, bootstrap + R0 and
10 search rounds, per-field/per-round fits 50/100/40, at most 8 terms, frontier
10, and Top-5 Train refits with max_nfev 200 followed by frozen Val selection.
Clean preprocessing uses `noise_sigma=0.0`, quintic spline derivatives and the
original spatial windows. `wo_llm` omits LLM initialization/updates but retains
the same full numerical search and LM5 probes. D0V1/D1V1 differ by whether the
original Fair19 domain context is supplied. LM5's Latinized Halton seed remains
the frozen value 42 even when the search seed is changed; no provider seed is
sent unless explicitly configured.

```bash
# One task, full paper budget
python -B scripts/run.py --task T01 --setting d1v1 --model YOUR_MODEL --seed 4204 --output-dir outputs/single

# All 19 tasks, three independent processes and one numerical thread per process
python -B scripts/run.py --tasks all --setting d1v1 --model YOUR_MODEL --output-dir outputs/d1v1

# IG-12 or OG-7; the same original data and runtime
python -B scripts/run.py --tasks ig12 --setting d0v1 --model YOUR_MODEL --output-dir outputs/d0v1_ig
python -B scripts/run.py --tasks og7 --setting d1v1 --model YOUR_MODEL --output-dir outputs/d1v1_og

# Full offline GraphSR baseline (can take substantial CPU time)
python -B scripts/run.py --tasks all --setting wo_llm --output-dir outputs/graphsr

# Multiple models in one queue, without reusing another model's responses
python -B scripts/run.py --tasks all --setting d1v1 --models MODEL_A MODEL_B --output-dir outputs/models
```

Replace model placeholders with available model IDs. The examples are actual
CLI forms; `python scripts/run.py --help` lists supported options. At most one
T3D search runs at once. `--workers 1` or `--workers 2` reduces concurrency.

Outputs are created under
`OUTPUT/SETTING/MODEL-SLUG/SEED/TASK/`. Each run saves its identity, effective
configuration, final equations/parameters, usage, elapsed time and status;
rounds, checkpoint, probe records and HTTP attempts are written at runtime only.
`errors.jsonl` records failed jobs while other jobs continue.

Repeat exactly the same command to resume. Completed, hash-verified searches and
evaluations are skipped. Changed configuration/data/code requires a new output
directory. OS locks prevent simultaneous processes from owning the same run.
An interrupted HTTP request with no recoverable response is blocked rather than
silently resent; inspect the ledger and use a new output directory if a new
request is deliberately authorized. A Test claim without a completed evaluation
is likewise not automatically repeated.

## Evaluation and collection

By default the controller evaluates each frozen equation in a fresh process and
collects results after the queue. To separate the phases, add `--no-evaluate`,
then run:

```bash
python -B scripts/evaluate.py --results-dir outputs/models
python -B scripts/collect_results.py --results-dir outputs/models
```

`per_task_results.csv`, `group_summary.csv`, and `summary.json` contain both the
original Appendix F.1 and paper F.1+F.2 scores, plus IG-12/OG-7/All-19 and PDE/ODE
slices. Partial coverage and valid Test counts are explicit. Summaries group by
setting, model, seed and smoke profile; smoke and paper runs are never averaged
together. Do not mix duplicate task runs for one group under one collection root.

F.1 is the original coefficient-free mechanism matcher, including its declared
GT-group versus unmatched-prediction-atom counting. Tiny nonzero terms are not
pruned and coefficient signs are not a separate structural condition. SR and
Jaccard average components within each task, then tasks equally. Exact requires
all components to be exact. F.2 is only the original restricted OG-PDE2
two-term Arrhenius rule with the published parameter/test-error thresholds;
the original terms and the decision remain visible.

Independent Test NRMSE is the paper's **RHS/derivative-target** error, including
spatial-window projection for PDEs. It is normalized by the original target
mean-square scale, not a forward-rollout or state-standard-deviation metric.
Nonfinite/domain-invalid components are missing. A task's Test mean is valid
only when every component is finite; missing tasks are never replaced by zero.
No Test or true equation enters fitting, graph expansion or model selection.

## Reproducibility scope

The ZIP contains original data and portable source/configuration, not historical
results or responses. API models and numerical libraries can remain
nondeterministic; successful execution does not promise bitwise replay of a
remote model. `configs/provenance.json` records the frozen runtime hashes.
Unit tests and the offline smoke command require no paid service.
