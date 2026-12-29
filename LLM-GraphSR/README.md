# LLM-GraphSR

LLM-GraphSR is a symbolic regression framework for discovering partial differential equations (PDEs) and ordinary differential equations (ODEs) from observations. It combines graph-based numerical equation search with LLM-guided expansion of mathematical operators.

## Project Structure

```text
llm_graphsr/       Equation discovery implementation
configs/          Benchmark and experiment configurations
datasets/         Training, validation, and test datasets
evaluation/       Reference equations and evaluation settings
scripts/          Experiment, evaluation, and result collection scripts
tests/            Offline tests
```

The repository includes 19 benchmarks (13 PDEs and 6 ODEs), each with independent training, validation, and test data.

## Installation

Python 3.12 is recommended. Run the following commands from the `LLM-GraphSR` directory.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install "setuptools>=68" wheel
python -m pip install --no-deps --no-build-isolation -e .
```

### Linux/macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install "setuptools>=68" wheel
python -m pip install --no-deps --no-build-isolation -e .
```

Dependency versions are specified in `requirements.txt`. Additional environment information is available in `requirements-lock.txt`.

## Quick Start

Verify the datasets and run the offline tests:

```bash
python -B scripts/verify_data.py
python -B -m unittest discover -s tests -v
```

Run a lightweight example without an LLM:

```bash
python -B scripts/run.py --task ODE007 --setting wo_llm --smoke --workers 1 --output-dir outputs/smoke
```

This example uses a reduced search budget to verify the installation and execution pipeline. It is not intended to reproduce the full-budget experimental results.

## API Configuration

Set your API key and model using environment variables, or copy `.env.example` to `.env` and update the configuration.

### Windows PowerShell

```powershell
$env:OPENAI_API_KEY = "YOUR_KEY"
$env:OPENAI_BASE_URL = "https://api.openai.com/v1"
$env:OPENAI_MODEL = "YOUR_MODEL"
```

### Linux/macOS

```bash
export OPENAI_API_KEY="YOUR_KEY"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="YOUR_MODEL"
```

Replace `YOUR_MODEL` with a model ID available to your account.

The implementation supports the OpenAI Chat Completions API and compatible endpoints. Custom endpoints can be specified through `--base-url`.

Different models may require different API parameters. The default `auto` profile selects a parameter configuration based on the model and endpoint. Explicit profiles and additional model-specific settings can be configured using `--api-profile` and `--model-config`, respectively. See `configs/models.example.json`.

API keys should never be committed to the repository.

## Running Experiments

Three experimental settings are supported:

| Setting  | Description                        |
| -------- | ---------------------------------- |
| `wo_llm` | GraphSR without LLM guidance       |
| `d0v1`   | LLM-GraphSR without domain context |
| `d1v1`   | LLM-GraphSR with domain context    |

### Single Benchmark

```bash
python -B scripts/run.py --task T01 --setting d1v1 --model YOUR_MODEL
```

### All 19 Benchmarks

```bash
python -B scripts/run.py --tasks all --setting d1v1 --model YOUR_MODEL --output-dir outputs/d1v1
```

### Benchmark Subsets

```bash
python -B scripts/run.py --tasks ig12 --setting d1v1 --model YOUR_MODEL --output-dir outputs/ig12

python -B scripts/run.py --tasks og7 --setting d1v1 --model YOUR_MODEL --output-dir outputs/og7
```

### GraphSR Without LLM Guidance

```bash
python -B scripts/run.py --tasks all --setting wo_llm --output-dir outputs/graphsr
```

### Comparing Multiple LLMs

```bash
python -B scripts/run.py --tasks all --setting d1v1 --models MODEL_A MODEL_B --output-dir outputs/models
```

Models are evaluated independently using the same numerical search protocol. Replace the model placeholders with available model IDs.

### Experiment Configuration

The default experimental configuration is specified in `configs/paper.json`, including the search rounds, fitting budgets, and random seed.

Use `--seed` to specify a search seed, `--workers` to control the number of parallel workers, and `--output-dir` to select the output directory.

For all supported arguments:

```bash
python scripts/run.py --help
```

Completed experiments are preserved when resuming the same configuration. Use a new output directory when changing the experiment protocol.

## Evaluation and Results

By default, the discovered equations are evaluated after each completed search. The reported metrics include:

* Jaccard similarity
* Symbolic Recall (SR)
* Exact Recovery
* Independent Test NRMSE
* LLM calls and token usage
* Runtime

Structural evaluation uses symbolic normalization and mechanism matching. Structural evaluation follows the paper's protocol,including symbolic normalization, mechanism matching, and the additional algebraic equivalence criterion for OG-PDE2.

Test NRMSE measures the prediction error of the differential equation relative to the root mean square of the target derivatives. Invalid test evaluations are reported as missing values rather than zero.

Test data and reference equations are not used during equation discovery.

To run equation discovery without immediate evaluation:

```bash
python -B scripts/run.py --tasks all --setting d1v1 --model YOUR_MODEL --no-evaluate --output-dir outputs/experiment
```

To perform evaluation and collect results separately:

```bash
python -B scripts/evaluate.py --results-dir outputs/experiment
python -B scripts/collect_results.py --results-dir outputs/experiment
```

Results are saved in:

| File                   | Description                   |
| ---------------------- | ----------------------------- |
| `per_task_results.csv` | Individual benchmark results  |
| `group_summary.csv`    | Aggregated benchmark results  |
| `summary.json`         | Structured experiment summary |

Results are grouped by model, experimental setting, random seed, and benchmark subset. The results of reduced-budget smoke tests are reported separately from full experiments.

## Scientific Understanding

Scientific interpretation is performed independently after equation
discovery. The decoder identifies candidate equation families,
variable roles, physical mechanisms, and potential deviations from
canonical equations.

To interpret discovered equations without domain context:

```bash
python scripts/interpret.py --results-dir outputs/d1v1 --model YOUR_MODEL --output-dir outputs/interpretations
```

Optional domain context can be supplied using `--domain-background`
or `--domain-file`. If coordinate information is unavailable,
use `--coordinates x` for a 1D PDE, or `--coordinates` alone
for an ODE.

The interpretation results are saved in `interpretation.json`,
including the inferred equation families, variable and term roles,
physical plausibility assessment, and API usage.

This stage does not modify discovered equations or rerun numerical
search. For all available arguments:

```bash
python scripts/interpret.py --help
```
## Reproducibility

This repository provides the equation-discovery implementation, benchmark datasets, experimental configurations, and evaluation scripts.

Offline tests do not require an API key. LLM-assisted experiments may produce different results across runs due to model nondeterminism.
