"""Run Fair19 discovery. Use --help for supported arguments."""
import os
from pathlib import Path
import sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_graphsr.cli import run_main
if __name__ == '__main__':
    raise SystemExit(run_main())
