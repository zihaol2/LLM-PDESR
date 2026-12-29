"""Export existing task and slice metrics to CSV/JSON."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_graphsr.cli import collect_main
if __name__ == '__main__':
    raise SystemExit(collect_main())
