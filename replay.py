"""Fresh decoding inside a private revision run."""
from pathlib import Path
import sys
import experiments.step4_run_main_and_ablations as m

if __name__ == "__main__":
    m.PRED_DIR = m.TABLE_DIR = Path("verification")
    sys.argv = ["replay", "--stages", "main", "--replay", "--force"]
    m.main()
