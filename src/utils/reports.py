"""Keep fresh evaluation reports separate from bundled data and earlier runs."""
from pathlib import Path
from tempfile import mkdtemp


EVALUATIONS_DIR = Path(__file__).resolve().parents[1] / "outputs" / "evaluations"


def new_report_dir(label):
    EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{label}-", dir=EVALUATIONS_DIR))
