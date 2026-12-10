"""Finish the follow-up analysis and delivery once recorded fits are complete."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("COUPLED_RESCUE_OUTPUT", str(REPO.parent / "presentation3_followup_2026-10-27")))


def main():
    while True:
        path = ROOT / "evidence/queue_status.json"
        if path.exists():
            status = json.loads(path.read_text())
            if status.get("failures"):
                raise RuntimeError("Numerical failures are recorded; inspect the queue")
            if status.get("phase") == "complete":
                break
        time.sleep(15)
    env = dict(os.environ, COUPLED_RESCUE_DEVICE="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    stages = [
        ("tests", [sys.executable, "-m", "pytest", "-q"]),
        ("domain", [sys.executable, "scripts/rescue_analysis.py", "domain"]),
        ("models", [sys.executable, "scripts/rescue_analysis.py", "models"]),
        ("prior", [sys.executable, "scripts/rescue_analysis.py", "prior"]),
        ("references", [sys.executable, "scripts/rescue_analysis.py", "references"]),
        ("predictive", [sys.executable, "scripts/rescue_analysis.py", "predictive"]),
        ("build", [sys.executable, "scripts/build_rescue_delivery.py"]),
    ]
    for name, command in stages:
        (ROOT / "evidence/finalization_status.json").write_text(json.dumps(dict(stage=name, status="running", command=command), indent=2))
        with (ROOT / "logs" / f"final_{name}.log").open("w") as log:
            subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    (ROOT / "evidence/finalization_status.json").write_text(json.dumps(dict(status="BUILT_AWAITING_REVIEW", individual_fits=33, ensembles=5), indent=2))


if __name__ == "__main__":
    main()
