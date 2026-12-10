"""Wait for recorded jobs, then run analysis and build the delivery."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(
    os.environ.get(
        "COUPLED_REVIEW_OUTPUT", str(REPO.parent / "presentation3_results_2026-10-26")
    )
)


def main():
    while True:
        state = json.loads((ROOT / "evidence/run_status.json").read_text())
        models = list((ROOT / "runs").glob("*_n*_seed*/metrics.json"))
        references = list((ROOT / "runs").glob("reference*/metrics.json"))
        if (
            not state.get("active")
            and not state.get("external_jobs")
            and not state.get("pending")
        ):
            if len(models) != 21 or len(references) != 12:
                raise RuntimeError(
                    "Scheduler finished without all required experiment records"
                )
            if any(x["returncode"] for x in state.get("finished", [])):
                raise RuntimeError("One or more numerical jobs failed; inspect logs")
            break
        time.sleep(15)
    jobs = [
        ("final_tests", [sys.executable, "-m", "pytest", "-q"]),
        ("analysis", [sys.executable, "scripts/review_analysis.py", "all"]),
        ("build", [sys.executable, "scripts/build_review_delivery.py"]),
    ]
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    for name, command in jobs:
        status = dict(stage=name, status="running", command=command)
        (ROOT / "evidence/finalization_status.json").write_text(
            json.dumps(status, indent=2)
        )
        with (ROOT / "logs" / f"final_{name}.log").open("w") as log:
            subprocess.run(
                command,
                cwd=REPO,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    (ROOT / "evidence/finalization_status.json").write_text(
        json.dumps(
            dict(
                status="BUILT_AWAITING_VISUAL_REVIEW", model_fits=21, reference_runs=12
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
