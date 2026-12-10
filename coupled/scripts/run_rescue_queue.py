"""Ten-core follow-up queue, with validation-only selection before final tests."""

# ruff: noqa: E402, E501
import argparse
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import rescue_training as study

ROOT = study.ROOT
CPU = sorted(os.sched_getaffinity(0))[:10]


def running(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rpartition(") ")[2].split()[0]
        return state != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def children(pid):
    try:
        direct = [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except FileNotFoundError:
        return []
    return direct + [child for p in direct for child in children(p)]


def jobs(problem, encoder=None):
    encoders = [encoder] if encoder else ["cnn", "flat", "shape"]
    modes = ["bulk", "joint"] if problem == "full_band" else ["joint"]
    return [dict(problem=problem, encoder=e, mode=m, seed=s) for e in encoders for m in modes for s in (42, 43, 44)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-pid", type=int, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, CPU)
    if running(args.generation_pid):
        for pid in [args.generation_pid, *children(args.generation_pid)]:
            os.sched_setaffinity(pid, CPU[:8])
    active, finished, failures = [], [], []
    phase = "training"
    began = time.perf_counter()
    while True:
        generation_active = running(args.generation_pid)
        generation_complete = (ROOT / "evidence/native_generation.json").exists()
        if not generation_active and not generation_complete:
            raise RuntimeError("Native generation stopped without a completion manifest; inspect native_generation.log")
        for entry in list(active):
            code = entry["process"].poll()
            if code is None:
                continue
            entry["log"].close()
            active.remove(entry)
            item = dict(name=entry["name"], phase=phase, returncode=code)
            finished.append(item)
            if code:
                failures.append(item)
            print("FINISHED", item, flush=True)
        candidates = []
        if not failures:
            if phase == "training":
                if (ROOT / "data/control2.json").exists():
                    candidates += jobs("control2")
                candidates += jobs("full_r10")
                if (ROOT / "data/control3.json").exists():
                    candidates += jobs("control3")
                selected = study.select_encoder("full_r10")
                if selected:
                    candidates += jobs("full_band", "flat")
            else:
                for problem in ("control2", "control3", "full_r10"):
                    candidates += jobs(problem)
                candidates += jobs("full_band", "flat")
        marker = "validation.json" if phase == "training" else "metrics.json"
        active_names = {entry["name"] for entry in active}
        remaining = []
        for job in candidates:
            name = study.run_name(**job)
            if (ROOT / "runs" / name / marker).exists() or name in active_names:
                continue
            remaining.append((name, job))
        available = CPU[8:] if generation_active else CPU
        occupied = {entry["core"] for entry in active}
        free = [c for c in available if c not in occupied]
        if study.DEVICE.type == "cuda":
            free = free[:max(0, 2 - len(active))]
        for (name, job), core in zip(remaining, free, strict=False):
            command = [sys.executable, str(study.study.REPO / "scripts/rescue_training.py"), "train" if phase == "training" else "evaluate"]
            for key, value in job.items():
                command += ["--" + key, str(value)]
            log = (ROOT / "logs" / f"{name}_{phase}.log").open("w")
            process = subprocess.Popen(command, cwd=study.study.REPO, stdout=log, stderr=subprocess.STDOUT)
            os.sched_setaffinity(process.pid, {core})
            active.append(dict(name=name, process=process, log=log, core=core))
            print("STARTED", phase, name, process.pid, "core", core, flush=True)
        validations = list((ROOT / "runs").glob("*/validation.json"))
        metrics = list((ROOT / "runs").glob("*/metrics.json"))
        state = dict(phase=phase, generation_pid=args.generation_pid, generation_active=generation_active, generation_complete=generation_complete, active=[dict(name=e["name"], pid=e["process"].pid, core=e["core"]) for e in active], trained=len(validations), evaluated=len(metrics), expected_fits=33, failures=failures, finished=finished, cpu_ids=CPU, elapsed_seconds=time.perf_counter() - began)
        write_status = study.write_json_atomic
        write_status(state, ROOT / "evidence/queue_status.json")
        if failures and not active:
            raise RuntimeError("One or more follow-up jobs failed; logs retained")
        if phase == "training" and len(validations) == 33 and not active and generation_complete and not generation_active:
            selections = {p: study.select_encoder(p) for p in ("control2", "control3", "full_r10")}
            checkpoints = {str(p.relative_to(ROOT)): study.sha256_file(p) for p in (ROOT / "runs").glob("*/best_model.pt")}
            write_status(dict(frozen_at_utc=datetime.now(UTC).isoformat(), encoder_selections=selections, checkpoints=checkpoints, rule="All states and encoder selections frozen before any final posterior evaluation"), ROOT / "evidence/frozen_before_final_tests.json")
            phase = "final_evaluation"
        elif phase == "final_evaluation" and len(metrics) == 33 and not active:
            state["phase"] = "complete"
            write_status(state, ROOT / "evidence/queue_status.json")
            print("QUEUE_COMPLETE", flush=True)
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
