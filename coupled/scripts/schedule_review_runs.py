"""Execute the preregistered experiment queue within a ten-core CPU budget."""

import argparse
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
PYTHON = sys.executable


def is_running(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-pids", nargs="*", type=int, default=[])
    parser.add_argument("--resume-state", type=Path)
    args = parser.parse_args()
    queue = []
    queue.append(("prt_full25000", 7, ["prt", "--workers", "7"], False))
    queue.append(("archived_iid_sbc", 1, [], False))
    for case in (0, 1, 2):
        for seed in (3303, 4404):
            queue.append(
                (
                    f"reference_refined_case{case}_seed{seed}",
                    1,
                    ["--case", str(case), "--seed", str(seed)],
                    False,
                )
            )
    for case in (0, 1, 2):
        for seed in (1101, 2202):
            if case == 0 and seed == 1101 and args.external_pids:
                continue
            queue.append(
                (
                    f"reference_case{case}_seed{seed}",
                    1,
                    ["reference", "--case", str(case), "--seed", str(seed)],
                    False,
                )
            )
    for backend in ("analytic", "prt"):
        for kind, mode in (("mdn", "joint"), ("mdn", "bulk"), ("flow", "joint")):
            for seed in (42, 43, 44):
                if args.external_pids and (backend, kind, mode, seed) == (
                    "analytic",
                    "mdn",
                    "joint",
                    42,
                ):
                    continue
                name = f"{backend}_{kind}_{mode}_n20000_seed{seed}"
                queue.append(
                    (
                        name,
                        1,
                        [
                            "train",
                            "--backend",
                            backend,
                            "--kind",
                            kind,
                            "--mode",
                            mode,
                            "--seed",
                            str(seed),
                            "--ntrain",
                            "20000",
                        ],
                        backend == "prt",
                    )
                )
    for n in (2000, 5000, 10000):
        queue.append(
            (
                f"prt_mdn_joint_n{n}_seed42",
                1,
                [
                    "train",
                    "--backend",
                    "prt",
                    "--kind",
                    "mdn",
                    "--mode",
                    "joint",
                    "--seed",
                    "42",
                    "--ntrain",
                    str(n),
                ],
                True,
            )
        )
    external = [
        dict(name=f"external_{pid}", pid=pid, cores=1) for pid in args.external_pids
    ]
    if args.resume_state:
        previous = json.loads(args.resume_state.read_text())
        external += previous.get("active", []) + previous.get("external_jobs", [])
    active_names = {x["name"] for x in external}
    queue = [
        job
        for job in queue
        if job[0] not in active_names
        and not (ROOT / "runs" / job[0] / "metrics.json").exists()
    ]
    if all(
        (ROOT / "runs/archived_iid_sbc" / f"seed{s}_metrics.json").exists()
        for s in (42, 43, 44)
    ):
        queue = [job for job in queue if job[0] != "archived_iid_sbc"]
    active = []
    finished = []
    started = time.time()
    while queue or active or external:
        external = [job for job in external if is_running(job["pid"])]
        for entry in list(active):
            name, weight, proc, log = entry
            code = proc.poll()
            if code is not None:
                log.close()
                active.remove(entry)
                finished.append(dict(name=name, returncode=code))
                print("FINISHED", name, code, flush=True)
        budget = 10 - sum(x["cores"] for x in external) - sum(x[1] for x in active)
        ready = (ROOT / "data/prt_manifest.json").exists() and json.loads(
            (ROOT / "data/prt_manifest.json").read_text()
        ).get("rows") == 25000
        for item in list(queue):
            name, weight, args, needs_prt = item
            if weight > budget or (needs_prt and not ready):
                continue
            log = (ROOT / "logs" / (name + ".log")).open("w")
            script = (
                "review_archived_sbc.py"
                if name == "archived_iid_sbc"
                else "refine_review_reference.py"
                if name.startswith("reference_refined")
                else "run_review_study.py"
            )
            cmd = [PYTHON, str(REPO / "scripts" / script), *args]
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
            active.append((name, weight, proc, log))
            queue.remove(item)
            budget -= weight
            print("START", name, "pid", proc.pid, flush=True)
        state = dict(
            started_unix=started,
            elapsed_seconds=time.time() - started,
            active=[dict(name=x[0], cores=x[1], pid=x[2].pid) for x in active],
            external_jobs=external,
            pending=[x[0] for x in queue],
            finished=finished,
            cpu_core_budget=10,
        )
        temp = ROOT / "evidence/run_status.tmp.json"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(ROOT / "evidence/run_status.json")
        if (
            queue
            and not active
            and not external
            and not ready
            and all(x[3] for x in queue)
        ):
            raise RuntimeError(
                "pRT dataset unavailable; dependent jobs remain recorded"
            )
        time.sleep(10)
    if any(x["returncode"] for x in finished):
        raise RuntimeError("One or more experiment jobs failed; inspect logs")


if __name__ == "__main__":
    main()
