"""Check recorded outputs, then optionally seal after human visual review."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path("/home/roddur/mlwork1/presentation3_followup_2026-10-27")


def load(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check():
    assert load(ROOT / "evidence/queue_status.json")["phase"] == "complete"
    freeze = load(ROOT / "evidence/frozen_before_final_tests.json")
    assert len(freeze["checkpoints"]) == 33
    snapshot = load(ROOT / "evidence/domain_correction_source_snapshot.json")
    for name, digest in snapshot["sha256"].items():
        assert sha(ROOT / "source" / name) == digest, name
    assert sha(ROOT / "EXPERIMENT_PLAN.md") == snapshot["plan_sha256"]
    designs = load(ROOT / "evidence/input_designs.json")["inputs"]
    for name, digest in designs.items():
        assert sha(ROOT / "data" / name) == digest, name
    amendment = load(ROOT / "evidence/compact_domain_amendment.json")
    for population in amendment["populations"]:
        path = ROOT / "data" / f"compact_{population['population']}.npz"
        assert sha(path) == population["mask_sha256"]
        assert int(np.load(path)["accepted"].sum()) == population["retained"]
    for name, digest in freeze["checkpoints"].items():
        assert sha(ROOT / name) == digest, name
    records = load(ROOT / "evidence/final_results.json")["records"]
    assert len(records) == 38
    assert len({r["name"] for r in records}) == 38
    totals = dict(
        control2=14000, control3=14000, full_fresh=3000, grid2=16641, grid3=18513
    )
    for name, rows in totals.items():
        assert (
            sha(ROOT / "data" / f"{name}.npz")
            == load(ROOT / "data" / f"{name}.json")["data_sha256"]
        )
        with np.load(ROOT / "data" / f"{name}.npz") as data:
            assert data["depth"].shape == (rows, 100), name
            assert np.isfinite(data["depth"]).all(), name
            assert np.isfinite(data["unit"]).all(), name
    for r in records:
        with np.load(ROOT / "runs" / r["name"] / "posterior.npz") as data:
            source = np.load(
                ROOT
                / "data"
                / (
                    f"{r['problem']}.npz"
                    if r["problem"].startswith("control")
                    else "full_fresh.npz"
                )
            )
            selected = source["split"] == 3
            if r["problem"] == "full_band":
                selected &= np.load(ROOT / "data/compact_fresh.npz")["accepted"]
            expected_rows = np.flatnonzero(selected)
            np.testing.assert_array_equal(data["final_rows"], expected_rows)
            expected_truth = source["unit"][selected]
            if not r["problem"].startswith("control"):
                expected_truth = expected_truth[:, 1:]
            np.testing.assert_array_equal(data["truth_unit"], expected_truth)
            n = 1500 if r["problem"].startswith("control") else 2000
            if r["problem"] == "full_band":
                fresh = np.load(ROOT / "data/full_fresh.npz")
                accepted = np.load(ROOT / "data/compact_fresh.npz")["accepted"]
                n = int(np.sum(accepted & (fresh["split"] == 3)))
            d = r["dimensions"]
            samples = data["sample_unit"]
            assert samples.shape == (n, 512, d), r["name"]
            assert np.isfinite(samples).all(), r["name"]
            assert np.all((samples >= 0) & (samples <= 1)), r["name"]
            assert data["truth_unit"].shape == (n, d)
            assert np.isfinite(data["log_prob_unit"]).all(), r["name"]
            assert len(np.unique(data["final_rows"])) == n
    chunks = [load(p) for p in (ROOT / "data/native_chunks").glob("*.json")]
    assert sum(c["rows"] for c in chunks) == 66154 + 768
    assert all(not c["failures"] for c in chunks)
    for name, expected in (
        ("run_summary", 38),
        ("training_summary", 33),
        ("parameter_calibration", 266),
        ("physical_parameter_calibration", 252),
        ("observed_subgroup_checks", 152),
    ):
        with (ROOT / "reports" / f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == expected, name
    assert len(list((ROOT / "figures").glob("*.pdf"))) == 12
    assert len(list((ROOT / "figures").glob("*.png"))) == 12
    info = subprocess.run(
        ["pdfinfo", str(ROOT / "Presentation_3_Revised.pdf")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    fields = {
        line.split(":", 1)[0]: line.split(":", 1)[1].strip()
        for line in info.splitlines()
        if ":" in line
    }
    assert int(fields["Pages"]) == 6
    assert fields["Page size"].startswith("1152 x 648 pts")
    for name in (
        "WHAT_TO_SAY.md",
        "RESULTS.md",
        "START_HERE.md",
        "INSTRUCTOR_BRIEF.md",
        "MODEL_FLOW_EXPLAINED.md",
    ):
        assert "\u2014" not in (ROOT / name).read_text(), name
    for name in ("reference_checks", "native_posterior_predictive"):
        assert len(load(ROOT / "evidence" / f"{name}.json")["records"]) == 6
    importance_path = ROOT / "evidence/importance_reference_checks.json"
    if importance_path.exists():
        from scipy.special import logsumexp

        importance = load(importance_path)
        assert importance["native_rows"] == 8192
        assert len(importance["records"]) == 4
        native_records = [
            load(p) for p in (ROOT / "data/native_importance_chunks").glob("*.json")
        ]
        assert sum(r["rows"] for r in native_records) == 8192
        assert all(not r["failures"] for r in native_records)
        edges = np.geomspace(0.605, 5.28, 101)
        sigma = np.sqrt(20**2 + 50**2 * np.sqrt(edges[:-1] * edges[1:]))
        for record in importance["records"]:
            for repeat in range(2):
                name = f"{record['problem']}_case{record['case']}_repeat{repeat}"
                proposal = np.load(ROOT / "data" / f"importance_proposals_{name}.npz")
                reference = np.load(ROOT / "data" / f"importance_reference_{name}.npz")
                np.testing.assert_array_equal(reference["unit"], proposal["unit"])
                assert reference["depth"].shape == (1024, 100)
                assert np.isfinite(reference["depth"]).all()
                logw = (
                    -0.5
                    * np.sum(
                        ((reference["depth"] - proposal["observed"]) / sigma) ** 2,
                        axis=1,
                    )
                    - proposal["logq"]
                )
                logw[
                    np.any(
                        (reference["unit"] < 1e-7) | (reference["unit"] > 1 - 1e-7),
                        axis=1,
                    )
                ] = -np.inf
                np.testing.assert_allclose(reference["log_weight"], logw)
                weights = np.exp(logw - logsumexp(logw))
                np.testing.assert_allclose(reference["weight"], weights)
                np.testing.assert_allclose(weights.sum(), 1.0)
                np.testing.assert_allclose(
                    record["repeats"][repeat]["ess"], 1 / np.sum(weights**2)
                )
            expected = (
                min(r["ess"] for r in record["repeats"]) >= 256
                and max(r["maximum_normalized_weight"] for r in record["repeats"])
                <= 0.02
                and record["repeat_maximum_quantile_shift_unit"] <= 0.02
            )
            assert record["stability_rule_met"] == expected
        assert (ROOT / "Importance_Reference_Checks.pdf").exists()
    assert (ROOT / "Full_Model_Calibration_Details.pdf").exists()
    result = dict(
        status="automated_checks_passed",
        checked_at_utc=datetime.now(UTC).isoformat(),
        individual_fits=33,
        mixtures=5,
        native_main_rows=sum(totals.values()),
        native_predictive_rows=768,
        figures=12,
        slide_pages=6,
        calibration_coordinate_rows=266,
        checkpoint_freeze_unchanged=True,
        native_importance_rows=8192 if importance_path.exists() else 0,
    )
    (ROOT / "evidence/delivery_checks.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def seal():
    importance_status = ROOT / "evidence/importance_reference_status.json"
    if importance_status.exists() and load(importance_status)["status"] != "complete":
        raise RuntimeError("The native reference follow-up is still running")
    review = ROOT / "evidence/visual_review.json"
    if not review.exists() or load(review).get("status") != "passed":
        raise RuntimeError("Record actual visual review before sealing")
    state = dict(
        status="COMPLETE_REVIEWED",
        completed_at_utc=datetime.now(UTC).isoformat(),
        individual_fits=33,
        ensembles=5,
        presentation="Presentation_3_Revised.pdf",
        explanation="WHAT_TO_SAY.md",
        scientific_scope=(
            "Methods benchmark and failure diagnosis; "
            "full physical retrieval remains unvalidated"
        ),
    )
    (ROOT / "evidence/finalization_status.json").write_text(json.dumps(state, indent=2))
    bundle = ROOT / "Presentation_3_Revised_Portable.zip"
    allowed = ("figures", "preview", "reports", "source", "logs", "evidence")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            rel = path.relative_to(ROOT)
            if not path.is_file() or path == bundle or path == ROOT / "SHA256SUMS.txt":
                continue
            if len(rel.parts) == 1 or (
                rel.parts[0] in allowed
                and "engineering_cpu_runs" not in rel.parts
                and path.suffix not in (".pt", ".npz", ".pyc")
            ):
                archive.write(path, rel)
    paths = [
        p
        for p in sorted(ROOT.rglob("*"))
        if p.is_file() and p != ROOT / "SHA256SUMS.txt"
    ]
    (ROOT / "SHA256SUMS.txt").write_text(
        "".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in paths)
    )
    subprocess.run(
        ["sha256sum", "-c", "--quiet", "SHA256SUMS.txt"], cwd=ROOT, check=True
    )
    subprocess.run(["unzip", "-tq", str(bundle)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    check()
    if args.seal:
        seal()
