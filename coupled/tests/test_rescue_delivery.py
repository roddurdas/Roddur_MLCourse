"""Synthetic fixtures check document plumbing, never scientific outcomes."""

# ruff: noqa: E501

import os
import subprocess
import sys
from pathlib import Path


def test_followup_report_and_slides_with_isolated_synthetic_fixture(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    program = r"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import build_rescue_delivery as b
root=Path(sys.argv[1]);b.ROOT=root
for name in ("figures","reports","preview","evidence","data","runs"):
 (root/name).mkdir()
def js(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value))
rng=np.random.default_rng(3)
records=[]
for problem,dim in [("control2",2),("control3",3),("full_r10",12),("full_band",12)]:
 js(root/"evidence"/f"selection_{problem}.json",{"selected_encoder":"flat"})
 encoders=["flat"] if problem=="full_band" else ["cnn","flat","shape"]
 modes=["bulk","joint"] if problem=="full_band" else ["joint"]
 specs=[(enc,mode,f"seed{seed}") for enc in encoders for mode in modes for seed in (42,43,44)]
 specs += [("flat",mode,"ensemble") for mode in modes]
 for enc,mode,suffix in specs:
  name=f"{problem}_{enc}_{mode}_{suffix}"
  names=["log10 H2O VMR","equilibrium temperature K"]+(["log10 cloud bar"] if dim==3 else []) if dim<12 else ["interior water fraction","log10 H2O VMR"]
  row=dict(name=name,problem=problem,encoder=enc,mode=mode,seed=42,n_cases=12,dimensions=dim,test_nll_unit=1.2,maximum_coverage_error=.02,calibration_pass=True,physical_calibration_pass=None,coverage={str(l):[l]*dim for l in (.5,.68,.9,.95)},sbc_ks_deviation=[.02]*dim,simultaneous_dkw_95=.04,joint_classifier={"paired_permutation_pvalue":.5},science_names=names,science_mae=[.2]*len(names),science_prior_mae=[.3]*len(names),science_mae_gain=[1/3]*len(names),median_68_contraction=[.1]*len(names))
  records.append(row)
  folder=root/"runs"/name;folder.mkdir()
  np.savez_compressed(folder/"posterior.npz",sample_unit=rng.uniform(size=(12,512,dim)))
  js(folder/"validation.json",{"validation_unit_nll":1.2})
 paired=[dict(fit=fit,bulk_minus_joint_mae=[.01,.02],paired_bootstrap_95=[[.005,.01],[.015,.03]]) for fit in ("seed42","seed43","seed44","ensemble")]
js(root/"evidence/final_results.json",dict(records=records,paired_band_comparisons=paired))
physics=dict(native_jacobian=[dict(case=i,step=1e-4,relative_singular_values=[1,1e-7,1e-8,1e-9]) for i in range(3)],structural_result="Fixture only",photometric_radius_fractional_offset_quantiles_10_50_90=[.01,.02,.03],boundary_reanchor=[dict(case=0,native_reanchor_maximum_depth_change_ppm=.01,analytic_reanchor_maximum_depth_change_ppm=.4)])
np.savez_compressed(root/"data/sensitivity.npz",wavelength=b.analysis.study.base.WAVE,sigma=b.analysis.study.base.SIGMA,**{f"parameter{j}":rng.normal(2000,10,(9,100)) for j in range(3)})
refs=[];ppc=[]
js(root/"evidence/training_scaling_audit.json",dict(training_rows=20000,mean_depth_over_one_million_ppm=400,all_bin_depth_over_one_million_rows=500,original_depth_scale_min_median_max_ppm=[2e7,3e7,5e7],compact_depth_scale_min_median_max_ppm=[1500,1700,1900]))
for dim in (2,3):
 for case in range(3):
  rr=dict(problem=f"control{dim}",case=case,resolution_comparison={"c2st":.51},grid_maximum_quantile_change=.01,grid_resolution_pass=True,network_vs_grid={"c2st":.52})
  refs.append(rr)
  folder=root/"runs"/f"reference_control{dim}_case{case}";folder.mkdir()
  np.savez_compressed(folder/"posterior.npz",fine=rng.uniform(size=(100,dim)),truth=np.full(dim,.5))
  js(folder/"reference_metrics.json",rr)
  np.savez_compressed(root/"data"/f"ppc{dim}_case{case}.npz",replicated=rng.normal(2000,10,(128,100)),expected=rng.normal(2000,1,(128,100)),observed=rng.normal(2000,10,100))
  ppc.append(dict(problem=f"control{dim}",case=case,spectral_predictive_tail=.5,observed_bins_in_95_predictive_interval=.95,known_truth_noise_tail=.5))
domain=[dict(population="fixture",rows=12,hydrostatic_invalid=0,cold_cia=0,excluded_rows=0)]
assert len(records)==38
b.figures(records,physics,refs,ppc)
counts=b.write_report(records,physics,refs,ppc,domain)
b.presentation(records,counts,refs)
assert len(list((root/"figures").glob("*.pdf")))==12
assert (root/"Presentation_3_Revised.pdf").stat().st_size>10000
assert "Slide 6" in (root/"WHAT_TO_SAY.md").read_text()
assert "\u2014" not in (root/"WHAT_TO_SAY.md").read_text()
print("synthetic delivery fixture passed")
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        cwd=repo,
        env=dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "synthetic delivery fixture passed" in result.stdout
