# Joint interior–atmosphere inference for sub-Neptunes

Roddur Das · 2211091 · NISER · CS460 Machine Learning

## Project summary

The project asks whether spectra improve inference of planetary interior and atmospheric properties beyond mass and radius alone. It began with analytic simulations and a two-target mixture density network, then expanded to native petitRADTRANS simulations, twelve-target density estimators, encoder comparisons and uncertainty diagnostics.

The corrected synthetic comparison improved atmospheric log-water MAE from 1.380 to 0.9872 dex with spectral inputs. Interior-water MAE improved only slightly (0.1604 to 0.1567), and the complete posterior failed calibration: maximum rank deviation 0.0443 exceeded the 0.0423 simultaneous limit. Physical-domain, scaling and identifiability audits explained important limitations without identifying a single universal failure mechanism.

Seventeen K2-18 b forward fits explored real-spectrum compatibility and reduction sensitivity. They were optimization fits, not a calibrated real-planet neural posterior. After the coupled-model failures, the project turned toward independent reproduction of the base models before coupling them.

The separate Vasist modern-port run attempted 12 million spectra, with 11,998,588 successful simulations. Neural training finished at epoch 962; evaluation used the best checkpoint at epoch 929. It produced 252/256 valid predictive spectra, 1.496% prior-support violations and maximum density-rank coverage deviation 0.026 over 1,000 cases. The MultiNest run was stopped on 10 December 2026 before the reference comparison completed. These results do not establish a completed reproduction of the published paper.

Continuing work after the course is to complete the atmospheric comparison, reproduce Baumeister and Tosi's ExoMDN interior model, define consistent pressure/composition boundaries, and regenerate and freshly calibrate a coupled estimator.

## Folder structure

| Folder | Contents |
|---|---|
| `coupled/` | Installable inference package, experiment scripts, configurations and tests |
| `vasist/` | Atmospheric reproduction code, tests, environment lock, parameter tables and attributed upstream implementation |
| `real_case/data/` | Small public K2-18 b observations and reduction tables; analysis code is in `coupled/` |
| `results/course/` | Recorded PoC, native-study, controlled-follow-up and real-case metrics and tables |
| `results/vasist/` | Generation, training and evaluation records; stopped reference-run status |
| `report/` | Final PDF, editable LaTeX source, plot appendix, figure provenance and build script |
| `scripts/` | PoC entry point and submission checks |

The report contains the detailed chronology, methods, equations, negative results and references. The results are archived outputs, not new training data. The 18 GB simulation database, model weights, posterior arrays, opacity files and partial MultiNest state remain in the original working archive and are excluded from this submission.

## Running the analytic proof of concept

Use Python 3.11 or 3.12. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e './coupled[ml,dev]'
python scripts/check_submission.py
bash scripts/run_poc.sh --quick --output artifacts/poc_quick
cd coupled
python -m pytest -q
```

Quick mode checks integration only. The full 10,000-simulation PoC uses `bash scripts/00_run_poc.sh --output artifacts/poc_seed42` from `coupled/`. Portable and archival environment specifications are included there. The initial gate was permissive; passing it does not establish strict calibration.

## Native and observational experiments

`coupled/scripts/run_review_study.py` implements the native/analytic review. `rescue_experiments.py`, `rescue_training.py` and `native_importance_reference.py` implement the controlled follow-up. Inspect their `--help` before running.

Set `COUPLED_PRT_INPUT` to your opacity directory, and `COUPLED_REVIEW_OUTPUT` / `COUPLED_RESCUE_OUTPUT` to new output directories. Historical defaults retain dated sibling-directory names. Follow-ups need the original cohort arrays or regenerated designs and spectra; small result tables cannot replace those inputs. Do not use the archived results directory as a new run destination.

K2-18 b analysis is in `coupled/scripts/k218_real_case.py` and `k218_reduction_followup.py`. The first script accepts `COUPLED_REAL_OUTPUT` and `COUPLED_SEALED_FOLLOWUP` overrides. Its pinned public-data and opacity requirements still apply. Alternative reductions share underlying observations and are fitted separately. The existing synthetic neural model should not be deployed on these observations without reconciling training support, spectral layout and noise assumptions.

## Vasist atmospheric reproduction

Use a separate environment for its pinned dependencies:

```bash
python -m venv .venv-vasist
source .venv-vasist/bin/activate
python -m pip install -e ./vasist
cd vasist
python -m pytest -q
python -m vasist.cli --help
```

Preparation needs pRT opacity, cloud and chemistry data. MultiNest additionally needs compatible native libraries and MPI; `vasist/env.example` shows local configuration. Start with the smoke workflow. The paper-scale script requests expensive simulation and training and should be launched explicitly.

The original run is stopped. Its complete partial reference state is retained outside this lightweight package. Before resuming, inspect `nested.py`, verify unchanged data/configuration and use the original workspace. Restarting the supervisor blindly can replay stages and overwrite history. Intermediate reference statistics are not converged posterior results.

## Build and checks

`bash report/build.sh` builds the report with latexmk/pdflatex or Tectonic. All figures are included; no simulator or retraining is required. `python scripts/check_submission.py` verifies figure hashes, inclusion paths and the recorded stop state.

Submission validation: 110 coupled tests passed; five Vasist tests passed. The packaged Vasist modules match the tested source byte-for-byte. All packaged Python files parsed with the project Python. The report compiled successfully, with no unresolved references or out-of-page text. These are software/build checks, not independent scientific validation.

## Attribution and references

Base papers: Vasist et al. (2023), A&A 672, A147, arXiv:2301.06575v2; Baumeister & Tosi (2023), A&A 676, A106, doi:10.1051/0004-6361/202346216. Additional references appear in the report.

`vasist/upstream/` preserves the authors' source from https://gitlab.uliege.be/francois.rozet/sbi-ear, commit `4660b27e0765a87becc0b2f09d0ad5faa38292cf`. Its license and the port's third-party notice are retained. Opacity/chemistry tables and public observations retain their own scientific attribution and terms. AI-assisted development and writing are acknowledged in the report. No blanket license is imposed on the combined third-party collection.

### Atmospheric port conventions and limitations

| Issue | Evidence and decision |
|---|---|
| Noise | PDF p4 §3.2 prints 0.1257e-17; `upstream/ees.py` uses 1.25754e-17. Default follows released code; sigma is saved and can be changed explicitly. |
| Dataset count | Paper: 12 million. Released `generate.py`: 1024 shards × 4096 = 4,194,304 valid rows. Paper-scale launcher explicitly requests 12 million. |
| Temperature coordinates | Table 1 gives physical hierarchical temperatures. Code samples latent u3,u2,u1 and maps T3=Tconnect(1−u3), T2=T3(1−u2), T1=T2(1−u1). Uniform complements give the same conditional uniforms. Fit in latent coordinates; plot physical values. |
| Photospheric pressure | Code samples uP uniformly and uses log10(delta)=−alpha(3+5uP), with pressure in dyn/cm². Consequently log10(Pphot/bar)=−3+5uP is uniform. Table wording `Pphot ∼ U(10^-3,10^2)` can instead suggest a linear-pressure uniform; that is not the released prior. |
| Benchmark | Code's .26/.29/.32 temperatures and .48 uP are rounded latent values. Their transformed temperatures differ slightly from the rounded printed Table 2; both are preserved in CSV. |
| Spectral units | pRT3 emission model returns wavelength in µm and observer flux W m^-2 µm^-1; no second radius/distance or flux conversion is applied. Network data are multiplied by 1e16; sigma gets the same scale. |
| Wavelengths | Upstream notebook uses a linear `linspace(.95,2.45,379)` for plots even though correlated-k grids are not generally linear in wavelength. Port uses actual returned wavelengths and verifies exact grid equality between simulations. No fabricated resampling to 379. |
| pRT stack | Original pRT 2.3.6 versus installed 3.4.0. Parameter name R_pl→planet_radius; legacy relative cloud scaling is mapped to eq_scaling_Fe(s)/eq_scaling_MgSiO3(s) (pRT3 log_X_cb now denotes absolute abundance); Radtrans constructor and return conventions adapted. New chemistry/cloud/opacity releases can alter spectra. Original code is preserved; modern port is a methodological reproduction. |
| Modern line lists | H2O HITEMP, CO natural-abundance HITEMP, CH4 YT34to10, NH3 CoYuTe, CO2 UCL-4000, H2S AYT2, VO VOMYT, TiO natural-abundance McKemmish, PH3 SAlTY, Na Allard, K Allard are explicitly requested. These names follow the installed pRT legacy-name conversion dictionaries. Numerical equivalence of database files across versions is not established. |
| Modern clouds | pRT3 crystalline DHS Fe and MgSiO3 are requested as the current port of legacy `_cd` clouds. Numerical equivalence needs comparison to original cloud tables. |
| Network | ResMLP dimensions and three 5×512 ELU NAF transforms follow source. Current zuko NAF internal transforms differ from 0.0.5 (including historical softclip behavior). Saved old state dictionaries are not automatically compatible. Compact mode is explicitly a pilot. |
| Data rejection | Released code filters NaN spectra. Port records failures and retains failed rows/status for auditing. Training uses valid rows. Any exclusion can alter the effective prior; measure and disclose this bias. |
| Checkpoint selection | Port saves last and best validation checkpoints, optimizer, scheduler and RNG states. Evaluation uses best by default; source saves final state. |
| Missing artifacts | Authors' downloaded source does not include the 12-million-row dataset, trained state.pth, original noisy event, or MultiNest posterior arrays. Saved notebook images are references, not recoverable posterior samples. |
| Notebook integrity | Released notebook contains a trailing comma invalid in strict JSON. `references` repairs a copy for parsing; original snapshot remains unchanged. |
| Figure details | PDF mixes 68%, 68.7%, 95%, 95.5%, 99.7% wording. Port consistently exports central 68.3%, 95.5%, 99.7% bands. Corner default density contour levels are standard 2D Gaussian 1/2/3-sigma enclosed masses .393/.865/.989. |
| Coverage | Joint HPD rank is fraction of posterior draws whose density exceeds density at true theta; coverage at c is fraction with rank ≤c. Use held-out simulations with independent noise. Wilson intervals are pointwise binomial uncertainty, not simultaneous bands, and exclude finite posterior-rank Monte Carlo error. |
| MultiNest | 4000 live points and efficiency .8 match paper. Evidence tolerance .5 is a local explicit choice, not a published recovered setting. No claim about MultiNest calibration can follow from a single comparison. |
| Resource claims | Paper's generation used 1000 CPUs and training a GTX 1080 Ti; present machine has no working CUDA. Runtime must be measured locally. |

