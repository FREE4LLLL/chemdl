# DI-Vopt Peer-Review Reproducibility Bundle

Bundle version `2026-12-07` covers the final submission closeout (`WF-20261207-01`). The verified environment uses Python 3.13.9 and the versions pinned in [requirements-repro.txt](requirements-repro.txt).

## Reproduce the numerical results

Run the commands from the directory containing [reproduce_manuscript_tables.py](reproduce_manuscript_tables.py). In the full Git checkout, enter `paper_assets/review_bundle` first.

```shell
python -m pip install -r requirements-repro.txt
python reproduce_manuscript_tables.py
```

The verifier checks the [SHA‑256 manifest](MANIFEST.sha256) before recomputing the manuscript statistics. To also regenerate the two verification plots, run:

```shell
python reproduce_manuscript_tables.py --make-figs --outdir repro_figs
```

## Frozen results

| Artifact | Description |
| --- | --- |
| `artifacts/res_t3_rebuild_2026_12_01.json` | Frozen primary task metadata and source groupings (31 tasks, 12 drift sources, 6 controls). |
| `artifacts/res_t3_unified_31tasks_2026_12_01.json` | Frozen primary fold-level benchmark outputs (including Corn physical splits). |
| `artifacts/res_wf20261202_08_attribution_folds_verified.json` | Verified 155-fold, 9-configuration component attribution archive. |
| `artifacts/res_wf20261202_03_apf_wd_corrected.json` | Frozen APF-WD corrected benchmark archive. |
| `artifacts/res_prospective_blind_2026_12_02.json` | Frozen external validation standardized archive (`P1`–`P7`). Note: legacy key `summary.prospective_5_shift_geom_vs_grid8` (`v2=0.5712`) includes non-evaluable `P5` (`~2.83e9`) and is kept for hash traceability only; manuscript Table 6 and verifier strictly use `P1/P2/P3/P6`. |
| `artifacts/external_task_inclusion.json` | Machine-readable inclusion table distinguishing 35 total external runs, 30 scorable folds, and 20 evaluable drift folds (`P1/P2/P3/P6`). |
| `artifacts/prereg_prospective_2026_12_02.json` | Pre-registration manifest whose SHA-256 is verified against `res_prospective_blind_2026_12_02.json["prereg_sha256"]`. |
| `COVERAGE_MAP.md` | Claim-to-artifact coverage map distinguishing bundled metric recomputation from full-repository split reconstruction and retraining. |
| `artifacts/WF-20261203-02-external-replay.json` | Frozen external per-sample original-scale replay archive (`P1`, `P2`, `P3`, `P6`). |
| `artifacts/res_wf20261202_03_stage3_ks_public.json` | Optional 5-label Stage 3 refinement archive (Table S2). |
| `artifacts/res_wf20261202_wheat_disjoint.json` | Budget-matched wheat split IDs and fold outcomes for Table 8 and Fig. 4b. |
| `artifacts/res_wf20261202_02_four_arm_summary.json` | Source membership and score summaries extracted from the frozen four-arm results for Figs. 2 and 3a. |
| `artifacts/res_wf20261202_03_alpha_sweep.json` | Frozen Wasserstein weight sweep for Fig. 3b and Table S1. |
| `artifacts/res_wf20261202_01_concentration_control.json`, `artifacts/res_wf20261202_01_protected_tc.json` | Frozen synthetic and benchmark results for Fig. 6. |
| `artifacts/res_wf20261202_08_sic_adapted.json` | Frozen 155-fold adapted `SIC-PCA` archive (12-source & 25-task vs. `Grid8 + PRESS`, Milk diagnostic). |
| `artifacts/res_wf20261202_08_mmd_matchedridge.json` | Frozen 155-fold adapted `MMD-MatchedRidge` archive. |
| `artifacts/WF-20261203-08-mmd-pls.json` | Frozen 155-fold adapted `MMD-PLS` archive (RPD 3.1/5.0/6.5/8.1). |
| `artifacts/res_wf20261203_fold_local_cv.json` | Frozen §2.1 exact Allen–PRESS verification (`5.55e-16`) and 5-config isotropic 4-fold CV audit. |
| `artifacts/res_wf20261202_08_stability.json` | Frozen §3.2 four-task fixed-split pool-size (`16–64`) and margin-threshold stability archive. |
| `artifacts/WF-20261203-08-multiseed.json` | Frozen §3.2 / Fig. S1 four-task three-seed resampling stability archive (`n_p = 16, 32, 64`). |
| `artifacts/WF-20261203-08-search.json` | Frozen §3.2 / S5 155-fold search-budget and tie-check archive. |

## Full publication figures & raw-spectra retraining (full repository only)

The standalone peer-review bundle verifies all frozen numerical archives above without external downloads. Re-running raw-spectra retraining or regenerating publication Figs. 1–6 and Supplementary Figs. S1–S2 requires the full Python repository (released upon acceptance) together with the open-access raw spectra:

1. **Publication Figs. 1–6 and Supplementary Figs. S1–S2**: download `nirs_intact.xlsx` and `nirs_milled.xlsx` from [Wheat DON NIR dataset, CC BY 4.0](https://doi.org/10.5281/zenodo.20931697), place them in one directory, and run from the full repository root:
   ```shell
   python _audit/plot_divopt_manuscript_figures.py --wheat-dir path/to/wheat --outdir publication_figures
   ```
2. **Re-running secondary audits from raw spectra** (frozen outputs already bundled and checked by `reproduce_manuscript_tables.py` above):
   - §2.1 five-config isotropic fold-local 4-fold CV (`_audit/wf20261203_fold_local_cv.py` in full repo)
   - §3.2 four-task single-seed fixed-split pool-size & margin stability (`_audit/wf20261202_08_stability.py` in full repo)
   - §3.2 / Fig. S1 four-task three-seed resampling stability (`_audit/wf20261203_multiseed.py` in full repo)
   - §3.2 Milk 10-fold SIC-PCA diagnostic (uses raw Milk spectra in full repo; 10-fold Milk ratio `4.2248` is already verified directly from bundled `artifacts/res_wf20261202_08_sic_adapted.json`)

The external timber data are available separately at [Timber MicroNIR dataset, CC BY 4.0](https://doi.org/10.5281/zenodo.4736103). Per-task primary dataset identifiers and split seeds are listed in the manuscript supplement, Table S4.

## Peer-review access

The verifier and manifest have passed a clean-directory run. An anonymous review URL or journal attachment will be provided through the submission process.
