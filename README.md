# DI-Vopt for near-infrared calibration transfer

This code and data release accompanies *Variance-informed preprocessing selection for near-infrared calibration transfer without target reference values*. It contains six figures, the model implementation, benchmark runners and numerical evidence for the December 2, 2026 manuscript draft.

## Reproduce

Use Python 3.13 in a virtual environment. The recorded Windows environment used the CPU build of PyTorch 2.15.0. Run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py check
python -m pytest -q tests
python reproduce.py primary
python reproduce.py wheat
python verify_review_numbers.py
```

The primary command rebuilds the 31-task summary from recorded fold results. The wheat command refits the bidirectional, physical-sample-disjoint and matched paired-view experiments, compares the mean metrics with the archive and writes fresh output under `runs/`. The review check recomputes task- and dataset-equal external effects, source-level Stage 3 comparisons, a source-bootstrap interval and sample-level wheat censoring counts.

The external wheat and timber input files are included. [The input manifest](data/INPUTS.json) lists the paths, sources and SHA-256 values for the full development loaders. To refit the main benchmark, place the original and processed files at these paths, or import an existing authorized cache with matching bytes.

```sh
python reproduce.py check-full --import-from /path/to/data-cache
python reproduce.py folds
python -m _audit.wf20261201_03_risk_ablation_full --output runs/four-arm.json
```

The cache import expects the directory containing `data_ext`, `data_raw` and `_external`. Some provenance links point to the upstream collection. Exact legacy processed NPZ and auxiliary MAT files require a compatible local copy. The release retains four-arm candidate scores, fold splits and errors. Observation-level predictions and evaluation responses were removed from the distributed four-arm JSON. Running the experiment with the full cache regenerates them.

The main model entry point is `chemdl.unified_pipeline.fit_di_vopt_ridge`. For v2 pass `ops_bank="phys18", allow_target_center=True`. The `_audit/` directory retains the original experiment names so that manuscript links resolve. To regenerate all six figures run `python -m _audit.plot_divopt_manuscript_figures` in a disposable checkout. Historical benchmark modules may write to their original archive paths. Use the commands above for output isolated from the archived results. The archived external runner includes the constant-response timber moisture task in its historical five-task summary. The manuscript evaluates drift on P1, P2, P3 and P6.

## Data attribution

The two wheat workbooks are unmodified files from Dedy Leonardo Nadeak, Maximilian Anlanger, Patrick Rennhofer, Michael Sulyok and Stephan Freitag, *Near-Infrared spectral data of wheat samples contaminated with deoxynivalenol* (2026). [Dataset and license](https://zenodo.org/records/20931697)

The two timber text files are unmodified files from Jakub Sandak, *NIR spectra collected along the glue-laminated timber production* (2021). [Dataset and license](https://zenodo.org/records/4736103)

Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MIT license](LICENSE) covers project software.

## Draft figure provenance

Figure 5 in this snapshot uses an illustrative SG first derivative with a 15-point window and polynomial degree 2. The fitted model uses an 11-point window and degree 3. The figure is scheduled for correction in the manuscript revision. The fitted benchmark results use the model operator.
