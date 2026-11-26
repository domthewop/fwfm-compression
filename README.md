# Sample-Efficient Post-Training Compression of Field-Weighted Factorization Machines

Domenic Merenda (dmerenda@contextspine.com)

Code and experimental results accompanying [*Sample-Efficient Post-Training Compression of Field-Weighted Factorization Machines via Analytical Main-Effect Compensation*](manuscript/merenda2026-fwfm-compression.pdf).

Mean compensation reduces rank-one held-out logit MSE by 81.6% on Avazu and 63.8% on Criteo relative to full-moment compression without additive correction (80,000 calibration observations). The measured eager PyTorch inference latency did not improve.

## Reproduce the results

```sh
python -m pip install numpy pandas scipy matplotlib
python analysis/check_math.py
python analysis/analyze.py
python figures/make_figures.py
```

The scripts read the CSV files in `results/`; no training data or GPU is needed. The full experiments require PyTorch with CUDA support and scikit-learn. See [data preparation and experiments](fwfm_confirmatory/README.md) and [ridge and sensitivity experiments](fwfm_final/README.md). Experimental results, configurations and environment information are organized by dataset and experiment in `results/`. The recorded source hashes identify the original runs. To analyze newly reproduced experiments, pass `--results-dir runs --out runs/analysis` to `analysis/analyze.py` and `--results-dir runs --out runs/figures` to `figures/make_figures.py`. Raw datasets and teacher checkpoints are not included.

The manuscript source is in `manuscript/`; compile with `pdflatex merenda2026-fwfm-compression.tex` twice from that directory.

## Citation and license

Paper: [10.5281/zenodo.24570929](https://doi.org/10.5281/zenodo.24570929).

Software and experimental results (v1.0.0): [10.5281/zenodo.24570910](https://doi.org/10.5281/zenodo.24570910).

See [CITATION.cff](CITATION.cff) for citation metadata.

Original material is licensed under the [But Not Amazon License 1.0](LICENSE) (`LicenseRef-BNA-1.0`), including the exclusions in Section 10. Third-party material and datasets retain their respective terms.
