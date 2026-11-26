# Ridge compensation and sensitivity experiments

Run after the [main experiments](../fwfm_confirmatory/README.md), retaining the local teacher checkpoints. Use checkpoints generated with the same release.

```sh
bash fwfm_final/run_final.sh avazu data/avazu/multiday_1m.csv runs/avazu/confirmatory runs/avazu
bash fwfm_final/run_final.sh criteo data/criteo/multiday_1p5m.tsv runs/criteo/confirmatory runs/criteo
```

Ridge penalties (1, 10, 100) are selected using separate unlabeled validation logits. Projection uses at most 50 sweeps. Sensitivity experiments use embedding dimensions 8, 16 and 32, seeds 41-43, learning rate .0005 and weight decay .01. Both analyses reuse the original data partitions. Run datasets sequentially for timing comparisons.

## Comparison with the original FwFM implementation

```sh
git clone https://github.com/michaelviderman/pytorch-fm.git yahoo-pytorch-fm
git -C yahoo-pytorch-fm checkout eee4f2242d7440bdf4dd162d4d7d3e91a064ffea
export PYTHONPATH="$PWD/yahoo-pytorch-fm:${PYTHONPATH:-}"
python fwfm_final/final.py --data data/criteo/multiday_1p5m.tsv --format criteo --teacher-dir runs/criteo/confirmatory --device cuda --out runs/yahoo/compatibility --seeds 41 --ranks 1 2 --cal-sizes 1000 --no-ridge --author
python fwfm_final/author_native.py --data data/criteo/multiday_1p5m.tsv --format criteo --out runs/yahoo/native
```

Use the same CUDA environment; the upstream dependency pins predate the RTX 5090. This comparison uses the upstream model classes under the partitions and training settings of this study.
