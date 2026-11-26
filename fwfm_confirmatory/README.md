# Avazu and Criteo experiments

Obtain the labeled [Avazu](https://www.kaggle.com/competitions/avazu-ctr-prediction/data) and [Criteo DAC](https://www.kaggle.com/datasets/mrkmakr/criteo-dataset) training files under their respective terms. From the repository root, using a CUDA-enabled PyTorch environment:

```sh
python fwfm_confirmatory/sample_avazu.py --data data/avazu/train.gz --out data/avazu/multiday_1m.csv --rate .025 --seed 20261126
python fwfm_confirmatory/sample_criteo.py --data data/criteo/dac/train.txt --out data/criteo/multiday_1p5m.tsv --rate .033 --seed 20261127
bash fwfm_confirmatory/run_suite.sh avazu data/avazu/multiday_1m.csv runs/avazu/confirmatory
bash fwfm_confirmatory/run_suite.sh criteo data/criteo/multiday_1p5m.tsv runs/criteo/confirmatory
```

The benchmark uses chronological 65/10/10/15% splits by source row order, with 10% of the calibration pool reserved for unlabeled selection. Seeds 41-45, dimension 8, ranks 1/2/4 and nested calibration sizes 100-80,000 are fixed in `confirm.py`. Dataset hashes and complete settings are recorded in `results/avazu/confirmatory/` and `results/criteo/confirmatory/`. Teacher checkpoints remain local for the subsequent experiments; they are not distributed.

The primary Criteo comparison was specified before its results were examined: at ranks 1 and 2, at least 20% mean MSE reduction at 80,000 calibration rows, with AUC loss and log-loss increase each at most .001. Secondary targets were fivefold calibration savings, twofold convergence speedup to within 5% of raw joint validation MSE, and 20% median serving-latency reduction at matched fidelity. These are practical thresholds, not significance tests. Results and limitations are reported in the paper.
