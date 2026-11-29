# QSAR Physicochemical Benchmark · 分子理化性质回归基线

A portable regression example adapted from the physicochemical-descriptor and evaluation modules of the QSAR project. It compares a random forest with a training-mean baseline on an illustrative aqueous-solubility task.

```sh
python -m pip install -r requirements.txt
python benchmark.py
```

The included `examples/solubility.csv` contains hand-authored illustrative values for common small molecules. The resulting scores demonstrate the pipeline. Use measured data and an appropriate validation design when evaluating predictive performance.

The input columns are `smiles` and `log_solubility`, where `log_solubility` is the base-ten logarithm of molar aqueous solubility. The example computes 11 RDKit descriptors and reports MAE, RMSE, and R² on a deterministic holdout. The benchmark runs locally and prints the report to standard output.
