# Use cases

The use cases are part of the package: the code is in
[`src/axyvora/usecases/`](../src/axyvora/usecases), and [docs/usecases.md](../docs/usecases.md)
describes them and the results of the full runs. Once Axyvora ML is installed they run anywhere:

```bash
python -m axyvora.usecases --quick                  # all of them on small data (about 30 s)
python -m axyvora.usecases.fraud_detection --json fraud.json
```

```python
from axyvora import usecases

report = usecases.run("demand_forecasting", quick=True)   # also in a Jupyter notebook
```

The scripts in this folder run the same code from a checkout of the repository, with its `src/`:

```bash
python usecases/run_all.py --quick                 # all use cases, small data
python usecases/run_all.py --out results/usecases  # full runs: one JSON report per use case + REPORT.md
python usecases/fraud_detection.py --json fraud.json
```

`_common.py` re-exports `Report`, `main` and the other helpers from `axyvora.usecases`, so scripts
written against it keep working.
