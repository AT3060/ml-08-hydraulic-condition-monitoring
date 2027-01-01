# Hydraulic Condition Monitoring with Dimensionality Reduction

[![CI](https://github.com/AT3060/ml-08-hydraulic-condition-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/AT3060/ml-08-hydraulic-condition-monitoring/actions/workflows/ci.yml)

One cycle of a hydraulic machine takes 60 seconds and produces **43,500 sensor values**. This project compresses them to a few numbers and tests which faults can still be recognized, with and without fault examples.

It is my project for **Chapter 8 – Dimensionality Reduction** of *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.), with real sensor data from the ZeMA test rig in Saarbrücken.

## Results

**How many numbers are really needed?**

| Question | Result |
|---|---|
| Dimensions for 95 % / 99 % of the variance | **4 / 11** instead of 43,500 |
| Error of the rebuilt pressure curve PS1 (new runs) | 0.6 bar with 10 numbers, 0.2 bar with 100 |
| Full PCA compared with randomized PCA (100 components) | 26 s and 2 s, same quality |
| Valve condition (4 classes), 10 dimensions + logistic regression, complete runs kept apart | accuracy 1.000 |
| The same with only 2 dimensions | accuracy 0.202 (guessing: about 0.25) |

![Explained variance](images/02_explained_variance.png)

The last two rows are the most interesting result: the first two components hold 90 % of the variance but say nothing about the valve. The valve is in component 3, which has only 3 % of the variance. **Large variance does not mean important.**

![Valve accuracy](images/04_valve_accuracy.png)

**Can faults be found if only normal cycles are known?** Only partly.

| Component | Faults found | False alarms (goal: 5 %) | ROC AUC |
|---|---|---|---|
| Cooler | 100 % | 7.5 % | 1.000 |
| Valve | 75 % (strong delays 100 %, small delay 24 %) | 15.6 % | 0.867 |
| Pump | 4 % | 0 % | 0.660 |
| Accumulator | 42 % | 44.4 % | 0.474 |

The monitor is not usable for the pump and the accumulator. A likely reason is that the other components keep changing in the normal data and hide the small effects. Improving this is the next step, see the open issues.

![Maps](images/05_maps.png)

## What is inside

| Path | Content |
|---|---|
| `src/hydraulics/data.py` | Download with checksum, loading, cache |
| `src/hydraulics/features.py` | Fair scaling per sensor, detection of repeated runs |
| `src/hydraulics/monitor.py` | Fault alarm with PCA (SPE and T2) |
| `tests/` | Tests with small artificial data, run in the CI |
| `notebooks/08_dimensionality_reduction.ipynb` | Analysis: PCA, randomized and incremental PCA, random projection, LLE, t-SNE |

## Decisions

* **Every sensor gets the same weight.** A pressure sensor has 6,000 values per cycle, a temperature sensor only 60. Without this step, the pressure sensors would dominate the PCA.
* **Repeated cycles stay together.** The machine repeated each setting several times. A random split would put near copies into training and test.
* **Calculated sensors are left out.** CE, CP and SE are computed from the other sensors.

## How to run

```bash
python -m venv .venv
source .venv/Scripts/activate      # Linux and macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
jupyter notebook notebooks/08_dimensionality_reduction.ipynb
```

The first run downloads about 77 MB from Zenodo.

## Limits

The data comes from a laboratory test rig. The faults were set on purpose, so a real factory would be more difficult. The fault monitor was tested with a single split of the runs.

## Data and licence

* Data: T. Schneider, S. Klein, M. Bastuck, *Condition monitoring of hydraulic systems Data Set at ZeMA*, [Zenodo](https://zenodo.org/records/1323611), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
* Code: MIT
