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

**Can faults be found if only normal cycles are known?** Mostly, after an improvement in version 1.1.0.

The first monitor kept 95 % of the variance and was not usable for the pump and the accumulator. An experiment with 10 random splits of the runs (`experiments/compare_monitors.py`) compared two ideas:

| ROC AUC (mean of 10 splits) | 95 % variance (v1.0) | **99.9 % variance (v1.1)** | 99.9 %, one monitor per cooler condition |
|---|---|---|---|
| Cooler | 0.999 | **0.999** | – |
| Valve | 0.837 | **0.997** | 0.862 |
| Pump | 0.638 | **0.919** | 0.815 |
| Accumulator | 0.614 | **0.853** | 0.888 |

Keeping more variance helps clearly. Small faults are in directions with very little variance. If PCA leaves normal variation out, it ends up in the reconstruction error and hides them. Separate monitors per cooler condition are only slightly better for the accumulator, but raise more false alarms (16 % instead of 6 %).

| Version 1.1 | Faults found | False alarms (goal: 5 %) |
|---|---|---|
| Cooler | 100 % | 8 % |
| Valve | 100 % | 11 % |
| Pump | 47 % | 8 % |
| Accumulator | 48 % | 6 % |

The monitor still misses about half of the pump and accumulator faults at this alarm limit. The notebook shows the first version with 95 %.

![Maps](images/05_maps.png)

## What is inside

| Path | Content |
|---|---|
| `src/hydraulics/data.py` | Download with checksum, loading, cache |
| `src/hydraulics/features.py` | Fair scaling per sensor, detection of repeated runs |
| `src/hydraulics/monitor.py` | Fault alarm with PCA (SPE and T2) |
| `experiments/compare_monitors.py` | Comparison of monitor settings on 10 splits |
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

The data comes from a laboratory test rig. The faults were set on purpose, so a real factory would be more difficult. The 99.9 % setting was chosen with the same faults that are shown in the table, so the results may be slightly too optimistic.

## Data and licence

* Data: T. Schneider, S. Klein, M. Bastuck, *Condition monitoring of hydraulic systems Data Set at ZeMA*, [Zenodo](https://zenodo.org/records/1323611), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
* Code: MIT
