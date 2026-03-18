# Practice 2 Report: Anomaly Detection in Sensor Data
## Offline vs Streaming Methods

**Author:** Alejandro Iabin Arteaga Hernandez  
**Institution:** Universidad Carlos III de Madrid

## Abstract
This report presents anomaly detection experiments for an industrial water pump scenario under two settings: offline (batch) and online (streaming). The implemented methods are IQR, K-Means, and Isolation Forest for offline analysis, and incremental K-Means plus Half-Space Trees (HST) for streaming analysis with River. Reported values in tables are taken as source of truth from generated result files in [results](results). Synthetic 2D figures in [images](images) are used for visual interpretation of detector behavior.

## Introduction
The objective is to detect anomalous behavior in multivariate sensor time series and compare the behavior of non-incremental and incremental approaches. In practical maintenance settings, anomaly detection supports early fault response, reduces unplanned downtime, and improves maintenance planning. The core comparison in this report is between methods trained on the full dataset and methods updating from the data stream one sample at a time.

## Dataset
Two datasets are used:
- **Synthetic 2D dataset** (for visual inspection): 1000 points with known ground-truth outliers.
- **Real sensor dataset** ([data/sensor.csv](data/sensor.csv)):
  - Rows: 220320
  - Columns: 55
  - Numeric columns: 53
  - Missing values: 344574

The sensor dataset is multivariate and large enough to evaluate both sensitivity and computational behavior of each method.

## Methods
### Offline methods
- **IQR:** per-feature quartile bounds, row is flagged if any feature falls outside its interval.
- **K-Means (batch):** fit centroids on full data, compute distance to assigned centroid, flag top-tail distances.
- **Isolation Forest (batch):** tree-based isolation model, contamination controls expected anomaly proportion.

### Online methods (streaming)
- **K-Means (incremental) with River:** process one sample at a time, update centroids online, threshold based on online distance quantile.
- **Half-Space Trees (HST) with River:** online isolation-inspired detector, score threshold from online score quantiles.

## Synthetic 2D Visual Results
The following figures from [images](images) show what each detector marks as anomalous in a simple 2D setting.

### Ground truth vs IQR
![Ground Truth](images/synthetic_ground_truth.png)
![IQR](images/synthetic_iqr.png)

### K-Means batch vs Isolation Forest
![K-Means Batch](images/synthetic_k_means_batch.png)
![Isolation Forest](images/synthetic_isolation_forest.png)

### Streaming K-Means vs HST
![K-Means Streaming](images/synthetic_k_means_streaming.png)
![HST Streaming](images/synthetic_hst_streaming.png)

Observed counts on synthetic data from script output:
- Ground truth outliers: 40
- IQR: 0
- K-Means batch: 40
- Isolation Forest batch: 40
- K-Means streaming: 36
- HST streaming: 60

## Sensor Dataset Quantitative Results
### Main method outcomes
Source: [results/sensor_methods_results.csv](results/sensor_methods_results.csv)

| Method | Outliers | Rate (%) | Time (s) |
|---|---:|---:|---:|
| IQR_batch | 220304 | 99.9927 | 2.8754 |
| KMeans_batch | 2204 | 1.0004 | 24.1891 |
| IsolationForest_batch | 2204 | 1.0004 | 1.4192 |
| KMeans_stream | 1855 | 0.8420 | 35.8808 |
| HST_stream | 1897 | 0.8610 | 42.0558 |

Additional score/distance statistics from the same source:
- KMeans_batch distance mean/std: 55176.3527 / 31698.7857 (q95=104676.3835, q99=109080.4970)
- IsolationForest_batch score mean/std: -0.1714 / 0.0639 (q95=-0.0388, q99=-0.0000)
- KMeans_stream distance mean/std: 60.6579 / 53.8787 (q95=119.4490, q99=222.1323)
- HST_stream score mean/std: 0.0917 / 0.0876 (q95=0.2403, q99=0.5048)

### Agreement between methods (Jaccard)
Source: [results/sensor_pairwise_jaccard.csv](results/sensor_pairwise_jaccard.csv)

| Method A | Method B | Jaccard |
|---|---|---:|
| IQR_batch | KMeans_batch | 0.010004 |
| IQR_batch | IsolationForest_batch | 0.010004 |
| IQR_batch | KMeans_stream | 0.008388 |
| IQR_batch | HST_stream | 0.008602 |
| KMeans_batch | IsolationForest_batch | 0.000000 |
| KMeans_batch | KMeans_stream | 0.001728 |
| KMeans_batch | HST_stream | 0.000000 |
| IsolationForest_batch | KMeans_stream | 0.044788 |
| IsolationForest_batch | HST_stream | 0.020403 |
| KMeans_stream | HST_stream | 0.037324 |

### Consensus analysis
Source: [results/sensor_consensus_counts.csv](results/sensor_consensus_counts.csv)

| Minimum methods agreeing | Count | Rate (%) |
|---:|---:|---:|
| 1 | 220311 | 99.9959 |
| 2 | 7762 | 3.5231 |
| 3 | 386 | 0.1752 |
| 4 | 5 | 0.0023 |
| 5 | 0 | 0.0000 |

## Discussion
### Interpretation
- IQR is extremely sensitive in this high-dimensional setup when row-level OR logic is used (any feature out of bounds marks the row), producing nearly all rows as anomalous.
- K-Means and Isolation Forest in batch mode output similar anomaly rates (~1%) but detect largely different samples (Jaccard ~ 0).
- Streaming methods (K-Means and HST) are slightly more conservative than the 1% batch settings, with rates around 0.84% to 0.86%.
- Low overlap between methods indicates different anomaly notions (distance tail vs isolation score vs online adaptation effects).

### Offline vs online
- Offline methods can leverage full history and are straightforward to compare with fixed thresholds.
- Online methods adapt continuously and are more suitable for deployment in live monitoring.
- Trade-off: streaming adaptation versus potential instability in early windows and sensitivity to quantile/warmup choices.

### Technical choices and limitations
- IQR limitations: univariate and non-contextual, weak for multivariate collective anomalies.
- K-Means sensitivity to scale and threshold quantile choice.
- HST requires meaningful feature limits (or scaling) for stable scoring.
- Absence of class labels in real sensor data prevents supervised metrics; interpretation remains mainly comparative and qualitative.

## Conclusion
The experiments confirm that method choice strongly affects anomaly definition and detected sets. IQR serves as a simple baseline but is too aggressive under current row-level logic for this multivariate sensor dataset. Multivariate and streaming methods provide more realistic anomaly rates and better fit operational monitoring scenarios. For practical use, combining detectors (or requiring multi-method consensus) appears more robust than relying on a single algorithm.

## Run Instructions

### 1) Create and activate a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install --upgrade pip
pip install pandas matplotlib river scikit-learn
```

### 3) Run synthetic experiment and generate plots

```bash
python practice2.py
```

Expected outputs:
- Synthetic outlier counts printed in terminal.
- Figures created in [images](images).

### 4) Run full sensor comparison and generate CSV results

```bash
python sensor_report.py
```

Expected outputs:
- Main method summary printed in terminal.
- Agreement and consensus summaries printed in terminal.
- CSV files in [results](results):
  - [results/sensor_methods_results.csv](results/sensor_methods_results.csv)
  - [results/sensor_pairwise_jaccard.csv](results/sensor_pairwise_jaccard.csv)
  - [results/sensor_consensus_counts.csv](results/sensor_consensus_counts.csv)

### 5) Build the PDF report (optional)

From the report directory:

```bash
cd report
latexmk -pdf report.tex
```

This generates [report/report.pdf](report/report.pdf) if a LaTeX distribution is installed.

## Reproducibility Notes
Source files used as truth:
- [results/sensor_methods_results.csv](results/sensor_methods_results.csv)
- [results/sensor_pairwise_jaccard.csv](results/sensor_pairwise_jaccard.csv)
- [results/sensor_consensus_counts.csv](results/sensor_consensus_counts.csv)

Figures used:
- [images/synthetic_ground_truth.png](images/synthetic_ground_truth.png)
- [images/synthetic_iqr.png](images/synthetic_iqr.png)
- [images/synthetic_k_means_batch.png](images/synthetic_k_means_batch.png)
- [images/synthetic_isolation_forest.png](images/synthetic_isolation_forest.png)
- [images/synthetic_k_means_streaming.png](images/synthetic_k_means_streaming.png)
- [images/synthetic_hst_streaming.png](images/synthetic_hst_streaming.png)
