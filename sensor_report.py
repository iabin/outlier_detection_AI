from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from practice2 import (
	hst_filter_streaming,
	iqr_filter_batch,
	isolation_forest_filter_batch,
	kmeans_filter_batch,
	kmeans_filter_streaming,
	load_full_dataset,
)


def main() -> None:
	start_total = time.perf_counter()
	output_dir = Path("results")
	output_dir.mkdir(parents=True, exist_ok=True)

	df = load_full_dataset("data/sensor.csv")
	n_rows, n_cols = df.shape
	num_cols = df.select_dtypes(include="number").shape[1]

	print("=== DATASET SUMMARY ===")
	print(f"rows={n_rows}")
	print(f"columns={n_cols}")
	print(f"numeric_columns={num_cols}")
	print(f"total_missing_values={int(df.isna().sum().sum())}")

	results: dict[str, dict[str, float | int]] = {}
	masks: dict[str, pd.Series] = {}

	start = time.perf_counter()
	_, iqr_mask = iqr_filter_batch(df)
	results["IQR_batch"] = {
		"count": int(iqr_mask.sum()),
		"pct": float(iqr_mask.mean() * 100),
		"seconds": time.perf_counter() - start,
	}
	masks["IQR_batch"] = iqr_mask

	start = time.perf_counter()
	_, km_mask, _, km_dist = kmeans_filter_batch(df)
	results["KMeans_batch"] = {
		"count": int(km_mask.sum()),
		"pct": float(km_mask.mean() * 100),
		"seconds": time.perf_counter() - start,
		"distance_mean": float(km_dist.mean()),
		"distance_std": float(km_dist.std()),
		"distance_q95": float(km_dist.quantile(0.95)),
		"distance_q99": float(km_dist.quantile(0.99)),
	}
	masks["KMeans_batch"] = km_mask

	start = time.perf_counter()
	_, if_mask, if_score = isolation_forest_filter_batch(df)
	results["IsolationForest_batch"] = {
		"count": int(if_mask.sum()),
		"pct": float(if_mask.mean() * 100),
		"seconds": time.perf_counter() - start,
		"score_mean": float(if_score.mean()),
		"score_std": float(if_score.std()),
		"score_q95": float(if_score.quantile(0.95)),
		"score_q99": float(if_score.quantile(0.99)),
	}
	masks["IsolationForest_batch"] = if_mask

	start = time.perf_counter()
	_, kms_mask, _, kms_dist = kmeans_filter_streaming(df)
	results["KMeans_stream"] = {
		"count": int(kms_mask.sum()),
		"pct": float(kms_mask.mean() * 100),
		"seconds": time.perf_counter() - start,
		"distance_mean": float(kms_dist.mean()),
		"distance_std": float(kms_dist.std()),
		"distance_q95": float(kms_dist.quantile(0.95)),
		"distance_q99": float(kms_dist.quantile(0.99)),
	}
	masks["KMeans_stream"] = kms_mask

	start = time.perf_counter()
	_, hst_mask, hst_score = hst_filter_streaming(df)
	results["HST_stream"] = {
		"count": int(hst_mask.sum()),
		"pct": float(hst_mask.mean() * 100),
		"seconds": time.perf_counter() - start,
		"score_mean": float(hst_score.mean()),
		"score_std": float(hst_score.std()),
		"score_q95": float(hst_score.quantile(0.95)),
		"score_q99": float(hst_score.quantile(0.99)),
	}
	masks["HST_stream"] = hst_mask

	print("\n=== METHOD RESULTS ===")
	for name, info in results.items():
		print(f"{name}: outliers={info['count']} ({info['pct']:.4f}%), time={info['seconds']:.2f}s")
		for key, value in info.items():
			if key in {"count", "pct", "seconds"}:
				continue
			print(f"  {key}={value:.6f}")

	methods_df = pd.DataFrame.from_dict(results, orient="index").reset_index(names="method")
	methods_csv = output_dir / "sensor_methods_results.csv"
	methods_df.to_csv(methods_csv, index=False)

	names = list(masks.keys())
	print("\n=== PAIRWISE AGREEMENT (JACCARD) ===")
	pairwise_rows: list[dict[str, float | int | str]] = []
	for i in range(len(names)):
		for j in range(i + 1, len(names)):
			a, b = masks[names[i]], masks[names[j]]
			inter = int((a & b).sum())
			union = int((a | b).sum())
			jac = (inter / union) if union else 0.0
			print(f"{names[i]} vs {names[j]}: intersection={inter}, union={union}, jaccard={jac:.6f}")
			pairwise_rows.append(
				{
					"method_a": names[i],
					"method_b": names[j],
					"intersection": inter,
					"union": union,
					"jaccard": jac,
				}
			)

	pairwise_df = pd.DataFrame(pairwise_rows)
	pairwise_csv = output_dir / "sensor_pairwise_jaccard.csv"
	pairwise_df.to_csv(pairwise_csv, index=False)

	print("\n=== CONSENSUS COUNTS ===")
	mask_df = pd.DataFrame(masks)
	votes = mask_df.sum(axis=1)
	consensus_rows: list[dict[str, float | int]] = []
	for k in [1, 2, 3, 4, 5]:
		cnt = int((votes >= k).sum())
		pct = cnt / n_rows * 100
		print(f"rows flagged by >= {k} methods: {cnt} ({pct:.4f}%)")
		consensus_rows.append({"min_methods": k, "count": cnt, "pct": pct})

	consensus_df = pd.DataFrame(consensus_rows)
	consensus_csv = output_dir / "sensor_consensus_counts.csv"
	consensus_df.to_csv(consensus_csv, index=False)

	total_runtime = time.perf_counter() - start_total
	print(f"\nTOTAL_RUNTIME_SECONDS={total_runtime:.2f}")
	print("\n=== SAVED FILES ===")
	print(methods_csv)
	print(pairwise_csv)
	print(consensus_csv)


if __name__ == "__main__":
	main()