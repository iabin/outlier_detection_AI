from __future__ import annotations

from pathlib import Path
import math
from typing import Iterator

import matplotlib.pyplot as plt
import pandas as pd
from river import anomaly, cluster, stats, stream
from sklearn.ensemble import IsolationForest


def load_full_dataset(csv_path: str | Path = "data/sensor.csv") -> pd.DataFrame:
	"""Load the entire sensor CSV as a pandas DataFrame (batch mode)."""
	path = Path(csv_path)
	if not path.exists():
		raise FileNotFoundError(f"CSV file not found: {path}")

	return pd.read_csv(path)


def load_synthetic_2d_dataset(
	file_path: str | Path = "data/synthetic_2d.csv",
) -> tuple[pd.DataFrame, pd.Series]:
	"""Load synthetic 2D data from disk."""
	path = Path(file_path)
	if not path.exists():
		raise FileNotFoundError(f"Synthetic CSV file not found: {path}")

	stored_df = pd.read_csv(path)
	if not {"x1", "x2", "true_outlier"}.issubset(stored_df.columns):
		raise ValueError("Synthetic dataset file is missing required columns: x1, x2, true_outlier")

	df = stored_df[["x1", "x2"]].copy()
	mask = stored_df["true_outlier"].astype(bool)
	return df, mask


def plot_outlier_comparison_2d(
	df: pd.DataFrame,
	outlier_masks: dict[str, pd.Series],
	output_dir: str | Path = "images",
) -> list[Path]:
	"""Plot x1/x2 data and save one image per detection method."""
	dir_path = Path(output_dir)
	dir_path.mkdir(parents=True, exist_ok=True)

	saved_paths: list[Path] = []
	for method_name, mask in outlier_masks.items():
		safe_name = method_name.lower().replace(" ", "_").replace("-", "_")
		plot_path = dir_path / f"synthetic_{safe_name}.png"

		fig, axis = plt.subplots(1, 1, figsize=(7, 6))
		axis.scatter(df["x1"], df["x2"], s=14, alpha=0.35, color="lightgray", label="all points")
		axis.scatter(
			df.loc[mask, "x1"],
			df.loc[mask, "x2"],
			s=28,
			alpha=0.95,
			color="crimson",
			label="detected outliers",
		)
		axis.set_title(f"{method_name} (n={int(mask.sum())})")
		axis.set_xlabel("x1")
		axis.set_ylabel("x2")
		axis.legend(loc="best")
		fig.tight_layout()
		fig.savefig(plot_path, dpi=160)
		plt.close(fig)

		saved_paths.append(plot_path)

	return saved_paths


def stream_dataset(
	df: pd.DataFrame,
) -> Iterator[tuple[dict[str, object], None]]:
	"""Yield rows one by one using River's streaming interface (online mode)."""
	# river.stream.iter_pandas creates an iterator compatible with online learning APIs.
	return stream.iter_pandas(df)


def iqr_filter_batch(
	df: pd.DataFrame,
	k: float = 1.5,
) -> tuple[pd.DataFrame, pd.Series]:
	"""Filter outliers with IQR in batch mode using River quantile estimators.

	Returns a tuple with:
	- filtered dataframe (rows without outliers),
	- boolean mask where True means the row is an outlier.
	"""
	numeric_columns = df.select_dtypes(include="number").columns
	if len(numeric_columns) == 0:
		raise ValueError("No numeric columns found for IQR filtering.")

	bounds: dict[str, tuple[float, float]] = {}
	for col in numeric_columns:
		q1_estimator = stats.Quantile(0.25)
		q3_estimator = stats.Quantile(0.75)
		column_values = pd.to_numeric(df[col], errors="coerce").dropna()
		if column_values.empty:
			continue

		for value in column_values.astype(float):
			q1_estimator.update(value)
			q3_estimator.update(value)

		q1 = q1_estimator.get()
		q3 = q3_estimator.get()
		if q1 is None or q3 is None:
			q1 = float(column_values.quantile(0.25))
			q3 = float(column_values.quantile(0.75))

		iqr = q3 - q1
		lower_bound = q1 - k * iqr
		upper_bound = q3 + k * iqr
		bounds[col] = (lower_bound, upper_bound)

	outlier_mask = pd.Series(False, index=df.index)
	for col in bounds:
		lower_bound, upper_bound = bounds[col]
		outlier_mask = outlier_mask | (df[col] < lower_bound) | (df[col] > upper_bound)

	filtered_df = df.loc[~outlier_mask].copy()
	return filtered_df, outlier_mask


def kmeans_filter_batch(
	df: pd.DataFrame,
	n_clusters: int = 8,
	distance_quantile: float = 0.99,
	seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
	"""Filter outliers in batch mode using River K-Means and centroid distance.

	A row is flagged as outlier when its distance to assigned centroid is above
	the selected distance quantile.
	"""
	numeric_df = df.select_dtypes(include="number").apply(pd.to_numeric, errors="coerce")
	if numeric_df.shape[1] == 0:
		raise ValueError("No numeric columns found for K-Means filtering.")

	# Keep batch mode robust by filling NaNs before fitting K-Means.
	numeric_df = numeric_df.dropna(axis=1, how="all")
	if numeric_df.shape[1] == 0:
		raise ValueError("All numeric columns are empty after NaN cleaning.")
	numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True)).fillna(0.0)
	records = numeric_df.to_dict(orient="records")

	kmeans = cluster.KMeans(n_clusters=n_clusters, seed=seed)
	for row in records:
		kmeans.learn_one(row)

	cluster_ids: list[int] = []
	distances: list[float] = []
	for row in records:
		cluster_id = int(kmeans.predict_one(row))
		center = kmeans.centers[cluster_id]
		distance = math.sqrt(
			sum((float(value) - float(center.get(feature, 0.0))) ** 2 for feature, value in row.items())
		)
		cluster_ids.append(cluster_id)
		distances.append(distance)

	distance_series = pd.Series(distances, index=df.index, name="kmeans_distance")
	threshold = float(distance_series.quantile(distance_quantile))
	outlier_mask = distance_series > threshold
	filtered_df = df.loc[~outlier_mask].copy()

	cluster_series = pd.Series(cluster_ids, index=df.index, name="kmeans_cluster")
	return filtered_df, outlier_mask, cluster_series, distance_series


def kmeans_filter_streaming(
	df: pd.DataFrame,
	n_clusters: int = 8,
	distance_quantile: float = 0.99,
	warmup: int = 500,
	seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
	"""Detect outliers with incremental K-Means over a data stream.

	Each row is scored online using distance to its assigned centroid before the
	model learns that row. The distance threshold is an online quantile estimate.
	"""
	numeric_df = df.select_dtypes(include="number").apply(pd.to_numeric, errors="coerce")
	if numeric_df.shape[1] == 0:
		raise ValueError("No numeric columns found for streaming K-Means filtering.")

	numeric_df = numeric_df.dropna(axis=1, how="all")
	if numeric_df.shape[1] == 0:
		raise ValueError("All numeric columns are empty after NaN cleaning.")
	numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True)).fillna(0.0)

	kmeans = cluster.KMeans(n_clusters=n_clusters, seed=seed)
	distance_quantile_estimator = stats.Quantile(distance_quantile)

	outlier_mask = pd.Series(False, index=df.index, name="kmeans_stream_outlier")
	cluster_ids: list[int] = []
	distances: list[float] = []

	for step, ((x, _), row_index) in enumerate(zip(stream_dataset(numeric_df), numeric_df.index)):
		cluster_id = int(kmeans.predict_one(x))
		center = kmeans.centers[cluster_id]
		distance = math.sqrt(
			sum((float(value) - float(center.get(feature, 0.0))) ** 2 for feature, value in x.items())
		)

		threshold = distance_quantile_estimator.get()
		is_outlier = step >= warmup and threshold is not None and distance > threshold
		outlier_mask.loc[row_index] = is_outlier

		cluster_ids.append(cluster_id)
		distances.append(distance)

		distance_quantile_estimator.update(distance)
		kmeans.learn_one(x)

	filtered_df = df.loc[~outlier_mask].copy()
	cluster_series = pd.Series(cluster_ids, index=df.index, name="kmeans_stream_cluster")
	distance_series = pd.Series(distances, index=df.index, name="kmeans_stream_distance")
	return filtered_df, outlier_mask, cluster_series, distance_series


def hst_filter_streaming(
	df: pd.DataFrame,
	score_quantile: float = 0.99,
	warmup: int = 500,
	n_trees: int = 25,
	height: int = 8,
	window_size: int = 250,
	seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
	"""Detect outliers with River Half-Space Trees in streaming mode."""
	numeric_df = df.select_dtypes(include="number").apply(pd.to_numeric, errors="coerce")
	if numeric_df.shape[1] == 0:
		raise ValueError("No numeric columns found for HST streaming filtering.")

	numeric_df = numeric_df.dropna(axis=1, how="all")
	if numeric_df.shape[1] == 0:
		raise ValueError("All numeric columns are empty after NaN cleaning.")
	numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True)).fillna(0.0)

	limits: dict[str, tuple[float, float]] = {}
	for col in numeric_df.columns:
		col_min = float(numeric_df[col].min())
		col_max = float(numeric_df[col].max())
		if col_max <= col_min:
			col_max = col_min + 1e-9
		limits[col] = (col_min, col_max)

	hst = anomaly.HalfSpaceTrees(
		n_trees=n_trees,
		height=height,
		window_size=window_size,
		limits=limits,
		seed=seed,
	)
	score_quantile_estimator = stats.Quantile(score_quantile)

	outlier_mask = pd.Series(False, index=df.index, name="hst_stream_outlier")
	scores: list[float] = []

	for step, ((x, _), row_index) in enumerate(zip(stream_dataset(numeric_df), numeric_df.index)):
		score = float(hst.score_one(x))
		threshold = score_quantile_estimator.get()
		is_outlier = step >= warmup and threshold is not None and score > threshold
		outlier_mask.loc[row_index] = is_outlier

		scores.append(score)

		score_quantile_estimator.update(score)
		hst.learn_one(x)

	filtered_df = df.loc[~outlier_mask].copy()
	score_series = pd.Series(scores, index=df.index, name="hst_stream_score")
	return filtered_df, outlier_mask, score_series


def isolation_forest_filter_batch(
	df: pd.DataFrame,
	contamination: float = 0.01,
	n_estimators: int = 200,
	seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
	"""Filter outliers in batch mode using Isolation Forest.

	Returns filtered data, outlier mask and anomaly score series.
	"""
	numeric_df = df.select_dtypes(include="number").apply(pd.to_numeric, errors="coerce")
	if numeric_df.shape[1] == 0:
		raise ValueError("No numeric columns found for Isolation Forest filtering.")

	numeric_df = numeric_df.dropna(axis=1, how="all")
	if numeric_df.shape[1] == 0:
		raise ValueError("All numeric columns are empty after NaN cleaning.")
	numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True)).fillna(0.0)

	model = IsolationForest(
		n_estimators=n_estimators,
		contamination=contamination,
		random_state=seed,
		n_jobs=-1,
	)
	model.fit(numeric_df)

	# predict outputs 1 for inliers and -1 for outliers.
	predictions = model.predict(numeric_df)
	outlier_mask = pd.Series(predictions == -1, index=df.index, name="iforest_outlier")

	# decision_function: lower values mean more anomalous points.
	anomaly_scores = pd.Series(-model.decision_function(numeric_df), index=df.index, name="iforest_score")
	filtered_df = df.loc[~outlier_mask].copy()
	return filtered_df, outlier_mask, anomaly_scores


if __name__ == "__main__":
	synthetic_data, synthetic_true_outliers = load_synthetic_2d_dataset()
	print(f"Synthetic 2D dataset shape: {synthetic_data.shape}")
	print(f"Synthetic true outliers: {int(synthetic_true_outliers.sum())}")

	synth_iqr_filtered, synth_iqr_outliers = iqr_filter_batch(synthetic_data, k=2.0)
	_, synth_km_outliers, _, _ = kmeans_filter_batch(synthetic_data, n_clusters=2, distance_quantile=0.96)
	_, synth_if_outliers, _ = isolation_forest_filter_batch(synthetic_data, contamination=0.04, n_estimators=150)
	_, synth_stream_km_outliers, _, _ = kmeans_filter_streaming(
		synthetic_data,
		n_clusters=2,
		distance_quantile=0.96,
		warmup=100,
	)
	_, synth_hst_outliers, _ = hst_filter_streaming(
		synthetic_data,
		score_quantile=0.96,
		warmup=100,
		n_trees=20,
		height=8,
		window_size=100,
	)
	print(f"Synthetic IQR outliers detected: {int(synth_iqr_outliers.sum())}")
	print(f"Synthetic K-Means outliers detected: {int(synth_km_outliers.sum())}")
	print(f"Synthetic Isolation Forest outliers detected: {int(synth_if_outliers.sum())}")
	print(f"Synthetic Streaming K-Means outliers detected: {int(synth_stream_km_outliers.sum())}")
	print(f"Synthetic HST outliers detected: {int(synth_hst_outliers.sum())}")
	print(f"Synthetic IQR filtered dataset shape: {synth_iqr_filtered.shape}")

	synthetic_plot_paths = plot_outlier_comparison_2d(
		synthetic_data,
		{
			"Ground Truth": synthetic_true_outliers,
			"IQR": synth_iqr_outliers,
			"K-Means Batch": synth_km_outliers,
			"Isolation Forest": synth_if_outliers,
			"K-Means Streaming": synth_stream_km_outliers,
			"HST Streaming": synth_hst_outliers,
		},
	)
	print("Saved synthetic outlier plots to:")
	for plot_path in synthetic_plot_paths:
		print(f"- {plot_path}")
