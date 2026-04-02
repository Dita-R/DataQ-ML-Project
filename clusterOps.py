# File: clusterOps.py
# Commit: add dataset-level clustering anonymization methods for k-means and hierarchical clustering

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def validate_cluster_columns(df: pd.DataFrame, column_names: Sequence[str]) -> None:
    if not column_names:
        raise ValueError("At least one column must be selected for clustering.")

    missing_columns = [column_name for column_name in column_names if column_name not in df.columns]
    if missing_columns:
        raise ValueError(f"Columns not found in dataframe: {missing_columns}")

    non_numeric_columns = [
        column_name
        for column_name in column_names
        if not pd.api.types.is_numeric_dtype(df[column_name])
    ]
    if non_numeric_columns:
        raise ValueError(f"Clustering columns must be numeric: {non_numeric_columns}")


def get_allowed_cluster_methods() -> List[str]:
    return ["KMeans", "Hierarchical"]


def get_default_cluster_config(method: str) -> Dict[str, Any]:
    if method == "KMeans":
        return {
            "cluster_count": 2,
            "max_iterations": 100,
            "random_seed": 42,
            "replace_mode": "centroid",
        }

    if method == "Hierarchical":
        return {
            "cluster_count": 2,
            "linkage": "average",
            "replace_mode": "centroid",
        }

    raise ValueError(f"Unsupported cluster method '{method}'.")


def build_numeric_matrix(
    df: pd.DataFrame,
    column_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    validate_cluster_columns(df, column_names)

    working_df = df.loc[:, list(column_names)].copy()
    valid_mask = ~working_df.isna().any(axis=1)
    valid_index = working_df.index[valid_mask].to_numpy()

    if len(valid_index) == 0:
        raise ValueError("No complete rows available for clustering after removing rows with missing values.")

    matrix = working_df.loc[valid_index].to_numpy(dtype=float)

    return matrix, valid_index


def compute_euclidean_distances(
    matrix: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    if matrix.ndim != 2 or centroids.ndim != 2:
        raise ValueError("matrix and centroids must both be 2D arrays.")

    diff = matrix[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=2))

    return distances


def initialize_kmeans_centroids(
    matrix: np.ndarray,
    cluster_count: int,
    random_seed: int,
) -> np.ndarray:
    row_count = matrix.shape[0]

    if cluster_count <= 0:
        raise ValueError("cluster_count must be greater than 0.")

    if cluster_count > row_count:
        raise ValueError("cluster_count cannot exceed the number of available rows.")

    generator = np.random.default_rng(random_seed)
    selected_indices = generator.choice(row_count, size=cluster_count, replace=False)

    return matrix[selected_indices].copy()


def assign_kmeans_clusters(
    matrix: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    distances = compute_euclidean_distances(matrix, centroids)
    return np.argmin(distances, axis=1)


def recompute_kmeans_centroids(
    matrix: np.ndarray,
    labels: np.ndarray,
    cluster_count: int,
    previous_centroids: np.ndarray,
) -> np.ndarray:
    feature_count = matrix.shape[1]
    updated_centroids = np.zeros((cluster_count, feature_count), dtype=float)

    for cluster_id in range(cluster_count):
        cluster_points = matrix[labels == cluster_id]

        if len(cluster_points) == 0:
            updated_centroids[cluster_id] = previous_centroids[cluster_id]
            continue

        updated_centroids[cluster_id] = cluster_points.mean(axis=0)

    return updated_centroids


def kmeans_cluster(
    df: pd.DataFrame,
    column_names: Sequence[str],
    *,
    cluster_count: int = 2,
    max_iterations: int = 100,
    random_seed: int = 42,
) -> Dict[str, Any]:
    matrix, valid_index = build_numeric_matrix(df, column_names)

    centroids = initialize_kmeans_centroids(
        matrix=matrix,
        cluster_count=cluster_count,
        random_seed=random_seed,
    )

    labels = np.zeros(matrix.shape[0], dtype=int)

    for _ in range(max_iterations):
        next_labels = assign_kmeans_clusters(matrix, centroids)
        next_centroids = recompute_kmeans_centroids(
            matrix=matrix,
            labels=next_labels,
            cluster_count=cluster_count,
            previous_centroids=centroids,
        )

        if np.array_equal(next_labels, labels) and np.allclose(next_centroids, centroids):
            labels = next_labels
            centroids = next_centroids
            break

        labels = next_labels
        centroids = next_centroids

    return {
        "method": "KMeans",
        "column_names": list(column_names),
        "valid_index": valid_index,
        "labels": labels,
        "representatives": centroids,
    }


def compute_cluster_distance(
    matrix: np.ndarray,
    cluster_a: List[int],
    cluster_b: List[int],
    linkage: str,
) -> float:
    points_a = matrix[np.array(cluster_a)]
    points_b = matrix[np.array(cluster_b)]

    pairwise_distances = np.sqrt(
        np.sum((points_a[:, np.newaxis, :] - points_b[np.newaxis, :, :]) ** 2, axis=2)
    )

    if linkage == "single":
        return float(np.min(pairwise_distances))

    if linkage == "complete":
        return float(np.max(pairwise_distances))

    if linkage == "average":
        return float(np.mean(pairwise_distances))

    raise ValueError(f"Unsupported linkage '{linkage}'.")


def hierarchical_cluster(
    df: pd.DataFrame,
    column_names: Sequence[str],
    *,
    cluster_count: int = 2,
    linkage: str = "average",
) -> Dict[str, Any]:
    matrix, valid_index = build_numeric_matrix(df, column_names)

    if cluster_count <= 0:
        raise ValueError("cluster_count must be greater than 0.")

    if cluster_count > matrix.shape[0]:
        raise ValueError("cluster_count cannot exceed the number of available rows.")

    clusters: List[List[int]] = [[row_index] for row_index in range(matrix.shape[0])]

    while len(clusters) > cluster_count:
        best_pair: Optional[Tuple[int, int]] = None
        best_distance: Optional[float] = None

        for left_index in range(len(clusters)):
            for right_index in range(left_index + 1, len(clusters)):
                current_distance = compute_cluster_distance(
                    matrix=matrix,
                    cluster_a=clusters[left_index],
                    cluster_b=clusters[right_index],
                    linkage=linkage,
                )

                if best_distance is None or current_distance < best_distance:
                    best_distance = current_distance
                    best_pair = (left_index, right_index)

        if best_pair is None:
            raise ValueError("Unable to merge clusters.")

        left_index, right_index = best_pair
        merged_cluster = clusters[left_index] + clusters[right_index]

        next_clusters: List[List[int]] = []
        for cluster_index, cluster in enumerate(clusters):
            if cluster_index in best_pair:
                continue
            next_clusters.append(cluster)

        next_clusters.append(merged_cluster)
        clusters = next_clusters

    labels = np.zeros(matrix.shape[0], dtype=int)
    representatives: List[np.ndarray] = []

    for cluster_id, cluster_rows in enumerate(clusters):
        labels[np.array(cluster_rows)] = cluster_id
        cluster_matrix = matrix[np.array(cluster_rows)]
        representatives.append(cluster_matrix.mean(axis=0))

    representatives_array = np.vstack(representatives)

    return {
        "method": "Hierarchical",
        "column_names": list(column_names),
        "valid_index": valid_index,
        "labels": labels,
        "representatives": representatives_array,
    }


def replace_with_cluster_representatives(
    df: pd.DataFrame,
    cluster_result: Dict[str, Any],
    *,
    replace_mode: str = "centroid",
) -> pd.DataFrame:
    if replace_mode != "centroid":
        raise ValueError(f"Unsupported replace_mode '{replace_mode}'.")

    output_df = df.copy()
    column_names = cluster_result["column_names"]
    valid_index = cluster_result["valid_index"]
    labels = cluster_result["labels"]
    representatives = cluster_result["representatives"]

    for row_position, row_index in enumerate(valid_index):
        cluster_id = int(labels[row_position])
        representative = representatives[cluster_id]

        for column_position, column_name in enumerate(column_names):
            output_df.at[row_index, column_name] = representative[column_position]

    return output_df


def apply_cluster_anonymization(
    df: pd.DataFrame,
    column_names: Sequence[str],
    *,
    method: str = "KMeans",
    cluster_count: int = 2,
    max_iterations: int = 100,
    random_seed: int = 42,
    linkage: str = "average",
    replace_mode: str = "centroid",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if method == "KMeans":
        cluster_result = kmeans_cluster(
            df=df,
            column_names=column_names,
            cluster_count=cluster_count,
            max_iterations=max_iterations,
            random_seed=random_seed,
        )
    elif method == "Hierarchical":
        cluster_result = hierarchical_cluster(
            df=df,
            column_names=column_names,
            cluster_count=cluster_count,
            linkage=linkage,
        )
    else:
        raise ValueError(f"Unsupported cluster method '{method}'.")

    anonymized_df = replace_with_cluster_representatives(
        df=df,
        cluster_result=cluster_result,
        replace_mode=replace_mode,
    )

    return anonymized_df, cluster_result