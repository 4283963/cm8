import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from collections import deque


class PointCloudFilter:
    def __init__(
        self,
        min_tree_height: float = 2.0,
        max_weed_height: float = 1.5,
        bird_filter_radius: float = 0.5,
        min_bird_cluster: int = 3,
    ):
        self.min_tree_height = min_tree_height
        self.max_weed_height = max_weed_height
        self.bird_filter_radius = bird_filter_radius
        self.min_bird_cluster = min_bird_cluster

    def filter_point_cloud(self, points: np.ndarray) -> Tuple[np.ndarray, Dict]:
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("点云数据必须是Nx3或更多列的数组")

        stats = {
            "total_points": len(points),
            "removed_outliers": 0,
            "removed_ground": 0,
            "removed_weeds": 0,
            "removed_birds": 0,
            "removed_noise": 0,
            "kept_points": 0,
            "ground_points": 0,
            "power_line_points": 0,
            "tree_points": 0,
        }

        df = pd.DataFrame(points[:, :3], columns=["x", "y", "z"])
        if points.shape[1] > 3:
            for col_idx in range(3, points.shape[1]):
                df[f"attr_{col_idx}"] = points[:, col_idx]

        if points.shape[1] > 4:
            df["classification"] = points[:, 4].astype(int) if "classification" not in df.columns else df["classification"]
        else:
            df["classification"] = 0

        df, removed = self._remove_statistical_outliers(df)
        stats["removed_outliers"] = removed

        ground_df, df = self._classify_ground(df)
        stats["ground_points"] = len(ground_df)

        power_line_df, df = self._extract_power_lines(df)
        stats["power_line_points"] = len(power_line_df)

        tree_candidates, removed_weed = self._filter_weeds(df)
        stats["removed_weeds"] = removed_weed

        tree_df, removed_bird = self._filter_birds_and_small_clusters(tree_candidates)
        stats["removed_birds"] = removed_bird

        kept = len(power_line_df) + len(tree_df) + len(ground_df)
        stats["kept_points"] = kept
        stats["tree_points"] = len(tree_df)
        stats["removed_noise"] = stats["total_points"] - kept

        result_df = pd.concat([
            power_line_df.assign(classification=11),
            ground_df.assign(classification=2),
            tree_df.assign(classification=5),
        ], ignore_index=True)

        return result_df[["x", "y", "z", "classification"]].values, stats

    def _remove_statistical_outliers(self, df: pd.DataFrame, k: int = 20, std_ratio: float = 2.0) -> Tuple[pd.DataFrame, int]:
        original_len = len(df)
        if original_len < k:
            return df, 0

        coords = df[["x", "y", "z"]].values
        sample_indices = np.random.choice(original_len, min(original_len, 1000), replace=False)
        sampled = coords[sample_indices]

        distances = np.zeros(original_len)
        for i in range(original_len):
            dists = np.sqrt(np.sum((sampled - coords[i]) ** 2, axis=1))
            distances[i] = np.mean(np.sort(dists)[: min(k, len(dists))])

        mean_dist = np.mean(distances)
        std_dist = np.std(distances)
        threshold = mean_dist + std_ratio * std_dist

        mask = distances <= threshold
        filtered_df = df[mask].reset_index(drop=True)
        removed = original_len - len(filtered_df)

        return filtered_df, removed

    def _classify_ground(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        z_values = df["z"].values
        if len(z_values) == 0:
            return df.iloc[0:0], df

        z_min = np.min(z_values)
        z_max = np.max(z_values)
        z_range = z_max - z_min

        if z_range < 0.5:
            return df.iloc[0:0], df

        hist, bins = np.histogram(z_values, bins=50)
        peak_idx = np.argmax(hist)
        ground_z_center = (bins[peak_idx] + bins[peak_idx + 1]) / 2
        ground_threshold = ground_z_center + 0.3

        ground_mask = df["z"] <= ground_threshold
        ground_df = df[ground_mask].reset_index(drop=True)
        non_ground_df = df[~ground_mask].reset_index(drop=True)

        return ground_df, non_ground_df

    def _extract_power_lines(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if len(df) < 10:
            return df.iloc[0:0], df

        coords = df[["x", "y", "z"]].values
        z_values = coords[:, 2]
        z_high = np.percentile(z_values, 70)

        high_mask = z_values >= z_high
        high_indices = np.where(high_mask)[0]
        high_points = df.iloc[high_indices].copy()

        if len(high_points) < 3:
            return df.iloc[0:0], df

        high_coords = high_points[["x", "y", "z"]].values
        is_power_line_sub = np.zeros(len(high_points), dtype=bool)

        for i in range(len(high_points)):
            if is_power_line_sub[i]:
                continue
            point = high_coords[i]
            dists = np.sqrt(np.sum((high_coords - point) ** 2, axis=1))
            neighborhood = dists <= 2.0
            count = np.sum(neighborhood)

            if count >= 5:
                neighbor_coords = high_coords[neighborhood]
                if len(neighbor_coords) >= 3:
                    linearness = self._compute_linearness(neighbor_coords)
                    if linearness > 0.85:
                        is_power_line_sub[neighborhood] = True

        full_is_power_line = np.zeros(len(df), dtype=bool)
        for idx_in_high, is_pl in enumerate(is_power_line_sub):
            if is_pl:
                full_is_power_line[high_indices[idx_in_high]] = True

        power_line_df = df[full_is_power_line].reset_index(drop=True)
        remaining_df = df[~full_is_power_line].reset_index(drop=True)

        return power_line_df, remaining_df

    def _compute_linearness(self, points: np.ndarray) -> float:
        if len(points) < 3:
            return 0.0

        centered = points - np.mean(points, axis=0)
        cov = centered.T @ centered / len(points)

        try:
            eigenvalues = np.linalg.eigvalsh(cov)
            eigenvalues = np.sort(eigenvalues)[::-1]

            if eigenvalues[0] < 1e-10:
                return 0.0

            linearity = (eigenvalues[0] - eigenvalues[1]) / (eigenvalues[0] + 1e-10)
            return float(np.clip(linearity, 0, 1))
        except Exception:
            return 0.0

    def _filter_weeds(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        original_len = len(df)

        height_from_ground = df["z"].values
        if len(height_from_ground) == 0:
            return df, 0

        z_ground = np.min(height_from_ground) if np.min(height_from_ground) < 1 else 0
        relative_height = height_from_ground - z_ground

        tree_mask = relative_height >= self.min_tree_height
        tree_candidates = df[tree_mask].reset_index(drop=True)
        removed = original_len - len(tree_candidates)

        return tree_candidates, removed

    def _filter_birds_and_small_clusters(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        original_len = len(df)
        if original_len < 3:
            return df, 0

        coords = df[["x", "y", "z"]].values
        visited = np.zeros(len(df), dtype=bool)
        is_bird = np.zeros(len(df), dtype=bool)

        for i in range(len(df)):
            if visited[i]:
                continue

            visited[i] = True
            cluster_indices = [i]
            queue = deque([i])

            while queue:
                current = queue.popleft()
                dists = np.sqrt(np.sum((coords - coords[current]) ** 2, axis=1))
                neighbors = np.where((dists <= self.bird_filter_radius) & (~visited))[0]

                for n in neighbors:
                    visited[n] = True
                    cluster_indices.append(n)
                    queue.append(n)

            cluster_size = len(cluster_indices)
            if cluster_size <= self.min_bird_cluster:
                centroid_z = np.mean(coords[cluster_indices, 2])
                z_ground = np.min(coords[:, 2])
                height = centroid_z - z_ground

                if height > self.min_tree_height * 0.5 or cluster_size <= 2:
                    is_bird[cluster_indices] = True

        kept_df = df[~is_bird].reset_index(drop=True)
        removed = original_len - len(kept_df)

        return kept_df, removed


def cluster_tree_points(points: np.ndarray, eps: float = 1.5, min_samples: int = 10) -> Tuple[np.ndarray, List[Dict]]:
    if len(points) == 0:
        return points, []

    coords = points[:, :3]
    n = len(coords)
    cluster_labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue

        dists = np.sqrt(np.sum((coords - coords[i]) ** 2, axis=1))
        neighborhood = np.where(dists <= eps)[0]

        if len(neighborhood) < min_samples:
            continue

        cluster_labels[neighborhood] = cluster_id
        visited[neighborhood] = True
        queue = deque(neighborhood.tolist())

        while queue:
            current = queue.popleft()
            current_dists = np.sqrt(np.sum((coords - coords[current]) ** 2, axis=1))
            current_neighbors = np.where((current_dists <= eps) & (~visited))[0]

            if len(current_neighbors) > 0:
                cluster_labels[current_neighbors] = cluster_id
                visited[current_neighbors] = True
                queue.extend(current_neighbors.tolist())

        cluster_id += 1

    clusters_info = []
    for cid in range(cluster_id):
        mask = cluster_labels == cid
        if np.sum(mask) == 0:
            continue

        cluster_coords = coords[mask]
        info = {
            "cluster_id": cid,
            "point_count": int(np.sum(mask)),
            "center_x": float(np.mean(cluster_coords[:, 0])),
            "center_y": float(np.mean(cluster_coords[:, 1])),
            "top_z": float(np.max(cluster_coords[:, 2])),
            "base_z": float(np.min(cluster_coords[:, 2])),
            "tree_height": float(np.max(cluster_coords[:, 2]) - np.min(cluster_coords[:, 2])),
            "crown_radius": float(np.max(np.std(cluster_coords[:, :2], axis=0))),
            "points": cluster_coords,
        }
        clusters_info.append(info)

    return cluster_labels, clusters_info


def cluster_power_line_points(points: np.ndarray, eps: float = 3.0, min_samples: int = 5) -> List[Dict]:
    if len(points) == 0:
        return []

    coords = points[:, :3]
    n = len(coords)
    cluster_labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue

        dists = np.sqrt(np.sum((coords - coords[i]) ** 2, axis=1))
        neighborhood = np.where(dists <= eps)[0]

        if len(neighborhood) < min_samples:
            continue

        cluster_labels[neighborhood] = cluster_id
        visited[neighborhood] = True
        queue = deque(neighborhood.tolist())

        while queue:
            current = queue.popleft()
            current_dists = np.sqrt(np.sum((coords - coords[current]) ** 2, axis=1))
            current_neighbors = np.where((current_dists <= eps) & (~visited))[0]

            if len(current_neighbors) > 0:
                cluster_labels[current_neighbors] = cluster_id
                visited[current_neighbors] = True
                queue.extend(current_neighbors.tolist())

        cluster_id += 1

    line_clusters = []
    phases = ["A", "B", "C", "D", "E"]
    for cid in range(cluster_id):
        mask = cluster_labels == cid
        if np.sum(mask) == 0:
            continue

        cluster_coords = coords[mask]
        sorted_idx = np.lexsort((cluster_coords[:, 1], cluster_coords[:, 0]))
        sorted_coords = cluster_coords[sorted_idx]

        info = {
            "cluster_id": cid,
            "phase": phases[cid] if cid < len(phases) else f"Line{cid}",
            "point_count": int(np.sum(mask)),
            "min_height": float(np.min(cluster_coords[:, 2])),
            "max_height": float(np.max(cluster_coords[:, 2])),
            "avg_height": float(np.mean(cluster_coords[:, 2])),
            "points": sorted_coords,
        }
        line_clusters.append(info)

    line_clusters.sort(key=lambda x: x["avg_height"], reverse=True)
    for idx, lc in enumerate(line_clusters):
        lc["phase"] = phases[idx] if idx < len(phases) else f"Line{idx}"

    return line_clusters
