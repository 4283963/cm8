import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional


class InfraredDenoiser:
    def __init__(self, strength: float = 1.0):
        self.strength = strength

    def denoise_matrix(self, matrix: np.ndarray) -> Tuple[np.ndarray, Dict]:
        stats = {
            "original_shape": list(matrix.shape),
            "original_mean": float(np.mean(matrix)),
            "original_std": float(np.std(matrix)),
            "original_min": float(np.min(matrix)),
            "original_max": float(np.max(matrix)),
        }

        if matrix.ndim != 2:
            raise ValueError("红外图像矩阵必须是二维数组")

        denoised = self._median_filter(matrix, kernel_size=3)
        stats["after_median_mean"] = float(np.mean(denoised))
        stats["after_median_std"] = float(np.std(denoised))

        denoised = self._gaussian_filter(denoised, sigma=self.strength)
        stats["after_gaussian_mean"] = float(np.mean(denoised))
        stats["after_gaussian_std"] = float(np.std(denoised))

        denoised = self._adaptive_threshold_denoise(denoised)
        stats["final_mean"] = float(np.mean(denoised))
        stats["final_std"] = float(np.std(denoised))
        stats["noise_reduction_ratio"] = float(
            1 - (np.std(denoised) / (np.std(matrix) + 1e-8))
        )

        return denoised, stats

    def _median_filter(self, matrix: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        if kernel_size % 2 == 0:
            kernel_size += 1

        pad = kernel_size // 2
        padded = np.pad(matrix, pad, mode="reflect")
        result = np.zeros_like(matrix, dtype=np.float64)
        rows, cols = matrix.shape

        for i in range(rows):
            for j in range(cols):
                window = padded[i : i + kernel_size, j : j + kernel_size]
                result[i, j] = np.median(window)

        return result

    def _gaussian_filter(self, matrix: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        kernel_size = int(6 * sigma) + 1
        if kernel_size % 2 == 0:
            kernel_size += 1

        pad = kernel_size // 2
        x = np.arange(kernel_size) - pad
        g = np.exp(-(x**2) / (2 * sigma**2))
        kernel_1d = g / g.sum()

        padded = np.pad(matrix, pad, mode="reflect")
        temp = np.zeros_like(padded, dtype=np.float64)
        rows, cols = padded.shape

        for i in range(rows):
            for j in range(pad, cols - pad):
                temp[i, j] = np.sum(padded[i, j - pad : j + pad + 1] * kernel_1d)

        result = np.zeros_like(matrix, dtype=np.float64)
        for j in range(cols - 2 * pad):
            for i in range(pad, rows - pad):
                result[i - pad, j] = np.sum(temp[i - pad : i + pad + 1, j + pad] * kernel_1d)

        return result

    def _adaptive_threshold_denoise(self, matrix: np.ndarray) -> np.ndarray:
        local_mean = self._local_mean(matrix, window_size=7)
        local_std = self._local_std(matrix, window_size=7, local_mean=local_mean)

        threshold = local_mean + self.strength * local_std
        mask = np.abs(matrix - local_mean) > self.strength * local_std

        result = matrix.copy()
        result[mask] = local_mean[mask]

        return result

    def _local_mean(self, matrix: np.ndarray, window_size: int = 7) -> np.ndarray:
        if window_size % 2 == 0:
            window_size += 1
        pad = window_size // 2
        padded = np.pad(matrix, pad, mode="reflect")
        rows, cols = matrix.shape
        result = np.zeros_like(matrix, dtype=np.float64)
        kernel = np.ones((window_size, window_size), dtype=np.float64) / (window_size**2)

        for i in range(rows):
            for j in range(cols):
                window = padded[i : i + window_size, j : j + window_size]
                result[i, j] = np.sum(window * kernel)

        return result

    def _local_std(self, matrix: np.ndarray, window_size: int = 7, local_mean: Optional[np.ndarray] = None) -> np.ndarray:
        if window_size % 2 == 0:
            window_size += 1
        pad = window_size // 2
        padded = np.pad(matrix, pad, mode="reflect")
        rows, cols = matrix.shape

        if local_mean is None:
            local_mean = self._local_mean(matrix, window_size)

        squared = matrix**2
        padded_sq = np.pad(squared, pad, mode="reflect")
        local_sq_mean = np.zeros_like(matrix, dtype=np.float64)
        kernel = np.ones((window_size, window_size), dtype=np.float64) / (window_size**2)

        for i in range(rows):
            for j in range(cols):
                window = padded_sq[i : i + window_size, j : j + window_size]
                local_sq_mean[i, j] = np.sum(window * kernel)

        variance = np.maximum(local_sq_mean - local_mean**2, 0)
        return np.sqrt(variance)

    def detect_hotspots(self, denoised_matrix: np.ndarray, hotspot_threshold: float = 0.8) -> pd.DataFrame:
        max_val = np.max(denoised_matrix)
        min_val = np.min(denoised_matrix)
        if max_val - min_val < 1e-8:
            return pd.DataFrame(columns=["row", "col", "intensity", "relative_temp"])

        normalized = (denoised_matrix - min_val) / (max_val - min_val)
        hotspot_mask = normalized >= hotspot_threshold

        rows, cols = np.where(hotspot_mask)
        data = {
            "row": rows,
            "col": cols,
            "intensity": denoised_matrix[rows, cols],
            "relative_temp": normalized[rows, cols],
        }

        return pd.DataFrame(data)


def denoise_infrared_files(file_matrices: list, strength: float = 1.0) -> Tuple[list, Dict]:
    denoiser = InfraredDenoiser(strength=strength)
    denoised_list = []
    all_stats = {
        "total_files": len(file_matrices),
        "files": [],
        "aggregated_noise_reduction": 0.0,
    }

    total_noise_reduction = 0.0
    for idx, matrix in enumerate(file_matrices):
        if isinstance(matrix, list):
            matrix = np.array(matrix, dtype=np.float64)
        denoised, stats = denoiser.denoise_matrix(matrix)
        denoised_list.append(denoised)
        stats["file_index"] = idx
        all_stats["files"].append(stats)
        total_noise_reduction += stats.get("noise_reduction_ratio", 0)

    if len(file_matrices) > 0:
        all_stats["aggregated_noise_reduction"] = total_noise_reduction / len(file_matrices)

    return denoised_list, all_stats
