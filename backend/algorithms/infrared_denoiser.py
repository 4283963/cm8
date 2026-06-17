import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
import warnings
import logging

logger = logging.getLogger(__name__)


class InfraredDenoiser:
    def __init__(self, strength: float = 1.0, log_epsilon: float = 1e-6):
        self.strength = strength
        self.log_epsilon = log_epsilon
        self._safety_epsilon = 1e-10

    def denoise_matrix(self, matrix: np.ndarray) -> Tuple[np.ndarray, Dict]:
        stats = {
            "original_shape": list(matrix.shape),
            "original_mean": float("nan"),
            "original_std": float("nan"),
            "original_min": float("nan"),
            "original_max": float("nan"),
            "has_invalid_values": False,
            "invalid_count": 0,
            "log_normalized": False,
            "oversaturated_pixels": 0,
            "zero_value_pixels": 0,
        }

        if matrix.ndim != 2:
            raise ValueError("红外图像矩阵必须是二维数组")

        matrix = self._sanitize_matrix(matrix, stats)

        if np.all(matrix == 0) or np.isnan(np.mean(matrix)):
            logger.warning("红外图像全为零或无效值，返回零矩阵并标记")
            stats["warning"] = "image_all_zero_or_invalid"
            stats["noise_reduction_ratio"] = 0.0
            stats["final_mean"] = 0.0
            stats["final_std"] = 0.0
            return np.zeros_like(matrix, dtype=np.float64), stats

        stats["original_mean"] = float(np.mean(matrix))
        stats["original_std"] = float(np.std(matrix))
        stats["original_min"] = float(np.min(matrix))
        stats["original_max"] = float(np.max(matrix))

        dynamic_range = stats["original_max"] - stats["original_min"]
        if dynamic_range > 100 or stats["original_max"] > 255:
            matrix = self._log_normalize(matrix, stats)

        denoised = self._median_filter(matrix, kernel_size=3)
        stats["after_median_mean"] = float(np.nanmean(denoised))
        stats["after_median_std"] = float(np.nanstd(denoised))

        denoised = self._gaussian_filter(denoised, sigma=self.strength)
        stats["after_gaussian_mean"] = float(np.nanmean(denoised))
        stats["after_gaussian_std"] = float(np.nanstd(denoised))

        denoised = self._adaptive_threshold_denoise(denoised)
        stats["final_mean"] = float(np.nanmean(denoised))
        stats["final_std"] = float(np.nanstd(denoised))

        original_std = stats["original_std"]
        final_std = stats["final_std"]
        if original_std > self._safety_epsilon:
            stats["noise_reduction_ratio"] = float(
                max(0.0, min(1.0, 1 - (final_std / original_std)))
            )
        else:
            stats["noise_reduction_ratio"] = 0.0

        return denoised, stats

    def _sanitize_matrix(self, matrix: np.ndarray, stats: Dict) -> np.ndarray:
        matrix = matrix.astype(np.float64).copy()

        invalid_mask = np.isnan(matrix) | np.isinf(matrix)
        invalid_count = int(np.sum(invalid_mask))
        if invalid_count > 0:
            stats["has_invalid_values"] = True
            stats["invalid_count"] = invalid_count
            logger.warning(f"发现 {invalid_count} 个无效像素值 (NaN/Inf)，已替换为邻近值")
            matrix[invalid_mask] = np.nanmedian(matrix[~invalid_mask]) if np.sum(~invalid_mask) > 0 else 0.0

        zero_count = int(np.sum(matrix == 0))
        stats["zero_value_pixels"] = zero_count

        min_positive = np.min(matrix[matrix > 0]) if np.sum(matrix > 0) > 0 else self.log_epsilon
        if zero_count > 0 and min_positive > 0:
            matrix[matrix == 0] = min(min_positive * 0.5, self.log_epsilon)
            stats["zero_pixels_replaced"] = zero_count
            logger.debug(f"替换了 {zero_count} 个零值像素为 {self.log_epsilon}")

        return matrix

    def _log_normalize(self, matrix: np.ndarray, stats: Dict) -> np.ndarray:
        try:
            min_val = np.min(matrix)
            max_val = np.max(matrix)

            if max_val - min_val < 1e-8:
                stats["log_normalized"] = False
                stats["log_normalize_skipped_reason"] = "dynamic_range_too_small"
                return matrix

            shifted = matrix - min_val + self.log_epsilon

            if np.any(shifted <= 0):
                shifted = np.maximum(shifted, self.log_epsilon)
                stats["log_clamped_pixels"] = int(np.sum(shifted <= self.log_epsilon))
                logger.debug(f"对数归一化前夹紧了 {stats['log_clamped_pixels']} 个像素")

            log_matrix = np.log(shifted)

            log_min = np.min(log_matrix)
            log_max = np.max(log_matrix)
            if log_max - log_min < 1e-10:
                stats["log_normalized"] = False
                stats["log_normalize_skipped_reason"] = "log_range_too_small"
                return matrix

            normalized = (log_matrix - log_min) / (log_max - log_min) * 255.0
            normalized = np.clip(normalized, 0, 255)

            stats["log_normalized"] = True
            stats["log_dynamic_range_original"] = float(max_val - min_val)
            stats["log_epsilon_used"] = self.log_epsilon

            logger.debug(f"对数归一化完成: 动态范围 {max_val - min_val:.1f} → 255.0")
            return normalized

        except Exception as e:
            logger.error(f"对数归一化失败，跳过并返回原始矩阵: {e}")
            stats["log_normalized"] = False
            stats["log_normalize_error"] = str(e)
            return matrix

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
        try:
            if denoised_matrix.size == 0:
                return pd.DataFrame(columns=["row", "col", "intensity", "relative_temp"])

            valid_mask = ~np.isnan(denoised_matrix) & ~np.isinf(denoised_matrix)
            if np.sum(valid_mask) == 0:
                return pd.DataFrame(columns=["row", "col", "intensity", "relative_temp"])

            max_val = float(np.max(denoised_matrix[valid_mask]))
            min_val = float(np.min(denoised_matrix[valid_mask]))

            if max_val - min_val < 1e-8:
                return pd.DataFrame(columns=["row", "col", "intensity", "relative_temp"])

            normalized = np.zeros_like(denoised_matrix, dtype=np.float64)
            normalized[valid_mask] = (denoised_matrix[valid_mask] - min_val) / (max_val - min_val)
            normalized[~valid_mask] = 0.0
            normalized = np.clip(normalized, 0.0, 1.0)

            hotspot_mask = normalized >= hotspot_threshold
            if not np.any(hotspot_mask):
                return pd.DataFrame(columns=["row", "col", "intensity", "relative_temp"])

            rows, cols = np.where(hotspot_mask)
            data = {
                "row": rows,
                "col": cols,
                "intensity": denoised_matrix[rows, cols],
                "relative_temp": normalized[rows, cols],
            }

            return pd.DataFrame(data)

        except Exception as e:
            logger.error(f"热点检测失败: {e}")
            return pd.DataFrame(columns=["row", "col", "intensity", "relative_temp"])


def denoise_infrared_files(file_matrices: list, strength: float = 1.0, fail_fast: bool = False) -> Tuple[list, Dict]:
    denoiser = InfraredDenoiser(strength=strength)
    denoised_list = []
    all_stats = {
        "total_files": len(file_matrices),
        "successful_files": 0,
        "failed_files": 0,
        "files": [],
        "errors": [],
        "aggregated_noise_reduction": 0.0,
        "partial_success": False,
    }

    total_noise_reduction = 0.0
    for idx, matrix in enumerate(file_matrices):
        try:
            if isinstance(matrix, list):
                matrix = np.array(matrix, dtype=np.float64)

            if matrix.size == 0:
                logger.warning(f"文件 {idx} 为空矩阵，跳过")
                all_stats["failed_files"] += 1
                all_stats["errors"].append({
                    "file_index": idx,
                    "error": "empty_matrix",
                })
                all_stats["files"].append({
                    "file_index": idx,
                    "status": "skipped",
                    "warning": "empty_matrix",
                })
                denoised_list.append(np.zeros((1, 1), dtype=np.float64))
                continue

            denoised, stats = denoiser.denoise_matrix(matrix)
            denoised_list.append(denoised)
            stats["file_index"] = idx
            stats["status"] = "success"
            all_stats["files"].append(stats)
            all_stats["successful_files"] += 1
            total_noise_reduction += stats.get("noise_reduction_ratio", 0)

        except Exception as e:
            logger.error(f"处理红外图像文件 {idx} 失败: {e}")
            if fail_fast:
                raise

            all_stats["failed_files"] += 1
            all_stats["errors"].append({
                "file_index": idx,
                "error_type": type(e).__name__,
                "error_message": str(e),
            })
            all_stats["files"].append({
                "file_index": idx,
                "status": "failed",
                "error": str(e),
            })
            denoised_list.append(np.zeros_like(matrix if isinstance(matrix, np.ndarray) else np.zeros((10, 10))))

    if all_stats["successful_files"] > 0 and all_stats["failed_files"] > 0:
        all_stats["partial_success"] = True

    if all_stats["successful_files"] > 0:
        all_stats["aggregated_noise_reduction"] = total_noise_reduction / all_stats["successful_files"]
    else:
        all_stats["aggregated_noise_reduction"] = 0.0
        all_stats["all_failed"] = True

    all_stats["success_rate"] = (
        all_stats["successful_files"] / all_stats["total_files"] * 100.0
        if all_stats["total_files"] > 0 else 0.0
    )

    return denoised_list, all_stats
