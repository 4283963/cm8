"""
树木生长预测算法模块
- Pandas 读取 SQLite 历史生长数据
- 多项式拟合（2次/3次）预测未来生长高度
- 估算年均生长速度
- 预测未来到达危险阈值的时间
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import hashlib

logger = logging.getLogger(__name__)


@dataclass
class GrowthPrediction:
    tree_global_id: str
    current_height: float
    predicted_height_3m: float
    predicted_height_6m: float
    predicted_height_12m: float
    avg_growth_rate: float
    monthly_growth_rate: float
    polynomial_degree: int
    r_squared: float
    history_count: int
    predictions: Dict[int, float]
    risk_months: Optional[int]
    is_future_dangerous: bool


class TreeGrowthPredictor:
    def __init__(self, polynomial_degree: int = 2, min_history_points: int = 2):
        self.polynomial_degree = polynomial_degree
        self.min_history_points = min_history_points

    @staticmethod
    def generate_tree_global_id(
        center_x: float,
        center_y: float,
        base_z: Optional[float] = None,
        line_name: str = "",
    ) -> str:
        base_z_str = f"{base_z:.1f}" if base_z is not None else "0.0"
        raw = f"{line_name}:{center_x:.1f}:{center_y:.1f}:{base_z_str}"
        return "TREE-" + hashlib.md5(raw.encode()).hexdigest()[:12].upper()

    def fit_polynomial(
        self,
        timestamps_months: np.ndarray,
        heights: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        n = len(timestamps_months)
        degree = min(self.polynomial_degree, max(1, n - 1))

        coeffs = np.polyfit(timestamps_months, heights, degree)
        poly = np.poly1d(coeffs)

        y_pred = poly(timestamps_months)
        ss_res = np.sum((heights - y_pred) ** 2)
        ss_tot = np.sum((heights - np.mean(heights)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        return coeffs, max(0.0, min(1.0, r_squared))

    def predict(
        self,
        history_records: List[Dict],
        future_months_list: List[int] = None,
    ) -> Optional[GrowthPrediction]:
        if future_months_list is None:
            future_months_list = [3, 6, 12]

        if not history_records or len(history_records) < self.min_history_points:
            logger.debug(f"历史数据不足，需要至少{self.min_history_points}个点，实际{len(history_records) if history_records else 0}")
            return self._fallback_prediction(history_records, future_months_list)

        try:
            df = pd.DataFrame(history_records)
            if "inspection_date" not in df.columns or "tree_height" not in df.columns:
                return self._fallback_prediction(history_records, future_months_list)

            df = df.dropna(subset=["inspection_date", "tree_height"])
            if len(df) < self.min_history_points:
                return self._fallback_prediction(history_records, future_months_list)

            df["inspection_date"] = pd.to_datetime(df["inspection_date"])
            df = df.sort_values("inspection_date").reset_index(drop=True)

            base_date = df["inspection_date"].iloc[0]
            df["months_since_start"] = (
                (df["inspection_date"].dt.year - base_date.year) * 12
                + (df["inspection_date"].dt.month - base_date.month)
                + (df["inspection_date"].dt.day - base_date.day) / 30.0
            ).astype(float)

            current_months = df["months_since_start"].max()
            current_height = float(df["tree_height"].iloc[-1])

            timestamps = df["months_since_start"].values.astype(float)
            heights = df["tree_height"].values.astype(float)

            coeffs, r_squared = self.fit_polynomial(timestamps, heights)
            poly = np.poly1d(coeffs)

            predictions = {}
            for fm in future_months_list:
                future_t = current_months + fm
                pred_height = float(poly(future_t))
                if pred_height < current_height:
                    pred_height = current_height + (pred_height - current_height) * 0.1
                predictions[fm] = round(pred_height, 3)

            if len(timestamps) >= 2:
                total_months = timestamps[-1] - timestamps[0]
                if total_months > 0:
                    avg_yearly_growth = (heights[-1] - heights[0]) / total_months * 12
                else:
                    avg_yearly_growth = 0.5
            else:
                avg_yearly_growth = 0.5

            avg_yearly_growth = max(0.05, min(avg_yearly_growth, 3.0))
            monthly_growth = avg_yearly_growth / 12.0

            for fm in future_months_list:
                if fm not in predictions:
                    predictions[fm] = round(current_height + monthly_growth * fm, 3)

            tree_global_id = history_records[0].get("tree_global_id", "UNKNOWN")

            return GrowthPrediction(
                tree_global_id=tree_global_id,
                current_height=round(current_height, 3),
                predicted_height_3m=predictions.get(3, round(current_height + monthly_growth * 3, 3)),
                predicted_height_6m=predictions.get(6, round(current_height + monthly_growth * 6, 3)),
                predicted_height_12m=predictions.get(12, round(current_height + monthly_growth * 12, 3)),
                avg_growth_rate=round(avg_yearly_growth, 4),
                monthly_growth_rate=round(monthly_growth, 4),
                polynomial_degree=min(self.polynomial_degree, max(1, len(timestamps) - 1)),
                r_squared=round(r_squared, 4),
                history_count=len(df),
                predictions=predictions,
                risk_months=None,
                is_future_dangerous=False,
            )

        except Exception as e:
            logger.error(f"生长预测失败: {e}")
            return self._fallback_prediction(history_records, future_months_list)

    def _fallback_prediction(
        self,
        history_records: List[Dict],
        future_months_list: List[int],
    ) -> Optional[GrowthPrediction]:
        if not history_records:
            return None

        current_height = float(history_records[-1].get("tree_height", 0))
        tree_global_id = history_records[-1].get("tree_global_id", "UNKNOWN")

        default_yearly = 0.5
        default_monthly = default_yearly / 12.0

        predictions = {}
        for fm in future_months_list:
            predictions[fm] = round(current_height + default_monthly * fm, 3)

        return GrowthPrediction(
            tree_global_id=tree_global_id,
            current_height=round(current_height, 3),
            predicted_height_3m=predictions.get(3, round(current_height + default_monthly * 3, 3)),
            predicted_height_6m=predictions.get(6, round(current_height + default_monthly * 6, 3)),
            predicted_height_12m=predictions.get(12, round(current_height + default_monthly * 12, 3)),
            avg_growth_rate=round(default_yearly, 4),
            monthly_growth_rate=round(default_monthly, 4),
            polynomial_degree=0,
            r_squared=0.0,
            history_count=len(history_records),
            predictions=predictions,
            risk_months=None,
            is_future_dangerous=False,
        )

    def estimate_risk_timeline(
        self,
        prediction: GrowthPrediction,
        current_clearance: float,
        safety_threshold: float,
        line_height: float,
        tree_base_height: float,
    ) -> Tuple[Optional[int], bool]:
        if current_clearance <= 0 or prediction is None:
            return None, False

        monthly_reduction = prediction.monthly_growth_rate
        if monthly_reduction <= 0:
            return None, False

        margin = current_clearance - safety_threshold

        if margin <= 0:
            return 0, True

        months_to_danger = margin / monthly_reduction

        if months_to_danger < 12:
            is_future_dangerous = True
        else:
            is_future_dangerous = False

        return max(0, int(round(months_to_danger))), is_future_dangerous

    def predict_tree_line_future_intersection(
        self,
        tree_center: np.ndarray,
        line_points: np.ndarray,
        current_top_z: float,
        current_clearance: float,
        prediction: GrowthPrediction,
        safety_threshold: float,
    ) -> Dict:
        if line_points is None or len(line_points) == 0:
            return {}

        try:
            tree_xy = np.array([tree_center[0], tree_center[1]])

            min_dist = float("inf")
            closest_line_pt = line_points[0]
            for pt in line_points:
                dist_xy = np.sqrt((pt[0] - tree_xy[0]) ** 2 + (pt[1] - tree_xy[1]) ** 2)
                if dist_xy < min_dist:
                    min_dist = dist_xy
                    closest_line_pt = pt

            line_z_at_closest = float(closest_line_pt[2])

            result = {}
            for months_ahead, pred_height in prediction.predictions.items():
                predicted_top_z = current_top_z + (pred_height - prediction.current_height)

                vertical_clearance = line_z_at_closest - predicted_top_z
                horizontal_clearance = min_dist
                predicted_clearance_3d = np.sqrt(
                    vertical_clearance ** 2 + horizontal_clearance ** 2
                )

                result[months_ahead] = {
                    "predicted_top_z": round(predicted_top_z, 3),
                    "predicted_tree_height": pred_height,
                    "predicted_clearance_3d": round(float(predicted_clearance_3d), 3),
                    "predicted_vertical_clearance": round(float(vertical_clearance), 3),
                    "horizontal_clearance": round(float(horizontal_clearance), 3),
                    "closest_line_point": [
                        round(float(closest_line_pt[0]), 3),
                        round(float(closest_line_pt[1]), 3),
                        round(float(closest_line_pt[2]), 3),
                    ],
                    "predicted_tree_top_point": [
                        round(float(tree_center[0]), 3),
                        round(float(tree_center[1]), 3),
                        round(predicted_top_z, 3),
                    ],
                    "below_safety_threshold": predicted_clearance_3d < safety_threshold,
                }

            return result

        except Exception as e:
            logger.error(f"未来交点预测失败: {e}")
            return {}


def match_trees_across_inspections(
    current_trees: List[Dict],
    historical_trees: List[Dict],
    position_threshold: float = 2.0,
) -> Dict[str, List[Dict]]:
    matches = {}

    for cur in current_trees:
        cur_id = cur.get("tree_global_id") or TreeGrowthPredictor.generate_tree_global_id(
            cur.get("center_x", 0),
            cur.get("center_y", 0),
            cur.get("base_z", 0),
        )

        candidates = [cur]

        for hist in historical_trees:
            hist_id = hist.get("tree_global_id")
            if hist_id and hist_id == cur_id:
                candidates.append(hist)
                continue

            dx = cur.get("center_x", 0) - hist.get("center_x", 0)
            dy = cur.get("center_y", 0) - hist.get("center_y", 0)
            dist = np.sqrt(dx * dx + dy * dy)

            height_diff = abs(cur.get("tree_height", 0) - hist.get("tree_height", 0))

            if dist < position_threshold and height_diff < 5.0:
                candidates.append(hist)

        if len(candidates) > 1:
            candidates.sort(key=lambda x: x.get("inspection_date", "") if x.get("inspection_date") else "")

        matches[cur_id] = candidates

    return matches
