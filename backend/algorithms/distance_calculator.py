import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


SAFETY_THRESHOLDS = {
    "110kV": {
        "threshold_vertical": 3.0,
        "threshold_horizontal": 4.0,
        "threshold_3d": 5.0,
        "description": "110kV线路安全距离",
    },
    "220kV": {
        "threshold_vertical": 4.0,
        "threshold_horizontal": 5.0,
        "threshold_3d": 6.0,
        "description": "220kV线路安全距离",
    },
    "330kV": {
        "threshold_vertical": 5.0,
        "threshold_horizontal": 6.0,
        "threshold_3d": 7.5,
        "description": "330kV线路安全距离",
    },
    "500kV": {
        "threshold_vertical": 7.0,
        "threshold_horizontal": 8.0,
        "threshold_3d": 10.0,
        "description": "500kV线路安全距离",
    },
    "750kV": {
        "threshold_vertical": 9.0,
        "threshold_horizontal": 10.0,
        "threshold_3d": 13.5,
        "description": "750kV线路安全距离",
    },
    "1000kV": {
        "threshold_vertical": 11.0,
        "threshold_horizontal": 12.0,
        "threshold_3d": 16.0,
        "description": "1000kV特高压线路安全距离",
    },
}


@dataclass
class DistanceResult:
    tree_cluster_id: int
    power_line_phase: str
    clearance_distance_3d: float
    clearance_distance_vertical: float
    clearance_distance_horizontal: float
    safety_threshold: float
    margin: float
    warning_level: str
    warning_type: str
    closest_line_point: np.ndarray
    closest_tree_point: np.ndarray
    suggestion: str


class ClearanceDistanceCalculator:
    def __init__(self, voltage_level: str = "220kV", custom_threshold: Optional[float] = None):
        thresholds = SAFETY_THRESHOLDS.get(
            voltage_level, SAFETY_THRESHOLDS["220kV"]
        )
        self.voltage_level = voltage_level
        self.threshold_vertical = thresholds["threshold_vertical"]
        self.threshold_horizontal = thresholds["threshold_horizontal"]
        self.threshold_3d = custom_threshold or thresholds["threshold_3d"]
        self.threshold_description = thresholds["description"]

    def compute_tree_line_distances(
        self,
        tree_clusters: List[Dict],
        power_line_clusters: List[Dict],
    ) -> List[DistanceResult]:
        results = []

        if not tree_clusters or not power_line_clusters:
            logger.warning("树木或高压线聚类为空，无法计算距离")
            return results

        for tree in tree_clusters:
            try:
                tree_points = tree.get("points", None)
                if tree_points is None or len(tree_points) == 0:
                    logger.debug(f"树木聚类 {tree.get('cluster_id')} 无点云，跳过")
                    continue

                for line in power_line_clusters:
                    try:
                        line_points = line.get("points", None)
                        if line_points is None or len(line_points) == 0:
                            logger.debug(f"线路 {line.get('phase')} 无点云，跳过")
                            continue

                        dist_3d, dist_vertical, dist_horizontal, closest_line_pt, closest_tree_pt = (
                            self._point_cloud_to_point_cloud_distance(tree_points, line_points)
                        )

                        if np.isnan(dist_3d) or np.isinf(dist_3d) or dist_3d < 0:
                            logger.warning(f"计算出无效距离: {dist_3d}，跳过该对")
                            continue

                        margin = dist_3d - self.threshold_3d
                        warning_level, warning_type, suggestion = self._classify_warning(
                            dist_3d, dist_vertical, dist_horizontal, tree, line
                        )

                        result = DistanceResult(
                            tree_cluster_id=tree["cluster_id"],
                            power_line_phase=line["phase"],
                            clearance_distance_3d=round(dist_3d, 3),
                            clearance_distance_vertical=round(dist_vertical, 3),
                            clearance_distance_horizontal=round(dist_horizontal, 3),
                            safety_threshold=self.threshold_3d,
                            margin=round(margin, 3),
                            warning_level=warning_level,
                            warning_type=warning_type,
                            closest_line_point=closest_line_pt,
                            closest_tree_point=closest_tree_pt,
                            suggestion=suggestion,
                        )
                        results.append(result)

                    except Exception as e:
                        logger.error(
                            f"计算距离时出错 (树#{tree.get('cluster_id')} vs {line.get('phase')}相): {e}"
                        )
                        continue

            except Exception as e:
                logger.error(f"处理树木聚类 {tree.get('cluster_id')} 时出错: {e}")
                continue

        results.sort(key=lambda r: r.clearance_distance_3d)
        return results

    def _point_cloud_to_point_cloud_distance(
        self, cloud_a: np.ndarray, cloud_b: np.ndarray
    ) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
        min_dist_3d = float("inf")
        min_dist_vertical = float("inf")
        min_dist_horizontal = float("inf")
        closest_a = cloud_a[0]
        closest_b = cloud_b[0]

        sample_size_a = min(len(cloud_a), 200)
        sample_size_b = min(len(cloud_b), 200)

        indices_a = np.random.choice(len(cloud_a), sample_size_a, replace=False) if len(cloud_a) > sample_size_a else np.arange(len(cloud_a))
        indices_b = np.random.choice(len(cloud_b), sample_size_b, replace=False) if len(cloud_b) > sample_size_b else np.arange(len(cloud_b))

        sampled_a = cloud_a[indices_a]
        sampled_b = cloud_b[indices_b]

        for i, pt_a in enumerate(sampled_a):
            diffs = sampled_b - pt_a
            dists_3d = np.sqrt(np.sum(diffs**2, axis=1))

            min_idx = np.argmin(dists_3d)
            if dists_3d[min_idx] < min_dist_3d:
                min_dist_3d = float(dists_3d[min_idx])
                closest_a = pt_a
                closest_b = sampled_b[min_idx]

                vertical_diff = abs(pt_a[2] - sampled_b[min_idx, 2])
                horizontal_diff = np.sqrt(
                    (pt_a[0] - sampled_b[min_idx, 0]) ** 2
                    + (pt_a[1] - sampled_b[min_idx, 1]) ** 2
                )
                min_dist_vertical = float(vertical_diff)
                min_dist_horizontal = float(horizontal_diff)

        return min_dist_3d, min_dist_vertical, min_dist_horizontal, closest_b, closest_a

    def _classify_warning(
        self,
        dist_3d: float,
        dist_vertical: float,
        dist_horizontal: float,
        tree: Dict,
        line: Dict,
    ) -> Tuple[str, str, str]:
        ratio = dist_3d / self.threshold_3d

        if ratio < 0.5 or dist_3d < 1.5:
            level = "severe"
            warning_type = "严重树线矛盾-立即修剪"
            suggestion = f"紧急!三维净空距离仅{dist_3d:.2f}m，低于安全阈值{self.threshold_3d}m的50%。建议立即修剪树木，必要时停运线路处理。"
        elif ratio < 0.75:
            level = "danger"
            warning_type = "树线距离严重不足"
            suggestion = f"危险!三维净空距离{dist_3d:.2f}m，低于安全阈值{self.threshold_3d}m。建议72小时内安排树木修剪。"
        elif ratio < 1.0:
            level = "caution"
            warning_type = "树线距离偏近-关注"
            suggestion = f"注意!三维净空距离{dist_3d:.2f}m，接近安全阈值{self.threshold_3d}m。建议列入月度巡检计划，大风天气重点监控。"
        else:
            level = "normal"
            warning_type = "正常-距离安全"
            suggestion = f"正常。三维净空距离{dist_3d:.2f}m，满足安全要求。"

        if dist_vertical < self.threshold_vertical * 0.7:
            warning_type = "垂直距离不足风险" + warning_type
        if dist_horizontal < self.threshold_horizontal * 0.7:
            warning_type = "水平距离不足风险/" + warning_type

        return level, warning_type, suggestion

    def generate_summary_report(
        self, results: List[DistanceResult]
    ) -> Dict:
        total = len(results)
        severe_count = sum(1 for r in results if r.warning_level == "severe")
        danger_count = sum(1 for r in results if r.warning_level == "danger")
        caution_count = sum(1 for r in results if r.warning_level == "caution")
        normal_count = sum(1 for r in results if r.warning_level == "normal")

        min_distance = min((r.clearance_distance_3d for r in results), default=0)
        avg_distance = np.mean([r.clearance_distance_3d for r in results]) if results else 0
        min_margin = min((r.margin for r in results), default=0)

        dangerous_trees = list(set(
            r.tree_cluster_id
            for r in results
            if r.warning_level in ["severe", "danger"]
        ))

        report = {
            "voltage_level": self.voltage_level,
            "safety_threshold_3d": self.threshold_3d,
            "safety_threshold_vertical": self.threshold_vertical,
            "safety_threshold_horizontal": self.threshold_horizontal,
            "total_comparisons": total,
            "severe_count": severe_count,
            "danger_count": danger_count,
            "caution_count": caution_count,
            "normal_count": normal_count,
            "overall_risk_level": self._overall_risk_level(severe_count, danger_count, caution_count),
            "min_clearance_distance": round(min_distance, 3),
            "avg_clearance_distance": round(float(avg_distance), 3),
            "min_margin": round(min_margin, 3),
            "dangerous_tree_count": len(dangerous_trees),
            "dangerous_tree_cluster_ids": dangerous_trees,
            "recommendations": self._generate_recommendations(severe_count, danger_count, caution_count),
        }
        return report

    def _overall_risk_level(
        self, severe: int, danger: int, caution: int
    ) -> str:
        if severe > 0:
            return "极高风险"
        elif danger > 3:
            return "高风险"
        elif danger > 0 or caution > 5:
            return "中风险"
        elif caution > 0:
            return "低风险"
        else:
            return "安全"

    def _generate_recommendations(
        self, severe: int, danger: int, caution: int
    ) -> List[str]:
        recs = []
        if severe > 0:
            recs.append(f"有{severe}处严重树线矛盾，应在24小时内启动应急修剪方案")
        if danger > 0:
            recs.append(f"有{danger}处危险距离段，建议一周内完成树木修剪工作")
        if caution > 0:
            recs.append(f"有{caution}处预警点，建议纳入季度维护计划")
        if severe + danger + caution == 0:
            recs.append("线路状态良好，建议按正常周期巡检")
        recs.append(f"参考标准：{self.voltage_level}线路三维安全距离不小于{self.threshold_3d}m")
        return recs


def get_available_safety_thresholds() -> List[Dict]:
    result = []
    for voltage, data in SAFETY_THRESHOLDS.items():
        result.append({
            "voltage_level": voltage,
            "threshold_vertical": data["threshold_vertical"],
            "threshold_horizontal": data["threshold_horizontal"],
            "threshold_3d": data["threshold_3d"],
            "description": data["description"],
        })
    return result
