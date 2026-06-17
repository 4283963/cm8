import sys
import os
import json
import traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.algorithms.infrared_denoiser import denoise_infrared_files
from backend.algorithms.point_cloud_filter import (
    PointCloudFilter,
    cluster_tree_points,
    cluster_power_line_points,
)
from backend.algorithms.distance_calculator import ClearanceDistanceCalculator
from backend.algorithms.mock_generator import MockInspectionDataGenerator

print("=== 算法模块测试 ===")

try:
    print("1. 生成模拟数据...")
    gen = MockInspectionDataGenerator(seed=42)
    mock = gen.generate_complete_dataset(num_trees=5, dangerous_tree_count=1)
    point_cloud_list = mock["raw_point_cloud"]
    infrared_matrix = mock["infrared_image_matrix"]
    print(f"   ✓ 点云数量: {len(point_cloud_list)}")

    points_array = []
    for pt in point_cloud_list:
        row = [
            pt.get("x", 0), pt.get("y", 0), pt.get("z", 0),
            pt.get("intensity", 0), pt.get("classification", 0),
        ]
        points_array.append(row)
    points_np = np.array(points_array, dtype=np.float64)

    print("2. 红外图像降噪...")
    if infrared_matrix:
        denoised, denoise_stats = denoise_infrared_files([infrared_matrix], strength=1.0)
        print(f"   ✓ 降噪率: {denoise_stats['aggregated_noise_reduction']*100:.1f}%")

    print("3. 点云滤波 (统计离群点/地面/高压线分离)...")
    pc_filter = PointCloudFilter(
        min_tree_height=2.0, max_weed_height=1.5,
        bird_filter_radius=0.5, min_bird_cluster=3,
    )
    filtered_points, filter_stats = pc_filter.filter_point_cloud(points_np)
    print(f"   ✓ 过滤统计: {filter_stats}")

    print("4. 高压线聚类...")
    line_mask = filtered_points[:, 3] == 11
    line_points = filtered_points[line_mask][:, :4]
    print(f"   高压线点数: {len(line_points)}")
    line_clusters = cluster_power_line_points(line_points)
    print(f"   ✓ 高压线聚类数: {len(line_clusters)}")
    for lc in line_clusters:
        print(f"     - {lc['phase']}相: {lc['point_count']}点, 平均高度{lc['avg_height']:.1f}m")

    print("5. 树木聚类...")
    tree_mask = filtered_points[:, 3] == 5
    tree_points = filtered_points[tree_mask][:, :4]
    print(f"   树木点数: {len(tree_points)}")
    tree_labels, tree_clusters = cluster_tree_points(tree_points)
    print(f"   ✓ 树木聚类数: {len(tree_clusters)}")
    for tc in tree_clusters:
        print(f"     - 树#{tc['cluster_id']}: {tc['point_count']}点, 高度{tc['tree_height']:.1f}m")

    print("6. 三维净空距离计算...")
    calc = ClearanceDistanceCalculator(voltage_level="220kV")
    results = calc.compute_tree_line_distances(tree_clusters, line_clusters)
    print(f"   ✓ 距离计算结果数: {len(results)}")
    for r in results[:5]:
        print(f"     - {r.power_line_phase}相 vs 树#{r.tree_cluster_id}: "
              f"3D距离{r.clearance_distance_3d:.2f}m, "
              f"等级={r.warning_level}")

    report = calc.generate_summary_report(results)
    print(f"\n7. 综合报告:")
    print(f"   整体风险: {report['overall_risk_level']}")
    print(f"   最小净空: {report['min_clearance_distance']:.2f}m")
    print(f"   严重/危险/注意: {report['severe_count']}/{report['danger_count']}/{report['caution_count']}")
    print(f"   建议: {report['recommendations'][0]}")

    print("\n✅ 所有算法模块测试通过！")

except Exception as e:
    print(f"\n❌ 错误发生: {type(e).__name__}: {e}")
    print("\n完整堆栈:")
    traceback.print_exc()
