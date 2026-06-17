#!/usr/bin/env python3
"""
极端场景鲁棒性测试脚本
测试各种异常情况下算法是否能优雅降级而不是崩溃
"""
import sys
import os
import numpy as np
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.algorithms.infrared_denoiser import (
    InfraredDenoiser,
    denoise_infrared_files,
)
from backend.algorithms.point_cloud_filter import (
    PointCloudFilter,
    cluster_tree_points,
    cluster_power_line_points,
)
from backend.algorithms.distance_calculator import ClearanceDistanceCalculator

PASS = "✅ PASS"
FAIL = "❌ FAIL"

test_results = []


def test_case(name):
    def decorator(func):
        def wrapper(*args, **kwargs):
            print(f"\n{'='*60}")
            print(f" 测试: {name}")
            print(f"{'='*60}")
            try:
                result = func(*args, **kwargs)
                print(f"  {PASS}: {name}")
                test_results.append((name, True, ""))
                return result
            except Exception as e:
                print(f"  {FAIL}: {name}")
                print(f"  错误: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                test_results.append((name, False, str(e)))
                return None
        return wrapper
    return decorator


@test_case("全零红外矩阵")
def test_zero_matrix():
    denoiser = InfraredDenoiser()
    matrix = np.zeros((100, 100), dtype=np.float64)
    denoised, stats = denoiser.denoise_matrix(matrix)
    print(f"  形状: {denoised.shape}")
    print(f"  警告: {stats.get('warning', '无')}")
    print(f"  降噪率: {stats['noise_reduction_ratio']:.2f}")
    print(f"  是否有NaN: {np.any(np.isnan(denoised))}")
    print(f"  是否有Inf: {np.any(np.isinf(denoised))}")
    assert denoised.shape == (100, 100)
    assert not np.any(np.isnan(denoised))
    assert not np.any(np.isinf(denoised))
    return stats


@test_case("含NaN和Inf的红外矩阵")
def test_nan_inf_matrix():
    denoiser = InfraredDenoiser()
    matrix = np.random.rand(80, 80) * 100
    matrix[10:15, 10:15] = np.nan
    matrix[20:22, 30:32] = np.inf
    matrix[50, 50] = -np.inf

    denoised, stats = denoiser.denoise_matrix(matrix)
    print(f"  无效像素数: {stats.get('invalid_count', 0)}")
    print(f"  是否含无效值: {stats.get('has_invalid_values', False)}")
    print(f"  输出是否有NaN: {np.any(np.isnan(denoised))}")
    print(f"  输出是否有Inf: {np.any(np.isinf(denoised))}")
    assert not np.any(np.isnan(denoised))
    assert not np.any(np.isinf(denoised))
    return stats


@test_case("过饱和热点（强光直射）")
def test_oversaturated_hotspots():
    denoiser = InfraredDenoiser()
    matrix = np.random.rand(120, 160) * 500 + 100
    matrix[40:45, 60:80] = 65535
    matrix[70:73, 100:110] = 65535

    denoised, stats = denoiser.denoise_matrix(matrix)
    print(f"  原始范围: {stats['original_min']:.1f} ~ {stats['original_max']:.1f}")
    print(f"  是否对数归一化: {stats.get('log_normalized', False)}")
    print(f"  动态范围: {stats.get('log_dynamic_range_original', 'N/A')}")
    print(f"  输出范围: {np.min(denoised):.1f} ~ {np.max(denoised):.1f}")
    assert np.max(denoised) <= 255.0
    assert np.min(denoised) >= 0.0
    assert not np.any(np.isnan(denoised))
    return stats


@test_case("大雾低对比度图像")
def test_low_contrast_fog():
    denoiser = InfraredDenoiser(strength=1.5)
    matrix = np.ones((100, 100)) * 128 + np.random.randn(100, 100) * 3
    matrix = np.clip(matrix, 120, 136)

    denoised, stats = denoiser.denoise_matrix(matrix)
    print(f"  原始均值: {stats['original_mean']:.2f}")
    print(f"  原始标准差: {stats['original_std']:.4f}")
    print(f"  降噪后标准差: {stats['final_std']:.4f}")
    print(f"  降噪率: {stats['noise_reduction_ratio']*100:.1f}%")
    assert not np.any(np.isnan(denoised))
    assert not np.any(np.isinf(denoised))
    return stats


@test_case("单像素极高值（激光反射）")
def test_single_pixel_extreme():
    denoiser = InfraredDenoiser()
    matrix = np.random.rand(100, 100) * 100 + 50
    matrix[50, 50] = 999999.99

    denoised, stats = denoiser.denoise_matrix(matrix)
    print(f"  原始最大值: {stats['original_max']:.1f}")
    print(f"  降噪后最大值: {np.max(denoised):.1f}")
    print(f"  是否对数归一化: {stats.get('log_normalized', False)}")
    assert np.max(denoised) <= 255.0
    return stats


@test_case("多文件混合（部分正常部分异常）")
def test_mixed_files():
    matrices = [
        np.random.rand(80, 80) * 200 + 30,
        np.zeros((50, 50)),
        np.random.rand(100, 100) * 50000,
        np.full((60, 60), np.nan),
    ]

    denoised_list, stats = denoise_infrared_files(matrices, strength=1.0)

    print(f"  总文件数: {stats['total_files']}")
    print(f"  成功: {stats['successful_files']}")
    print(f"  失败: {stats['failed_files']}")
    print(f"  成功率: {stats['success_rate']:.1f}%")
    print(f"  部分成功: {stats['partial_success']}")
    print(f"  结果数量: {len(denoised_list)}")
    print(f"  结果均非None: {all(d is not None for d in denoised_list)}")
    print(f"  结果均无NaN: {all(not np.any(np.isnan(d)) for d in denoised_list)}")

    assert len(denoised_list) == 4
    assert all(d is not None for d in denoised_list)
    assert all(not np.any(np.isnan(d)) for d in denoised_list)
    assert all(not np.any(np.isinf(d)) for d in denoised_list)
    return stats


@test_case("热点检测（空矩阵）")
def test_hotspot_detection_empty():
    denoiser = InfraredDenoiser()
    matrix = np.zeros((50, 50))
    result = denoiser.detect_hotspots(matrix)
    print(f"  结果行数: {len(result)}")
    assert len(result) == 0
    return result


@test_case("热点检测（全相同值）")
def test_hotspot_detection_uniform():
    denoiser = InfraredDenoiser()
    matrix = np.full((60, 60), 100.0)
    result = denoiser.detect_hotspots(matrix)
    print(f"  结果行数: {len(result)}")
    assert len(result) == 0
    return result


@test_case("空点云")
def test_empty_point_cloud():
    pc_filter = PointCloudFilter()
    empty_cloud = np.zeros((0, 5), dtype=np.float64)
    filtered, stats = pc_filter.filter_point_cloud(empty_cloud)
    print(f"  总点数: {stats['total_points']}")
    print(f"  保留点数: {stats['kept_points']}")
    print(f"  警告: {stats.get('warning', '无')}")
    assert len(filtered) == 0
    return stats


@test_case("点云含NaN/Inf")
def test_point_cloud_with_nan():
    pc_filter = PointCloudFilter()
    cloud = np.random.rand(500, 5) * 50
    cloud[10:20, 2] = np.nan
    cloud[30:32, 0] = np.inf
    cloud[100, 1] = -np.inf

    filtered, stats = pc_filter.filter_point_cloud(cloud)
    print(f"  移除无效点: {stats.get('invalid_points_removed', 0)}")
    print(f"  总点数: {stats['total_points']}")
    print(f"  保留点数: {stats['kept_points']}")
    print(f"  输出是否有NaN: {np.any(np.isnan(filtered))}")
    assert not np.any(np.isnan(filtered))
    assert not np.any(np.isinf(filtered))
    return stats


@test_case("单一点云（无法聚类）")
def test_single_point_cloud():
    pc_filter = PointCloudFilter()
    cloud = np.array([[0.0, 0.0, 10.0, 100, 5]])
    filtered, stats = pc_filter.filter_point_cloud(cloud)
    print(f"  总点数: {stats['total_points']}")
    print(f"  保留点数: {stats['kept_points']}")
    labels, clusters = cluster_tree_points(filtered)
    print(f"  树木聚类数: {len(clusters)}")
    assert len(clusters) == 0
    return stats


@test_case("空聚类输入")
def test_empty_cluster_input():
    tree_labels, tree_clusters = cluster_tree_points(np.zeros((0, 4)))
    line_clusters = cluster_power_line_points(np.zeros((0, 4)))

    print(f"  树木聚类: {len(tree_clusters)}个")
    print(f"  线路聚类: {len(line_clusters)}个")
    assert len(tree_clusters) == 0
    assert len(line_clusters) == 0
    return True


@test_case("距离计算（空输入）")
def test_distance_calc_empty():
    calc = ClearanceDistanceCalculator()
    results = calc.compute_tree_line_distances([], [])
    report = calc.generate_summary_report(results)
    print(f"  结果数: {len(results)}")
    print(f"  风险等级: {report['overall_risk_level']}")
    assert len(results) == 0
    return report


@test_case("热点检测含NaN值")
def test_hotspot_with_nan():
    denoiser = InfraredDenoiser()
    matrix = np.random.rand(100, 100) * 200 + 50
    matrix[20:30, 20:30] = np.nan
    matrix[70:75, 70:75] = 240

    result = denoiser.detect_hotspots(matrix, hotspot_threshold=0.9)
    print(f"  热点数量: {len(result)}")
    assert isinstance(result, type(result))
    assert "row" in result.columns
    return result


@test_case("对数归一化边界值测试（包含0值）")
def test_log_normalize_with_zeros():
    denoiser = InfraredDenoiser(log_epsilon=1e-6)
    matrix = np.random.rand(100, 100) * 10000
    matrix[0:5, 0:5] = 0
    matrix[10, 10] = 0

    denoised, stats = denoiser.denoise_matrix(matrix)
    print(f"  零值像素数: {stats.get('zero_value_pixels', 0)}")
    print(f"  替换零值数: {stats.get('zero_pixels_replaced', 0)}")
    print(f"  是否对数归一化: {stats.get('log_normalized', False)}")
    print(f"  输出最小值: {np.min(denoised):.4f}")
    print(f"  输出是否有NaN: {np.any(np.isnan(denoised))}")
    print(f"  输出是否有-Inf: {np.any(np.isneginf(denoised))}")

    assert not np.any(np.isnan(denoised))
    assert not np.any(np.isneginf(denoised))
    assert np.min(denoised) >= 0
    return stats


@test_case("极端高动态范围（16位红外数据）")
def test_high_dynamic_range():
    denoiser = InfraredDenoiser()
    matrix = np.random.rand(120, 160) * 60000 + 1000
    matrix[60:62, 80:82] = 0

    denoised, stats = denoiser.denoise_matrix(matrix)
    print(f"  原始动态范围: {stats['original_min']:.0f} ~ {stats['original_max']:.0f}")
    print(f"  对数归一化: {stats.get('log_normalized', False)}")
    print(f"  输出范围: {np.min(denoised):.1f} ~ {np.max(denoised):.1f}")
    print(f"  降噪率: {stats['noise_reduction_ratio']*100:.1f}%")
    assert np.max(denoised) <= 255.0
    assert not np.any(np.isnan(denoised))
    return stats


@test_case("None输入保护")
def test_none_input_protection():
    pc_filter = PointCloudFilter()

    try:
        filtered, stats = pc_filter.filter_point_cloud(None)
        print(f"  None输入处理: 警告={stats.get('warning', '无')}")
        assert len(filtered) == 0
    except Exception as e:
        print(f"  错误: {e}")
        raise AssertionError("None输入未被正确处理")

    labels, clusters = cluster_tree_points(None)
    print(f"  树木聚类None输入: 聚类数={len(clusters)}")
    assert len(clusters) == 0

    line_clusters = cluster_power_line_points(None)
    print(f"  线路聚类None输入: 聚类数={len(line_clusters)}")
    assert len(line_clusters) == 0

    return True


def print_summary():
    print("\n" + "=" * 60)
    print("  测 试 结 果 汇 总")
    print("=" * 60)

    passed = sum(1 for _, p, _ in test_results if p)
    failed = sum(1 for _, p, _ in test_results if not p)
    total = len(test_results)

    print(f"\n  总测试数: {total}")
    print(f"  通过: {passed}  {PASS}")
    print(f"  失败: {failed}  {FAIL if failed > 0 else '—'}")
    print(f"  通过率: {passed/total*100:.1f}%")

    if failed > 0:
        print("\n  失败详情:")
        for name, _, error in test_results:
            if not _:
                print(f"    - {name}: {error[:80]}")

    print()
    return failed == 0


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║     国家电网巡检系统 - 极端场景鲁棒性测试                ║
║     验证: log0除零 / 过饱和 / 大雾 / NaN点云 等场景       ║
╚══════════════════════════════════════════════════════════╝
    """)

    test_zero_matrix()
    test_nan_inf_matrix()
    test_oversaturated_hotspots()
    test_low_contrast_fog()
    test_single_pixel_extreme()
    test_mixed_files()
    test_hotspot_detection_empty()
    test_hotspot_detection_uniform()
    test_empty_point_cloud()
    test_point_cloud_with_nan()
    test_single_point_cloud()
    test_empty_cluster_input()
    test_distance_calc_empty()
    test_hotspot_with_nan()
    test_log_normalize_with_zeros()
    test_high_dynamic_range()
    test_none_input_protection()

    all_passed = print_summary()
    sys.exit(0 if all_passed else 1)
