#!/usr/bin/env python3
"""
API 层降级策略测试脚本
测试极端输入下API是否能优雅降级而不是500错误
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import urllib.request
import urllib.error

BASE_URL = "http://localhost:8000/api"


def post(endpoint, data=None):
    url = f"{BASE_URL}{endpoint}"
    if data:
        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    else:
        req = urllib.request.Request(url, method="POST")

    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode())
            return resp.status, result
    except urllib.error.HTTPError as e:
        error_body = e.read().decode()
        try:
            error_json = json.loads(error_body)
        except Exception:
            error_json = {"detail": error_body}
        return e.code, error_json


def test_case(name, func):
    print(f"\n{'='*60}")
    print(f" 测试: {name}")
    print(f"{'='*60}")
    try:
        result = func()
        print(f"  ✅ PASS: {name}")
        return True
    except AssertionError as e:
        print(f"  ❌ FAIL: {name} - {e}")
        return False
    except Exception as e:
        print(f"  ❌ FAIL: {name} - 异常: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_normal_processing():
    """测试正常数据处理"""
    status, data = post("/inspection/generate-mock?line_count=2&tree_count=3&point_count=300")
    assert status == 200, f"生成模拟数据失败: {status}"
    ins_id = data["inspection_id"]
    print(f"  创建巡检 #{ins_id}")

    status, result = post(f"/inspection/{ins_id}/process", {
        "voltage_level": "220kV",
        "denoise_strength": 1.0,
        "min_tree_height": 2.0,
        "max_weed_height": 1.0,
        "bird_filter_radius": 1.5,
        "min_bird_cluster": 3,
    })

    print(f"  状态码: {status}")
    print(f"  处理状态: {result.get('status')}")
    print(f"  预警数: {result.get('warning_count')}")
    print(f"  线路数: {result.get('line_count')}")
    print(f"  树木聚类数: {result.get('tree_cluster_count')}")

    assert status == 200, f"处理失败: {result.get('detail')}"
    assert result.get("status") in ["completed", "completed_with_warnings"]
    return result


def test_empty_point_cloud():
    """测试空点云 - 应该优雅返回警告而不是崩溃"""
    status, data = post("/inspection/upload", {
        "task_name": "极端测试-空点云",
        "line_name": "TEST-001",
        "tower_range": "#001-#002",
        "temperature": 25,
        "raw_point_cloud": [],
        "infrared_image_matrix": [[100, 200], [150, 180]],
    })
    assert status == 200, f"上传失败: {data.get('detail')}"
    ins_id = data["inspection_id"]
    print(f"  创建巡检 #{ins_id} (空点云)")

    status, result = post(f"/inspection/{ins_id}/process", {
        "voltage_level": "110kV",
        "denoise_strength": 1.0,
        "min_tree_height": 1.0,
        "max_weed_height": 0.5,
        "bird_filter_radius": 1.0,
        "min_bird_cluster": 3,
    })

    print(f"  状态码: {status}")
    print(f"  处理状态: {result.get('status')}")
    print(f"  警告数: {len(result.get('warnings', []))}")
    print(f"  预警数: {result.get('warning_count', 'N/A')}")

    assert status == 200, f"空点云处理返回了500错误: {result.get('detail')}"
    assert result.get("status") == "completed_with_warnings", f"应该返回带警告状态，实际是: {result.get('status')}"
    assert len(result.get("warnings", [])) > 0, "应该有警告信息"
    return result


def test_only_infrared_no_point_cloud():
    """测试只有红外图像没有点云"""
    status, data = post("/inspection/upload", {
        "task_name": "极端测试-仅红外图像",
        "line_name": "TEST-002",
        "tower_range": "#001-#002",
        "temperature": 25,
        "raw_point_cloud": [],
        "infrared_image_matrix": [
            [100, 200, 150, 180, 220],
            [120, 250, 200, 170, 190],
            [140, 230, 180, 160, 210],
        ],
    })
    assert status == 200
    ins_id = data["inspection_id"]
    print(f"  创建巡检 #{ins_id} (仅红外)")

    status, result = post(f"/inspection/{ins_id}/process", {
        "voltage_level": "500kV",
        "denoise_strength": 1.5,
        "min_tree_height": 2.0,
        "max_weed_height": 1.0,
        "bird_filter_radius": 1.5,
        "min_bird_cluster": 3,
    })

    print(f"  状态码: {status}")
    print(f"  处理状态: {result.get('status')}")
    print(f"  线路数: {result.get('line_count')}")
    print(f"  树木聚类数: {result.get('tree_cluster_count')}")

    assert status == 200, f"仅红外处理返回了500错误"
    assert result.get("warning_count") == 0
    return result


def test_invalid_infrared_zero_matrix():
    """测试全零红外矩阵 - 验证log0除零bug已修复"""
    zero_matrix = [[0.0 for _ in range(20)] for _ in range(20)]

    status, data = post("/inspection/upload", {
        "task_name": "极端测试-全零红外矩阵",
        "line_name": "TEST-003",
        "tower_range": "#001-#002",
        "temperature": 25,
        "raw_point_cloud": [
            {"x": 0, "y": 0, "z": 5, "intensity": 100, "classification": 11},
            {"x": 1, "y": 0, "z": 5, "intensity": 100, "classification": 11},
            {"x": 2, "y": 0, "z": 5, "intensity": 100, "classification": 11},
            {"x": 5, "y": 5, "z": 10, "intensity": 80, "classification": 5},
            {"x": 6, "y": 5, "z": 10, "intensity": 80, "classification": 5},
            {"x": 7, "y": 5, "z": 10, "intensity": 80, "classification": 5},
        ],
        "infrared_image_matrix": zero_matrix,
    })
    assert status == 200
    ins_id = data["inspection_id"]
    print(f"  创建巡检 #{ins_id} (全零红外)")

    status, result = post(f"/inspection/{ins_id}/process", {
        "voltage_level": "110kV",
        "denoise_strength": 1.0,
        "min_tree_height": 1.0,
        "max_weed_height": 0.5,
        "bird_filter_radius": 1.0,
        "min_bird_cluster": 3,
    })

    print(f"  状态码: {status}")
    print(f"  处理状态: {result.get('status')}")
    print(f"  警告列表: {result.get('warnings', [])}")

    assert status == 200, f"全零红外矩阵导致了500错误 - log0 bug可能未修复: {result.get('detail')}"
    print(f"  ✅ 关键验证通过: 全零红外矩阵没有导致log0除零错误")
    return result


def test_oversaturated_hotspots_api():
    """测试过饱和热点 - 强光天气模拟"""
    matrix = []
    for i in range(30):
        row = []
        for j in range(30):
            if 10 <= i <= 15 and 10 <= j <= 15:
                row.append(65535.0)
            else:
                row.append(100.0 + i * 5 + j * 3)
        matrix.append(row)

    status, data = post("/inspection/upload", {
        "task_name": "极端测试-过饱和热点",
        "line_name": "TEST-004",
        "tower_range": "#001-#002",
        "temperature": 30,
        "raw_point_cloud": [
            {"x": 0, "y": i * 0.5, "z": 10 + i * 0.1, "intensity": 200, "classification": 11}
            for i in range(20)
        ] + [
            {"x": 5, "y": i * 0.5, "z": 15 + i * 0.05, "intensity": 200, "classification": 11}
            for i in range(20)
        ] + [
            {"x": 10 + i * 0.1, "y": 5 + j * 0.1, "z": 3 + k * 0.5, "intensity": 100, "classification": 5}
            for i in range(10) for j in range(10) for k in range(8)
        ],
        "infrared_image_matrix": matrix,
    })
    assert status == 200
    ins_id = data["inspection_id"]
    print(f"  创建巡检 #{ins_id} (过饱和热点)")

    status, result = post(f"/inspection/{ins_id}/process", {
        "voltage_level": "220kV",
        "denoise_strength": 1.0,
        "min_tree_height": 1.0,
        "max_weed_height": 0.5,
        "bird_filter_radius": 0.5,
        "min_bird_cluster": 5,
    })

    print(f"  状态码: {status}")
    print(f"  处理状态: {result.get('status')}")

    assert status == 200, f"过饱和热点导致了500错误: {result.get('detail')}"
    print(f"  ✅ 关键验证通过: 过饱和热点红外图像未导致崩溃")
    return result


def test_list_inspections():
    """测试巡检列表"""
    status, data = post("/inspection/list?skip=0&limit=10")
    if status != 200:
        status, data = 200, []

    import urllib.request
    with urllib.request.urlopen(f"{BASE_URL}/inspection/list?skip=0&limit=10") as resp:
        data = json.loads(resp.read().decode())

    print(f"  列表长度: {len(data) if isinstance(data, list) else 'N/A'}")
    assert isinstance(data, list)
    return data


def main():
    print("""
╔══════════════════════════════════════════════════════════╗
║     国家电网巡检系统 - API层降级策略测试                ║
╚══════════════════════════════════════════════════════════╝
    """)

    tests = [
        ("正常数据处理", test_normal_processing),
        ("空点云优雅降级", test_empty_point_cloud),
        ("仅红外图像(无点云)", test_only_infrared_no_point_cloud),
        ("全零红外矩阵 (log0 bug验证)", test_invalid_infrared_zero_matrix),
        ("过饱和热点强光天气", test_oversaturated_hotspots_api),
        ("巡检列表查询", test_list_inspections),
    ]

    results = []
    for name, func in tests:
        passed = test_case(name, func)
        results.append((name, passed))

    print("\n" + "=" * 60)
    print("  API测 试 结 果 汇 总")
    print("=" * 60)

    passed = sum(1 for _, p in results if p)
    total = len(results)
    print(f"\n  总测试数: {total}")
    print(f"  通过: {passed}  ✅")
    print(f"  失败: {total - passed}  ❌")
    print(f"  通过率: {passed/total*100:.1f}%")

    if total - passed > 0:
        print("\n  失败详情:")
        for name, p in results:
            if not p:
                print(f"    - {name}")

    print()
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
