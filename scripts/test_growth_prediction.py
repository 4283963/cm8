#!/usr/bin/env python3
"""
树木生长预测功能测试
- 多项式拟合测试
- Pandas历史数据读取测试
- 未来危险交点预测测试
- API接口测试
"""
import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.algorithms.tree_growth_predictor import (
    TreeGrowthPredictor,
    GrowthPrediction,
    match_trees_across_inspections,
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
            except AssertionError as e:
                print(f"  {FAIL}: {name}")
                print(f"  断言失败: {e}")
                test_results.append((name, False, str(e)))
                return None
            except Exception as e:
                print(f"  {FAIL}: {name}")
                print(f"  错误: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                test_results.append((name, False, str(e)))
                return None
        return wrapper
    return decorator


@test_case("树木全局ID生成")
def test_global_id():
    gid = TreeGrowthPredictor.generate_tree_global_id(123.456, 78.901, 2.5, "220kV示范线")
    print(f"  生成的全局ID: {gid}")
    assert gid.startswith("TREE-")
    assert len(gid) == 17

    gid2 = TreeGrowthPredictor.generate_tree_global_id(123.456, 78.901, 2.5, "220kV示范线")
    assert gid == gid2, "相同参数应生成相同ID"

    gid3 = TreeGrowthPredictor.generate_tree_global_id(200.0, 78.901, 2.5, "220kV示范线")
    assert gid != gid3, "不同参数应生成不同ID"
    return gid


@test_case("多项式拟合 - 线性生长数据")
def test_polynomial_fit_linear():
    predictor = TreeGrowthPredictor(polynomial_degree=2, min_history_points=2)
    timestamps = np.array([0, 3, 6, 9, 12], dtype=float)
    heights = np.array([10.0, 10.3, 10.6, 10.9, 11.2], dtype=float)

    coeffs, r2 = predictor.fit_polynomial(timestamps, heights)
    poly = np.poly1d(coeffs)
    pred_15 = float(poly(15))

    print(f"  系数: {coeffs}")
    print(f"  R²: {r2:.4f}")
    print(f"  预测15个月后高度: {pred_15:.2f}m")
    print(f"  真实值15个月: 11.5m")
    print(f"  误差: {abs(pred_15 - 11.5):.3f}m")

    assert r2 > 0.95, "R²应大于0.95"
    assert abs(pred_15 - 11.5) < 0.1, "预测误差应小于0.1m"
    return r2, pred_15


@test_case("多项式拟合 - 二次曲线生长")
def test_polynomial_fit_quadratic():
    predictor = TreeGrowthPredictor(polynomial_degree=2, min_history_points=2)
    timestamps = np.array([0, 6, 12, 18, 24, 30], dtype=float)
    heights = 5.0 + 0.1 * timestamps + 0.001 * timestamps ** 2

    coeffs, r2 = predictor.fit_polynomial(timestamps, heights)
    poly = np.poly1d(coeffs)
    pred_36 = float(poly(36))
    true_36 = 5.0 + 0.1 * 36 + 0.001 * 36 ** 2

    print(f"  系数: {coeffs}")
    print(f"  R²: {r2:.6f}")
    print(f"  预测36个月后: {pred_36:.3f}m, 真实值: {true_36:.3f}m")
    print(f"  误差: {abs(pred_36 - true_36):.4f}m")

    assert r2 > 0.999
    assert abs(pred_36 - true_36) < 0.01
    return r2


@test_case("完整预测流程 - 含Pandas时间序列")
def test_full_prediction_pandas():
    predictor = TreeGrowthPredictor(polynomial_degree=2)

    base_date = datetime(2025, 1, 15)
    history = []
    for i in range(6):
        months = i * 2
        inspection_date = base_date + timedelta(days=months * 30)
        height = 12.0 + 0.5 * months + 0.02 * months ** 2
        history.append({
            "tree_global_id": "TREE-TEST001",
            "inspection_date": inspection_date.isoformat(),
            "tree_height": height,
            "top_z": 15.0 + height,
            "base_z": 15.0,
            "crown_radius": 3.0,
        })

    prediction = predictor.predict(history, future_months_list=[3, 6, 12])

    print(f"  当前高度: {prediction.current_height:.2f}m")
    print(f"  3月后预测: {prediction.predicted_height_3m:.2f}m")
    print(f"  6月后预测: {prediction.predicted_height_6m:.2f}m")
    print(f"  12月后预测: {prediction.predicted_height_12m:.2f}m")
    print(f"  年均生长速度: {prediction.avg_growth_rate:.3f}m/年")
    print(f"  月均生长速度: {prediction.monthly_growth_rate:.4f}m/月")
    print(f"  多项式阶数: {prediction.polynomial_degree}")
    print(f"  R²: {prediction.r_squared:.4f}")
    print(f"  使用历史点数: {prediction.history_count}")

    assert prediction is not None
    assert prediction.current_height > 0
    assert prediction.predicted_height_6m > prediction.predicted_height_3m > prediction.current_height
    assert prediction.avg_growth_rate > 0
    assert prediction.r_squared > 0.9
    return prediction


@test_case("少量历史数据 - 降级预测")
def test_fallback_prediction():
    predictor = TreeGrowthPredictor(min_history_points=2)

    history = [{
        "tree_global_id": "TREE-TEST002",
        "inspection_date": "2026-01-01",
        "tree_height": 15.5,
        "top_z": 20.5,
        "base_z": 5.0,
    }]

    prediction = predictor.predict(history)

    print(f"  当前高度: {prediction.current_height:.2f}m")
    print(f"  3月后预测: {prediction.predicted_height_3m:.2f}m")
    print(f"  6月后预测: {prediction.predicted_height_6m:.2f}m")
    print(f"  多项式阶数: {prediction.polynomial_degree} (0表示降级)")
    print(f"  R²: {prediction.r_squared}")

    assert prediction is not None
    assert prediction.current_height == 15.5
    assert prediction.polynomial_degree == 0
    return prediction


@test_case("空数据预测")
def test_empty_prediction():
    predictor = TreeGrowthPredictor()
    prediction = predictor.predict([])

    print(f"  空输入预测结果: {prediction}")
    assert prediction is None, "空数据应返回None"
    return True


@test_case("风险时间线预测")
def test_risk_timeline():
    predictor = TreeGrowthPredictor()
    prediction = GrowthPrediction(
        tree_global_id="TREE-RISK001",
        current_height=18.0,
        predicted_height_3m=18.3,
        predicted_height_6m=18.6,
        predicted_height_12m=19.2,
        avg_growth_rate=1.2,
        monthly_growth_rate=0.3,
        polynomial_degree=1,
        r_squared=0.95,
        history_count=5,
        predictions={3: 18.3, 6: 18.6, 12: 19.2},
        risk_months=None,
        is_future_dangerous=False,
    )

    months, is_danger = predictor.estimate_risk_timeline(
        prediction=prediction,
        current_clearance=8.0,
        safety_threshold=6.0,
        line_height=25.0,
        tree_base_height=5.0,
    )

    print(f"  当前净空: 8.0m, 安全阈值: 6.0m (裕度2.0m)")
    print(f"  月生长速度: {prediction.monthly_growth_rate}m")
    print(f"  预计达到危险时间: {months}个月")
    print(f"  是否未来有风险: {is_danger}")

    assert is_danger is True, "裕度2m，月生长0.3m，约6.6个月达到阈值，应判定为未来风险"
    assert months is not None
    assert 6 <= months <= 7, f"预期约7个月，实际{months}个月"
    return months, is_danger


@test_case("安全距离充足 - 无风险")
def test_no_risk():
    predictor = TreeGrowthPredictor()
    prediction = GrowthPrediction(
        tree_global_id="TREE-SAFE",
        current_height=10.0,
        predicted_height_3m=10.2,
        predicted_height_6m=10.4,
        predicted_height_12m=10.8,
        avg_growth_rate=0.8,
        monthly_growth_rate=0.067,
        polynomial_degree=1,
        r_squared=0.95,
        history_count=5,
        predictions={3: 10.2, 6: 10.4, 12: 10.8},
        risk_months=None,
        is_future_dangerous=False,
    )

    months, is_danger = predictor.estimate_risk_timeline(
        prediction=prediction,
        current_clearance=20.0,
        safety_threshold=6.0,
        line_height=30.0,
        tree_base_height=5.0,
    )

    print(f"  当前净空: 20.0m, 安全阈值: 6.0m")
    print(f"  预计达到危险时间: {months}个月")
    print(f"  是否未来有风险: {is_danger}")

    assert is_danger is False
    return months, is_danger


@test_case("未来3D危险交点预测")
def test_future_intersection_3d():
    predictor = TreeGrowthPredictor()

    tree_center = np.array([10.0, 10.0, 18.0])
    line_points = np.array([
        [9.5, 8.0, 25.0],
        [10.0, 10.0, 25.2],
        [10.5, 12.0, 25.1],
    ])
    current_top_z = 18.0
    current_clearance = 7.2

    prediction = GrowthPrediction(
        tree_global_id="TREE-INT001",
        current_height=15.0,
        predicted_height_3m=15.5,
        predicted_height_6m=16.0,
        predicted_height_12m=17.0,
        avg_growth_rate=1.0,
        monthly_growth_rate=0.083,
        polynomial_degree=1,
        r_squared=0.98,
        history_count=4,
        predictions={3: 15.5, 6: 16.0, 12: 17.0},
        risk_months=None,
        is_future_dangerous=False,
    )

    result = predictor.predict_tree_line_future_intersection(
        tree_center=tree_center,
        line_points=line_points,
        current_top_z=current_top_z,
        current_clearance=current_clearance,
        prediction=prediction,
        safety_threshold=6.0,
    )

    print(f"  预测时间点数: {len(result)}")
    for months, data in result.items():
        print(f"  {months}个月后:")
        print(f"    - 树梢高度: {data['predicted_top_z']:.2f}m")
        print(f"    - 预测净空: {data['predicted_clearance_3d']:.2f}m")
        print(f"    - 是否低于阈值: {data['below_safety_threshold']}")
        print(f"    - 电线最近点: {data['closest_line_point']}")
        print(f"    - 预测树梢点: {data['predicted_tree_top_point']}")

    assert 3 in result
    assert 6 in result
    assert result[3]["predicted_top_z"] > current_top_z
    assert result[6]["predicted_top_z"] > result[3]["predicted_top_z"]
    assert len(result[3]["closest_line_point"]) == 3
    return result


@test_case("跨巡检树木匹配")
def test_tree_matching():
    current_trees = [
        {"tree_global_id": "TREE-A", "center_x": 10.0, "center_y": 20.0, "base_z": 5.0, "tree_height": 15.0},
        {"tree_global_id": "TREE-B", "center_x": 50.0, "center_y": 60.0, "base_z": 5.0, "tree_height": 18.0},
    ]
    historical_trees = [
        {"tree_global_id": "TREE-A", "center_x": 10.1, "center_y": 20.2, "base_z": 5.0, "tree_height": 14.8, "inspection_date": "2025-12-01"},
        {"tree_global_id": "TREE-A-OLD", "center_x": 9.9, "center_y": 19.8, "base_z": 5.0, "tree_height": 14.5, "inspection_date": "2025-06-01"},
        {"tree_global_id": "TREE-C", "center_x": 100.0, "center_y": 200.0, "base_z": 5.0, "tree_height": 12.0, "inspection_date": "2025-12-01"},
    ]

    matches = match_trees_across_inspections(current_trees, historical_trees, position_threshold=2.0)

    print(f"  匹配结果数量: {len(matches)}")
    for gid, candidates in matches.items():
        print(f"  {gid}: 匹配到 {len(candidates)} 条历史记录")

    assert "TREE-A" in matches
    assert len(matches["TREE-A"]) >= 3
    return matches


@test_case("距离计算器集成未来预测")
def test_distance_calculator_integration():
    calc = ClearanceDistanceCalculator(voltage_level="220kV")

    tree_data = [{
        "cluster_id": 1,
        "tree_global_id": "TREE-INT",
        "center_x": 10.0,
        "center_y": 10.0,
        "top_z": 18.0,
        "base_z": 5.0,
        "tree_height": 13.0,
        "crown_radius": 3.0,
        "points": np.array([[10, 10, 18, 80]]),
    }]

    line_data = [{
        "phase": "A",
        "avg_height": 25.0,
        "points": np.array([
            [9.5, 8.0, 25.0, 200],
            [10.0, 10.0, 25.2, 200],
            [10.5, 12.0, 25.1, 200],
        ]),
    }]

    from backend.algorithms.tree_growth_predictor import TreeGrowthPredictor
    tgp = TreeGrowthPredictor()
    predictions_map = {
        1: GrowthPrediction(
            tree_global_id="TREE-INT",
            current_height=13.0,
            predicted_height_3m=13.4,
            predicted_height_6m=13.8,
            predicted_height_12m=14.6,
            avg_growth_rate=0.8,
            monthly_growth_rate=0.067,
            polynomial_degree=1,
            r_squared=0.9,
            history_count=5,
            predictions={3: 13.4, 6: 13.8, 12: 14.6},
            risk_months=None,
            is_future_dangerous=False,
        ),
    }

    future_preds = calc.predict_future_distances(
        tree_clusters_with_growth=tree_data,
        power_line_clusters=line_data,
        distance_results=[],
        predictions_by_tree=predictions_map,
    )

    print(f"  预测结果数: {len(future_preds)}")
    for fp in future_preds:
        print(f"  树#{fp['tree_cluster_id']} vs {fp['power_line_phase']}相:")
        print(f"    当前净空: {fp['current_clearance']:.2f}m")
        print(f"    年均生长: {fp['avg_growth_rate']:.3f}m/年")
        print(f"    风险月份: {fp['risk_progression_months']}")
        print(f"    是否未来危险: {fp['is_future_dangerous']}")
        if fp.get("suggestion"):
            print(f"    建议: {fp['suggestion'][:60]}...")
        if fp.get("future_3m"):
            print(f"    3月后净空: {fp['future_3m']['predicted_clearance_3d']:.2f}m")
        if fp.get("future_6m"):
            print(f"    6月后净空: {fp['future_6m']['predicted_clearance_3d']:.2f}m")

    assert len(future_preds) >= 1
    assert "future_3m" in future_preds[0]
    assert "future_6m" in future_preds[0]
    return future_preds


@test_case("Pandas DataFrame构建历史数据")
def test_pandas_dataframe():
    base_date = datetime(2025, 1, 1)
    records = []
    for i in range(12):
        d = base_date + timedelta(days=i * 30)
        records.append({
            "tree_global_id": "TREE-PANDAS",
            "inspection_date": d,
            "tree_height": 10.0 + i * 0.1,
            "top_z": 15.0 + i * 0.1,
            "base_z": 5.0,
            "crown_radius": 2.5,
            "clearance_distance": 10.0 - i * 0.1,
        })

    df = pd.DataFrame(records)
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])
    df = df.sort_values("inspection_date")

    print(f"  Pandas DataFrame形状: {df.shape}")
    print(f"  时间范围: {df['inspection_date'].min()} ~ {df['inspection_date'].max()}")
    print(f"  高度均值: {df['tree_height'].mean():.2f}m")
    print(f"  高度趋势: {df['tree_height'].iloc[0]:.1f}m -> {df['tree_height'].iloc[-1]:.1f}m")
    print(f"  净空趋势: {df['clearance_distance'].iloc[0]:.1f}m -> {df['clearance_distance'].iloc[-1]:.1f}m")

    predictor = TreeGrowthPredictor()
    history_for_pred = df.to_dict("records")
    for r in history_for_pred:
        r["inspection_date"] = r["inspection_date"].isoformat()

    pred = predictor.predict(history_for_pred)

    print(f"  预测R²: {pred.r_squared:.4f}")
    print(f"  6月后高度: {pred.predicted_height_6m:.2f}m")

    assert len(df) == 12
    assert pred is not None
    assert pred.predicted_height_6m > pred.current_height
    return df


def print_summary():
    print("\n" + "=" * 60)
    print("  树木生长预测 - 测试结果汇总")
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
                print(f"    - {name}: {error[:100]}")

    print()
    return failed == 0


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║     国家电网巡检系统 - 树木生长预测算法测试              ║
║     验证: Pandas多项式拟合 / 未来危险交点 / 风险时间线   ║
╚══════════════════════════════════════════════════════════╝
    """)

    test_global_id()
    test_polynomial_fit_linear()
    test_polynomial_fit_quadratic()
    test_full_prediction_pandas()
    test_fallback_prediction()
    test_empty_prediction()
    test_risk_timeline()
    test_no_risk()
    test_future_intersection_3d()
    test_tree_matching()
    test_distance_calculator_integration()
    test_pandas_dataframe()

    ok = print_summary()
    sys.exit(0 if ok else 1)
