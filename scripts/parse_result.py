import json
with open('/tmp/step2.json') as f:
    d = json.load(f)

print("=" * 50)
print("  国家电网巡检系统 - 处理结果报告")
print("=" * 50)

print("\n【处理状态】")
print(f"  状态: {d['status']}")
print(f"  高压线数: {d['line_count']} 相")
print(f"  树木聚类: {d['tree_cluster_count']} 棵")
print(f"  预警总数: {d['warning_count']} 条")

sr = d['statistics']['summary_report']
print("\n【综合风险评估】")
print(f"  整体风险等级: {sr['overall_risk_level']}")
print(f"  电压等级: {sr['voltage_level']}")
print(f"  三维安全阈值: {sr['safety_threshold_3d']} m")
print(f"  最小净空距离: {sr['min_clearance_distance']} m")
print(f"  平均净空距离: {sr['avg_clearance_distance']} m")
print(f"  预警分布 - 严重: {sr['severe_count']}  危险: {sr['danger_count']}  注意: {sr['caution_count']}  安全: {sr['normal_count']}")

print("\n【处置建议】")
for idx, r in enumerate(sr['recommendations'], 1):
    print(f"  {idx}. {r}")

fs = d['statistics']['filter']
print("\n【点云过滤统计】")
print(f"  原始点云总数: {fs['total_points']:,}")
print(f"  保留有效点: {fs['kept_points']:,}")
print(f"  - 高压线点: {fs['power_line_points']:,}")
print(f"  - 树木点云: {fs['tree_points']:,}")
print(f"  - 地面点云: {fs['ground_points']:,}")
print(f"  过滤掉的干扰:")
print(f"  - 统计离群点: {fs['removed_outliers']:,}")
print(f"  - 杂草点: {fs['removed_weeds']:,}")
print(f"  - 飞鸟/小噪声: {fs['removed_birds']:,}")
print(f"  - 其他噪声: {fs['removed_noise']:,}")

ds = d['statistics'].get('denoise')
if ds:
    print("\n【红外图像降噪统计】")
    print(f"  处理文件数: {ds['total_files']}")
    print(f"  综合降噪率: {ds['aggregated_noise_reduction']*100:.1f}%")
    for finfo in ds['files']:
        print(f"  - 文件{finfo['file_index']}: 标准差{finfo['original_std']:.1f}→{finfo['final_std']:.1f}, 降噪率{finfo['noise_reduction_ratio']*100:.1f}%")

print("\n【API测试完成✅】")
