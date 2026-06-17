import numpy as np
import random
from typing import List, Dict, Tuple


class MockInspectionDataGenerator:
    def __init__(self, seed: int = None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

    def generate_complete_dataset(
        self,
        line_name: str = "220kV示范线",
        tower_range: str = "#001-#010",
        num_trees: int = 5,
        dangerous_tree_count: int = 1,
        include_noise: bool = True,
    ) -> Dict:
        task_name = f"无人机巡检-{line_name}-{tower_range}-{np.datetime64('now').astype(str)[:10]}"

        point_cloud = []
        line_points_A, line_coords_A = self._generate_power_line(
            x_start=0, x_end=200, y_base=30, z_base=25, sag=2.5, phase="A"
        )
        line_points_B, line_coords_B = self._generate_power_line(
            x_start=0, x_end=200, y_base=40, z_base=23, sag=2.5, phase="B"
        )
        line_points_C, line_coords_C = self._generate_power_line(
            x_start=0, x_end=200, y_base=50, z_base=21, sag=2.5, phase="C"
        )

        point_cloud.extend(line_points_A)
        point_cloud.extend(line_points_B)
        point_cloud.extend(line_points_C)

        ground_points = self._generate_ground(x_range=(0, 200), y_range=(0, 80), density=0.5)
        point_cloud.extend(ground_points)

        tree_data = self._generate_multiple_trees(
            line_coords_A + line_coords_B + line_coords_C,
            num_trees=num_trees,
            dangerous_count=dangerous_tree_count,
        )
        tree_points_list, tree_meta = tree_data
        for tp in tree_points_list:
            point_cloud.extend(tp)

        if include_noise:
            noise_points = self._generate_noise(x_range=(0, 200), y_range=(0, 80), z_range=(0, 35))
            point_cloud.extend(noise_points)

            weed_points = self._generate_weeds(x_range=(0, 200), y_range=(0, 80))
            point_cloud.extend(weed_points)

            bird_points = self._generate_birds(count=3, x_range=(50, 150), y_range=(20, 60), z_range=(15, 30))
            point_cloud.extend(bird_points)

        infrared_matrix = self._generate_infrared_matrix(height=120, width=160, lines_count=3)

        np.random.shuffle(point_cloud)

        return {
            "task_name": task_name,
            "line_name": line_name,
            "tower_range": tower_range,
            "drone_id": f"DJI-M300-{random.randint(1000, 9999)}",
            "weather": random.choice(["晴", "多云", "阴"]),
            "temperature": round(random.uniform(15, 32), 1),
            "raw_point_cloud": point_cloud,
            "infrared_image_matrix": infrared_matrix.tolist(),
            "_metadata": {
                "expected_tree_count": len(tree_meta),
                "expected_dangerous_trees": [t for t in tree_meta if t.get("is_dangerous")],
                "expected_line_count": 3,
            },
        }

    def _generate_power_line(
        self,
        x_start: float,
        x_end: float,
        y_base: float,
        z_base: float,
        sag: float,
        phase: str,
        point_density: float = 0.3,
    ) -> Tuple[List[Dict], np.ndarray]:
        x_coords = np.arange(x_start, x_end, point_density)
        span = x_end - x_start
        x_normalized = (x_coords - x_start) / span

        z_sag = -4 * sag * x_normalized * (1 - x_normalized)
        z_coords = z_base + z_sag
        y_coords = np.full_like(x_coords, y_base) + np.random.normal(0, 0.05, len(x_coords))
        z_coords += np.random.normal(0, 0.08, len(x_coords))

        points = []
        coords_list = []
        for seq, (x, y, z) in enumerate(zip(x_coords, y_coords, z_coords)):
            pt = {
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "z": round(float(z), 4),
                "intensity": random.uniform(180, 255),
                "classification": 11,
                "phase": phase,
            }
            points.append(pt)
            coords_list.append([float(x), float(y), float(z)])

        return points, np.array(coords_list)

    def _generate_ground(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        density: float = 0.5,
    ) -> List[Dict]:
        x_min, x_max = x_range
        y_min, y_max = y_range

        num_points = int((x_max - x_min) * (y_max - y_min) * density)
        x_coords = np.random.uniform(x_min, x_max, num_points)
        y_coords = np.random.uniform(y_min, y_max, num_points)
        z_coords = np.random.normal(0.1, 0.2, num_points)
        z_coords = np.maximum(z_coords, 0)

        points = []
        for x, y, z in zip(x_coords, y_coords, z_coords):
            points.append({
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "z": round(float(z), 4),
                "intensity": random.uniform(30, 80),
                "classification": 2,
            })
        return points

    def _generate_tree(
        self,
        base_x: float,
        base_y: float,
        base_z: float = 0,
        height: float = 8,
        crown_radius: float = 3,
        point_count: int = 200,
        is_dangerous: bool = False,
        nearest_line_point: np.ndarray = None,
    ) -> Tuple[List[Dict], Dict]:
        points = []

        trunk_height = height * 0.6
        trunk_radius = crown_radius * 0.15
        for _ in range(point_count // 5):
            h = np.random.uniform(0, trunk_height)
            angle = np.random.uniform(0, 2 * np.pi)
            r = np.random.uniform(0, trunk_radius)
            x = base_x + r * np.cos(angle)
            y = base_y + r * np.sin(angle)
            z = base_z + h
            points.append({
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "z": round(float(z), 4),
                "intensity": random.uniform(40, 90),
                "classification": 5,
            })

        crown_height_start = trunk_height * 0.7
        crown_height_end = height
        for _ in range(point_count):
            h = np.random.uniform(crown_height_start, crown_height_end)
            angle = np.random.uniform(0, 2 * np.pi)
            height_ratio = (h - crown_height_start) / (crown_height_end - crown_height_start + 1e-8)
            current_radius = crown_radius * np.sin(height_ratio * np.pi) * np.random.uniform(0.7, 1.0)
            x = base_x + current_radius * np.cos(angle)
            y = base_y + current_radius * np.sin(angle)
            z = base_z + h
            points.append({
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "z": round(float(z), 4),
                "intensity": random.uniform(60, 130),
                "classification": 5,
            })

        if is_dangerous and nearest_line_point is not None:
            for _ in range(30):
                line_pt = nearest_line_point
                t = np.random.uniform(0, 1)
                top_x = base_x
                top_y = base_y
                top_z = base_z + height

                x = top_x + t * (line_pt[0] - top_x) + np.random.normal(0, 0.2)
                y = top_y + t * (line_pt[1] - top_y) + np.random.normal(0, 0.2)
                z = top_z + t * (line_pt[2] - top_z) + np.random.normal(0, 0.2)
                points.append({
                    "x": round(float(x), 4),
                    "y": round(float(y), 4),
                    "z": round(float(z), 4),
                    "intensity": random.uniform(60, 130),
                    "classification": 5,
                })

        meta = {
            "base_x": base_x,
            "base_y": base_y,
            "height": height,
            "crown_radius": crown_radius,
            "is_dangerous": is_dangerous,
            "point_count": len(points),
        }
        return points, meta

    def _generate_multiple_trees(
        self,
        all_line_coords: np.ndarray,
        num_trees: int,
        dangerous_count: int,
    ) -> Tuple[List[List[Dict]], List[Dict]]:
        tree_points_list = []
        tree_meta_list = []
        dangerous_assigned = 0

        x_coords = all_line_coords[:, 0]
        x_min, x_max = np.min(x_coords), np.max(x_coords)

        for idx in range(num_trees):
            base_x = x_min + (x_max - x_min) * (idx + 0.5) / num_trees + np.random.normal(0, 8)
            side = random.choice([-1, 1])
            y_base_line = np.mean(all_line_coords[:, 1])
            base_y = y_base_line + side * np.random.uniform(5, 20)

            is_dangerous = dangerous_assigned < dangerous_count
            dangerous_assigned += 1 if is_dangerous else 0

            if is_dangerous:
                height = np.random.uniform(16, 24)
                crown_radius = np.random.uniform(4, 6)
            else:
                height = np.random.uniform(5, 14)
                crown_radius = np.random.uniform(2, 4.5)

            nearest_line_pt = None
            if is_dangerous:
                dists = np.sqrt(
                    (all_line_coords[:, 0] - base_x) ** 2 +
                    (all_line_coords[:, 1] - base_y) ** 2
                )
                nearest_idx = np.argmin(dists)
                nearest_line_pt = all_line_coords[nearest_idx]

            tree_points, meta = self._generate_tree(
                base_x=base_x,
                base_y=base_y,
                height=height,
                crown_radius=crown_radius,
                point_count=random.randint(150, 300),
                is_dangerous=is_dangerous,
                nearest_line_point=nearest_line_pt,
            )
            tree_points_list.append(tree_points)
            tree_meta_list.append(meta)

        return tree_points_list, tree_meta_list

    def _generate_noise(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Tuple[float, float],
        count: int = 80,
    ) -> List[Dict]:
        points = []
        x_min, x_max = x_range
        y_min, y_max = y_range
        z_min, z_max = z_range

        for _ in range(count):
            points.append({
                "x": round(float(np.random.uniform(x_min, x_max)), 4),
                "y": round(float(np.random.uniform(y_min, y_max)), 4),
                "z": round(float(np.random.uniform(z_min, z_max)), 4),
                "intensity": random.uniform(0, 255),
                "classification": 0,
                "is_noise": True,
            })
        return points

    def _generate_weeds(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        count: int = 120,
    ) -> List[Dict]:
        points = []
        x_min, x_max = x_range
        y_min, y_max = y_range

        for _ in range(count):
            points.append({
                "x": round(float(np.random.uniform(x_min, x_max)), 4),
                "y": round(float(np.random.uniform(y_min, y_max)), 4),
                "z": round(float(np.random.uniform(0.1, 1.2)), 4),
                "intensity": random.uniform(50, 100),
                "classification": 5,
                "is_weed": True,
            })
        return points

    def _generate_birds(
        self,
        count: int = 3,
        x_range: Tuple[float, float] = (50, 150),
        y_range: Tuple[float, float] = (20, 60),
        z_range: Tuple[float, float] = (15, 30),
        points_per_bird: int = 4,
    ) -> List[Dict]:
        points = []
        x_min, x_max = x_range
        y_min, y_max = y_range
        z_min, z_max = z_range

        for _ in range(count):
            cx = np.random.uniform(x_min, x_max)
            cy = np.random.uniform(y_min, y_max)
            cz = np.random.uniform(z_min, z_max)

            for _ in range(points_per_bird):
                points.append({
                    "x": round(float(cx + np.random.normal(0, 0.15)), 4),
                    "y": round(float(cy + np.random.normal(0, 0.15)), 4),
                    "z": round(float(cz + np.random.normal(0, 0.15)), 4),
                    "intensity": random.uniform(120, 180),
                    "classification": 0,
                    "is_bird": True,
                })
        return points

    def _generate_infrared_matrix(
        self,
        height: int = 120,
        width: int = 160,
        lines_count: int = 3,
    ) -> np.ndarray:
        matrix = np.zeros((height, width), dtype=np.float64)
        matrix += np.random.normal(25, 8, (height, width))

        for phase in range(lines_count):
            line_y = int(height * 0.25 + phase * height * 0.2)
            line_intensity_base = 55 + phase * 8

            for x in range(width):
                sag = int(15 * np.sin(np.pi * x / width))
                y = line_y + sag
                for dy in range(-2, 3):
                    for dx in range(-1, 2):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < height and 0 <= xx < width:
                            dist = np.sqrt(dy**2 + dx**2)
                            intensity = line_intensity_base * np.exp(-dist * 0.5) + np.random.normal(0, 4)
                            matrix[yy, xx] = max(matrix[yy, xx], intensity)

        for _ in range(random.randint(3, 7)):
            tree_x = random.randint(0, width - 1)
            tree_y = random.randint(int(height * 0.55), height - 5)
            tree_h = random.randint(20, int(height * 0.35))
            tree_w = random.randint(10, 25)
            tree_intensity = random.randint(38, 52)

            for ty in range(tree_h):
                current_w = int(tree_w * np.sin(np.pi * ty / tree_h))
                for tx in range(-current_w, current_w + 1):
                    yy, xx = tree_y - ty, tree_x + tx
                    if 0 <= yy < height and 0 <= xx < width:
                        intensity = tree_intensity + np.random.normal(0, 5)
                        dist = np.sqrt((tx / max(current_w, 1))**2 + (ty / tree_h)**2)
                        matrix[yy, xx] = max(matrix[yy, xx], intensity * np.exp(-dist * 0.3))

        matrix += np.random.poisson(2, (height, width)).astype(np.float64) * 2
        matrix = np.clip(matrix, 0, 255)
        return matrix
