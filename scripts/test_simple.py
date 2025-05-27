import open3d as o3d
import numpy as np

def create_pose_matrix(origin, direction):
    z = direction / np.linalg.norm(direction)
    up = np.array([0, 0, 1]) if abs(z[2]) < 0.9 else np.array([0, 1, 0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack((x, y, z))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = origin
    return T

def make_cylinder_with_axis(radius, height, origin, direction, color, axis_size=0.1):
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height, resolution=100, split=4)
    cyl.compute_vertex_normals()
    # cyl.paint_uniform_color(color)
    T = create_pose_matrix(origin, direction)
    cyl.transform(T)
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size)
    axis.transform(T)
    return cyl, axis

# 방향 벡터
Z = np.array([0, 0, 1])      # 해머 헤드 방향 (세로)
X = np.array([1, 0, 0])      # 손잡이 방향 (수평)

# ▶ 해머 머리 (짧고 굵음, 수직)
origin_head = np.array([0.0, 0.0, 0.0])
cyl_head, axis_head = make_cylinder_with_axis(
    radius=0.035, height=0.11,
    origin=origin_head, direction=Z,
    color=[0.2, 0.2, 0.2],
    axis_size=0.1
)

# ▶ 손잡이 (가늘고 김, 수평으로 오른쪽 뻗음)
origin_handle = origin_head + np.array([0.0, 0.0, 0]) + np.array([0.2, 0.0, 0.0])
cyl_handle, axis_handle = make_cylinder_with_axis(
    radius=0.015, height=0.35,
    origin=origin_handle, direction=X,
    color=[0.6, 0.4, 0.2],
    axis_size=0.1
)

# ▶ 시각화
o3d.visualization.draw_geometries([
    cyl_head, axis_head,
    cyl_handle, axis_handle
])
