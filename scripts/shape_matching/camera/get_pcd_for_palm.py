import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import os

#########################
# ROI polygon in pixels
#########################
roi_pts = np.array([
    # [78, 180],   # top-left
    # [550, 180],  # top-right
    # [550, 400],  # bottom-right
    # [78, 400],   # bottom-left
    [165, 180],   # top-left
    [475, 180],  # top-right
    [475, 400],  # bottom-right
    [165, 400],   # bottom-left
], dtype=np.int32)

#########################
# Initialize RealSense
#########################
pipeline = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipeline.start(cfg)

align = rs.align(rs.stream.color)

pc = rs.pointcloud()

#########################
# Open3D Visualizer
#########################
pcd = o3d.geometry.PointCloud()
vis = o3d.visualization.Visualizer()
vis.create_window("ROI PointCloud", width=640, height=480)
added = True

home_path = os.path.expanduser("~")
i = 1

print("Press 'r' to save point cloud, 'q' to quit.")

while True:
    frames = pipeline.wait_for_frames()
    frames = align.process(frames)

    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()
    if not depth_frame or not color_frame:
        continue

    # Generate the full point cloud
    pc.map_to(color_frame)
    points_rs = pc.calculate(depth_frame)

    # Convert to numpy array
    vtx = np.asanyarray(points_rs.get_vertices()).view(np.float32).reshape(-1,3)

    # Create mask
    depth_image = np.asanyarray(depth_frame.get_data())
    mask = np.zeros(depth_image.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [roi_pts], 255)

    mask_flat = mask.flatten()

    # Keep only points inside ROI
    vtx_roi = vtx[mask_flat > 0]

    # Keep only points with 0 < z <= 0.9 meters
    valid = (vtx_roi[:,2] > 0) & (vtx_roi[:,2] <= 0.85)
    vtx_roi = vtx_roi[valid]

    if len(vtx_roi) > 0:
        pcd.points = o3d.utility.Vector3dVector(vtx_roi)

    # Show RGB with ROI overlay
    color_image = np.asanyarray(color_frame.get_data())
    rgb_disp = color_image.copy()
    cv2.polylines(rgb_disp, [roi_pts], True, (0,255,0), 2)
    cv2.imshow("RGB with ROI", rgb_disp)

    key = cv2.waitKey(1)
    if key == ord('r'):
        i += 1
        filename = os.path.join(home_path, f'workspace_roi_{i}.ply')
        o3d.io.write_point_cloud(filename, pcd)
        print(f"Saved point cloud to {filename}")
    elif key == ord('q'):
        break

    if added:
        vis.add_geometry(pcd)
        added = False
    vis.update_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()

pipeline.stop()
cv2.destroyAllWindows()
vis.destroy_window()
