#!/usr/bin/env python3
"""
Interactive Point Prompt Segmentation with Shape Matching
Click on objects in RGB image to segment and estimate 6D pose using RealSense D455
"""

import cv2
import numpy as np
import open3d as o3d
from ultralytics import YOLO
import sys
import os
import copy
import pyrealsense2 as rs
import time

# Add paths for imports
sys.path.append("lib")  # For SO3, SE3, utils
sys.path.append("scripts/shape_matching/shape_recognition")
sys.path.append("scripts")

# Try to import shape_recognition (autowrap/Fortran - FAST)
# If fails, fallback to shape_recog_for_vis (lambdify/Python - SLOW)
try:
    from shape_recognition import Shape_recognition
    print("✅ Using shape_recognition.py (autowrap - Fortran compiled)")
except Exception as e:
    print(f"⚠️  shape_recognition.py failed ({e})")
    print("   Falling back to shape_recog_for_vis.py (lambdify - Python, slower)")
    from shape_recog_for_vis import Shape_recognition
from SO3 import SO3
from SE3 import SE3

class RealSenseCamera:
    """RealSense D455 Camera wrapper (based on test_ev.py)"""
    def __init__(self):
        self.context = rs.context()
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.align = rs.align(rs.stream.color)

        # Filters
        self.spatial_filter = rs.spatial_filter()
        self.hole_filling_filter = rs.hole_filling_filter(0)
        self.temporal = rs.temporal_filter()
        self.depth_to_disparity = rs.disparity_transform(True)
        self.disparity_to_depth = rs.disparity_transform(False)

        # Configure streams
        pipeline_wrapper = rs.pipeline_wrapper(self.pipeline)
        pipeline_profile = self.config.resolve(pipeline_wrapper)
        device = pipeline_profile.get_device()
        self.device_product_line = str(device.get_info(rs.camera_info.product_line))

        print(f"   {self.device_product_line} is ready")

        # Enable streams
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

        # Start pipeline
        self.profile = self.pipeline.start(self.config)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        # Get intrinsics
        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.color_intrinsic = color_stream.get_intrinsics()
        self.fx = self.color_intrinsic.fx
        self.fy = self.color_intrinsic.fy
        self.ppx = self.color_intrinsic.ppx
        self.ppy = self.color_intrinsic.ppy

        self.intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
            640, 480, self.fx, self.fy, self.ppx, self.ppy
        )

        print(f"   Camera intrinsics: fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.ppx:.2f}, cy={self.ppy:.2f}")
        print(f"   Depth scale: {self.depth_scale} (depth units to meters)")

        # Warm up: skip first 5 frames for camera stabilization
        print("   Warming up camera (skipping first 5 frames)...")
        import time
        for i in range(5):
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=5000)
                time.sleep(0.1)  # Small delay between frames
            except Exception as e:
                print(f"   Warning: Frame {i+1} failed: {e}")
        print("   Camera ready!")

    def stream(self):
        """Capture one frame from camera"""
        frames = self.pipeline.wait_for_frames()
        frames = self.align.process(frames)
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        # Apply filters to depth
        depth_frame = self.depth_to_disparity.process(depth_frame)
        depth_frame = self.spatial_filter.process(depth_frame)
        depth_frame = self.temporal.process(depth_frame)
        depth_frame = self.disparity_to_depth.process(depth_frame)

        # Convert to numpy arrays
        depth = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        return color_image, depth

    def stop(self):
        """Stop the pipeline"""
        self.pipeline.stop()


class InteractiveSegmentation:
    def __init__(self, model_path="FastSAM-x.pt"):
        """Initialize interactive segmentation with RealSense camera"""
        print("=" * 70)
        print("Interactive Point Prompt Segmentation (RealSense D455)")
        print("=" * 70)

        # Initialize camera
        print(f"\n📷 Initializing RealSense camera...")
        self.camera = RealSenseCamera()

        # Capture initial frame
        self.rgb, self.depth = self.camera.stream()

        print(f"   RGB shape: {self.rgb.shape}")
        print(f"   Depth shape: {self.depth.shape}, dtype: {self.depth.dtype}")
        print(f"   Depth range: {self.depth.min():.1f} - {self.depth.max():.1f} (raw units)")

        # Convert sample depth to meters for display
        sample_depth_m = self.depth[240, 320] * self.camera.depth_scale
        print(f"   Center pixel depth: {sample_depth_m:.3f} meters")

        # Load FastSAM model
        print(f"\n🤖 Loading FastSAM model: {model_path}")
        self.model = YOLO(model_path)

        # Initialize shape recognizer
        print("🔧 Initializing shape recognizer...")
        self.shape_recognizer = Shape_recognition()

        # Create multiprocessing pool for shape recognition
        import multiprocessing as mp
        from multiprocessing.pool import ThreadPool
        import logging

        # Matching test_ev.py configuration for optimal performance
        num_workers = mp.cpu_count()  # Use all available CPUs
        num_threads = 100  # test_ev.py uses 100 threads
        print(f"   Using {num_workers} worker processes and {num_threads} threads for shape recognition")
        self.pool = mp.Pool(processes=num_workers, initializer=Shape_recognition.init_worker)
        self.threadpool = ThreadPool(processes=num_threads)
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.WARNING)

        # Display image
        self.display_img = self.rgb.copy()
        self.window_name = "Click on objects to segment (Q to quit, SPACE to refresh)"

        # Click counter
        self.click_count = 0

        # Cache for FastSAM results (to avoid re-running on every click)
        self.cached_masks = None
        self.cached_results = None
        self.colors = [
            (0, 0, 255),    # Red
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 255, 255),  # Yellow
            (255, 0, 255),  # Magenta
            (255, 255, 0),  # Cyan
        ]

        # Use camera intrinsics
        self.intrinsics = self.camera.intrinsic_o3d

        # Run FastSAM on initial frame to cache results
        print("🔄 Running initial FastSAM segmentation...")
        self.run_fastsam_segmentation()

        print("\n✅ Initialization complete!")
        print("\n" + "=" * 70)
        print("Instructions:")
        print("=" * 70)
        print("  - SPACE: Capture new frame from camera")
        print("  - Click on any object to segment it")
        print("  - Each click will:")
        print("    1. Run FastSAM segmentation")
        print("    2. Extract point cloud")
        print("    3. Estimate 6D pose (shape matching)")
        print("    4. Show 3D visualization")
        print("  - Q: Quit")
        print("=" * 70)
        print()

    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks"""
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"\n{'=' * 70}")
            print(f"Click #{self.click_count + 1} at ({x}, {y})")
            print("=" * 70)

            # Draw click point
            color = self.colors[self.click_count % len(self.colors)]
            cv2.circle(self.display_img, (x, y), 5, color, -1)
            cv2.putText(self.display_img, f"#{self.click_count + 1}",
                       (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, color, 2)
            cv2.imshow(self.window_name, self.display_img)

            # Process the click
            self.process_click(x, y, self.click_count)

            self.click_count += 1

    def run_fastsam_segmentation(self):
        """Run FastSAM segmentation once and cache results"""
        fastsam_start = time.time()
        try:
            results = self.model(self.rgb, conf=0.4, iou=0.9, retina_masks=True)

            if len(results) == 0 or results[0].masks is None:
                print("   ❌ No masks detected!")
                self.cached_masks = None
                self.cached_results = None
                return False

            self.cached_masks = results[0].masks.data.cpu().numpy()
            self.cached_results = results
            fastsam_time = time.time() - fastsam_start
            print(f"   ✅ Detected {len(self.cached_masks)} masks (cached for fast access) - took {fastsam_time:.3f}s")
            return True

        except Exception as e:
            print(f"   ❌ FastSAM failed: {e}")
            self.cached_masks = None
            self.cached_results = None
            return False

    def process_click(self, x, y, idx):
        """Process a single click: segment, extract point cloud, estimate pose"""

        click_start_time = time.time()

        # Step 1: Use cached FastSAM results
        step1_start = time.time()
        print(f"\n🔍 Step 1: Using cached FastSAM segmentation...")

        if self.cached_masks is None:
            print("   ⚠️  No cached masks, running FastSAM...")
            if not self.run_fastsam_segmentation():
                return

        masks = self.cached_masks
        step1_time = time.time() - step1_start
        print(f"   ✅ Using {len(masks)} cached masks ({step1_time:.3f}s)")

        # Step 2: Find mask at clicked point
        step2_start = time.time()
        print(f"\n📍 Step 2: Finding mask at point ({x}, {y})...")

        # Get mask dimensions
        mask_h, mask_w = masks.shape[1:3]

        # Scale click coordinates to mask size
        mask_x = int(x * mask_w / self.rgb.shape[1])
        mask_y = int(y * mask_h / self.rgb.shape[0])

        # Find which mask contains this point
        selected_mask = None
        for i, mask in enumerate(masks):
            if mask[mask_y, mask_x] > 0.5:
                selected_mask = mask
                step2_time = time.time() - step2_start
                print(f"   ✅ Found mask #{i} ({step2_time:.3f}s)")
                break

        if selected_mask is None:
            print("   ❌ No mask found at this point!")
            return

        # Resize mask to original image size
        selected_mask = cv2.resize(
            selected_mask,
            (self.rgb.shape[1], self.rgb.shape[0])
        )

        # Step 3: Extract point cloud
        step3_start = time.time()
        print(f"\n☁️  Step 3: Extracting point cloud...")
        try:
            pcd = self.extract_point_cloud(selected_mask)

            if pcd is None or len(np.asarray(pcd.points)) == 0:
                print("   ❌ Failed to extract point cloud!")
                return

            num_points = len(np.asarray(pcd.points))
            step3_time = time.time() - step3_start
            print(f"   ✅ Extracted {num_points} points ({step3_time:.3f}s)")

        except Exception as e:
            print(f"   ❌ Point cloud extraction failed: {e}")
            return

        # Step 4: Estimate 6D pose using Shape_recognition
        step4_start = time.time()
        print(f"\n🎯 Step 4: Estimating 6D pose (shape recognition)...")
        try:
            # Pre-process point cloud (exactly matching test_ev.py workflow)
            preprocess_start = time.time()

            # 1. Voxel downsample with same size as test_ev.py
            t1 = time.time()
            pcd = pcd.voxel_down_sample(voxel_size=0.002)
            print(f"   [4.1] Voxel downsample: {time.time()-t1:.3f}s")

            # 2. Estimate normals
            t2 = time.time()
            pcd.estimate_normals()
            print(f"   [4.2] Estimate normals: {time.time()-t2:.3f}s")

            # 3. Filter by inner product with [0,0,-1] (remove points not facing camera)
            t3 = time.time()
            inner_result = np.inner(np.asarray(pcd.normals), [0, 0, -1])
            false_idx = np.where(inner_result > -0.5)[0]  # Points to remove

            xyz_temp = np.asarray(pcd.points)
            xyz = np.delete(xyz_temp, false_idx, 0)

            pcd.points = o3d.utility.Vector3dVector(xyz)

            if len(np.asarray(pcd.points)) > 0:
                # Recalculate normals after filtering
                normals_temp = np.asarray(pcd.normals)
                normals = np.delete(normals_temp, false_idx, 0)
                pcd.normals = o3d.utility.Vector3dVector(normals)

            print(f"   [4.3] Inner product filter: {time.time()-t3:.3f}s ({len(xyz)} points remaining, removed {len(false_idx)} points)")

            # 4. Remove statistical outliers (matching test_ev.py parameters)
            t4 = time.time()
            pcd = self.shape_recognizer.outliers_removal(
                pcd, no_neighbors=60, std_ratio=1.0, vis=False
            )
            print(f"   [4.4] Outlier removal: {time.time()-t4:.3f}s")

            # 5. Re-estimate normals after outlier removal
            t5 = time.time()
            pcd.estimate_normals()
            print(f"   [4.5] Re-estimate normals: {time.time()-t5:.3f}s")

            # 6. Orient normals towards camera
            t6 = time.time()
            o3d.geometry.PointCloud.orient_normals_towards_camera_location(pcd)
            print(f"   [4.6] Orient normals: {time.time()-t6:.3f}s")

            preprocess_time = time.time() - preprocess_start
            print(f"   → Total preprocessing: {preprocess_time:.3f}s")

            # Prepare for shape recognition (single cluster)
            xyz = np.asarray(pcd.points)
            normals = np.asarray(pcd.normals)

            pcd_list = [xyz]
            normals_list = [normals]

            # Optimization config parameters (matching test_ev.py exactly)
            optim_config_params = {
                "voxel_size": 0.003,
                "scales": np.linspace(1.5, 7.0, num=30, endpoint=False).tolist(),  # Same as test_ev.py
                "sphere": {
                    "damping_factor": 10,
                    "c": 2,
                    "threshold": 10e-7
                },
                "cylinder": {
                    "damping_factor": 100,
                    "c": 2,
                    "threshold": 10e-7
                }
            }

            print(f"   Point cloud after preprocessing: {len(xyz)} points")

            # Run shape recognition (matching test_ev.py API)
            shape_recog_start = time.time()
            print(f"   [4.7] Running shape recognition...")
            geometry = self.shape_recognizer.shape_recognition(
                self.pool,
                self.threadpool,
                self.logger,
                pcd,
                pcd_list,
                len(pcd_list),
                normals_list,
                optim_config_params
            )
            shape_recog_time = time.time() - shape_recog_start
            print(f"   [4.7] Shape recognition completed: {shape_recog_time:.3f}s")

            step4_time = time.time() - step4_start
            print(f"   → Total Step 4 time: {step4_time:.3f}s")

            if geometry and len(geometry) > 0:
                geom = geometry[0]
                print(f"   ✅ Shape recognition successful!")
                print(f"   Shape type: {geom.get('type', 'unknown')}")

                if 'refined' in geom:
                    refined = geom['refined']
                    if 'adherence' in refined:
                        print(f"   Adherence: {refined['adherence']:.3f}")
                    if 'T' in refined:
                        T = refined['T']
                        print(f"   Transformation matrix:")
                        for row in T:
                            print(f"   [{row[0]:7.4f}, {row[1]:7.4f}, {row[2]:7.4f}, {row[3]:7.4f}]")

                pose_result = geometry
            else:
                print("   ⚠️  Shape recognition returned no results")
                pose_result = None

        except Exception as e:
            print(f"   ⚠️  Shape recognition failed: {e}")
            import traceback
            traceback.print_exc()
            pose_result = None

        # Step 5: Visualize in 3D
        step5_start = time.time()
        print(f"\n🎨 Step 5: Visualizing in 3D...")
        self.visualize_3d(pcd, pose_result, idx)
        step5_time = time.time() - step5_start
        print(f"   ✅ 3D visualization completed ({step5_time:.3f}s)")

        # Step 6: Show segmentation overlay
        step6_start = time.time()
        self.show_segmentation_overlay(selected_mask, idx)
        step6_time = time.time() - step6_start

        # Total time
        total_click_time = time.time() - click_start_time
        print(f"\n{'='*70}")
        print(f"⏱️  TIMING SUMMARY:")
        print(f"   Step 1 (FastSAM cache):      {step1_time:.3f}s")
        print(f"   Step 2 (Find mask):          {step2_time:.3f}s")
        print(f"   Step 3 (Extract PCD):        {step3_time:.3f}s")
        print(f"   Step 4 (Shape recognition):  {step4_time:.3f}s")
        print(f"   Step 5 (3D visualization):   {step5_time:.3f}s")
        print(f"   Step 6 (Overlay):            {step6_time:.3f}s")
        print(f"   ━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"   TOTAL CLICK PROCESSING:      {total_click_time:.3f}s")
        print(f"{'='*70}")

    def extract_point_cloud(self, mask):
        """Extract point cloud from masked region (using proper depth_scale)"""
        # Create depth image with mask applied (set non-mask areas to 0)
        depth_img_for_pcd = copy.deepcopy(self.depth)

        # Invert mask (set masked area, zero out rest)
        mask_inv = np.where(mask < 0.5)
        depth_img_for_pcd[mask_inv] = 0

        # Convert to Open3D depth image (uint16)
        depth_o3d = o3d.geometry.Image(np.uint16(depth_img_for_pcd))

        # Calculate Open3D depth_scale from RealSense depth_scale
        # Open3D depth_scale = 1.0 / RealSense depth_scale
        # This converts depth units to meters
        o3d_depth_scale = 1.0 / self.camera.depth_scale

        # Create point cloud from depth image
        pcd = o3d.geometry.PointCloud.create_from_depth_image(
            depth_o3d,
            self.intrinsics,
            depth_scale=o3d_depth_scale
        )

        if len(np.asarray(pcd.points)) == 0:
            return None

        # Add colors from RGB
        # Create RGB image
        rgb_o3d = o3d.geometry.Image(self.rgb)

        # Create RGBD image
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d,
            depth_o3d,
            depth_scale=o3d_depth_scale,
            convert_rgb_to_intensity=False
        )

        # Create colored point cloud
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd,
            self.intrinsics
        )

        return pcd

    def print_pose_result(self, result):
        """Print pose estimation result"""
        print(f"\n   📊 Pose Estimation Result:")
        print(f"   Shape Type: {result.get('shape_type', 'UNKNOWN')}")

        if 'position' in result:
            pos = result['position']
            print(f"   Position (m): [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")

        if 'dimensions' in result:
            dims = result['dimensions']
            print(f"   Dimensions (m): {dims}")

        if 'transformation_matrix' in result:
            T = result['transformation_matrix']
            print(f"   Transformation Matrix:")
            for row in T:
                print(f"   [{row[0]:7.4f}, {row[1]:7.4f}, {row[2]:7.4f}, {row[3]:7.4f}]")

    def visualize_3d(self, pcd, pose_result, idx):
        """Visualize point cloud and pose in 3D (matching test_ev.py style)"""
        mesh_list = []

        # Add point cloud
        mesh_list.append(pcd)

        # Add camera coordinate frame
        camera = o3d.geometry.TriangleMesh.create_coordinate_frame(0.1)
        mesh_list.append(camera)

        # Add geometry visualization if available
        if pose_result is not None and len(pose_result) > 0:
            try:
                for k in range(len(pose_result)):
                    geom = pose_result[k]

                    # Skip non-primitive shapes
                    if geom['type'] == "Non-primitive shape":
                        print(f"   Skipping non-primitive shape")
                        continue

                    T_camera_object = geom["refined"]["T"]

                    # Cylinder
                    if geom["type"] == "cylinder":
                        # Transformation for cylinder orientation
                        t_init = np.eye(4)
                        t_init[:4, :4] = [[0, 0, 1, 0],
                                          [0, 1, 0, 0],
                                          [-1, 0, 0, 0],
                                          [0, 0, 0, 1]]

                        T_camera_object = T_camera_object.dot(t_init)

                        r = abs(geom["cylinder_radius"])
                        h = abs(geom['refined']['height'])

                        cylinder = o3d.geometry.TriangleMesh.create_cylinder(
                            radius=float(r), height=float(h), resolution=100, split=4
                        )
                        cylinder_rot = copy.deepcopy(cylinder).transform(t_init)
                        cylinder_rot.paint_uniform_color([0, 0, 1])
                        cylinder_fin = copy.deepcopy(cylinder).transform(T_camera_object)

                        c_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.1)
                        c_f.transform(T_camera_object)

                        mesh_list.append(cylinder_fin)
                        mesh_list.append(c_f)

                        print(f"   Cylinder - radius: {r:.4f}, height: {h:.4f}")

                    # Plane
                    elif geom["type"] == "plane":
                        length = geom["refined"]["length"]
                        width = geom["refined"]["width"]
                        height = geom["refined"]["height"]

                        plane_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.1)
                        plane_f.transform(T_camera_object)
                        mesh_list.append(plane_f)

                        print(f"   Plane - length: {length:.4f}, width: {width:.4f}, height: {height:.4f}")

                    # Sphere
                    elif geom["type"] == "sphere":
                        r = abs(geom["refined"]["model"][3, 0])

                        sphere = o3d.geometry.TriangleMesh.create_sphere(
                            radius=float(r), resolution=100
                        )
                        sphere_rot = copy.deepcopy(sphere).transform(T_camera_object)
                        sphere_rot.paint_uniform_color([0, 1, 0])

                        s_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.1)
                        s_f.transform(T_camera_object)

                        mesh_list.append(sphere_rot)
                        mesh_list.append(s_f)

                        print(f"   Sphere - radius: {r:.4f}")

            except Exception as e:
                print(f"   ⚠️  Failed to visualize geometry: {e}")
                import traceback
                traceback.print_exc()

        # Visualize
        o3d.visualization.draw_geometries(
            mesh_list,
            window_name=f"Object #{idx + 1} - 3D View",
            width=1280,
            height=720
        )

    def show_segmentation_overlay(self, mask, idx):
        """Show segmentation overlay on RGB image"""
        overlay = self.rgb.copy()
        color = self.colors[idx % len(self.colors)]

        # Create colored mask
        mask_colored = np.zeros_like(self.rgb)
        mask_colored[mask > 0.5] = color

        # Blend with original image
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)

        # Show
        cv2.imshow(f"Segmentation #{idx + 1}", overlay)
        cv2.waitKey(1000)  # Show for 1 second
        cv2.destroyWindow(f"Segmentation #{idx + 1}")

    def capture_new_frame(self):
        """Capture new frame from camera"""
        print("\n📷 Capturing new frame...")
        self.rgb, self.depth = self.camera.stream()

        self.display_img = self.rgb.copy()
        cv2.imshow(self.window_name, self.display_img)

        # Show depth info
        center_depth_m = self.depth[240, 320] * self.camera.depth_scale
        print(f"   ✅ New frame captured (center depth: {center_depth_m:.3f}m, range: {self.depth.min()}-{self.depth.max()} units)")

        # Run FastSAM on new frame
        print("🔄 Running FastSAM segmentation on new frame...")
        self.run_fastsam_segmentation()

    def run(self):
        """Run interactive segmentation"""
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        cv2.imshow(self.window_name, self.display_img)

        print("\n🚀 Interactive mode started!")
        print("   Press SPACE to capture new frame, click on objects to segment...")
        print()

        try:
            while True:
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == ord('Q') or key == 27:  # Q or ESC
                    break
                elif key == ord(' '):  # SPACE
                    self.capture_new_frame()

        finally:
            # Cleanup
            cv2.destroyAllWindows()
            self.camera.stop()
            self.pool.close()
            self.pool.join()
            self.threadpool.close()
            self.threadpool.join()

            print(f"\n✅ Total objects processed: {self.click_count}")
            print("\n" + "=" * 70)
            print("Session ended")
            print("=" * 70)


def main():
    # Model path
    model_path = "FastSAM-x.pt"

    # Check model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return

    # Run interactive segmentation with live camera
    try:
        app = InteractiveSegmentation(model_path)
        app.run()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
