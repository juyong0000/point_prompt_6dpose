#!/usr/bin/env python3 
from fastsam import FastSAM, FastSAMPrompt
import torch
import numpy as np
import rospy
import cv2
import time
import random
import pyrealsense2 as rs
import copy
import os
from utils import *
import open3d as o3d
# import keyboard
import glob
import sys
import subprocess, signal
sys.path.append(os.path.join(os.path.dirname(__file__), "shape_matching", "shape_recognition"))
# print("Current working directory:", os.getcwd())
# print("Files in directory:", os.listdir('.'))
# sys.path.append("shape_matching/shape_recognition")
# sys.path.append("")
from shape_recog_for_vis import Shape_recognition
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
import multiprocessing as mp
import logging
from SO3 import SO3
from SE3 import SE3

from std_msgs.msg import UInt8
from shelf_picking_fastsam.msg import Pose, MultiPose
from scipy.spatial.transform import Rotation as R
import math
import matplotlib.pyplot as plt

def command_callback(data):
    global start_command
    print("INFO: CALLBACK SIGNAL DETECTED", data.data)
    start_command = data.data

def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
class fast:
    def __init__(self, cfg):
        
        self.cfg = cfg
        self.context = rs.context()
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.align = rs.align(rs.stream.color)
        self.spatial_filter = rs.spatial_filter()
        self.hole_filling_filter = rs.hole_filling_filter(0)
        self.temporal = rs.temporal_filter()
        self.depth_to_disparity = rs.disparity_transform(True)
        self.disparity_to_depth = rs.disparity_transform(False)

        pipeline_wrapper = rs.pipeline_wrapper(self.pipeline)
        pipeline_profile = self.config.resolve(pipeline_wrapper)
        device = pipeline_profile.get_device()
        self.device_product_line = str(device.get_info(rs.camera_info.product_line))

        print(self.device_product_line + " is ready")
        self.device_name = device.get_info(rs.camera_info.name).replace(" ", "_")
        self.device_name = self.device_name + "_" + device.get_info(rs.camera_info.serial_number)

        if self.device_product_line == 'L500':
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        
        else:
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

        self.profile = self.pipeline.start(self.config)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        print("Depth Scale is: " , self.depth_scale)


    def stream(self):
        
        frames = self.pipeline.wait_for_frames()
        frames = self.align.process(frames)
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()



        ## filter depth frame
        depth_frame = self.depth_to_disparity.process(depth_frame)

        depth_frame = self.spatial_filter.process(depth_frame)
        # depth_frame = self.hole_filling_filter.process(depth_frame)
        depth_frame = self.temporal.process(depth_frame)
        depth_frame = self.disparity_to_depth.process(depth_frame)
        # colored_depth_frame = self.colorizer.colorize(depth_frame)
        depth = np.asanyarray(depth_frame.get_data()) * self.depth_scale * 1000

        self.color_image = np.asanyarray(color_frame.get_data())

        self.color_intrinsic = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.depth_intrinsic = self.profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.fx = self.color_intrinsic.fx
        self.fy = self.color_intrinsic.fy
        self.ppx = self.color_intrinsic.ppx
        self.ppy = self.color_intrinsic.ppy
        print("fx, fy, ppx, ppy: ", self.fx, self.fy, self.ppx, self.ppy)
        self.intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(640, 480, self.fx, self.fy, self.ppx, self.ppy)
        # self.colored_depth_image = np.asanyarray(colored_depth_frame.get_data())
        # self.depth_image = np.asanyarray(depth_frame.get_data())

        return self.color_image, depth
def kcb():         
    print("asdasdasdasdasdasdasdasdasdasdasdas")
    # def create_prompt(self):


# model = FastSAM('FastSAM-x.pt')

if __name__ == '__main__':
    
    save_index = 1
    start_command = 1
    
    rospy.init_node('shelf_picking_fastsam', anonymous=True)
    rate = rospy.Rate(2)
    
    rospy.Subscriber('/start_command', UInt8, command_callback)
    detector_nd = rospy.Publisher('grasp_point', MultiPose, queue_size=10)
    multiple_grasp_msg = MultiPose()
    grasp_msg = Pose()
    grasp_msg_set = []
    
    T_base_camera =     np.array([ [0.99948806,  0.03083259,  0.00854268, 0.59208416 ],
                                    [0.03073193, -0.99945949,  0.01167397, 0.30110935],
                                    [0.00889801, -0.01140546, -0.99989537, 0.90241591],
                                    [0.        ,  0.        ,  0.        , 1.        ] ] )
    logger   =   logging.getLogger("virtual_observer")
    logger.setLevel(logging.DEBUG)

    voxel_size                                         = 0.003
    scales                                             = np.linspace(1.5, 7.0, num=30, endpoint=False).tolist()
    optim_config_params                                = {}

    optim_config_params["scales"]                      = scales
    optim_config_params["voxel_size"]                  = voxel_size

    optim_config_params["sphere"]                   = {}
    optim_config_params["sphere"]["damping_factor"] = 10
    optim_config_params["sphere"]["c"]              = 2
    optim_config_params["sphere"]["threshold"]      = 10e-7

    optim_config_params["cylinder"]                    = {}
    optim_config_params["cylinder"]["damping_factor"]  = 20
    optim_config_params["cylinder"]["c"]               = 2
    optim_config_params["cylinder"]["threshold"]       = 10e-7

    pool        = Pool(mp.cpu_count(), init_worker)
    threadpool  = ThreadPool(processes = 100)
    cfg = []
    # cam = KinectCamera(cfg)
    cam = fast(cfg)

    # model = FastSAM('./weights/FastSAM.pt')
    model = FastSAM('FastSAM-x.pt')
    print("check",torch.cuda.is_available())
    
    DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print(DEVICE)
    shape_recog = Shape_recognition()

    count = 0
    # vis = o3d.visualization.VisualizerWithKeyCallback()
    
    # vis.create_window(window_name="6d pose estimation")

    # vis.register_key_callback(65,kcb())
    # view_ctl = vis.get_view_control()

    # view_ctl.set_zoom(0.1)  # Adjust zoom if needed
    # 180 degrees rotation around x-axis
    # vis.update_geometry()
    # vis.poll_events()
    # vis.update_renderer()

    while not rospy.is_shutdown():
        
        if start_command == 1:
            start_stream = time.perf_counter()
            rgb, depth = cam.stream()
            end_stream = time.perf_counter()
            print(f"INFO: Camera streaming took: {end_stream - start_stream:.4f} seconds")
            # cv2.namedWindow('rgb image')
            # cv2.namedWindow('depth image')
            key = ord('p')
        
        else:
            continue
        

    # while 1:
        count += 1 
        pcd = o3d.geometry.PointCloud()
        pcd_list = []
        normals_list = []
        mesh_list = []

        start_stream = time.perf_counter()
        rgb, depth = cam.stream()
        end_stream = time.perf_counter()
        print(f"INFO: Camera streaming took: {end_stream - start_stream:.4f} seconds")
        # cv2.imshow('frame', rgb)  
        # print(rgb[480,640])
        
        temp_rgb = copy.deepcopy(rgb)
        
        # rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # rgb[150:405, 90:570] = temp_rgb[150:405, 90:570]
        
        # rgb[0:150, :] = (128,50,0)
        # rgb[75:150, :] = (50,150,60)
        # rgb[405:480, :] = (60,50,80)
        # rgb[:, 0:90] = (128,150,255)
        # rgb[:, 45:90] = (128,150,35)
        # rgb[:, 80:90] = (180,180,180)
        # rgb[:, 570:640] = (12,50,150)
        # rgb[:, 570:600] = (180,180,180)
        
        # depth[0:150, :] = 980
        # depth[400:480, :] = 980
        # depth[:, 0:90] = 980
        # depth[:, 565:640] = 980

        rng = np.random.default_rng()

        # rgb[0:150, :]     = rng.integers(0, 256, size=(150, 640, 3), dtype=np.uint8)
        # rgb[75:150, :]    = rng.integers(0, 256, size=(75,  640, 3), dtype=np.uint8)
        # rgb[405:480, :]   = rng.integers(0, 256, size=(75,  640, 3), dtype=np.uint8)

        # rgb[:, 0:90]      = rng.integers(0, 256, size=(480, 90, 3),  dtype=np.uint8)
        # rgb[:, 45:90]     = rng.integers(0, 256, size=(480, 45, 3),  dtype=np.uint8)
        # rgb[:, 80:90]     = rng.integers(0, 256, size=(480, 10, 3),  dtype=np.uint8)
        # rgb[:, 570:640]   = rng.integers(0, 256, size=(480, 70, 3),  dtype=np.uint8)
        # rgb[:, 570:600]   = rng.integers(0, 256, size=(480, 30, 3),  dtype=np.uint8)

        # ---- Depth --------------------------------------------------
        # pick a realistic sensor range—for example 950-1000 mm
        depth_range = (500, 1000)            # (min, max) in mm
        depth[0:150, :]   = rng.integers(*depth_range, size=(150, 640)).astype(depth.dtype)
        depth[400:480, :] = rng.integers(*depth_range, size=(80,  640)).astype(depth.dtype)
        depth[:, 0:90]    = rng.integers(*depth_range, size=(480, 90)).astype(depth.dtype)
        depth[:, 570:640] = rng.integers(*depth_range, size=(480, 70)).astype(depth.dtype)
        
        # rgb     =   rgb[150:405,90:570]
        # depth   = depth[150:405,90:570]
        cv2.imshow('frame', rgb)
        start = time.perf_counter()
            
        k = cv2.waitKey(1)
        if k == 27: # esc
            cv2.destroyAllWindows()
            
        depth_mask = np.where(depth > 900)
        depth[depth_mask] = 0

######
        start_fastsam = time.perf_counter()
        everything_results = model(
            source=rgb,
            device=DEVICE,
            retina_masks=True,
            imgsz=1024,
            conf=0.45,
            iou=0.9,
        )
        end_fastsam = time.perf_counter()
        print(f"INFO: FastSAM inference took: {end_fastsam - start_fastsam:.4f} seconds")

        end = time.perf_counter()
        total_time = end - start
        fps = 1 / total_time

        prompt_process = FastSAMPrompt(rgb, everything_results, device=DEVICE)

        mask_list = []
        mask_list_np = []
        start_prompt = time.perf_counter()
        # for i in range (20):
        #     for j in range(10):
        #         # ann  = prompt_process.point_prompt(points=[[100+24*(i), 165+25*(j)]], pointlabel=[1])
        #         ann  = prompt_process.point_prompt(points=[[150+22*(i), 150+20*(j)]], pointlabel=[1])
        for i in range (30):
            for j in range(6):
                ann  = prompt_process.point_prompt(points=[[150+13*(i), 150+40*(j)]], pointlabel=[1])
                # print(np.shape(ann))
        #         mask_list_np.append(np.asarray(np.where(ann[0,:,:] == 0)))
                mask_list.append(np.where(ann[0,:,:] == 0))
        end_prompt = time.perf_counter()
        print(f"INFO: Point prompting loop took: {end_prompt - start_prompt:.4f} seconds")

        ## === [A] 1차 마스크 정제 (morphology) === ##
        start_refine = time.perf_counter()
        raw_mask = (ann[0] == 0).astype(np.uint8)      # 1-채널 0/1 마스크
        kernel = np.ones((7, 7), np.uint8)
        refined = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN,  kernel)
        refined = cv2.morphologyEx(refined,  cv2.MORPH_CLOSE, kernel)

        ## === [B] 2차 마스크 정제 (depth edge) === ##
        depth_edges = cv2.Laplacian(depth, cv2.CV_64F)
        edge_thresh = (np.abs(depth_edges) > 2.0).astype(np.uint8)
        refined[edge_thresh == 1] = 0                  # 경계 주변 제거
        end_refine = time.perf_counter()
        print(f"INFO: Mask refinement took: {end_refine - start_refine:.4f} seconds")

        if refined.sum() < 200:   # 너무 작은 trash mask 제거
            continue

        mask_list.append(np.where(refined == 1))

        # ann = prompt_process.point_prompt(points=[[433, 236]], pointlabel=[1])
        # mask_list_np.append(np.asarray(np.where(ann[0,:,:] == 0)))
        # mask_list.append(np.where(ann[0,:,:] == 0))
        # print(type(mask_list[0])) 
        # print(type(mask_list_np[0]))
        print("first",len(mask_list)) 

        # # Visualize all masks generated by the point prompts
        # for idx, mask_indices in enumerate(mask_list):
        #     # Create a blank mask
        #     mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        #     mask[mask_indices] = 255  # Set mask pixels to 255

        #     # Create a color mask (red)
        #     color_mask = np.zeros_like(rgb)
        #     color_mask[:, :, 1] = mask  # blue channel

        #     # Blend the mask with the original image
        #     alpha = 0.9  # Transparency factor
        #     overlay = cv2.addWeighted(rgb, 1.0, color_mask, alpha, 0)

        #     # Show the result
        #     cv2.imshow(f'Segmentation Overlay {idx+1}/{len(mask_list)}', overlay)
        #     # key = cv2.waitKey(0)
        #     # cv2.destroyAllWindows()
        #     # if key == 27:  # ESC to break early
        #     # break

        def to_tuple(arr):
            """Convert a numpy array to a tuple of its elements."""
            return tuple(arr.flatten())

        def remove_duplicates(lst):
            seen = set()
            unique_lst = []
            
            for item in lst:
                # Convert 3D array to tuple
                item_array = np.array(item)
                item_tuple = to_tuple(item_array)
                
                if item_tuple not in seen:
                    unique_lst.append(item)
                    seen.add(item_tuple)
            
            return unique_lst
        
        start_dedup = time.perf_counter()
        # Call the function
        mask_list = remove_duplicates(mask_list)
        end_dedup = time.perf_counter()
        print(f"INFO: Duplicate mask removal took: {end_dedup - start_dedup:.4f} seconds")
        

        # Print the result
        print("final",len(mask_list))        

#######        
        # print("prompt",time.time()-start)

        pcd_list_for_box = []
        
        # cv2.putText(rgb, f'FPS: {int(fps)}', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # cv2.imshow('depth', depth*1000)
        
        t_cam = np.eye(4)
        t_cam[:4,:4] = [[1,0,0,0],
                        [0,-1,0,0],
                        [0,0,-1,0],
                        [0,0,0,1]]
        t_cam_2 = np.eye(4)
        t_cam_2[:4,:4] = [[-1,0,0,0],
                            [0,-1,0,0],
                            [0,0,1,0],
                            [0,0,0,1]]
        
        
        # res = glob.glob('./start*')
        # res = glob.glob('./start*yaml')
        
        # print("res",res)
        # if len(res) == 0:
        #     continue
        # else:    
        print(count)
        if count == 10:
            count = 0
            # os.system('rm '+res[0])
            continue
        

        start_pcd_loop = time.perf_counter()
        print("masklist",len(mask_list))


        for i in range (len(mask_list)):    
            
            depth_img_for_pcd = copy.deepcopy(depth)
            depth_img_for_pcd[mask_list[i]] = 0
            depth_o3d = o3d.geometry.Image(np.uint16(depth_img_for_pcd))
            pcd_temp = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, cam.intrinsic_o3d, depth_scale=1000.0)
            
            print(len(np.asarray(pcd_temp.points)))
            
            if len(np.asarray(pcd_temp.points)) > 32000:
                continue
            if len(np.asarray(pcd_temp.points)) < 1000:
                continue
            
            # print(len(np.asarray(pcd_temp.points)))
            pcd_temp = pcd_temp.voxel_down_sample(voxel_size = 0.003)
            # pcd_temp = pcd_temp.transform(t_cam@t_cam_2)
            pcd_temp.estimate_normals() 
            inner_result = np.inner(pcd_temp.normals,[0,0,-1])
            # o3d.visualization.draw_geometries([pcd_temp]) 
            false_idx = np.where(inner_result > -0.7)
            
            xyz_temp = np.asarray(pcd_temp.points)
            
            xyz  = np.delete(xyz_temp, false_idx, 0)
            
            pcd_temp.points = o3d.utility.Vector3dVector(xyz)
            # o3d.visualization.draw_geometries([pcd_temp]) 
            
            # xyz = np.asarray(pcd_temp.points)
            # print(pcd_temp)
            if len(np.asarray(pcd_temp.points)) < 140:
                continue
            
            # o3d.visualization.draw_geometries([pcd_temp]) 
            pcd_temp = shape_recog.outliers_removal(pcd_temp, no_neighbors = 90, std_ratio = 1.0, vis = False)
            # o3d.visualization.draw_geometries([pcd_temp]) 
            pcd_temp.estimate_normals()

            # pcd_temp, clusters, cluster_ids = shape_recog.clustering(pool, pcd_temp, eps = 0.005, min_points = 11, threshold = 300, no_neighbors = 30, vis = False)
            # pcd_temp.estimate_normals()
    
            o3d.geometry.PointCloud.orient_normals_towards_camera_location(pcd_temp)


            xyz = np.asarray(pcd_temp.points)
            
            pcd_list.append(xyz)

            normals = np.asarray(pcd_temp.normals)  
            normals_list.append(normals)
            
            # pcd_temp.paint_uniform_color([0.4,0.4,0.4])
            pcd += pcd_temp
            pcd_list_for_box.append(pcd_temp)
        end_pcd_loop = time.perf_counter()
        print(f"INFO: Point cloud processing loop took: {end_pcd_loop - start_pcd_loop:.4f} seconds")
    
        # o3d.visualization.draw_geometries([pcd]) 
        start_shape = time.perf_counter()
        geometry = shape_recog.shape_recognition(pool, threadpool, logger, pcd, pcd_list, len(pcd_list), normals_list, optim_config_params)
        end_shape = time.perf_counter()
        print(f"INFO: Shape recognition took: {end_shape - start_shape:.4f} seconds")

        # frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)

        t_init = np.eye(4)
        t_init[:4,:4] = [[0,0,1,0],
                        [0,1,0,0],
                        [-1,0,0,0],
                        [0,0,0,1]]


        # mesh_list.append(frame)

        mesh_list.append(pcd)
        only_frame = []
        object_data = []
        object_dataset = []

        print("len",len(geometry))
        start_obj_proc = time.perf_counter()
        for k in range(len(geometry)):
            # print("geometry: ",k)
            # print(geometry[k])

            if geometry[k]['type'] == "Non-primitive shape":
                non_primitive_id = geometry[k]["cluster_number"]
                box = o3d.geometry.PointCloud.get_oriented_bounding_box(pcd_list_for_box[non_primitive_id])
                box.color = (1,0,0)
                mesh_list.append(box)
                # print(geometry[k]["cluster_number"])
                
                continue

            
            # T_camera_object = np.dot(geometry[k]["refined"]["T"],t_cam)
            T_camera_object = geometry[k]["refined"]["T"]
            # print(T_camera_object)
            if geometry[k]["type"] == "cylinder":
                T_camera_object = T_camera_object.dot(t_init)
            
                
                r = abs(geometry[k]["cylinder_radius"])
                h = abs(geometry[k]['refined']['height'])
                # if r > 0.05:
                #     continue
                # print("cylinder")
                # print("radius : ",r)
                # print("height : ",h)
                # print("T_camera_object : ",T_camera_object)
                cylinder_frame = o3d.geometry.TriangleMesh.create_cylinder(radius=float(r), height=float(h), resolution = 100, split =4)

                cylinder_rot = copy.deepcopy(cylinder_frame).transform(t_init)
                
                cylinder_rot_fin = copy.deepcopy(cylinder_frame).transform(T_camera_object)
                cylinder_rot_fin.paint_uniform_color([0,0,1])
                c_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.15)
                c_f.transform(T_camera_object)
                mesh_list.append(cylinder_rot_fin)
                # mesh_list.append(c_f)
                only_frame.append(c_f)
                
                object_data = [
                    {
                        'type': 'cylinder',
                        'radius': r, #radius
                        'height': h, #height
                        'T_camera_object': T_camera_object
                    }
                ]
                
                object_dataset.append(object_data)
                
            if geometry[k]["type"] == "plane":
                
                length  = geometry[k]["refined"]["length"]
                width = geometry[k]["refined"]["width"]
                height = geometry[k]["refined"]["height"]
                # if width > 0.07:
                #     continue
                # if T_camera_object[0, 1] > 0.5:
                #     t_x2_1qd = np.eye(4) # align x axis to 1 quadrant
                #     t_x2_1qd[:4,:4] = [[-1,0,0,0],
                #                     [0,-1,0,0],
                #                     [0,0,1,0],
                #                     [0,0,0,1]]
                #     T_camera_object = T_camera_object.dot(t_x2_1qd)


                # if T_camera_object[2, 1] > 0.5:
                #     t_book = np.eye(4)
                #     t_book[:4,:4] = [[1,0,0,0],
                #                     [0,0,-1,0],
                #                     [0,1,0,0],
                #                     [0,0,0,1]]
                #     T_camera_object = T_camera_object.dot(t_book)


                para_list = [length, width]
                # print("plane")
                # print("length : ",length)
                # print("width : ",width)
                # print("T_camera_object : ",T_camera_object)
                # print(para_list)
                # if max(para_list) > 0.20:
                #     continue
                # T_camera_object[2, 3] = T_camera_object[2, 3] + height/2

                plane_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.15)
                plane_f.transform(T_camera_object)
                # mesh_list.append(plane_f)
                only_frame.append(plane_f)
                
                object_data = [
                    {
                        'type': 'plane',
                        'length': length,
                        'width': width,
                        'T_camera_object': T_camera_object
                    }
                ]
                
                object_dataset.append(object_data)

            if geometry[k]["type"] == "sphere":

                r = abs(geometry[k]["refined"]["model"][3,0])
                if r > 0.08:
                    continue
                sphere = o3d.geometry.TriangleMesh.create_sphere(radius=float(r),resolution = 100)
                sphere_rot = copy.deepcopy(sphere).transform(T_camera_object)
                sphere_rot.paint_uniform_color([0,1,0])
                s_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.15)
                s_f.transform(T_camera_object)
                mesh_list.append(sphere_rot)
                # mesh_list.append(s_f)
                only_frame.append(s_f)
                
            # object_data.append(result_object)
        
        # print("$$$$$$$$$$$$object_data",object_data)
            
        # print("visualize",time.time()-start)
        print(object_dataset)
        print('='*50)
        print("len",len(object_dataset))

        # Sort the list by the value of T_camera_object[1, 3]
        sorted_object_dataset = sorted(object_dataset,key=lambda x: (x[0]['type'] != 'cylinder', x[0]['T_camera_object'][1, 3]))
        # sorted_object_dataset = object_dataset
        # if sorted_object_dataset[0][0]['type'] != 'cylinder':
        #     # sorted_object_dataset = sorted(object_dataset,key=lambda x: (x[0]['length']/x[0]['width']))
        #     sorted_object_dataset = sorted(object_dataset,key=lambda x: x[0]['T_camera_object'][1, 3])
        # if sorted_object_dataset[0][0]['length']/sorted_object_dataset[0][0]['width'] > 4:
        #     sorted_object_dataset = sorted(object_dataset,key=lambda x: (abs(x[0]['T_camera_object'][0, 3])))
        end_obj_proc = time.perf_counter()
        print(f"INFO: Object data processing and sorting took: {end_obj_proc - start_obj_proc:.4f} seconds")
        print("len_sorted_object_dataset",len(sorted_object_dataset))
        for i in range(len(sorted_object_dataset)):
            print(i,sorted_object_dataset[i][0])
        
        print("len_mesh_list",len(mesh_list))
        # o3d.visualization.draw_geometries(mesh_list) # visualize the mesh_list (output of point cloud clustering)
        
        # # Function to save geometries in the specified directory
        def save_geometries(geometries, directory):
            for i, geometry in enumerate(geometries):
                if isinstance(geometry, o3d.geometry.PointCloud):
                    filename = os.path.join(directory, f"point_cloud_{i}.ply")
                    o3d.io.write_point_cloud(filename, geometry)
                    print(f"Saved PointCloud to {filename}")
                elif isinstance(geometry, o3d.geometry.TriangleMesh):
                    filename = os.path.join(directory, f"mesh_{i}.ply")
                    o3d.io.write_triangle_mesh(filename, geometry)
                    print(f"Saved TriangleMesh to {filename}")
                else:
                    print(f"Unsupported geometry type at index {i}: {type(geometry)}")

        # # Function to save geometries in the specified directory
        # def save_geometries(geometries, directory):
        #     for i, geometry in enumerate(geometries):
        #         if isinstance(geometry, o3d.geometry.PointCloud):
        #             filename = os.path.join(directory, f"point_cloud_{i}.ply")
        #             o3d.io.write_point_cloud(filename, geometry)
        #             print(f"Saved PointCloud to {filename}")
        #         elif isinstance(geometry, o3d.geometry.TriangleMesh):
        #             filename = os.path.join(directory, f"mesh_{i}.ply")
        #             o3d.io.write_triangle_mesh(filename, geometry)
        #             print(f"Saved TriangleMesh to {filename}")
        #         else:
        #             print(f"Unsupported geometry type at index {i}: {type(geometry)}")

        # # Function to create a trial directory and save geometries
        # def save_with_trial_directory(base_directory, trial_name, geometries):
        #     # Create the trial directory
        #     trial_directory = os.path.join(base_directory, trial_name)
        #     os.makedirs(trial_directory, exist_ok=True)
            
        #     # Save geometries to the trial directory
        #     save_geometries(geometries, trial_directory)
        #     print(f"Saved geometries to {trial_directory}")

        # # Define the base directory where you want to save files
        # base_directory = "/home/palm/catkin_ws/src/shelf_picking_fastsam/scripts/output_mesh_data"  # Replace with your desired path

        # # Define trial names or numbers
        # trial_names = ["trial1", "trial2", "trial3", "trial4", "trial5"]  # You can add as many trials as needed

        # # Example of saving with different trial directories
        # for trial_name in trial_names:
        #     # Example list of geometries to save (replace with your actual list of geometries)
        #     geometries_to_save = mesh_list + only_frame  # Replace with your actual geometries
        #     save_with_trial_directory(base_directory, trial_name, only_frame)
        #     save_with_trial_directory(base_directory, trial_name, mesh_list)
        
        
        
        # mesh_from_list = mesh_list
        # pcd_from_list = mesh_list[]
        # o3d.io.write_triangle_mesh("combined_mesh.ply", mesh_from_list)
        # o3d.io.write_point_cloud("combined_point_cloud.ply", pcd_from_list)            
        # if 

        # _rotation_for_flat = R.from_matrix(rotation_for_flat)
        # quat = _rotation_for_flat.as_quat()
        '''
        only for visualization
        '''
        start_vis = time.perf_counter()
        o3d.visualization.draw_geometries(mesh_list + only_frame)
        end_vis = time.perf_counter()
        print(f"INFO: Visualization window was open for: {end_vis - start_vis:.4f} seconds")

        # R = o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi, 0, 0])
        # # 모든 mesh에 회전 적용
        # for mesh in mesh_list:
        #     mesh.rotate(R, center=(0,0,0))
        # for frame in only_frame:
        #     frame.rotate(R, center=(0,0,0))
        # o3d.visualization.draw_geometries(mesh_list + only_frame)

        # for mesh in mesh_list:
        #     mesh.rotate(R, center=(0,0,0))
        # for frame in only_frame:
        #     frame.rotate(R, center=(0,0,0))
        
        # while True:  # Assuming you want this in a loop to keep waiting for key presses
        _key = cv2.waitKey(0)
        if _key == ord('s'):  # Wait for the 's' key

            cv2.destroyAllWindows()
            print("_key", _key)

            # Define the directory where you want to save files
            save_directory = f"/home/palm/catkin_ws/src/shelf_picking_fastsam/scripts/output_mesh_data/t_r{save_index}"
            # save_directory = "/home/palm/catkin_ws/src/shelf_picking_fastsam/scripts/output_mesh_data/t"+save_index
            # save_directory = str(save_directory)
            
            # Ensure the directory exists
            os.makedirs(save_directory, exist_ok=True)
            
            # Save all geometries in the list
            save_geometries(mesh_list, save_directory)
            save_geometries(only_frame, save_directory)
            
            if rgb.shape[-1] == 3:  # Check if there are 3 color channels
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)# Define the filenames
            
            rgb_filename = os.path.join(save_directory, "rgb_image.png")

            # Save the RGB image
            plt.imsave(rgb_filename, rgb)
        
            save_index += 1

            if sorted_object_dataset[0][0]['type'] == 'cylinder':
                grasp_msg.modality.data = "cylinder"
                
                grasp_msg.position.x = sorted_object_dataset[0][0]['T_camera_object'][0, 3]
                grasp_msg.position.y = sorted_object_dataset[0][0]['T_camera_object'][1, 3]
                grasp_msg.position.z = sorted_object_dataset[0][0]['T_camera_object'][2, 3]
                
                grasp_msg.grasp_width = 2*sorted_object_dataset[0][0]['radius']
                grasp_msg.grasp_depth = sorted_object_dataset[0][0]['height'] # This value might not be used 
                        
                # rotate the T matrix to EE frame
                
                # T_camera_object_temp = sorted_object_dataset[0][0]['T_camera_object']
                # T_cylinder = np.eye(4)
                # T_cylinder[:4,:4] = [[0,1,0,0],
                #                      [1,0,0,0],
                #                      [0,0,-1,0]
                #                      [0,0,0,1]]
                # _T_camera_object = T_camera_object_temp.dot(T_cylinder)


                if sorted_object_dataset[0][0]['T_camera_object'][2,0] < -0.5:
                    _T_camera_object = R.from_matrix(sorted_object_dataset[0][0]['T_camera_object'][:3,:3])
                    T_cylinder = np.eye(3)
                    T_cylinder[:3,:3] = [[0,1,0],
                                        [1,0,0],
                                        [0,0,-1]]
                    _T_camera_object = _T_camera_object*R.from_matrix(T_cylinder)
                    quat = _T_camera_object.as_quat()
                    
                    print("_T_camera_object",_T_camera_object)
                    print("quat",quat)
                    
                #     qx = grasp_msg.orientation.x = quat[0]
                #     qy = grasp_msg.orientation.y = quat[1]
                #     qz = grasp_msg.orientation.z = quat[2]
                #     qw = grasp_msg.orientation.w = quat[3]
                else:
                    print(" Cylinder ERROR "* 20)
                    
                qx = grasp_msg.orientation.x = 0
                qy = grasp_msg.orientation.y = 1/math.sqrt(2)
                qz = grasp_msg.orientation.z = -1/math.sqrt(2)
                qw = grasp_msg.orientation.w = 0
                
            elif sorted_object_dataset[0][0]['type'] == 'plane':
                grasp_msg.modality.data = "plane"
                
                grasp_msg.position.x = sorted_object_dataset[0][0]['T_camera_object'][0, 3]
                grasp_msg.position.y = sorted_object_dataset[0][0]['T_camera_object'][1, 3]
                grasp_msg.position.z = sorted_object_dataset[0][0]['T_camera_object'][2, 3]
                
                grasp_msg.grasp_width = sorted_object_dataset[0][0]['width']
                grasp_msg.grasp_depth = sorted_object_dataset[0][0]['length']  # it's bothering to make new msg for this value
                
                # rotating the object frame to EE frame
                # es
                if abs(sorted_object_dataset[0][0]['T_camera_object'][0,0]) > 1/math.sqrt(2):
                    print(" layed object " * 5)
                    _T_camera_object = R.from_matrix(sorted_object_dataset[0][0]['T_camera_object'][:3,:3])
                    print("_T_camera_object",_T_camera_object.as_matrix())
                    if _T_camera_object.as_matrix()[0][0] > 1/math.sqrt(2):
                        T_plane_s_laid = np.eye(3)
                        T_plane_s_laid[:3,:3] = [[-1,0,0],
                                                [0,-1,0],
                                                [0,0,1]]
                        _T_camera_object = _T_camera_object*R.from_matrix(T_plane_s_laid)
                        print("3333_T_camera_object",_T_camera_object.as_matrix())
                    
                    T_plane = np.eye(3)
                    T_plane[:3,:3] = [[1,0,0],
                                        [0,0,1],
                                        [0,-1,0]]
                    _T_camera_object = _T_camera_object*R.from_matrix(T_plane)
                    # rotating a and y axis to direct the negative direction
                    # if _T_camera_object[0][0]['T_camera_object'][0,0] > 1/math.sqrt(2) --> x axis is directed to positive () direction so rotate 180 degree

                    quat = _T_camera_object.as_quat()
                    
                    print("_T_camera_object_after",_T_camera_object.as_matrix())
                    print("quat",quat)
                    
                    qx = grasp_msg.orientation.x = quat[0]
                    qy = grasp_msg.orientation.y = quat[1]
                    qz = grasp_msg.orientation.z = quat[2]
                    qw = grasp_msg.orientation.w = quat[3]
                elif abs(sorted_object_dataset[0][0]['T_camera_object'][0,0]) < 1/math.sqrt(2):
                    print(" standing object " * 5)
                    _T_camera_object = R.from_matrix(sorted_object_dataset[0][0]['T_camera_object'][:3,:3])
                    print("_T_camera_object",_T_camera_object)
                    
                    T_plane = np.eye(3)
                    T_plane[:3,:3] = [[-1,0,0],
                                        [0,0,-1],
                                        [0,-1,0]]
                    _T_camera_object = _T_camera_object*R.from_matrix(T_plane)
                    quat = _T_camera_object.as_quat()
                    
                    print("_T_camera_object",_T_camera_object)
                    print("quat",quat)
                    
                    qx = grasp_msg.orientation.x = quat[0]
                    qy = grasp_msg.orientation.y = quat[1]
                    qz = grasp_msg.orientation.z = quat[2]
                    qw = grasp_msg.orientation.w = quat[3]

            # cv2.destroyAllWindows()
            grasp_msg_set.append(copy.deepcopy(grasp_msg))
            multiple_grasp_msg.grasp_poses = grasp_msg_set
            
            detector_nd.publish(multiple_grasp_msg)
            print("================ Sended data ================")
            print(sorted_object_dataset[0][0])
            print("================ Sended data ================")
            _key = 0
            
            continue
        
        else:
            continue    
        
        

        # seunghwan code
        # Extract dimensions and transformation matrix
        # print("object_data[0][0]['type']",object_data[0][0]['type'])
        # print("object_data[0]['type']",object_data[0]['type'])
        # length = object_data[0][0]['length']
        # width = object_data[0]['width']
        # transformation = object_data[0]['T_camera_object']

        # # Create a plane mesh
        # mesh_rush = o3d.geometry.TriangleMesh.create_box(width=width, height=length, depth=0.001)  # A very thin box as a plane

        # # Translate the mesh to align its center
        # mesh_rush.translate([-width / 2, -length / 2, 0])

        # # Apply the transformation matrix
        # mesh_rush.transform(transformation)

        # # Set the color for visualization
        # mesh_rush.paint_uniform_color([0.8, 0.3, 0.3])  # Example color

        # # Visualize the plane
        # o3d.visualization.draw_geometries([mesh_rush])
            

# Function to create and transform plane or cylinder
            # def create_geometry(obj):
            #     if obj['type'] == 'plane':
            #         length = obj['length']
            #         width = obj['width']
            #         # Create a plane mesh using a thin box
            #         plane = o3d.geometry.TriangleMesh.create_box(width=width, height=length, depth=0.001)
            #         plane.translate([-width / 2, -length / 2, 0])  # Center it
            #         plane.transform(obj['T_camera_object'])  # Apply transformation
            #         plane.paint_uniform_color([0.8, 0.3, 0.3])  # Example color
            #         geometries.append(plane)
            #     elif obj['type'] == 'cylinder':
            #         radius = obj['radius']
            #         height = obj['height']
            #         # Create a cylinder
            #         cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height)
            #         cylinder.translate([0, 0, 0])  # Center it
            #         cylinder.transform(obj['T_camera_object'])  # Apply transformation
            #         cylinder.paint_uniform_color([0.3, 0.3, 0.8])  # Example color
            #         geometries.append(cylinder)
                    
            # for group in object_data:
            #     for obj in group:
            #         create_geometry(obj)
                    
            
            
            
            

            # Visualize all geometries
            # o3d.visualization.draw_geometries(geometries)
            # for geo in mesh_list:
                
            #     vis.add_geometry(geo)

            # vis.poll_events()
            # vis.update_renderer()


            # # vis.run()
            # vis.clear_geometries()
            # for geo in mesh_list:
            #     vis.remove_geometry(geo)
            # torch.cuda.empty_cache()

        
        # if cv2.waitKey(1) &0xFF ==x ord('q'):
        #     break

    



    # o3d.visualization.draw_geometries([pcd]) 
        cv2.destroyAllWindows()

        # cap.release()