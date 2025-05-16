from fastsam import FastSAM, FastSAMPrompt
import torch
import numpy as np
import cv2
import time
import os
import random
import pyrealsense2 as rs
import copy
from utils import *
import open3d as o3d
# import keyboard
import glob
import yaml
import sys
import subprocess, signal
sys.path.append("/home/hand/catkin_ws/src/CoAS-Net")

from predict_for_pp import Predict_for_pp

sys.path.append("../test_uoais/shape_matching/shape_recognition")
sys.path.append("")
from shape_recognition import Shape_recognition
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
import multiprocessing as mp
import logging
from SO3 import SO3
from SE3 import SE3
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
        depth = np.asanyarray(depth_frame.get_data()) 

        self.color_image = np.asanyarray(color_frame.get_data())

        self.color_intrinsic = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.depth_intrinsic = self.profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.fx = self.color_intrinsic.fx
        self.fy = self.color_intrinsic.fy
        self.ppx = self.color_intrinsic.ppx
        self.ppy = self.color_intrinsic.ppy
        self.intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(640, 480, self.fx, self.fy, self.ppx, self.ppy)
        # self.colored_depth_image = np.asanyarray(colored_depth_frame.get_data())
        # self.depth_image = np.asanyarray(depth_frame.get_data())

        return self.color_image, depth


# model = FastSAM('FastSAM-x.pt')

if __name__ == '__main__':
    # vis = o3d.visualization.Visualizer()
    # vis.create_window()
    T_base_end =     np.array([ [ 1,  0,   0, -0.41],
                                    [0,  0,  -1, -0.715],
                                    [0,  1,   0, 0.765],
                                    [0,  0,   0, 1] ] )
    T_end_camera = np.array([   [ -1,  0,   0, 0],
                                [0,  0,   -1, 0],
                                [0,  -1,   0, 0],
                                [0,  0,   0, 1] ] )
    T_base_camera = np.array([[-0.04169015, -0.99836721,  0.03904918, 0.17192216 ],
                              [-0.99911458,  0.04143636, -0.00728639, -0.83450959],
                              [ 0.00565644, -0.03931838, -0.99921072,  0.88040647],  
                              [ 0.        ,  0.        ,  0.        ,  1.        ],])


    # cam_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)
    # cam_f.transform(T_base_camera)
    # base_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.4)
    
    # o3d.visualization.draw_geometries([cam_f,base_f])
    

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
    optim_config_params["cylinder"]["damping_factor"]  = 100
    optim_config_params["cylinder"]["c"]               = 2
    optim_config_params["cylinder"]["threshold"]       = 10e-7

    pool = Pool(mp.cpu_count(), init_worker)
    threadpool  = ThreadPool(processes = 100)
    cfg = []
    # cam = KinectCamera(cfg)
    
    predict = Predict_for_pp()
    cam = fast(cfg)
    

    # model = FastSAM('./weights/FastSAM.pt')
    model = FastSAM('FastSAM-x.pt')

    DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print(DEVICE)
    shape_recog = Shape_recognition()
    # with open('./start.yaml') as f:
    # # Load the YAML content into a Python data structure (usually a dictionary)
    #     yaml_data = yaml.load(f,Loader=yaml.FullLoader)

    # # Now, yaml_data contains the content of the YAML file
    # # print(yaml_data)

    while 1:
        res = glob.glob('./start*')
        if len(res) == 0:
            continue
        else:    
            pcd = o3d.geometry.PointCloud()
            pcd_list = []
            normals_list = []
            mesh_list = []

            rgb, depth = cam.stream()   
            point_prompt = predict.predict_suction_point(rgb,depth)
            print("final_prompt@@@@",point_prompt)
            # rgb_image_path = 'rgb_image.png'
            # rgb_image = cv2.imread(rgb_image_path)

            # # Convert BGR to RGB
            # rgb_image_rgb = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
            # depth_image_path = 'depth_image.png'
            # depth_image = cv2.imread(depth_image_path, cv2.IMREAD_UNCHANGED)
            start = time.perf_counter()
            depth = depth*0.25
            # print(rgb[0:10,:])
            # rgb[0:110,:] =   128
            # rgb[440:480,:] = 128
            # rgb[:,0:230] =    128
            # rgb[:,500:640] =  128
             
            # depth[0:110,:] =  0
            # depth[440:480,:] =0
            # depth[:,0:230] =  0
            # depth[:,500:640] =0
            
            # rgb     =   rgb[100:350,100:470]
            # depth   = depth[100:350,100:470]

            everything_results = model(
                source=rgb,
                device=DEVICE,
                retina_masks=True,
                imgsz=1024,
                conf=0.4,
                iou=0.9,
            )
            
            # print(everything_results[0].masks.shape)
            # print(everything_results[0].boxes.shape)
            # print(everything_results[0].boxes[0].xyxy.cpu().numpy())
            
            # for box in everything_results[0].boxes:
            #     box = box.xyxy.cpu().numpy()[0]
            #     print(box)
            #     cv2.rectangle(rgb, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)

            #everything_results = list(everything_results)
            
            #print(everything_results[0].masks.shape)
            
            end = time.perf_counter()
            total_time = end - start
            fps = 1 / total_time

            prompt_process = FastSAMPrompt(rgb, everything_results, device=DEVICE)
            
            

            ann = prompt_process.point_prompt(points=[[point_prompt[0],point_prompt[1]]], pointlabel=[1])
            print(np.shape(ann))

            mask = np.where(ann[0,:,:] == 0)
            # print(mask)
            print(np.shape(mask))
            # print("mask",len(mask))
            # img,annotation = prompt_process.plot_to_result(rgb, annotations=np.array([ann_tot]))
    
            img,annotation = prompt_process.plot_to_result(rgb, annotations=ann)
            # cv2.circle(img,(int(point_prompt[0]),int(point_prompt[1])),5,(0,255,0),thickness=2)
            # cv2.putText(rgb, f'FPS: {int(fps)}', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow('frame', rgb)
            cv2.imshow('img', img)
            cv2.waitKey(0)      
            # cv2.imshow('depth', depth*1000)

            # for i in range (3):
                # rgb[mask[:][0],mask[:][1]] = 0
                # depth[mask_t[i][:][0],mask_t[i][:][1]] = 0

            pose = 1
            start = time.time()
            if pose == 1:
                
                depth_img_for_pcd = copy.deepcopy(depth)

                depth_img_for_pcd[mask] = 0
                depth_o3d = o3d.geometry.Image(np.uint16(depth_img_for_pcd))
                pcd_temp = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, cam.intrinsic_o3d, depth_scale=1000.0)
                # print(len(np.asarray(pcd_temp.points)))
                if len(np.asarray(pcd_temp.points)) < 500:
                    continue
                pcd_temp = pcd_temp.voxel_down_sample(voxel_size = 0.002)
                pcd_temp.estimate_normals() 
                inner_result = np.inner(pcd_temp.normals,[0,0,-1])
                
                # o3d.visualization.draw_geometries([pcd_temp,camera]) 
                
                false_idx = np.where(inner_result > -0.5)
                
                xyz_temp = np.asarray(pcd_temp.points)
                
                xyz  = np.delete(xyz_temp, false_idx, 0)
                
                pcd_temp.points = o3d.utility.Vector3dVector(xyz)
                # o3d.visualization.draw_geometries([pcd_temp]) 
                
                # xyz = np.asarray(pcd_temp.points)
                pcd_temp = shape_recog.outliers_removal(pcd_temp, no_neighbors = 60, std_ratio = 1.0, vis = False)
                pcd_temp.estimate_normals()
                # o3d.visualization.draw_geometries([pcd_temp]) 
                
                o3d.geometry.PointCloud.orient_normals_towards_camera_location(pcd_temp)
                
                normals = np.asarray(pcd_temp.normals)  
                
                normals_list.append(normals)
                xyz = np.asarray(pcd_temp.points)
                pcd_list.append(xyz)
            
                pcd += pcd_temp
                # o3d.visualization.draw_geometries([pcd]) 
                time_seg = time.time()-start
                time_a = time.time()
                print("time_seg",time_seg)
                geometry = shape_recog.shape_recognition(pool, threadpool, logger, pcd, pcd_list, len(pcd_list), normals_list, optim_config_params)
                time_geo = time.time()-time_a
                print("time_geg",time_geo)
                frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)
                t_init = np.eye(4)
                t_init[:4,:4] = [[0,0,1,0],
                                [0,1,0,0],
                                [-1,0,0,0],
                                [0,0,0,1]]
                c2b = np.eye(4)
                c2b[:4,:4] =    [[1,0,0,    -0.25        ],
                                [0,1,0,     -0.25        ],
                                [0,0,1,     0.86790189 ],
                                [0,0,0,1                ]]
                
    
                mesh_list.append(pcd)
                # base = o3d.geometry.TriangleMesh.create_coordinate_frame(0.5)
                # mesh_list.append(base)
                camera = o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)
                # camera.transform(T_base_camera)
                mesh_list.append(camera)

                print("len",len(geometry))
                
                for k in range(len(geometry)):
                    
                    T_camera_object = geometry[k]["refined"]["T"]
                    
                    if geometry[k]['type'] == "Non-primitive shape":
                        non_primitive_id = geometry[k]["cluster_number"]
                        # box = o3d.geometry.PointCloud.get_oriented_bounding_box(pcd_list_for_box[non_primitive_id])
                        # box.color = (1,0,0)
                        # mesh_list.append(box)
                        # print(geometry[k]["cluster_number"])
                        
                        continue

                    
                    
                
                    # print(T_camera_object)
                    if geometry[k]["type"] == "cylinder":
                        T_camera_object = T_camera_object.dot(t_init)
                        T_base_object = T_base_camera.dot(T_camera_object)
                        
                        r = abs(geometry[k]["cylinder_radius"])
                        h = abs(geometry[k]['refined']['height'])


                        cylinder_frame = o3d.geometry.TriangleMesh.create_cylinder(radius=float(r), height=float(h), resolution = 100, split =4)

                        cylinder_rot = copy.deepcopy(cylinder_frame).transform(t_init)
                        cylinder_rot.paint_uniform_color([0,0,1])
                        cylinder_rot_fin = copy.deepcopy(cylinder_frame).transform(T_camera_object)
                        
                        c_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)
                        c_f.transform(T_camera_object)
                        mesh_list.append(cylinder_rot_fin)
            
                        mesh_list.append(c_f)
                        print("geometry : cylinder")
                        print("radius : ",r)
                        print("length : ", 0)
                        print("width : ", 0)
                        print("height : ",h)
                        # print("T_base_object : ",T_base_object)
                        print(T_base_object)
                        
                    if geometry[k]["type"] == "plane":
                        T_base_object = T_base_camera.dot(T_camera_object)
                        length  = geometry[k]["refined"]["length"]
                        width = geometry[k]["refined"]["width"]
                        height = geometry[k]["refined"]["height"]
        
                        para_list = [length, width, height]
                        para_list.sort()
                        X = para_list[0]
                        Y = para_list[1]
                        Z = para_list[2]

                        # T_camera_object[2, 3] = T_camera_object[2, 3] + height/2

                        plane_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)
                        plane_f.transform(T_camera_object)
                        mesh_list.append(plane_f)
                        print("geometry : plane")
                        print("radius : " , 0)
                        print("length : ",length)
                        print("width : ",width)
                        print("height : ",height)
                        # print("T_base_object : " ,T_base_object)
                        print(T_base_object)
                        
                    if geometry[k]["type"] == "sphere":

                        r = abs(geometry[k]["refined"]["model"][3,0])
            
                        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=float(r),resolution = 100)
                        sphere_rot = copy.deepcopy(sphere).transform(T_camera_object)
                        sphere_rot.paint_uniform_color([0,1,0])
                        s_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)
                        s_f.transform(T_camera_object)
                        mesh_list.append(sphere_rot)
                        mesh_list.append(s_f)
                        print("radius : ",r)
                        print("T_camera_object : " ,T_camera_object)
                o3d.visualization.draw_geometries(mesh_list) 


                # for geo in mesh_list:
                #     vis.add_geometry(geo)
                # vis.poll_events()
                # vis.update_renderer()
                # for geo in mesh_list:
                #     vis.remove_geometry(geo)
                torch.cuda.empty_cache()

            if cv2.waitKey(1) &0xFF == ord('q'):
                break
        os.system('rm '+res[0])        
    



    # o3d.visualization.draw_geometries([pcd]) 
    cv2.destroyAllWindows()

    # cap.release()