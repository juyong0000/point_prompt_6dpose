from fastsam import FastSAM, FastSAMPrompt
import torch
import numpy as np
import cv2
import time
import random
import pyrealsense2 as rs
import copy
from utils import *
import open3d as o3d
# import keyboard
import sys
import subprocess, signal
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


if __name__ == '__main__':
    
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

    pool        = Pool(mp.cpu_count(), init_worker)
    threadpool  = ThreadPool(processes = 100)
   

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


   
    pcd = o3d.geometry.PointCloud()
    pcd_list = []
    normals_list = []
    mesh_list = []

    rgb, depth = cam.stream()   

    start = time.perf_counter()
    rgb     =   rgb[80:360,150:470]
    depth   = depth[80:360,150:470]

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
    
    
    mask_list = []
    # # everything prompt
    # ann = prompt_process.everything_prompt()
    ann = prompt_process.point_prompt(points=[[134, 88]], pointlabel=[1])

    # print(np.count_nonzero(ann[0,:,:]))
    # ann = np.array(ann)

    # ann = ann.cpu().numpy()
    # print(np.shape(ann))
    # print(np.count_nonzero(ann[0,:,:]))
    # print(np.where(ann[:,:,:] == 1))

    # for i in range(np.shape(ann)[0]):
    #     mask_list.append(np.where(ann[i,:,:] == 0))
    #     # print(np.where(ann[i,:,:] == 1))
    #     print(np.shape((np.where(ann[i,:,:] == 1))))
    #     print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
    # for i in range (5):
    #     for j in range(8):
    #         ann = prompt_process.point_prompt(points=[[5+40*(i), 40*(j)]], pointlabel=[1])
    #         mask_list.append(np.where(ann[0,:,:] == 0))
        

    # img_list = []
    annotation_list=[]
    mask = []


    # print("mask",len(mask))
    # img,annotation = prompt_process.plot_to_result(rgb, annotations=np.array([ann_tot]))

    img,annotation = prompt_process.plot_to_result(rgb, annotations=ann)
    cv2.circle(img,(134,88),5,(0,255,0),thickness=2)
    cv2.putText(rgb, f'FPS: {int(fps)}', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow('frame', rgb)
    cv2.imshow('img', img)
    cv2.imshow('depth', depth*1000)

    # for i in range (3):
        # rgb[mask[:][0],mask[:][1]] = 0
        # depth[mask_t[i][:][0],mask_t[i][:][1]] = 0
    
    pose = 0
    start = time.time()
    if pose == 1:
        

        for i in range (np.shape(ann)[0]):
            
            depth_img_for_pcd = copy.deepcopy(depth)
            depth_img_for_pcd[mask_list[i]] = 0
            depth_o3d = o3d.geometry.Image(np.uint16(depth_img_for_pcd))
            pcd_temp = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, cam.intrinsic_o3d, depth_scale=1000.0)
            # print(len(np.asarray(pcd_temp.points)))
            if len(np.asarray(pcd_temp.points)) < 500:
                continue
            pcd_temp = pcd_temp.voxel_down_sample(voxel_size = 0.004)
            pcd_temp.estimate_normals() 
            inner_result = np.inner(pcd_temp.normals,[0,0,-1])
            # o3d.visualization.draw_geometries([pcd_temp]) 
            false_idx = np.where(inner_result > -0.5)
            
            xyz_temp = np.asarray(pcd_temp.points)
            
            xyz  = np.delete(xyz_temp, false_idx, 0)
            
            pcd_temp.points = o3d.utility.Vector3dVector(xyz)
            # o3d.visualization.draw_geometries([pcd_temp]) 
            
            # xyz = np.asarray(pcd_temp.points)
            pcd_temp = shape_recog.outliers_removal(pcd_temp, no_neighbors = 30, std_ratio = 1.0, vis = False)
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
    
        print("len",len(geometry))
        for k in range(len(geometry)):

            if geometry[k]['type'] == "Non-primitive shape":
                non_primitive_id = geometry[k]["cluster_number"]
                # box = o3d.geometry.PointCloud.get_oriented_bounding_box(pcd_list_for_box[non_primitive_id])
                # box.color = (1,0,0)
                # mesh_list.append(box)
                # print(geometry[k]["cluster_number"])
                
                continue

            
            T_camera_object = geometry[k]["refined"]["T"]
            
            # print(T_camera_object)
            if geometry[k]["type"] == "cylinder":
                T_camera_object = T_camera_object.dot(t_init)
                
                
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
            if geometry[k]["type"] == "plane":
                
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

            if geometry[k]["type"] == "sphere":

                r = abs(geometry[k]["refined"]["model"][3,0])
        
                sphere = o3d.geometry.TriangleMesh.create_sphere(radius=float(r),resolution = 100)
                sphere_rot = copy.deepcopy(sphere).transform(T_camera_object)
                sphere_rot.paint_uniform_color([0,1,0])
                s_f = o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)
                s_f.transform(T_camera_object)
                mesh_list.append(sphere_rot)
                mesh_list.append(s_f)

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





    # o3d.visualization.draw_geometries([pcd]) 
    cv2.destroyAllWindows()

    # cap.release()