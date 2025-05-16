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

    
    cfg = []
    # cam = KinectCamera(cfg)

    cam = fast(cfg)
    
    model = FastSAM('FastSAM-x.pt')

    DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print(DEVICE)
  

    while 1:
        res = glob.glob('./start*')
        if len(res) == 0:
            continue
        else:    
            
            rgb, depth = cam.stream()   
      
            # rgb_image_path = 'rgb_image.png'
            # rgb_image = cv2.imread(rgb_image_path)

            # # Convert BGR to RGB
            # rgb_image_rgb = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
            # depth_image_path = 'depth_image.png'
            # depth_image = cv2.imread(depth_image_path, cv2.IMREAD_UNCHANGED)
            start = time.perf_counter()
            depth = depth*0.25
            cv2.imshow('frame', rgb)
            k = cv2.waitKey(1)
            if k == 27: # esc
                cv2.destroyAllWindows()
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
##

            # everything_results = model(
            #     source=rgb,
            #     device=DEVICE,
            #     retina_masks=True,
            #     imgsz=1024,
            #     conf=0.4,
            #     iou=0.9,
            # )
            
            
            
##           
            
            
            # print(everything_results[0].masks.shape)
            # print(everything_results[0].boxes.shape)
            # print(everything_results[0].boxes[0].xyxy.cpu().numpy())
            
            # for box in everything_results[0].boxes:
            #     box = box.xyxy.cpu().numpy()[0]
            #     print(box)
            #     cv2.rectangle(rgb, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)

            #everything_results = list(everything_results)
            
            #print(everything_results[0].masks.shape)
            
            
            """
            
            
            end = time.perf_counter()
            total_time = end - start
            fps = 1 / total_time

            prompt_process = FastSAMPrompt(rgb, everything_results, device=DEVICE)
            
            

            ann = prompt_process.point_prompt(points=[[point_prompt[0],point_prompt[1]]], pointlabel=[1])
          

            mask = np.where(ann[0,:,:] == 0)
            # print(mask)
            print(np.shape(mask))
         
            img,annotation = prompt_process.plot_to_result(rgb, annotations=ann)
            cv2.circle(img,(int(point_prompt[0]),int(point_prompt[1])),5,(0,255,0),thickness=2)
            # cv2.putText(rgb, f'FPS: {int(fps)}', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow('frame', rgb)
            cv2.imshow('img', img)
            cv2.waitKey(0)      
            
            
            """
            
            
            
            
            # cv2.imshow('depth', depth*1000)

            # for i in range (3):
                # rgb[mask[:][0],mask[:][1]] = 0
                # depth[mask_t[i][:][0],mask_t[i][:][1]] = 0


         
            torch.cuda.empty_cache()

            if cv2.waitKey(1) &0xFF == ord('q'):
                break
        os.system('rm '+res[0])        
    



    # o3d.visualization.draw_geometries([pcd]) 
    cv2.destroyAllWindows()

    # cap.release()