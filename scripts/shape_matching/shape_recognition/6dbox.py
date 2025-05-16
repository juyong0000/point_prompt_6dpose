import open3d as o3d
import numpy as np

pcd = o3d.io.read_point_cloud("tilted_box.pcd")

# print(pcd)
frame =  o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)
box = o3d.geometry.PointCloud.get_oriented_bounding_box(pcd)
box.color = (1,0,0)
o3d.visualization.draw_geometries([pcd,box,frame])