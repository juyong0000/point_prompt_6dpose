"""
Python replacement for ROS messages (Pose and MultiPose)
This module replaces the ROS message definitions with pure Python classes
"""

class Point:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z

    def __repr__(self):
        return f"Point(x={self.x}, y={self.y}, z={self.z})"


class Quaternion:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.w = w

    def __repr__(self):
        return f"Quaternion(x={self.x}, y={self.y}, z={self.z}, w={self.w})"


class String:
    def __init__(self, data=""):
        self.data = data

    def __repr__(self):
        return f"String(data='{self.data}')"


class Pose:
    """
    Replacement for shelf_picking_fastsam.msg.Pose
    """
    def __init__(self):
        self.modality = String()
        self.material = String()
        self.position = Point()
        self.orientation = Quaternion()
        self.appr_angle = 0.0
        self.end_effector_rot_ang = 0.0
        self.grasp_width = 0.0
        self.grasp_depth = 0.0
        self.push_direction = 0.0
        self.finger_rot_angle = 0
        self.collision_refined = False
        self.target_cam = String()

    def to_dict(self):
        """Convert to dictionary for easy serialization"""
        return {
            'modality': self.modality.data,
            'material': self.material.data,
            'position': {'x': self.position.x, 'y': self.position.y, 'z': self.position.z},
            'orientation': {'x': self.orientation.x, 'y': self.orientation.y,
                           'z': self.orientation.z, 'w': self.orientation.w},
            'appr_angle': self.appr_angle,
            'end_effector_rot_ang': self.end_effector_rot_ang,
            'grasp_width': self.grasp_width,
            'grasp_depth': self.grasp_depth,
            'push_direction': self.push_direction,
            'finger_rot_angle': self.finger_rot_angle,
            'collision_refined': self.collision_refined,
            'target_cam': self.target_cam.data
        }

    def __repr__(self):
        return f"Pose(modality={self.modality.data}, position={self.position}, orientation={self.orientation})"


class MultiPose:
    """
    Replacement for shelf_picking_fastsam.msg.MultiPose
    """
    def __init__(self):
        self.grasp_poses = []

    def to_dict(self):
        """Convert to dictionary for easy serialization"""
        return {
            'grasp_poses': [pose.to_dict() for pose in self.grasp_poses]
        }

    def __repr__(self):
        return f"MultiPose(grasp_poses={len(self.grasp_poses)} poses)"
