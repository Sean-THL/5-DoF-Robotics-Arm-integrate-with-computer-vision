#!/usr/bin/env python3

"""!
Class to represent the camera.
"""
 
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor, MultiThreadedExecutor

import cv2
import time
import numpy as np
from PyQt5.QtGui import QImage
from PyQt5.QtCore import QThread, pyqtSignal, QTimer
from std_msgs.msg import String
from sensor_msgs.msg import Image, CameraInfo
from apriltag_msgs.msg import *
from cv_bridge import CvBridge, CvBridgeError
import math


class Camera():
    """!
    @brief      This class describes a camera.
    """

    def __init__(self):
        """!
        @brief      Constructs a new instance.
        """
        self.VideoFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.GridFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.TagImageFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.TransformFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRaw = np.zeros((720,1280)).astype(np.uint16)
        """ Extra arrays for colormapping the depth image"""
        self.DepthFrameHSV = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRGB = np.zeros((720,1280, 3)).astype(np.uint8)


        # mouse clicks & calibration variables
        self.camera_calibrated = True
        self.intrinsic_matrix = [[896.86, 0, 660.523], [0, 897.203, 381.419], [0, 0, 1]]
        #self.intrinsic_matrix = [[730.9296875, 0, 498.234375], [0, 731.75, 412.81640625], [0, 0, 1]]
        #self.extrinsic_matrix = [[1, 0, 0, 0], [0, math.cos(self.theta), -math.sin(self.theta), 275], [math.sin(self.theta), math.cos(self.theta), 990], [0,0,0,1]]
        self.extrinsic_matrix = [[1, 0, 0, 0], [0, -0.9848, -0.1736, 275], [0,0.1736, -0.9848, 990], [0,0,0,1]]
        self.last_click = np.array([0, 0]) # This contains the last clicked position
        self.new_click = False # This is automatically set to True whenever a click is received. Set it to False yourself after processing a click
        self.rgb_click_points = np.zeros((5, 2), int)
        self.depth_click_points = np.zeros((5, 2), int)
        self.grid_x_points = np.arange(-450, 500, 50)
        self.grid_y_points = np.arange(-175, 525, 50)
        self.grid_points = np.array(np.meshgrid(self.grid_x_points, self.grid_y_points))
        self.tag_detections = np.array([])
        self.tag_locations = [[-250, -25], [250, -25], [250, 275], [-250, 275]]
        """ block info """
        self.block_contours = np.array([])
        self.block_detections = np.array([])
        self.Homography = np.eye(3)
        self.color_range={
            #"Red":[([0,40,40],[10, 255,255]),([160,50,40], [180,255,255])],
            "Red":[([0,80,76],[8, 255,255]),([170,80,60], [179,255,255])],
            "Orange":[([10,100,100],[19,255,255])],
            "Yellow":[([20,110,80],[34,255,255])],
            "Green":[([35,60,50],[85, 255,255])],
            "Blue":[([95,60,50],[130,255,255])],
            "Purple":[([131,40,40],[170,255,255])],
        }
        self.block_results={}

    def processVideoFrame(self):
        """!
        @brief      Process a video frame
        """
        cv2.drawContours(self.VideoFrame, self.block_contours, -1,
                         (255, 0, 255), 2)

    def ColorizeDepthFrame(self):
        """!
        @brief Converts frame to colormaped formats in HSV and RGB
        """
        self.DepthFrameHSV[..., 0] = self.DepthFrameRaw >> 1
        self.DepthFrameHSV[..., 1] = 0xFF
        self.DepthFrameHSV[..., 2] = 0x9F
        self.DepthFrameRGB = cv2.cvtColor(self.DepthFrameHSV,
                                          cv2.COLOR_HSV2RGB)

    def loadVideoFrame(self):
        """!
        @brief      Loads a video frame.
        """
        self.VideoFrame = cv2.cvtColor(
            cv2.imread("data/rgb_image.png", cv2.IMREAD_UNCHANGED),
            cv2.COLOR_BGR2RGB)

    def loadDepthFrame(self):
        """!
        @brief      Loads a depth frame.
        """
        self.DepthFrameRaw = cv2.imread("data/raw_depth.png",
                                        0).astype(np.uint16)

    def convertQtVideoFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """
        try:
            frame = cv2.resize(self.VideoFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtGridFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """
        try:
            frame = cv2.resize(self.GridFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtDepthFrame(self):
        """!
       @brief      Converts colormaped depth frame to format suitable for Qt

       @return     QImage
       """
        try:
            img = QImage(self.DepthFrameRGB, self.DepthFrameRGB.shape[1],
                         self.DepthFrameRGB.shape[0], QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtTagImageFrame(self):
        """!
        @brief      Converts tag image frame to format suitable for Qt

        @return     QImage
        """
        try:
            frame = cv2.resize(self.TagImageFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None
    
    def convertQtTransformFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """
        try:
            frame = cv2.resize(self.TransformFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def getAffineTransform(self, coord1, coord2):
        """!
        @brief      Find the affine matrix transform between 2 sets of corresponding coordinates.

        @param      coord1  Points in coordinate frame 1
        @param      coord2  Points in coordinate frame 2

        @return     Affine transform between coordinates.
        """
        pts1 = coord1[0:3].astype(np.float32)
        pts2 = coord2[0:3].astype(np.float32)
        print(cv2.getAffineTransform(pts1, pts2))
        return cv2.getAffineTransform(pts1, pts2)
    
    def imageToWorldCoordinates(self, u, v, z):
        """!
        @brief      Convert image coordinates to world coordinates
        """  
        k_inv = np.linalg.inv(self.intrinsic_matrix)

        print(self.Homography)

        [u, v, e] = np.linalg.inv(self.Homography) @ [u, v, 1] 

        [u, v, e] =  [u/e, v/e, 1]

        image_point = np.array([u, v, 1])

        normalized_coords = k_inv @ image_point

        camera_coords = normalized_coords * z

        camera_coords_homogenous = np.array([camera_coords[0], camera_coords[1], camera_coords[2], 1])

        h_inv = np.linalg.inv(self.extrinsic_matrix)

        world_coords = h_inv @ camera_coords_homogenous

        return world_coords[:3]

    def worldToCameraCoordinates(self, world_coords):
        """!
        @brief      Convert world coordinates to camera coordinates
        
        @param      world_coords  List of [x, y, z] world coordinates or list of coordinate lists
        
        @return     Camera coordinates in same format as input
        """
        # Handle single coordinate or list of coordinates
        if isinstance(world_coords[0], (list, tuple, np.ndarray)):
            # Multiple coordinates
            camera_coords = []
            for coord in world_coords:
                world_point = np.array([coord[0], coord[1], 0, 1])
                camera_point = np.array(self.extrinsic_matrix) @ world_point
                image_point = np.array(self.intrinsic_matrix) * (1 / camera_point[2]) @ camera_point[:3]
                camera_coords.append(image_point[:2])
            print(camera_coords)
            return camera_coords
        else:
            # Single coordinate
            world_point = np.array([world_coords[0], world_coords[1], 0, 1])
            camera_point = np.array(self.extrinsic_matrix) @ world_point
            return camera_point[:2]


    def loadCameraCalibration(self, file):
        """!
        @brief      Load camera intrinsic matrix from file.

                    TODO: use this to load in any calibration files you need to

        @param      file  The file

        """
        pass

    def blockDetector(self):
        """!
        @brief      Detect blocks from rgb

                    TODO: Implement your block detector here. You will need to locate blocks in 3D space and put their XYZ
                    locations in self.block_detections
        """
        self.block_detections = np.zeros((0, 5))

        for block_key, block_data in self.block_results.items():
            centroid = block_data["Centroid"]
            color = block_data["Color"]
            orientation = block_data["Angle"]
            x_block, y_block = centroid
            
            [u, v, e] = np.linalg.inv(self.Homography) @ [x_block, y_block, 1]
            [u, v, e] =  [u/e, v/e, 1]

            u = np.clip(u, 0, 1280 - 1)
            v = np.clip(v, 0, 720 - 1)             
            z_block = self.DepthFrameRaw[int(v)][int(u)]

            if z_block <= 0:
                print("Invalid depth value!")
                return
    
            image_point = np.array([u, v, 1])
            k_inv = np.linalg.inv(self.intrinsic_matrix)
            normalized_coords = k_inv @ image_point
            camera_coords = normalized_coords * z_block
            camera_coords_homogenous = np.array([camera_coords[0], camera_coords[1], camera_coords[2], 1])
            h_inv = np.linalg.inv(self.extrinsic_matrix)
            world_coords = h_inv @ camera_coords_homogenous

            world_coords = world_coords[:3]
            x_block_w, y_block_w, z_block_w = world_coords
            cv2.putText(self.TransformFrame, f'x:{int(x_block_w)}', (int(x_block)+20,int(y_block)+40),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), thickness=2)
            cv2.putText(self.TransformFrame, f'y:{int(y_block_w)}', (int(x_block)+20,int(y_block)+60),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), thickness=2)                 

            self.block_detections = np.vstack((self.block_detections, np.array([[color, x_block_w, y_block_w, z_block_w, orientation]], dtype=object)))

    def detectBlocksInDepthImage(self):
        """!
        @brief      Detect blocks from depth
                    Blob detector to find blocks in the depth image
        """
        #1. Capture the image
        rgb_image = self.VideoFrame.copy()
        rgb_image = cv2.warpPerspective(rgb_image, self.Homography, (rgb_image.shape[1], rgb_image.shape[0]))

        self.TransformFrame = rgb_image

        depth_image = self.DepthFrameRaw.copy()

        #2. Pre-processing
        hsv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        self.block_results = {}
        block_idx = 1

        for color, ranges in self.color_range.items():
            color_mask=np.zeros(hsv_image.shape[:2], dtype=np.uint8)
            # Masking the color one by one (nested loop included due to the Red)
            for (lo,hi) in ranges:
                lower_np = np.array(lo,dtype=np.uint8)
                upper_np = np.array(hi, dtype=np.uint8)
                color_mask |= cv2.inRange(hsv_image, lower_np, upper_np)
        
            # Drawing the rectangle based on the depth
            mask = np.zeros_like(depth_image, dtype=np.uint8)
            cv2.rectangle(mask, (275,120),(1100,720), 255, cv2.FILLED)
            cv2.rectangle(mask, (575,414),(723,720), 0, cv2.FILLED)
            cv2.rectangle(self.TransformFrame, (140,0),(1400,720), (255, 0, 0), 2)
            cv2.rectangle(self.TransformFrame, (540 ,386),(740,720), (255, 0, 0), 2)
            thresh = cv2.bitwise_and(color_mask, mask)

            # Finding Contour
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Drawing Contours based on the area
            MIN_AREA = 500 
            for c in contours:
                area = cv2.contourArea(c)
                if area < MIN_AREA:
                    continue
                
                M = cv2.moments(c)
                if M["m00"] ==0:
                    continue

                # Finding the centroid
                cx=int(M["m10"]/M["m00"])
                cy=int(M["m01"]/M["m00"])
                
                cv2.putText(self.TransformFrame, str(color), (cx-30,cy+40),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), thickness=2)
                cv2.drawContours(self.TransformFrame, [c], -1, (0, 255, 255), 2)
                angle = cv2.minAreaRect(c)[2]
                # cv2.putText(self.TransformFrame, str(int(angle)), (cx+10,cy-30),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), thickness=1)
                # cv2.putText(self.TransformFrame, f'x:{cx}', (cx-50,cy-40),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), thickness=2)
                # cv2.putText(self.TransformFrame, f'y:{cy}', (cx+20,cy-40),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), thickness=2)
        
                block_key = f"Block{block_idx}"
                self.block_results[block_key] = {
                    "Color":str(color),
                    "Moment": M,
                    "Centroid":(cx, cy), 
                    "Angle": angle
                }
                block_idx += 1
        return self.block_detections

    def projectGridInRGBImage(self):
        """!
        @brief      projects

                    Uses the intrinsic and extrinsic matrices to project the gridpoints 
                    on the board into pixel coordinates. Copy self.VideoFrame to self.GridFrame
                    and draw on self.GridFrame the grid intersection points from self.grid_points
        """
        K = np.asarray(self.intrinsic_matrix, dtype=float)   
        Rt = np.asarray(self.extrinsic_matrix, dtype=float)

        modified_image = self.VideoFrame.copy()

        grid_x = self.grid_points[0].flatten()
        grid_y = self.grid_points[1].flatten()
        grid_z = np.zeros_like(grid_x)

        # 3D world points
        world_points = np.vstack([grid_x, grid_y, grid_z, np.ones_like(grid_x)])
        # World to camera coordinates
        camera_points = Rt @ world_points

        X_cam = camera_points[0, :]
        Y_cam = camera_points[1, :]
        Z_cam = camera_points[2, :]

        u = (K[0, 0] * X_cam / Z_cam) + K[0, 2]
        v = (K[1, 1] * Y_cam / Z_cam) + K[1, 2] 

        for i in range(len(u)):
            cv2.circle(modified_image, (int(u[i]), int(v[i])), 3, (0, 255, 0), -1, cv2.LINE_AA)

        self.GridFrame = modified_image
     
    def drawTagsInRGBImage(self, msg):
        """
        @brief      Draw tags from the tag detection

                    Uses the tag detections output to draw the corners/center/tagID of
                    the apriltags on the copy of the RGB image. And output the video to self.TagImageFrame.
                    Message type can be found here: /opt/ros/humble/share/apriltag_msgs/msg

                    center of the tag: (detection.centre.x, detection.centre.y) they are floats
                    id of the tag: detection.id
        """
        modified_image = self.VideoFrame.copy()
        
        for detection in msg.detections:
            # 1. Highlight the circle
            # center of the tag: (detection.centre.x, detection.centre.y) they are floats
            center_point= (int(detection.centre.x), int(detection.centre.y))
            cv2.circle(modified_image, center_point, 3, (0,255,0), -1, cv2.LINE_AA,)

            # 2. Drawing the edges of the Apriltag
            corners = np.array([
            [int(detection.corners[0].x), int(detection.corners[0].y)],
            [int(detection.corners[1].x), int(detection.corners[1].y)],
            [int(detection.corners[2].x), int(detection.corners[2].y)],
            [int(detection.corners[3].x), int(detection.corners[3].y)]], dtype=np.int32)
            cv2.polylines(modified_image, [corners], isClosed=True, color=(0, 255, 0), thickness=2)
            
            # 3. The tag's ID
            # id of the tag: detection.id
            tag_id = str(detection.id)
            tag_location= (int(detection.centre.x) + 20, int(detection.centre.y) + 40)
            cv2.putText(modified_image, f"ID={tag_id}", tag_location, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        self.TagImageFrame = modified_image # Everytime the function is called, it record the positon again

    def recover_homogenous_transform_pnp(self, image_points, world_points, K):
        '''
        Use SolvePnP to find the rigidbody transform representing the camera pose in
        world coordinates
        
        Args:
            image_points: Image coordinates (N, 2) numpy array
            world_points: World coordinates (N, 3) numpy array  
            K: Camera intrinsic matrix (3, 3) numpy array
        
        Returns:
            4x4 homogeneous transformation matrix
        '''
        # The distortion coefficient, which is usually set as a zero vector.
        distCoeffs = np.array([0.1452116072177887, -0.4892308712005615, -0.0012472006492316723, -0.0003476899000816047, 0.45278146862983704])
        #distCoeffs = np.zeros((5,1))

        # Ensure the input format is correct
        world_points = np.array(world_points, dtype=np.float32).reshape(-1, 3)
        image_points = np.array(image_points, dtype=np.float32).reshape(-1, 2)
        K = np.array(K, dtype=np.float32)
        
        # Use solvePnP to solve the camera pose
        success, R_exp, t = cv2.solvePnP(world_points,
                                        image_points,
                                        K,
                                        distCoeffs,
                                        flags=cv2.SOLVEPNP_ITERATIVE)
        
        if not success:
            print("PnP solve failed")
            return None
            
        # Convert the rotation vector to a rotation matrix
        R, _ = cv2.Rodrigues(R_exp)
        return np.row_stack((np.column_stack((R, t)), (0, 0, 0, 1)))

    def calibrate_camera_with_apriltags(self):
        """
        Use April tags to automatically calibrate the camera extrinsic parameters
        
        Returns:
            bool: Whether the calibration is successful
        """
        if not hasattr(self.tag_detections, 'detections') or len(self.tag_detections.detections) == 0:
            print("No April tags detected, cannot calibrate")
            return False
        
        # Collect image and world coordinates
        image_points = []
        world_points = []
        
        for detection in self.tag_detections.detections:
            tag_id = detection.id
            
            # Check if there is a corresponding world coordinate
            if tag_id <= len(self.tag_locations):
                # Use the tag center point
                center_x = detection.centre.x
                center_y = detection.centre.y
                
                # Get the corresponding world coordinates (assuming z=0, on the table)
                world_x, world_y = self.tag_locations[tag_id - 1]  # tag_id starts from 1
                
                image_points.append([center_x, center_y])
                world_points.append([world_x, world_y, 0])  # z=0 is assumed to be on the table

                print(f"Tag {tag_id}: Image coordinates ({center_x:.1f}, {center_y:.1f}) -> World coordinates ({world_x}, {world_y}, 0)")
        
        if len(image_points) < 4:
            print(f"Not enough tags detected ({len(image_points)}/4), at least 4 points are needed for calibration")
            return False
        
        # Use PnP algorithm to calculate the extrinsic matrix
        H = self.recover_homogenous_transform_pnp(image_points, world_points, self.intrinsic_matrix)

        if H is not None:
            self.extrinsic_matrix = H.tolist() # Update the extrinsic matrix
            self.camera_calibrated = True
            print("Camera extrinsic calibration successful!")
            print("New extrinsic matrix:")
            print(np.array(self.extrinsic_matrix))
            return True
        else:
            print("Extrinsic calibration failed")
            return False


class ImageListener(Node):
    def __init__(self, topic, camera):
        super().__init__('image_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, data.encoding)
        except CvBridgeError as e:
            print(e)
        self.camera.VideoFrame = cv_image
        self.camera.detectBlocksInDepthImage()
        self.camera.blockDetector()


class TagDetectionListener(Node):
    def __init__(self, topic, camera):
        super().__init__('tag_detection_listener')
        self.topic = topic
        self.tag_sub = self.create_subscription(
            AprilTagDetectionArray,
            topic,
            self.callback,
            10
        )
        self.camera = camera

    def callback(self, msg):
        self.camera.tag_detections = msg
        if np.any(self.camera.VideoFrame != 0):
            self.camera.drawTagsInRGBImage(msg)


class CameraInfoListener(Node):
    def __init__(self, topic, camera):
        super().__init__('camera_info_listener')  
        self.topic = topic
        self.tag_sub = self.create_subscription(CameraInfo, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        self.camera.intrinsic_matrix = np.reshape(data.k, (3, 3))


class DepthListener(Node):
    def __init__(self, topic, camera):
        super().__init__('depth_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(data, data.encoding)
        except CvBridgeError as e:
            print(e)
        self.camera.DepthFrameRaw = cv_depth
        self.camera.ColorizeDepthFrame()


class VideoThread(QThread):
    updateFrame = pyqtSignal(QImage, QImage, QImage, QImage, QImage)

    def __init__(self, camera, parent=None):
        QThread.__init__(self, parent=parent)
        self.camera = camera
        image_topic = "/camera/color/image_raw"
        depth_topic = "/camera/aligned_depth_to_color/image_raw"
        camera_info_topic = "/camera/color/camera_info"
        tag_detection_topic = "/detections"
        image_listener = ImageListener(image_topic, self.camera)
        depth_listener = DepthListener(depth_topic, self.camera)
        camera_info_listener = CameraInfoListener(camera_info_topic,
                                                  self.camera)
        tag_detection_listener = TagDetectionListener(tag_detection_topic,
                                                      self.camera)
        
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(image_listener)
        self.executor.add_node(depth_listener)
        self.executor.add_node(camera_info_listener)
        self.executor.add_node(tag_detection_listener)

    def run(self):
        if __name__ == '__main__':
            cv2.namedWindow("Image window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Depth window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Tag window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Grid window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Transform window", cv2.WINDOW_NORMAL)
            time.sleep(0.5)
        try:
            while rclpy.ok():
                start_time = time.time()
                rgb_frame = self.camera.convertQtVideoFrame()
                depth_frame = self.camera.convertQtDepthFrame()
                tag_frame = self.camera.convertQtTagImageFrame()
                self.camera.projectGridInRGBImage()
                grid_frame = self.camera.convertQtGridFrame()
                transform_frame = self.camera.convertQtTransformFrame()
                if ((rgb_frame != None) & (depth_frame != None)):
                    self.updateFrame.emit(
                        rgb_frame, depth_frame, tag_frame, grid_frame, transform_frame)
                self.executor.spin_once() # comment this out when run this file alone.
                elapsed_time = time.time() - start_time
                sleep_time = max(0.03 - elapsed_time, 0)
                time.sleep(sleep_time)

                if __name__ == '__main__':
                    cv2.imshow(
                        "Image window",
                        cv2.cvtColor(self.camera.VideoFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Depth window", self.camera.DepthFrameRGB)
                    cv2.imshow(
                        "Tag window",
                        cv2.cvtColor(self.camera.TagImageFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Grid window",
                        cv2.cvtColor(self.camera.GridFrame, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(3)
                    time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        
        self.executor.shutdown()
        

def main(args=None):
    rclpy.init(args=args)
    try:
        camera = Camera()
        videoThread = VideoThread(camera)
        videoThread.start()
        try:
            videoThread.executor.spin()
        finally:
            videoThread.executor.shutdown()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()