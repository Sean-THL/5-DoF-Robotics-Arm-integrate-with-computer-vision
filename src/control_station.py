#!/usr/bin/python
"""!
Main GUI for Arm lab
"""
import os, sys
script_path = os.path.dirname(os.path.realpath(__file__))

import argparse
import cv2
import numpy as np
import rclpy
import time
from functools import partial

from PyQt5.QtCore import QThread, Qt, pyqtSignal, pyqtSlot, QTimer
from PyQt5.QtGui import QPixmap, QImage, QCursor
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QMainWindow, QFileDialog

from resource.ui import Ui_MainWindow
from rxarm import RXArm, RXArmThread
from camera import Camera, VideoThread
from kinematics import IK_geometric
from state_machine import StateMachine, StateMachineThread
""" Radians to/from  Degrees conversions """
D2R = np.pi / 180.0
R2D = 180.0 / np.pi


class Gui(QMainWindow):
    """!
    Main GUI Class

    Contains the main function and interfaces between the GUI and functions.
    """
    def __init__(self, parent=None):
        QWidget.__init__(self, parent)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        """ Groups of ui commonents """
        self.joint_readouts = [
            self.ui.rdoutBaseJC,
            self.ui.rdoutShoulderJC,
            self.ui.rdoutElbowJC,
            self.ui.rdoutWristAJC,
            self.ui.rdoutWristRJC,
        ]
        self.joint_slider_rdouts = [
            self.ui.rdoutBase,
            self.ui.rdoutShoulder,
            self.ui.rdoutElbow,
            self.ui.rdoutWristA,
            self.ui.rdoutWristR,
        ]
        self.joint_sliders = [
            self.ui.sldrBase,
            self.ui.sldrShoulder,
            self.ui.sldrElbow,
            self.ui.sldrWristA,
            self.ui.sldrWristR,
        ]
        """Objects Using Other Classes"""
        self.camera = Camera()
        print("Creating rx arm...")
        self.rxarm = RXArm()
        print("Done creating rx arm instance.")
        self.sm = StateMachine(self.rxarm, self.camera)
        
        # Flags
        self.ik_test_mode = False # IK test mode flag (for easy cleanup)
        self.grabbed_block = False
        """
        Attach Functions to Buttons & Sliders
        TODO: NAME AND CONNECT BUTTONS AS NEEDED
        """
        # Video
        self.ui.videoDisplay.setMouseTracking(True)
        self.ui.videoDisplay.mouseMoveEvent = self.trackMouse
        self.ui.videoDisplay.mousePressEvent = self.calibrateMousePress

        # Buttons
        # Handy lambda function false that can be used with Partial to only set the new state if the rxarm is initialized
        #nxt_if_arm_init = lambda next_state: self.sm.set_next_state(next_state if self.rxarm.initialized else None)
        nxt_if_arm_init = lambda next_state: self.sm.set_next_state(next_state)
        self.ui.btn_estop.clicked.connect(self.estop)
        self.ui.btn_init_arm.clicked.connect(self.initRxarm)
        self.ui.btn_torq_off.clicked.connect(
            lambda: self.rxarm.disable_torque())
        self.ui.btn_torq_on.clicked.connect(lambda: self.rxarm.enable_torque())
        self.ui.btn_sleep_arm.clicked.connect(lambda: self.rxarm.sleep())
        self.ui.btn_calibrate.clicked.connect(partial(nxt_if_arm_init, 'calibrate'))

        # User Buttons
        # To make a button activate a state, copy the lines for btnUser3 but change 'execute' to whichever state you want
        self.ui.btnUser1.setText('Open Gripper')
        self.ui.btnUser1.clicked.connect(lambda: self.rxarm.gripper.release())
        self.ui.btnUser2.setText('Close Gripper')
        self.ui.btnUser2.clicked.connect(lambda: self.rxarm.gripper.grasp())
        self.ui.btnUser3.setText('Execute')
        self.ui.btnUser3.clicked.connect(partial(nxt_if_arm_init, 'execute'))
        self.ui.btnUser4.setText('Clear Poses')
        self.ui.btnUser4.clicked.connect(self.sm.clear_waypoints)
        self.ui.btnUser5.setText('Record Pose')
        self.ui.btnUser5.clicked.connect(self.sm.record_waypoint)
        self.ui.btnUser6.setText('calibration')
        self.ui.btnUser6.clicked.connect(self.sm.calibrate)
        self.ui.btnUser7.setText('IK Test: OFF')
        self.ui.btnUser7.clicked.connect(self.toggle_ik_test_mode)

        # Sliders
        for sldr in self.joint_sliders:
            sldr.valueChanged.connect(self.sliderChange)
        self.ui.sldrMoveTime.valueChanged.connect(self.sliderChange)
        self.ui.sldrAccelTime.valueChanged.connect(self.sliderChange)
        # Direct Control
        self.ui.chk_directcontrol.stateChanged.connect(self.directControlChk)
        # Status
        self.ui.rdoutStatus.setText("Waiting for input")
        """initalize manual control off"""
        self.ui.SliderFrame.setEnabled(False)
        """Setup Threads"""

        # State machine
        self.StateMachineThread = StateMachineThread(self.sm)
        self.StateMachineThread.updateStatusMessage.connect(
            self.updateStatusMessage)
        self.StateMachineThread.start()
        self.VideoThread = VideoThread(self.camera)
        self.VideoThread.updateFrame.connect(self.setImage)
        self.VideoThread.start()
        self.ArmThread = RXArmThread(self.rxarm)
        self.ArmThread.updateJointReadout.connect(self.updateJointReadout)
        self.ArmThread.updateEndEffectorReadout.connect(
            self.updateEndEffectorReadout)
        self.ArmThread.start()

    """ Slots attach callback functions to signals emitted from threads"""

    @pyqtSlot(str)
    def updateStatusMessage(self, msg):
        self.ui.rdoutStatus.setText(msg)

    @pyqtSlot(list)
    def updateJointReadout(self, joints):
        for rdout, joint in zip(self.joint_readouts, joints):
            rdout.setText(str('%+.2f' % (joint * R2D)))

    # Distances should be in mm
    @pyqtSlot(list)
    def updateEndEffectorReadout(self, pos):
        self.ui.rdoutX.setText(str("%+.2f mm" % (pos[0])))
        self.ui.rdoutY.setText(str("%+.2f mm" % (pos[1])))
        self.ui.rdoutZ.setText(str("%+.2f mm" % (pos[2])))
        self.ui.rdoutPhi.setText(str("%+.2f rad" % (pos[3])))
        self.ui.rdoutTheta.setText(str("%+.2f rad" % (pos[4])))
        self.ui.rdoutPsi.setText(str("%+.2f rad" % (pos[5])))

    @pyqtSlot(QImage, QImage, QImage, QImage, QImage)
    def setImage(self, rgb_image, depth_image, tag_image, grid_image, transform_image):
        """!
        @brief      Display the images from the camera.

        @param      rgb_image    The rgb image
        @param      depth_image  The depth image
        """
        if (self.ui.radioVideo.isChecked()):
            self.ui.videoDisplay.setPixmap(QPixmap.fromImage(rgb_image))
        if (self.ui.radioDepth.isChecked()):
            self.ui.videoDisplay.setPixmap(QPixmap.fromImage(depth_image))
        if (self.ui.radioTags.isChecked()):
            self.ui.videoDisplay.setPixmap(QPixmap.fromImage(tag_image))
        if (self.ui.radioGrid.isChecked()):
            self.ui.videoDisplay.setPixmap(QPixmap.fromImage(grid_image))
        if (self.ui.radioTransform.isChecked()):
            self.ui.videoDisplay.setPixmap(QPixmap.fromImage(transform_image))

    """ Other callback functions attached to GUI elements"""

    def estop(self):
        self.rxarm.disable_torque()
        self.sm.set_next_state('estop')

    def sliderChange(self):
        """!
        @brief Slider changed

        Function to change the slider labels when sliders are moved and to command the arm to the given position
        """
        for rdout, sldr in zip(self.joint_slider_rdouts, self.joint_sliders):
            rdout.setText(str(sldr.value()))

        self.ui.rdoutMoveTime.setText(
            str(self.ui.sldrMoveTime.value() / 10.0) + "s")
        self.ui.rdoutAccelTime.setText(
            str(self.ui.sldrAccelTime.value() / 20.0) + "s")
        self.rxarm.set_moving_time(self.ui.sldrMoveTime.value() / 10.0)
        self.rxarm.set_accel_time(self.ui.sldrAccelTime.value() / 20.0)

        # Do nothing if the rxarm is not initialized
        if self.rxarm.initialized:
            joint_positions = np.array(
                [sldr.value() * D2R for sldr in self.joint_sliders])
            # Only send the joints that the rxarm has
            self.rxarm.set_positions(joint_positions[0:self.rxarm.num_joints])

    def directControlChk(self, state):
        """!
        @brief      Changes to direct control mode

                    Will only work if the rxarm is initialized.

        @param      state  State of the checkbox
        """
        if state == Qt.Checked and self.rxarm.initialized:
            # Go to manual and enable sliders
            self.sm.set_next_state("manual")
            self.ui.SliderFrame.setEnabled(True)
        else:
            # Lock sliders and go to idle
            self.sm.set_next_state("idle")
            self.ui.SliderFrame.setEnabled(False)
            self.ui.chk_directcontrol.setChecked(False)

    def trackMouse(self, mouse_event):
        """!
        @brief      Show the mouse position in GUI

                    TODO: after implementing workspace calibration display the world coordinates the mouse points to in the RGB
                    video image.

        @param      mouse_event  QtMouseEvent containing the pose of the mouse at the time of the event not current time
        """

        pt = mouse_event.pos()
        if self.camera.DepthFrameRaw.any() != 0:

            [u, v, e] = np.linalg.inv(self.camera.Homography) @ [pt.x(), pt.y(), 1]

            [u, v, e] =  [u/e, v/e, 1]

            u = np.clip(u, 0, 1280 - 1)
            v = np.clip(v, 0, 720 - 1)             

            z = self.camera.DepthFrameRaw[int(v)][int(u)]

            image_point = np.array([u, v, 1])

            k_inv = np.linalg.inv(self.camera.intrinsic_matrix)

            normalized_coords = k_inv @ image_point

            camera_coords = normalized_coords * z

            camera_coords_homogenous = np.array([camera_coords[0], camera_coords[1], camera_coords[2], 1])

            h_inv = np.linalg.inv(self.camera.extrinsic_matrix)

            world_coords = h_inv @ camera_coords_homogenous

            self.ui.rdoutMousePixels.setText("(%.0f,%.0f,%.0f)" %
                                             (pt.x(), pt.y(), z))
            if self.camera.camera_calibrated and z > 0:
                # world_coords = self.camera.imageToWorldCoordinates(pt.x(), pt.y(), z)
                self.ui.rdoutMouseWorld.setText("(%.0f,%.0f,%.0f)" %
                                             (world_coords[0], world_coords[1], world_coords[2]))
            else:
                self.ui.rdoutMouseWorld.setText("(-,-,-)")

    def calibrateMousePress(self, mouse_event):
        """!
        @brief Record mouse click positions for calibration

        @param      mouse_event  QtMouseEvent containing the pose of the mouse at the time of the event not current time
        """
        """ Get mouse posiiton """
        pt = mouse_event.pos()
        self.camera.last_click[0] = pt.x()
        self.camera.last_click[1] = pt.y()
        self.camera.new_click = True
        
        # IK test mode: click to move arm to position
        # if self.ik_test_mode:
        #     self.test_ik_at_click(pt)
        
        if not self.grabbed_block:
            self.click_to_grab(pt)
            self.grabbed_block = True
        elif self.grabbed_block:
            self.click_to_place(pt)
            self.grabbed_block = False

    def initRxarm(self):
        """!
        @brief      Initializes the rxarm.
        """
        self.ui.SliderFrame.setEnabled(False)
        self.ui.chk_directcontrol.setChecked(False)
        self.rxarm.enable_torque()
        self.sm.set_next_state('initialize_rxarm')
    
    def toggle_ik_test_mode(self):
        """!
        @brief      Toggle IK test mode on/off
        """
        self.ik_test_mode = not self.ik_test_mode
        if self.ik_test_mode:
            self.ui.btnUser7.setText('IK Test: ON')
            self.ui.rdoutStatus.setText("IK Test Mode: Click on video to move arm")
        else:
            self.ui.btnUser7.setText('IK Test: OFF')
            self.ui.rdoutStatus.setText("IK Test Mode: OFF")
        self.rxarm.test_IK_through_FK()
    
    def test_ik_at_click(self, pt):
        """!
        @brief      Test IK by clicking on video display
        @param      pt  QPoint containing click position
        """
        if not self.rxarm.initialized:
            print("WARNING: RXArm not initialized! Proceeding anyway...")
            print("Make sure torque is enabled and arm is in a safe position!")
            
        if self.camera.DepthFrameRaw.any() == 0:
            print("No depth data available!")
            return
        
        # Get world coordinates from click (same logic as trackMouse)
        [u, v, e] = np.linalg.inv(self.camera.Homography) @ [pt.x(), pt.y(), 1]
        [u, v, e] = [u/e, v/e, 1]
        u = np.clip(u, 0, 1280 - 1)
        v = np.clip(v, 0, 720 - 1)
        z = self.camera.DepthFrameRaw[int(v)][int(u)]
        
        if z <= 0:
            print("Invalid depth value!")
            return
        
        image_point = np.array([u, v, 1])
        k_inv = np.linalg.inv(self.camera.intrinsic_matrix)
        normalized_coords = k_inv @ image_point
        camera_coords = normalized_coords * z
        camera_coords_homogenous = np.array([camera_coords[0], camera_coords[1], camera_coords[2], 1])
        h_inv = np.linalg.inv(self.camera.extrinsic_matrix)
        world_coords = h_inv @ camera_coords_homogenous
        
        # Create pose vector [x, y, z, roll, yaw, pitch]
        # For testing, use a horizontal end effector orientation (yaw=0)
        x, y, z_world = world_coords[0], world_coords[1], world_coords[2]
        pose_1 = [x, y, z_world + 100, 0, 0, 0]  # Simple pose with zero orientation
        pose_2 = [x, y, z_world, 0, 0, 0]  # Simple pose with zero orientation
        end_angle = np.pi/2  # Horizontal end effector
        
        print(f"\nIK Test: Click at pixel ({pt.x()}, {pt.y()})")
        print(f"World coordinates: ({x:.2f}, {y:.2f}, {z_world:.2f}) mm")
        print(f"Pose: {pose_1}")
        
        # Calculate IK solutions
        solutions_1 = IK_geometric(pose_1, end_angle)
        solutions_2 = IK_geometric(pose_2, end_angle)
        
        if len(solutions_2) > 0:
            # Use the first solution
            joint_angles_1 = solutions_1[0]
            joint_angles_2 = solutions_2[0]
            print(f"IK Solution (rad): {joint_angles_1}")
            print(f"IK Solution (deg): {joint_angles_1 * 180/np.pi}")
            print(f"IK Solution (rad): {joint_angles_2}")
            print(f"IK Solution (deg): {joint_angles_2 * 180/np.pi}")
            
            # Send to arm
            self.rxarm.set_gripper_state(False)
            self.rxarm.set_positions(joint_angles_1)
            time.sleep(self.rxarm.moving_time)
            self.rxarm.set_positions(joint_angles_2)
            time.sleep(self.rxarm.moving_time)
            self.rxarm.set_gripper_state(True)
            self.rxarm.set_positions(joint_angles_1)
            
            #self.rxarm.set_positions(joint_angles_1)
            self.ui.rdoutStatus.setText(f"Grabbing from: ({x:.0f}, {y:.0f}, {z_world:.0f}) mm")
        else:
            print("No IK solution found!")
            self.ui.rdoutStatus.setText("No IK solution found!")

    def click_to_grab(self, grab_pt):
        """!
        @brief      Pick up a block by clicking on the video display in the GUI
        @param      pt  QPoint containing click position
        """
        if not self.rxarm.initialized:
            print("WARNING: RXArm not initialized! Proceeding anyway...")
            print("Make sure torque is enabled and arm is in a safe position!")  
            
        if self.camera.DepthFrameRaw.any() == 0:
            print("No depth data available!")
            return
        
        # Get world coordinates from click (same logic as trackMouse)
        # need to transform to compare in the same frame as block_detections
        [u, v, e] = np.linalg.inv(self.camera.Homography) @ [grab_pt.x(), grab_pt.y(), 1]
        [u, v, e] = [u/e, v/e, 1]
        u = np.clip(u, 0, 1280 - 1)
        v = np.clip(v, 0, 720 - 1)
        z = self.camera.DepthFrameRaw[int(v)][int(u)]
        
        if z <= 0:
            print("Invalid depth value!")
            return
    
        image_point = np.array([u, v, 1])
        k_inv = np.linalg.inv(self.camera.intrinsic_matrix)
        normalized_coords = k_inv @ image_point
        camera_coords = normalized_coords * z
        camera_coords_homogenous = np.array([camera_coords[0], camera_coords[1], camera_coords[2], 1])
        h_inv = np.linalg.inv(self.camera.extrinsic_matrix)
        world_coords = h_inv @ camera_coords_homogenous

        world_coords = world_coords[:3]

        # test prints
        print(f">>Clicked coords (world frame): {world_coords}")
        print(f"Current block detections: {self.camera.block_detections}")

        block_positions = self.camera.block_detections[:, 1:4].astype(np.float32) # get xyz 

        # determine which block we clicked on by computing Euclidean distances to all blocks
        click_to_block_distances = np.linalg.norm(block_positions - world_coords, axis=1)
        closest_block = np.argmin(click_to_block_distances)
        color, x_block, y_block, z_block, orientation = self.camera.block_detections[closest_block]
        orientation = orientation * D2R # convert block angle to radians

        print(f">>The closest block is index {closest_block} in the list at ({x_block}, {y_block}, {z_block}. Angle (deg) = {orientation})")

        y_block -= 10
        pose_1 = [x_block, y_block, z_block + 50, 0, 0, 0]  # Simple pose with zero orientation
        pose_2 = [x_block, y_block, z_block, 0, 0, 0]  # Simple pose with zero orientation
        end_angle = np.pi/2  # Horizontal end effector
        
        # Calculate IK solutions
        solutions_1 = IK_geometric(pose_1, end_angle, orientation)
        solutions_2 = IK_geometric(pose_2, end_angle, orientation)
        
        if len(solutions_2) > 0:
            # Use the first solution
            joint_angles_1 = solutions_1[0]
            joint_angles_2 = solutions_2[0]
            # print(f"** MOVING TO IK Solution (rad): {joint_angles_1}")
            print(f"** MOVING TO IK Solution (deg): {joint_angles_1 * 180/np.pi}")
            # print(f"** MOVING TO IK Solution (rad): {joint_angles_2}")
            print(f"** MOVING TO IK Solution (deg): {joint_angles_2 * 180/np.pi}")
            
            # Send to arm
            self.rxarm.set_gripper_state(False)
            self.rxarm.set_positions(joint_angles_1)
            time.sleep(self.rxarm.moving_time)
            self.rxarm.set_positions(joint_angles_2)
            time.sleep(self.rxarm.moving_time)
            self.rxarm.set_gripper_state(True)
            self.rxarm.set_positions(joint_angles_1)
        else:
            print("No IK solution found!")
            self.ui.rdoutStatus.setText("No IK solution found!")


    def click_to_place(self, place_pt):
        """!
        @brief      Place up a block by clicking on the video display in the GUI
        @param      pt  QPoint containing click position
        """
        if not self.rxarm.initialized:
            print("WARNING: RXArm not initialized! Proceeding anyway...")
            print("Make sure torque is enabled and arm is in a safe position!")
            # return  
            
        if self.camera.DepthFrameRaw.any() == 0:
            print("No depth data available!")
            return
        
        # Get world coordinates from click (same logic as trackMouse)
        # need to transform to compare in the same frame as block_detections
        [u, v, e] = np.linalg.inv(self.camera.Homography) @ [place_pt.x(), place_pt.y(), 1]
        [u, v, e] = [u/e, v/e, 1]
        u = np.clip(u, 0, 1280 - 1)
        v = np.clip(v, 0, 720 - 1)
        z = self.camera.DepthFrameRaw[int(v)][int(u)]
        
        if z <= 0:
            print("Invalid depth value!")
            return
    
        image_point = np.array([u, v, 1])
        k_inv = np.linalg.inv(self.camera.intrinsic_matrix)
        normalized_coords = k_inv @ image_point
        camera_coords = normalized_coords * z
        camera_coords_homogenous = np.array([camera_coords[0], camera_coords[1], camera_coords[2], 1])
        h_inv = np.linalg.inv(self.camera.extrinsic_matrix)
        world_coords = h_inv @ camera_coords_homogenous

        # pose vector [x, y, z, roll, yaw, pitch]
        x_world, y_world, z_world = world_coords[0], world_coords[1], world_coords[2]
        z_world += 50 # adjust z to avoid ground slam

        # test prints
        print(f">>Clicked coords (world frame): {world_coords}")
        print(f"Current block detections: {self.camera.block_detections}")

        pose_1 = [x_world, y_world, z_world + 50, 0, 0, 0]  # Simple pose with zero orientation
        pose_2 = [x_world, y_world, z_world - 10, 0, 0, 0]  # Simple pose with zero orientation
        end_angle = np.pi/2  # Horizontal end effector
        
        # Calculate IK solutions
        solutions_1 = IK_geometric(pose_1, end_angle, 0)
        solutions_2 = IK_geometric(pose_2, end_angle, 0)
        
        if len(solutions_2) > 0:
            # Use the first solution
            joint_angles_1 = solutions_1[0]
            #joint_angles_1 = np.array([0, -np.pi/2, 0, 0, 0])
            joint_angles_2 = solutions_2[0]
            # print(f"** MOVING TO IK Solution (rad): {joint_angles_1}")
            print(f"** MOVING TO IK Solution (deg): {joint_angles_1 * 180/np.pi}")
            # print(f"** MOVING TO IK Solution (rad): {joint_angles_2}")
            print(f"** MOVING TO IK Solution (deg): {joint_angles_2 * 180/np.pi}")
            
            # Send to arm
            self.rxarm.set_gripper_state(True)
            self.rxarm.set_positions(joint_angles_1)
            time.sleep(self.rxarm.moving_time)
            self.rxarm.set_positions(joint_angles_2)
            time.sleep(self.rxarm.moving_time)
            self.rxarm.set_gripper_state(False)
            self.rxarm.set_positions(joint_angles_1)
        else:
            print("No IK solution found!")
            self.ui.rdoutStatus.setText("No IK solution found!")

def main():
    """!
    @brief      Starts the GUI
    """
    app = QApplication(sys.argv)
    app_window = Gui()
    app_window.show()

    # Set thread priorities
    app_window.VideoThread.setPriority(QThread.HighPriority)
    app_window.ArmThread.setPriority(QThread.NormalPriority)
    app_window.StateMachineThread.setPriority(QThread.LowPriority)

    sys.exit(app.exec_())


# Run main if this file is being run directly
if __name__ == '__main__':
    main()
