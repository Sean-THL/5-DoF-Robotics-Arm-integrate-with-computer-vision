"""!
The state machine that implements the logic.
"""
from PyQt5.QtCore import QThread, Qt, pyqtSignal, pyqtSlot, QTimer
import time
import numpy as np
import rclpy
from rxarm import Waypoint
import cv2

class StateMachine():
    """!
    @brief      This class describes a state machine.
    """

    def __init__(self, rxarm, camera):
        """!
        @brief      Constructs a new instance.

        @param      rxarm   The rxarm
        @param      planner  The planner
        @param      camera   The camera
        """
        self.rxarm = rxarm
        self.camera = camera
        self.status_message = "State: Idle"
        self.current_state = "idle"
        self.next_state = "idle"
        self.waypoints = []

        # Original default waypoints

        # self.waypoints = [Waypoint(j, False) for j in [
        #     [-np.pi/2,       -0.5,      -0.3,          0.0,        0.0],
        #     [0.75*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2],
        #     [0.5*-np.pi/2,   -0.5,      -0.3,      np.pi/2,        0.0],
        #     [0.25*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2],
        #     [0.0,             0.0,       0.0,          0.0,        0.0],
        #     [0.25*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2],
        #     [0.5*np.pi/2,     0.5,       0.3,     -np.pi/3,        0.0],
        #     [0.75*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2],
        #     [np.pi/2,         0.5,       0.3,     -np.pi/3,        0.0],
        #     [0.0,             0.0,       0.0,          0.0,        0.0]]]

    def set_next_state(self, state):
        """!
        @brief      Sets the next state.

            This is in a different thread than run so we do nothing here and let run handle it on the next iteration.

        @param      state  a string representing the next state.
        """
        self.next_state = state

    def run(self):
        """!
        @brief      Run the logic for the next state

                    This is run in its own thread.

                    TODO: Add states and functions as needed.
        """

        # IMPORTANT: This function runs in a loop. If you make a new state, it will be run every iteration.
        #            The function (and the state functions within) will continuously be called until the state changes.

        if self.next_state == "initialize_rxarm":
            self.initialize_rxarm()

        if self.next_state == "idle":
            self.idle()

        if self.next_state == "estop":
            self.estop()

        if self.next_state == "execute":
            self.execute()

        if self.next_state == "calibrate":
            self.calibrate()

        if self.next_state == "detect":
            self.detect()

        if self.next_state == "manual":
            self.manual()


    """Functions run for each state"""

    def manual(self):
        """!
        @brief      Manually control the rxarm
        """
        self.status_message = "State: Manual - Use sliders to control arm"
        self.current_state = "manual"

    def idle(self):
        """!
        @brief      Do nothing
        """
        self.status_message = "State: Idle - Waiting for input"
        self.current_state = "idle"

    def estop(self):
        """!
        @brief      Emergency stop disable torque.
        """
        self.status_message = "EMERGENCY STOP - Check rxarm and restart program"
        self.current_state = "estop"
        self.rxarm.disable_torque()

    def execute(self):
        """!
        @brief      Go through all waypoints
        
        Travels to each of the waypoints in self.waypoints sequentially
        """
        self.status_message = "State: Execute - Executing motion plan"
        
        for waypoint in self.waypoints:
            if self.current_state == "estop":
                self.rxarm.disable_torque()
                return

            self.rxarm.set_positions(waypoint.joint_angles)
            time.sleep(self.rxarm.moving_time)

            if (self.rxarm.get_gripper_state() != waypoint.gripper_closed):
                time.sleep(0.5)
                self.rxarm.set_gripper_state(waypoint.gripper_closed)

        self.next_state = "idle"

    def record_waypoint(self) -> None:
        self.waypoints.append(Waypoint(
            self.rxarm.get_positions(),
            self.rxarm.get_gripper_state()
        ))


    def clear_waypoints(self) -> None:
        self.waypoints = []


    def calibrate(self):
        """!
        @brief      Gets the user input to perform the calibration
        """
        self.current_state = "calibrate"
        self.next_state = "idle"

        """TODO Perform camera calibration routine here"""
        self.camera.calibrate_camera_with_apriltags()
        self.status_message = "Calibration - Completed Calibration"

        orig_rgb = self.camera.VideoFrame.copy()

        src_pts = np.array([])

        if len(self.camera.tag_detections.detections) != 4:
            return

        # Source points are tag detections from the image frame
        for detection in self.camera.tag_detections.detections:
            src_pts = np.append(src_pts, detection.centre.x)
            src_pts = np.append(src_pts, detection.centre.y)

        src_pts = src_pts.reshape((4, 2))

        # Destination points are tag locations (given in world frame)
        world_dest_pts = self.camera.tag_locations

        # transform destination points from world frame to image frame
        dest_pts = np.array([[393+2, 554-2], [888-2, 554-2], [888-2, 222+2], [393+2, 222+2]])
        

        self.camera.Homography = cv2.findHomography(src_pts, dest_pts)[0]
        print(f">>>Homography result: {self.camera.Homography}\n")
        
        new_img_rgb = cv2.warpPerspective(orig_rgb, self.camera.Homography, (orig_rgb.shape[1], orig_rgb.shape[0]))

        self.camera.TransformFrame = new_img_rgb

    def initialize_rxarm(self):
        """!
        @brief      Initializes the rxarm.
        """
        self.current_state = "initialize_rxarm"
        self.status_message = "RXArm Initialized!"
        if not self.rxarm.initialize():
            print('Failed to initialize the rxarm')
            self.status_message = "State: Failed to initialize the rxarm!"
            time.sleep(5)
        self.next_state = "idle"

class StateMachineThread(QThread):
    """!
    @brief      Runs the state machine
    """
    updateStatusMessage = pyqtSignal(str)
    
    def __init__(self, state_machine, parent=None):
        """!
        @brief      Constructs a new instance.

        @param      state_machine  The state machine
        @param      parent         The parent
        """
        QThread.__init__(self, parent=parent)
        self.sm=state_machine

    def run(self):
        """!
        @brief      Update the state machine at a set rate
        """
        while True:
            self.sm.run()
            self.updateStatusMessage.emit(self.sm.status_message)
            time.sleep(0.05)