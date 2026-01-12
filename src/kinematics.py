"""!
Implements Forward and Inverse kinematics with product of exponentials
"""

import numpy as np

from scipy.linalg import expm # expm is a matrix exponential function
D2R = np.pi / 180.0
R2D = 180.0 / np.pi

def clamp(angle):
    """!
    @brief      Clamp angles between (-pi, pi]

    @param      angle  The angle

    @return     Clamped angle
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle <= -np.pi:
        angle += 2 * np.pi
    return angle

def clamp_custom(angle, min, max):
    """!
    @brief      Clamp angles between (-min, max]

    @param      angle  The angle in degrees

    @return     Clamped angle in radians
    """
    while angle > max:
        angle -= 2
    while angle <= min:
        angle += 2
    return angle * D2R

def get_euler_angles_from_T(T):
    """!
    @brief      Gets the euler angles from a transformation matrix.

                TODO: Implement this function return the 3 Euler angles from a 4x4 transformation matrix T
                If you like, add an argument to specify the Euler angles used (xyx, zyz, etc.)

    @param      T     transformation matrix

    @return     The euler angles from T.

    R=T[0:3,0:3]
    # Protect arcsin from tiny numerical drift:
    r31 = np.clip(-R[2, 0], -1.0, 1.0)  # -r31

    x_deg = np.arcsin(r31)              # pitch
    y_deg = np.arctan2(R[2, 1], R[2, 2])# roll
    z_deg = np.arctan2(R[1, 0], R[0, 0])
    """

    x_deg = np.arctan2(T[1,2],-T[0,2]) # roll, phi
    y_deg = np.arccos(T[2, 2]) # yaw, theta
    z_deg = np.arctan2(T[2, 1], T[2, 0]) # pitch, psi
    return (x_deg, y_deg, z_deg)



def get_pose_from_T(T):
    """!
    @brief      Gets the pose from T.

                TODO: implement this function return the 6DOF pose vector from a 4x4 transformation matrix T

    @param      T     transformation matrix

    @return     The pose vector from T.
    """
    x=T[0,3]
    y=T[1,3]
    z=T[2,3]

    roll, yaw, pitch = get_euler_angles_from_T(T)
    return [x, y, z, roll, yaw, pitch]



def FK_pox(joint_angles, m_mat, s_lst):
    """!
    @brief      Get a  representing the pose of the desired link

                TODO: implement this function, Calculate forward kinematics for rexarm using product of exponential
                formulation return a 4x4 homogeneous matrix representing the pose of the desired link

    @param      joint_angles  The joint angles
                m_mat         The M matrix
                s_lst         List of screw vectors
    
    @return     a 4x4 homogeneous matrix representing the pose of the desired link, and the 4x4 screw matrices
    """
    # Storing each link's rotation axis and rotation center
    w_all=[]
    v_all=[]
    for row in s_lst:
        w_all.append(row[0:3])
        v_all.append(row[3:])

    # Construct the m_hat
    w_hat_all = []
    for w_vec in w_all:
        # w_vec is now a vector like [wx, wy, wz]
        # Unpack the vector directly into its components
        wx, wy, wz = w_vec
        
        # Create the 3x3 skew-symmetric matrix (w_hat)
        w_hat = np.array([
            [0, -wz, wy],
            [wz, 0, -wx],
            [-wy, wx, 0]
        ])      
        w_hat_all.append(w_hat)

    # Create a list to store the final 4x4 screw matrices
    S_all = []

    # Loop through the number of joints (which is 5)
    for i in range(len(w_hat_all)):
        w_hat = w_hat_all[i]  # Get the i-th 3x3 w_hat matrix
        v_vec = v_all[i]      # Get the i-th 3-element v vector

        # Create the 4x4 screw matrix [S]
        # The np.hstack and np.vstack functions are great for this
        top_part = np.hstack([w_hat, v_vec.reshape(3, 1)])
        bottom_row = np.array([[0, 0, 0, 0]])
        S_matrix = np.vstack([top_part, bottom_row])
        
        S_all.append(S_matrix)

    #Construct transformation matrix for each link
    T1 = expm(S_all[0] * joint_angles[0])
    T2 = expm(S_all[1] * joint_angles[1])
    T3 = expm(S_all[2] * joint_angles[2])
    T4 = expm(S_all[3] * joint_angles[3])
    T5 = expm(S_all[4] * joint_angles[4])

    HTM = T1 @ T2 @ T3 @ T4 @ T5 @ m_mat
    #returning 4x4 HTM by multiplying every links and HOME matrix
    return HTM, S_all

def IK_geometric(pose, end_angle, block_angle):
    """!
    @brief      Get all possible joint configs that produce the pose.

    @param      pose       The desired pose vector as np.array [x, y, z, roll, yaw, pitch]
    @param      end_angle  The angle between the end and the horizontal plane

    @return     All four possible joint configurations in a numpy array 4x4 where each row is one possible joint
                configuration
    """
    
    # RX_200_params
    L1 = 103.91  # Base height
    L2 = 200.0   # Second link length
    L3 = 50.0    # Third link offset
    L_e = 205.73
    L4 = 200.0   # Fourth link length  
    L_w = 174.15  

    # Extract the target position and orientation
    x, y, z, roll, yaw, pitch = pose
    
    # Store all possible joint configurations
    solutions = []
    
    # Joint 1 (Base rotation): Calculate the angle around the Z-axis
    # There are two possible solutions: forward and backward
    theta1_1 = np.arctan2(-x, y)
    theta1_2 = theta1_1 + np.pi
    
    for theta1 in [theta1_1, theta1_2]:
        
        # Wrist center position
        rho_c = np.sqrt(x**2 + y**2) - L_w * np.cos(end_angle)
        z_c = z + L_w * np.sin(end_angle)  
        
        # Distance from wrist center to shoulder joint center
        R = np.sqrt(rho_c**2 + (z_c-L1)**2)
        
        # Check if the distance is within the workspace
        if R > (L_e + L4) or R < abs(L_e - L4):
            continue  # Out of workspace, skip this solution
        
        # Joint 3: Using cosine rule to calculate the angle
        cos_theta3 = (- R**2 + L_e**2 + L4**2) / (2 * L_e * L4)
        
        # Check if cos_theta3 is within the valid range
        if abs(cos_theta3) > 1:
            continue
            
        # Elbow joint has two possible configurations: elbow up or down
        theta3_1 = -np.arccos(cos_theta3) + np.pi/2 + np.arctan2(L3, L2)
        theta3_2 = -(np.arccos(cos_theta3) - np.pi/2) + np.arctan2(L3, L2)
        
        for theta3 in [theta3_1, theta3_2]:
            # Joint 2: Calculate the angle of the shoulder
            alpha = np.arctan2(z_c-L1, rho_c)
            beta = np.arccos((R**2 + L_e**2 - L4**2) / (2 * R * L_e))
            theta2 = np.pi/2 - alpha - beta - np.arctan2(L3, L2)

            # Joint 4: Calculate the angle of the wrist
            # Wrist angle needs to ensure the end effector reaches the desired pose
            theta4 = -np.pi + (alpha + beta) + np.arccos(cos_theta3) + end_angle
                
            # Theta5 option based on detected block angle
            if(theta1 >= 0):
                theta5 = theta1 - (np.pi/2 - block_angle)

            elif(theta1 < 0):
                theta5 = block_angle - abs(theta1)
                
            solutions.append([theta1, theta2, theta3, theta4, theta5])
    
    # If no solution is found, return zero configuration
    if len(solutions) == 0:
        solutions.append([0, 0, 0, 0, 0])
    
    return np.array(solutions)