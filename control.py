import mujoco
import numpy as np
import time

## Controller File to convert desired pose to torque 
def pose_to_torque(dpose: np.ndarray, dpose_dot: np.ndarray) -> np.ndarray:
    Kp = 200
    Kd = 200
    # completely random made up variables btw lmao
    torques = Kp*dpose + Kd*dpose_dot

    return torques