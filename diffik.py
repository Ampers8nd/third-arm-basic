from control import pose_to_torque
import math
import mujoco
import mujoco.viewer
import numpy as np
import time

# Integration timestep in seconds. This corresponds to the amount of time the joint
# velocities will be integrated for to obtain the desired joint positions.
integration_dt: float = 1.0

# Damping term for the pseudoinverse. This is used to prevent joint velocities from
# becoming too large when the Jacobian is close to singular.
damping: float = 1e-4

# Whether to enable gravity compensation.
# This is technically something we did for the original 3rd arm very recently.
gravity_compensation: bool = True

# Simulation timestep in seconds.
dt: float = 0.002

# Maximum allowable joint velocity in rad/s. Set to 0 to disable.
# In reality, this will be something that is not infinite, because the motors
# have a finite speed limit. Also, not all motors have the same speed limit.
max_angvel = 0.0

def main() -> None:
    assert mujoco.__version__ >= "3.1.0", "Please upgrade to mujoco 3.1.0 or later."
    
    # Load the model and data.
    model = mujoco.MjModel.from_xml_path("very-basic-arm/scene.xml")
    data = mujoco.MjData(model)

    # Base welds
    hold_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "hold_a")
    hold_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "hold_b")

    # Override the simulation timestep.
    model.opt.timestep = dt

    # End-effector site we wish to control, in this case a site attached
    # to the "last" link
    site_id = model.site("arm_tool").id

    # Name of bodies we wish to apply gravity compensation to.

    # LEAN SORRY: Should gravity compensation NOT be applied to floating_frame, aka the base?
    # In the future when we want to make it move like a slinky?
    body_names = [
        "arm_base",
        "arm_link1",
        "arm_link2",
        "arm_tool_base",
    ]

    body_ids = [model.body(name).id for name in body_names]
    if gravity_compensation:
        model.body_gravcomp[body_ids] = 1.0

    # We do gravity compensation here, but the controller in control doesnt actually do that?
    # So what does this do?
    # For the record whatever I did was probably right.

    # Get the dof and actuator ids for the joints we wish to control.
    # This needs to segregated for both joint and dofs
    dof_names = [
        "arm_shoulder_roll",
        "arm_shoulder_pitch",
        "arm_shoulder_yaw",
        "arm_elbow_pitch",
        "arm_wrist_roll",
        "arm_wrist_pitch",
        "arm_wrist_yaw"
    ]

    dof_ids = np.concatenate([
        model.joint("arm_shoulder").dofadr[0] + np.arange(3),
        model.joint("arm_elbow").dofadr,
        model.joint("arm_wrist").dofadr[0] + np.arange(3),
    ])
    actuator_ids = np.array([model.actuator(name).id for name in dof_names])
    # Each motor drives one local joint axis. Read its signed torque scale.
    actuator_joint_ids = model.actuator_trnid[actuator_ids, 0]
    gear_axes = dof_ids - model.jnt_dofadr[actuator_joint_ids]
    torque_scales = model.actuator_gear[actuator_ids, gear_axes]
    ctrl_min, ctrl_max = model.actuator_ctrlrange[actuator_ids].T

    # Initial joint configuration saved as a keyframe in the XML file.
    key_id = model.key("both_down").id

    # Mocap body we will control with our mouse.
    # SORRY: Slinky xml also has mocapid true objects. How are they supposed to be used?
    mocap_id = model.body("target").mocapid[0]

    # Pre-allocate numpy arrays.
    jac = np.zeros((6, model.nv))
    # print(model.nv)
    diag = damping * np.eye(6)
    error = np.zeros(6)
    error_pos = error[:3]
    error_ori = error[3:]
    site_quat = np.zeros(4)
    site_quat_conj = np.zeros(4)
    error_quat = np.zeros(4)

    # Define a trajectory for the end-effector site to follow.
    # def circle(t: float, r: float, h: float, k: float, f: float) -> np.ndarray:
    #     """Return the (x, y) coordinates of a circle with radius r centered at (h, k)
    #     as a function of time t and frequency f."""
    #     x = r * np.cos(2 * np.pi * f * t) + h
    #     y = r * np.sin(2 * np.pi * f * t) + k
    #     return np.array([x, y])

    anchored_base = 1 # 1 for A, 2 for B
    try_swap = False
    controls_resume_at = 0.0

    def key_callback(keycode):
        # Example: Apply control input on 'W' key
        nonlocal try_swap
        if keycode == ord('7'):
            # wait my code implicitly assumes a single button controls the swapping.
            try_swap = True
    
    def swap_base(a_pose: np.ndarray, b_pose: np.ndarray):
        # a_pose and b_pose both contain position and orientation data
        print("ATTEMPTING SWAP")
        nonlocal try_swap
        nonlocal anchored_base
        nonlocal site_id
        nonlocal controls_resume_at
        tgt_base = None 
        # check tgt_base for validity, otherwise bounce back (don't change)
        a_tgt_quat = np.array([1, 0, 0, 0])
        b_tgt_quat = np.array([0, 0, 1, 0])
        ang_delta = 15 # max angular error before swap is unfeasible 
        # Maybe make this cleaner, idk
        hold_tgt = None
        release_tgt = None
        new_site_id = None
        match anchored_base:
            case 1:
                tgt_base = 2
                cur_base = b_pose
                tgt_quat = b_tgt_quat
                hold_tgt = hold_b
                release_tgt = hold_a
                new_site_id = model.site("face_a").id
            case 2:
                tgt_base = 1
                cur_base = a_pose
                tgt_quat = a_tgt_quat
                hold_tgt = hold_a
                release_tgt = hold_b
                new_site_id = model.site("arm_tool").id

        cur_quat = cur_base[-4:]
        cur_pos = cur_base[:3]
        cur_normal = np.zeros(3)
        tgt_normal = np.zeros(3)
        mujoco.mju_rotVecQuat(cur_normal, np.array([0.0, 0.0, 1.0]), cur_quat)
        mujoco.mju_rotVecQuat(tgt_normal, np.array([0.0, 0.0, 1.0]), tgt_quat)
        dot = np.clip(np.dot(cur_normal, tgt_normal), -1.0, 1.0)
        angle_deg = math.degrees(np.arccos(dot))
        possible = abs(cur_pos[2]) <= 1e-3 and angle_deg < ang_delta
        if possible:
            anchored_base = tgt_base
            controls_resume_at = data.time + 0.5
            data.ctrl[actuator_ids] = 0.0
            # Start the target at the released base's mounting-face pose.
            data.eq_active[hold_tgt] = 1
            data.eq_active[release_tgt] = 0
            site_id = new_site_id
            data.mocap_pos[mocap_id] = data.site(site_id).xpos
            mujoco.mju_mat2Quat(
                data.mocap_quat[mocap_id], data.site(site_id).xmat
            )
            print("SWAPPED")
        else:
            print("CURRENT BASE CANNOT BE SWAPPED")
            print(cur_pos[2])
            print(angle_deg)


        try_swap = False
            
    

    with mujoco.viewer.launch_passive(
        model=model, data=data, key_callback=key_callback, show_left_ui=False, show_right_ui=False
    ) as viewer:
        # Reset the simulation to the initial keyframe.
        mujoco.mj_resetDataKeyframe(model, data, key_id)

        # Initialize the camera view to that of the free camera.
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        # Toggle site frame visualization.
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE

        while viewer.is_running():
            step_start = time.time()

            # Set the target position of the end-effector site.
            # data.mocap_pos[mocap_id, 0:2] = circle(data.time, 0.1, 0.5, 0.0, 0.5)
            # data

            # Position error.
            error_pos[:] = data.mocap_pos[mocap_id] - data.site(site_id).xpos

            # Orientation error.
            mujoco.mju_mat2Quat(site_quat, data.site(site_id).xmat)
            mujoco.mju_negQuat(site_quat_conj, site_quat)
            mujoco.mju_mulQuat(error_quat, data.mocap_quat[mocap_id], site_quat_conj)
            mujoco.mju_quat2Vel(error_ori, error_quat, 1.0)

            # Get the Jacobian with respect to the end-effector site.
            mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site_id)

            # Solve system of equations: J @ dq = error.
            if anchored_base == 1:
                jac[:, :6] = 0 # Set to 0 to make base A is anchored
                dq = jac.T @ np.linalg.solve(jac @ jac.T + diag, error)
                dq[:6] = 0
            else:
                # Allow only velocities that leave base B's mounting face stationary.
                anchor_jac = np.zeros((6, model.nv))
                mujoco.mj_jacSite(
                    model, data, anchor_jac[:3], anchor_jac[3:],
                    model.site("arm_tool").id,
                )
                _, singular_values, vh = np.linalg.svd(anchor_jac, full_matrices=True)
                tolerance = np.finfo(float).eps * max(anchor_jac.shape) * singular_values[0]
                rank = np.count_nonzero(singular_values > tolerance)
                nullspace = vh[rank:].T

                # Track base A within that allowed motion, keeping J_B @ dq = 0.
                reduced_jac = jac @ nullspace
                dq = nullspace @ reduced_jac.T @ np.linalg.solve(
                    reduced_jac @ reduced_jac.T + diag, error
                )

            # Scale down joint velocities if they exceed maximum.
            if max_angvel > 0:
                dq_abs_max = np.abs(dq).max()
                if dq_abs_max > max_angvel:
                    dq *= max_angvel / dq_abs_max

            # Integrate joint velocities to obtain joint positions.
            q = data.qpos.copy()
            mujoco.mj_integratePos(model, q, dq, integration_dt)
            # q and dq are both desired
            delta_q = np.zeros(model.nv) # separate dq that IS ONLY PASSED INTO THE CONTROLLER
            mujoco.mj_differentiatePos(model, delta_q, integration_dt, data.qpos, q)
            delta_dq = dq - data.qvel

            # Set the control signal.
            # SORRY: I disabled the clipping code (have to find that again)
            torques = pose_to_torque(delta_q, delta_dq)
            # print(torques.shape)
            # Convert joint torques (Nm) to motor inputs, then enforce XML limits.
            if data.time < controls_resume_at:
                data.ctrl[actuator_ids] = 0.0
            else:
                data.ctrl[actuator_ids] = torques[dof_ids] / torque_scales

            # Step the simulation.
            mujoco.mj_step(model, data)

            # i lowk don't know where this should go so im gonna put it here.
            # Swap base (if necessary)
            if try_swap:
                a_pos = data.site("face_a").xpos
                b_pos = data.site("arm_tool").xpos
                quat_a = np.zeros(4)
                quat_b = np.zeros(4)
                mujoco.mju_mat2Quat(quat_a, data.site("face_a").xmat)
                mujoco.mju_mat2Quat(quat_b, data.site("arm_tool").xmat)
                a_pose = np.concat((a_pos, quat_a))
                b_pose = np.concat((b_pos, quat_b))
                swap_base(a_pose, b_pose)

            viewer.sync()
            time_until_next_step = dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()

    



