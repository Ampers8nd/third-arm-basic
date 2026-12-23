# Seven-DOF arm with two releasable bases

Open the model from the repository root with MuJoCo installed.

```bash
conda activate third_arm_basic
python -m mujoco.viewer --mjcf very-basic-arm/slinky.xml
```

The model needs only `slinky.xml` and the OBJ files in `assets/`.
It has seven actuated joint axes and a floating root. The `hold_a` weld
starts engaged and `hold_b` starts released. The `both_down` keyframe
places both flanges flat against their anchors. Gravity compensation is enabled.

Each rigid beam has a 90 × 80 mm section with 390 mm between joint centres.
Both flanges are 156 mm across, with 120 mm from mounting face to ball centre.
Mount dimensions, masses, damping, joint limits and torque ratings are estimates.

The OBJ meshes use metres. The optional `generate_meshes.py` script rebuilds
them from dimensions in millimetres. When resizing parts, also update the
joint offsets, sites and collision primitives in `slinky.xml`.
