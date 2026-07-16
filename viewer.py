import time
import mujoco
import mujoco.viewer

MODEL = "scene.xml"

# -------------------------------------------------
# Load model
# -------------------------------------------------

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

# start from hover keyframe if available
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)

# -------------------------------------------------
# Launch viewer
# -------------------------------------------------

with mujoco.viewer.launch_passive(model, data) as viewer:

    viewer.cam.distance = 2.2
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -25
    viewer.cam.lookat[:] = [0.0, 0.0, 0.20]

    timestep = model.opt.timestep

    while viewer.is_running():

        start = time.time()

        mujoco.mj_step(model, data)

        # camera follows drone COM
        viewer.cam.lookat[:] = data.qpos[0:3]

        viewer.sync()

        elapsed = time.time() - start

        if elapsed < timestep:
            time.sleep(timestep - elapsed)