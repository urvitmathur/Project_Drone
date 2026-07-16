"""
main.py

Main simulation loop.

Author: ChatGPT
"""

import mujoco
import mujoco.viewer
import numpy as np

from state_estimator import StateEstimator

from motor_model import QuadMotorModel
from rolling_controller import RollingController


# ----------------------------------------------------
# Load model
# ----------------------------------------------------

model = mujoco.MjModel.from_xml_path(
    "scene_cage.xml"
)

data = mujoco.MjData(model)

# ----------------------------------------------------
# Create objects
# ----------------------------------------------------

estimator = StateEstimator(model, data)

controller = RollingController()

motors = QuadMotorModel()

# ----------------------------------------------------

dt = model.opt.timestep

desired_velocity = np.array([

    0.4,

    0.0

])

# ----------------------------------------------------

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        # --------------------------------------------
        # Read State
        # --------------------------------------------

        state = estimator.state()

        omega = state["angular_velocity"]

        R = state["R"]

        # --------------------------------------------
        # Controller
        # --------------------------------------------

        motor_forces = controller.step(

            desired_velocity,

            omega,

            R

        )

        # --------------------------------------------
        # Normalize
        # --------------------------------------------

        maximum = np.max(np.abs(motor_forces))

        if maximum > 1:

            commands = motor_forces / maximum

        else:

            commands = motor_forces

        # --------------------------------------------
        # Motor Dynamics
        # --------------------------------------------

        motors.set_commands(commands)

        motors.update(dt)

        # --------------------------------------------
        # Send to MuJoCo
        # --------------------------------------------

        data.ctrl[:] = motors.actuator_commands()

        # --------------------------------------------
        # Step Physics
        # --------------------------------------------

        mujoco.mj_step(model, data)

        viewer.sync()