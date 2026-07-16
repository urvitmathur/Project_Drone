"""
state_estimator.py

Reads the MuJoCo state and converts it into a
robot state that controllers can use.

Author: ChatGPT
"""

import numpy as np
import mujoco


class StateEstimator:

    def __init__(self, model, data):

        self.model = model
        self.data = data

        # Body IDs
        self.body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            "cage"
        )

        # IMU Site
        self.imu_site = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            "imu"
        )

    # --------------------------------------------------

    def rotation_matrix(self):

        """
        Returns body rotation matrix.

        Shape:

        (3,3)
        """

        return self.data.xmat[self.body_id].reshape(3,3)

    # --------------------------------------------------

    def quaternion(self):

        """
        Body quaternion.
        """

        return self.data.xquat[self.body_id].copy()

    # --------------------------------------------------

    def position(self):

        """
        World position.
        """

        return self.data.xpos[self.body_id].copy()

    # --------------------------------------------------

    def linear_velocity(self):

        """
        World linear velocity.
        """

        return self.data.cvel[self.body_id][3:].copy()

    # --------------------------------------------------

    def angular_velocity(self):

        """
        World angular velocity.
        """

        return self.data.cvel[self.body_id][:3].copy()

    # --------------------------------------------------

    def imu_accelerometer(self):

        """
        Accelerometer reading.

        Requires accelerometer sensor
        in XML.
        """

        sensor_id = self.model.sensor(
            "body_linacc"
        ).id

        adr = self.model.sensor_adr[sensor_id]

        return self.data.sensordata[
            adr:adr+3
        ].copy()

    # --------------------------------------------------

    def imu_gyro(self):

        """
        Gyroscope reading.
        """

        sensor_id = self.model.sensor(
            "body_gyro"
        ).id

        adr = self.model.sensor_adr[sensor_id]

        return self.data.sensordata[
            adr:adr+3
        ].copy()

    # --------------------------------------------------

    def state(self):

        """
        Returns everything.

        This is the only function
        the controller should call.
        """

        return {

            "R": self.rotation_matrix(),

            "quat": self.quaternion(),

            "position": self.position(),

            "linear_velocity":
                self.linear_velocity(),

            "angular_velocity":
                self.angular_velocity(),

            "gyro":
                self.imu_gyro(),

            "accelerometer":
                self.imu_accelerometer()

        }