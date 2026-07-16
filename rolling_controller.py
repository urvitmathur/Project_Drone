"""
rolling_controller.py

High-level rolling controller for CAROLLINE.

Uses:
    - kinematics.py
    - dynamics.py
    - allocator.py

Implements Equations (14)-(18)
from the CAROLLINE paper.

Author: ChatGPT
"""

import numpy as np

from allocator import ForceAllocator
from kinematics import RollingKinematics
from dynamics import Dynamics


class RollingController:

    def __init__(self):

        # ----------------------------------------
        # Controller Gains
        # ----------------------------------------

        self.Kp = np.diag([8.0, 8.0, 4.0])

        # Weight matrix from Eq. (13)

        self.W = np.diag([
            1.0,
            1.0,
            10.0          # Penalize z-axis rolling
        ])

        # ----------------------------------------
        # Robot Parameters
        # ----------------------------------------

        self.mass = 0.94

        self.radius = 0.40

        self.body_inertia = np.diag([
            0.018,
            0.018,
            0.015
        ])

        # ----------------------------------------
        # Subsystems
        # ----------------------------------------

        self.kinematics = RollingKinematics(
            sphere_radius=self.radius
        )

        self.dynamics = Dynamics(
            body_mass=self.mass,
            body_inertia=self.body_inertia,
            sphere_radius=self.radius
        )

        self.allocator = ForceAllocator(
            sphere_radius=self.radius,
            arm_length=0.1125,
            mu=0.0201
        )

    # ------------------------------------------------------

    def desired_angular_velocity(
            self,
            desired_velocity,
            rotation_matrix):

        """
        Equation (14)

        Convert desired ground velocity
        into desired rolling angular velocity.
        """

        return self.kinematics.linear_to_angular(
            desired_velocity,
            rotation_matrix,
            self.W
        )

    # ------------------------------------------------------

    def angular_velocity_controller(
            self,
            omega_des,
            omega):

        """
        Equation (15)

        Proportional controller.
        """

        return self.Kp @ (omega_des - omega)

    # ------------------------------------------------------

    def desired_torque(
            self,
            omega_dot,
            omega,
            rotation_matrix):

        """
        Equation (16)

        Compute rigid-body torque.
        """

        return self.dynamics.compute_torque(
            omega_dot=omega_dot,
            omega=omega,
            R=rotation_matrix
        )

    # ------------------------------------------------------

    def allocate_motor_forces(
            self,
            torque,
            rotation_matrix):

        """
        Equations (17)-(18)
        """

        forces = self.allocator.allocate(
            desired_torque=torque,
            rotation_matrix=rotation_matrix
        )

        return self.allocator.saturate(forces)

    # ------------------------------------------------------

    def step(
            self,
            desired_velocity,
            omega,
            rotation_matrix):

        """
        Full controller pipeline.

        Inputs
        ------
        desired_velocity : ndarray (2,)
            Desired ground velocity

        omega : ndarray (3,)
            Current angular velocity

        rotation_matrix : ndarray (3x3)
            Current body orientation

        Returns
        -------
        motor_forces : ndarray (4,)
        """

        # ----------------------------------------
        # Eq. (14)
        # ----------------------------------------

        omega_des = self.desired_angular_velocity(
            desired_velocity,
            rotation_matrix
        )

        # ----------------------------------------
        # Eq. (15)
        # ----------------------------------------

        omega_dot = self.angular_velocity_controller(
            omega_des,
            omega
        )

        # ----------------------------------------
        # Eq. (16)
        # ----------------------------------------

        torque = self.desired_torque(
            omega_dot,
            omega,
            rotation_matrix
        )

        # ----------------------------------------
        # Eq. (17)-(18)
        # ----------------------------------------

        motor_forces = self.allocate_motor_forces(
            torque,
            rotation_matrix
        )

        return motor_forces