"""
allocator.py

Motor force allocation for CAROLLINE.

Implements the torque allocation described in
the CAROLLINE paper.

τ = QF

Author: ChatGPT
"""

import numpy as np


class ForceAllocator:

    def __init__(self,
                 sphere_radius=0.20,
                 arm_length=0.1125,
                 mu=0.0201):

        self.q = sphere_radius
        self.L = arm_length
        self.mu = mu

    # -----------------------------------------------------

    def build_Q(self, R):

        """
        R : 3x3 rotation matrix

        Returns

        Q (3x4)
        """

        R31 = R[2, 0]
        R32 = R[2, 1]

        q = self.q
        L = self.L
        mu = self.mu

        Q = np.array([
            [ q*R32,
              q*R32 - L,
              q*R32,
              q*R32 + L],

            [-q*R31 + L,
             -q*R31,
             -q*R31 - L,
             -q*R31],

            [-mu,
              mu,
             -mu,
              mu]
        ])

        return Q

    # -----------------------------------------------------

    def allocate(self,
                 desired_torque,
                 rotation_matrix):

        """
        desired_torque

            τ = [τx τy τz]

        rotation_matrix

            body orientation

        Returns

            Motor thrusts
        """

        Q = self.build_Q(rotation_matrix)

        QQT = Q @ Q.T

        forces = Q.T @ np.linalg.inv(QQT) @ desired_torque

        return forces

    # -----------------------------------------------------

    def saturate(self,
                 forces,
                 minimum=-5.0,
                 maximum=5.0):

        return np.clip(
            forces,
            minimum,
            maximum
        )