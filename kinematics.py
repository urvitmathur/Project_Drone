"""
kinematics.py

Rolling kinematics for CAROLLINE.

Implements the rolling Jacobian
described in the paper.

Author: ChatGPT
"""

import numpy as np


class RollingKinematics:

    def __init__(self,
                 sphere_radius=0.40):

        self.radius = sphere_radius

    # ---------------------------------------------------------

    def contact_vector(self, R):

        """
        Returns vector from
        contact point
        to COM.

        q = R * [0,0,r]
        """

        return R @ np.array([0.0,0.0,self.radius])

    # ---------------------------------------------------------

    def contact_frame(self, R):

        """
        Returns

        ex
        ey
        ez

        expressed in world frame.
        """

        ex = R[:,0]

        ey = R[:,1]

        ez = R[:,2]

        return ex,ey,ez

    # ---------------------------------------------------------

    def jacobian(self,R):

        """
        Rolling Jacobian

        Equation (4)
        """

        q = self.contact_vector(R)

        ex,ey,ez = self.contact_frame(R)

        J = np.column_stack([

            np.cross(ex,q),

            np.cross(ey,q),

            np.cross(ez,q)

        ])

        return J[:2,:]

    # ---------------------------------------------------------

    def angular_to_linear(self,
                          omega,
                          R):

        """
        Equation (3)

        v = Jω
        """

        J = self.jacobian(R)

        return J @ omega

    # ---------------------------------------------------------

    def linear_to_angular(self,
                          velocity,
                          R,
                          W):

        """
        Equation (14)
        """

        J = self.jacobian(R)

        Winv = np.linalg.inv(W)

        omega = (
            Winv
            @ J.T
            @ np.linalg.inv(
                J
                @ Winv
                @ J.T
            )
            @ velocity
        )

        return omega