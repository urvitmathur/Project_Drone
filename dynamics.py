"""
dynamics.py

Rigid-body dynamics for CAROLLINE.

Implements the time-varying inertia tensor and
Euler rigid-body dynamics.

Based on Section II-B of the CAROLLINE paper.

Author: ChatGPT
"""

import numpy as np


class Dynamics:

    def __init__(self,
                 body_mass,
                 body_inertia,
                 sphere_radius):

        """
        Parameters

        body_mass

            total mass

        body_inertia

            inertia tensor about COM

        sphere_radius

            cage radius
        """

        self.mass = body_mass

        self.IB = np.array(body_inertia)

        self.radius = sphere_radius

    # --------------------------------------------------------

    def contact_vector(self, R):

        """
        Vector from contact point
        to COM.
        """

        return R @ np.array([0,0,self.radius])

    # --------------------------------------------------------

    def inertia_tensor(self, R):

        """
        Equation (6)

        I = IB + M[(qᵀq)E − qqᵀ]
        """

        q = self.contact_vector(R)

        E = np.eye(3)

        qq = np.outer(q,q)

        I = self.IB + self.mass * (

            np.dot(q,q)*E

            -

            qq

        )

        return I

    # --------------------------------------------------------

    def coriolis(self,
                 omega,
                 R):

        """
        ω × Iω
        """

        I = self.inertia_tensor(R)

        return np.cross(

            omega,

            I @ omega

        )

    # --------------------------------------------------------

    def compute_torque(self,
                       omega_dot,
                       omega,
                       R):

        """
        Equation (16)

        τ = Iωdot + ω × Iω
        """

        I = self.inertia_tensor(R)

        tau = (

            I @ omega_dot

            +

            np.cross(

                omega,

                I @ omega

            )

        )

        return tau

    # --------------------------------------------------------

    def angular_acceleration(self,
                             torque,
                             omega,
                             R):

        """
        Solve

        Iωdot = τ − ω×Iω
        """

        I = self.inertia_tensor(R)

        rhs = torque - np.cross(

            omega,

            I @ omega

        )

        omega_dot = np.linalg.solve(

            I,

            rhs

        )

        return omega_dot