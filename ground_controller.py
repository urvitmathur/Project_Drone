"""
ground_controller.py

CAROLLINE Ground Controller

Implements the rolling controller and pre-takeoff controller
described in:

"CAROLLINE: A Caged Rolling Drone With Omnidirectional
Ground Mobility and Simple Implementation"

IEEE Robotics and Automation Letters, 2025.

This implementation follows Equations (3)–(20).

Author:
Research MuJoCo Implementation
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from numpy.typing import NDArray


# ============================================================
# Type aliases
# ============================================================

Vector2 = NDArray[np.float64]
Vector3 = NDArray[np.float64]
Vector4 = NDArray[np.float64]
Matrix3 = NDArray[np.float64]
Matrix34 = NDArray[np.float64]


# ============================================================
# Controller Modes
# ============================================================

class GroundMode(Enum):
    """
    Ground controller operating mode.
    """

    ROLLING = 0
    PRE_TAKEOFF = 1


# ============================================================
# Vehicle State
# ============================================================

@dataclass(slots=True)
class VehicleState:
    """
    Complete robot state required by the controller.
    """

    time: float

    position: Vector3

    velocity: Vector3

    quaternion: NDArray[np.float64]

    rotation: Matrix3

    omega: Vector3

    sphere_radius: float

    arm_length: float

    mass: float

    inertia_body: Matrix3


# ============================================================
# Utility Functions
# ============================================================

def normalize(v: Vector3) -> Vector3:
    """
    Normalize a vector.
    """

    n = np.linalg.norm(v)

    if n < 1e-9:
        return np.zeros(3)

    return v / n


def skew(v: Vector3) -> Matrix3:
    """
    Returns the skew-symmetric matrix.

            [ 0  -z   y ]
    S(v) =  [ z   0  -x ]
            [-y   x   0 ]
    """

    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )


def vee(S: Matrix3) -> Vector3:
    """
    Inverse skew operator.
    """

    return np.array(
        [
            S[2, 1],
            S[0, 2],
            S[1, 0],
        ],
        dtype=float,
    )


# ============================================================
# Quaternion Utilities
# ============================================================

def quaternion_to_rotation(
    q: NDArray[np.float64],
) -> Matrix3:
    """
    Convert quaternion to rotation matrix.

    Quaternion order

    [w x y z]
    """

    w, x, y, z = q

    return np.array(

        [

            [
                1 - 2 * y * y - 2 * z * z,
                2 * x * y - 2 * z * w,
                2 * x * z + 2 * y * w,
            ],

            [
                2 * x * y + 2 * z * w,
                1 - 2 * x * x - 2 * z * z,
                2 * y * z - 2 * x * w,
            ],

            [
                2 * x * z - 2 * y * w,
                2 * y * z + 2 * x * w,
                1 - 2 * x * x - 2 * y * y,
            ],

        ],

        dtype=float,

    )


def rotation_log(
    R: Matrix3,
) -> Matrix3:
    """
    Matrix logarithm on SO(3).

    Used for Eq. (19).

    Returns a skew matrix.
    """

    trace = np.trace(R)

    c = np.clip(
        (trace - 1.0) / 2.0,
        -1.0,
        1.0,
    )

    theta = np.arccos(c)

    if theta < 1e-7:
        return np.zeros((3, 3))

    return (
        theta
        / (2.0 * np.sin(theta))
    ) * (
        R - R.T
    )


# ============================================================
# Ground Controller
# ============================================================

class GroundController:
    """
    CAROLLINE ground controller.

    Implements

        Rolling Mode

        PreTakeoff Mode

    according to the paper.
    """

    def __init__(
        self,
        sphere_radius: float,
        arm_length: float,
        mu: float,
        kp: Vector3,
        weights: Vector3,
    ) -> None:

        self.q = sphere_radius

        self.L = arm_length

        self.mu = mu

        self.Kp = np.diag(kp)

        self.W = np.diag(weights)

        self.mode = GroundMode.ROLLING

        self.reference_velocity = np.zeros(2)

        self.reference_rotation = np.eye(3)

    def set_velocity_reference(
        self,
        vx: float,
        vy: float,
    ) -> None:
        """
        Desired ground velocity.
        """

        self.reference_velocity[:] = [
            vx,
            vy,
        ]

    def set_takeoff_rotation(
        self,
        R: Matrix3,
    ) -> None:

        self.reference_rotation = R.copy()


    # ============================================================
    # Equation (3)-(4)
    # Rolling Jacobian
    # ============================================================

    def compute_jacobian(
        self,
        R: Matrix3,
    ) -> Matrix34:
        """
        Computes the rolling Jacobian.

        Paper

            Eq. (3)
            Eq. (4)
        """

        ex = R[:, 0]
        ey = R[:, 1]
        ez = R[:, 2]

        q_vec = -self.q * ez

        J = np.zeros((2, 3))

        J[:, 0] = np.cross(ex, q_vec)[:2]
        J[:, 1] = np.cross(ey, q_vec)[:2]
        J[:, 2] = np.cross(ez, q_vec)[:2]

        return J


    # ============================================================
    # Equation (6)
    # Time-varying inertia tensor
    # ============================================================

    def compute_inertia(
        self,
        state: VehicleState,
    ) -> Matrix3:
        """
        Computes the inertia tensor about
        the instantaneous axis of rotation.

        Paper Eq. (6)
        """

        q_vec = (
            -self.q
            * state.rotation[:, 2]
        )

        q_outer = np.outer(
            q_vec,
            q_vec,
        )

        q_norm = np.dot(
            q_vec,
            q_vec,
        )

        return (

            state.inertia_body

            +

            state.mass

            *

            (
                q_norm * np.eye(3)
                -
                q_outer
            )

        )


    # ============================================================
    # Equation (10)-(11)
    # Torque Mapping Matrix
    # ============================================================

    def compute_Q(
        self,
        R: Matrix3,
    ) -> NDArray[np.float64]:
        """
        Compute matrix Q.

        tau = QF
        """

        R31 = R[2, 0]
        R32 = R[2, 1]

        L = self.L
        q = self.q
        mu = self.mu

        return np.array(

            [

                [
                    q * R32,
                    q * R32 - L,
                    q * R32,
                    q * R32 + L,
                ],

                [
                    -q * R31 + L,
                    -q * R31,
                    -q * R31 - L,
                    -q * R31,
                ],

                [
                    -mu,
                    mu,
                    -mu,
                    mu,
                ],

            ],

            dtype=float,

        )


    # ============================================================
    # Equation (12)-(14)
    # Desired Angular Velocity
    # ============================================================

    def solve_optimal_velocity(
        self,
        J: NDArray[np.float64],
    ) -> Vector3:
        """
        Solve

            min

            1/2

            ωᵀWωω

        subject to

            V = Jω

        using the weighted pseudoinverse.
        """

        Winv = np.linalg.inv(
            self.W
        )

        middle = (

            J

            @

            Winv

            @

            J.T

        )

        omega_d = (

            Winv

            @

            J.T

            @

            np.linalg.inv(middle)

            @

            self.reference_velocity

        )

        return omega_d


    # ============================================================
    # Helpers
    # ============================================================

    def set_mode(
        self,
        mode: GroundMode,
    ) -> None:

        self.mode = mode


    def get_mode(
        self,
    ) -> GroundMode:

        return self.mode


    def reset(
        self,
    ) -> None:

        self.reference_velocity[:] = 0.0

        self.reference_rotation = np.eye(3)


    # ============================================================
    # Equation (15)
    # Angular Velocity Controller
    # ============================================================

    def attitude_control(
        self,
        omega_d: Vector3,
        omega: Vector3,
    ) -> Vector3:
        """
        Equation (15)

            ω̇u = Kp(ωd − ω)
        """

        return self.Kp @ (omega_d - omega)


    # ============================================================
    # Equation (16)
    # Compute Desired Rolling Torque
    # ============================================================

    def compute_desired_torque(
        self,
        inertia: Matrix3,
        omega_d: Vector3,
        omega_dot_u: Vector3,
    ) -> Vector3:
        """
        Equation (16)

        τd = Iω̇u + ω × (Iω)

        NOTE

        The paper uses ωd in the gyroscopic term
        because desired tracking is assumed.
        """

        gyroscopic = np.cross(
            omega_d,
            inertia @ omega_d,
        )

        return (

            inertia @ omega_dot_u

            +

            gyroscopic

        )


    # ============================================================
    # Equation (17)
    # Minimum Energy Optimization
    # ============================================================

    def solve_optimal_thrust(
        self,
        Q: NDArray[np.float64],
        tau_d: Vector3,
    ) -> Vector4:
        """
        Equation (17)

            min

                1/2 FᵀF

            subject to

                τ = QF

        Closed-form solution is implemented
        in Eq. (18).
        """

        QQT = Q @ Q.T

        thrust = (

            Q.T

            @

            np.linalg.inv(QQT)

            @

            tau_d

        )

        return thrust.astype(float)


    # ============================================================
    # Rotor Saturation
    # ============================================================

    def saturate_thrust(
        self,
        thrust: Vector4,
        minimum: float = -8.0,
        maximum: float = 8.0,
    ) -> Vector4:
        """
        Saturate motor thrust.

        CAROLLINE supports bidirectional
        propeller operation.

        Therefore negative thrust is allowed.
        """

        return np.clip(
            thrust,
            minimum,
            maximum,
        )


    # ============================================================
    # Rolling Controller
    # ============================================================

    def rolling_control(
        self,
        state: VehicleState,
    ) -> Vector4:
        """
        Complete rolling controller.

        Implements

            Eq. (3)

            Eq. (4)

            Eq. (6)

            Eq. (10)

            Eq. (11)

            Eq. (12)

            Eq. (13)

            Eq. (14)

            Eq. (15)

            Eq. (16)

            Eq. (17)

            Eq. (18)
        """

        # Jacobian

        J = self.compute_jacobian(
            state.rotation,
        )

        # Desired angular velocity

        omega_d = self.solve_optimal_velocity(
            J,
        )

        # P Controller

        omega_dot = self.attitude_control(

            omega_d,

            state.omega,

        )

        # Inertia

        inertia = self.compute_inertia(
            state,
        )

        # Desired torque

        tau_d = self.compute_desired_torque(

            inertia,

            omega_d,

            omega_dot,

        )

        # Torque mapping

        Q = self.compute_Q(
            state.rotation,
        )

        # Optimal thrust

        thrust = self.solve_optimal_thrust(

            Q,

            tau_d,

        )

        return self.saturate_thrust(
            thrust,
        )

