"""Controllers for CAROLLINE.

Every controller returns a tuple (T, tau_body):
    T         : desired net thrust along body +z          (scalar, N)
    tau_body  : desired body-frame torque [tx, ty, tz]    (Nm)

The conversion from (T, tau_body) to the four motor thrusts is done ONCE in
run.py by inverting the physical allocation matrix that is read directly from
the MuJoCo model. Controllers therefore never touch arm lengths or motor
signs, which removes the whole class of mixer sign bugs.

RollingController implements the paper's rolling model directly:
    desired ground velocity  ->  desired sphere angular velocity (rolling
    kinematics, Eq. 3-4)  ->  angular-velocity P law (Eq. 15)  ->  rolling
    torque via the inertia about the contact point (Eq. 16).
Because the drone is rigidly fixed inside the cage, the whole body tumbles
while rolling; we therefore control angular velocity about the vertical
(world) axes, NOT body attitude. Trying to hold the body upright while
rolling (the previous approach) fights the rolling motion itself.
"""

from typing import Tuple

import numpy as np

import config


def _vee(S: np.ndarray) -> np.ndarray:
    """Inverse-hat: extract the axial vector of a skew-symmetric matrix."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


class RollingController:
    """Omnidirectional sphere-rolling controller (paper Eq. 12-18)."""

    def __init__(self) -> None:
        self.kp_pos = config.RollingGains.KP_POS
        self.v_max = config.RollingGains.V_MAX
        self.kw = config.RollingGains.KW
        self.ki_w = config.RollingGains.KI_W
        self.i_clamp = config.RollingGains.I_CLAMP
        self.f_press = config.RollingGains.F_PRESS
        self.rho = config.CAGE_RADIUS
        # Angular-velocity error integrator (world frame), for slope climbing.
        self.i_omega = np.zeros(3)
        # Inertia about the ground contact point (parallel-axis, Eq. 6):
        # horizontal axes get + M*rho^2; vertical axis unchanged.
        Ic = config.INERTIA.copy()
        Ic[0] += config.MASS * self.rho ** 2
        Ic[1] += config.MASS * self.rho ** 2
        self.I_contact = np.diag(Ic)

    def reset(self) -> None:
        """Clear the integrator (call when re-entering rolling mode)."""
        self.i_omega = np.zeros(3)

    def velocity_to_thrust(self,
                           v_d: np.ndarray,
                           r_mat: np.ndarray,
                           omega_body: np.ndarray,
                           dt: float = 0.0) -> Tuple[float, np.ndarray]:
        """Core rolling law: desired ground velocity -> (thrust, body torque).

        Used directly by keyboard teleop, and by compute_control() after the
        position loop produces v_d.
            v_d        : desired ground velocity [vx, vy] (world frame)
            r_mat      : 3x3 body->world rotation matrix
            omega_body : body-frame angular velocity (MuJoCo qvel[3:6])
            dt         : timestep for the integrator (0 disables integration)
        """
        v_d = np.asarray(v_d, dtype=float)
        speed = np.linalg.norm(v_d)
        if speed > self.v_max:
            v_d = v_d * (self.v_max / speed)

        # Rolling kinematics: for a sphere of radius rho rolling without slip,
        #   vx = rho*wy ,  vy = -rho*wx   (world frame).
        # wz is left at 0 (yaw comes only from weak drag torque).
        w_d = np.array([-v_d[1] / self.rho,
                         v_d[0] / self.rho,
                         0.0])

        # Angular-velocity error, compared in the world frame.
        w_world = r_mat @ omega_body
        e_w = w_d - w_world

        # Integrate the error (world frame) with anti-windup. This supplies the
        # steady holding torque needed on inclines so the drone can climb ramps
        # instead of stalling at the base.
        if dt > 0.0:
            self.i_omega = np.clip(self.i_omega + e_w * dt,
                                   -self.i_clamp, self.i_clamp)

        # PI angular-velocity law (Eq. 15 + integral).
        w_dot = self.kw * e_w + self.ki_w * self.i_omega

        # Rolling torque via inertia about the contact point (Eq. 16),
        # then rotate world torque into the body frame for allocation.
        tau_world = self.I_contact @ w_dot + np.cross(w_d, self.I_contact @ w_d)
        tau_body = r_mat.T @ tau_world
        return self.f_press, tau_body

    def compute_control(self,
                        p_xy: np.ndarray,
                        p_xy_d: np.ndarray,
                        dp_xy: np.ndarray,
                        r_mat: np.ndarray,
                        omega_body: np.ndarray,
                        dt: float = 0.0) -> Tuple[float, np.ndarray]:
        """Waypoint mode: position error -> desired velocity -> rolling law."""
        v_d = -self.kp_pos * (p_xy - p_xy_d)
        return self.velocity_to_thrust(v_d, r_mat, omega_body, dt)


class PreTakeoffController:
    """Posture recovery to an upright attitude (paper Eq. 19-20)."""

    def __init__(self) -> None:
        self.kp = config.PreTakeoffGains.KP_SO3
        self.kd = config.PreTakeoffGains.KD_SO3

    def compute_control(self, r_mat: np.ndarray,
                        omega_body: np.ndarray) -> Tuple[float, np.ndarray]:
        # Target attitude = upright, yaw 0.
        r_d = np.eye(3)
        # SO(3) attitude error (Lee et al. convention).
        e_R = _vee(0.5 * (r_d.T @ r_mat - r_mat.T @ r_d))
        # Zero net thrust; pure recovery torque. With bidirectional motors the
        # allocation can realise a pure torque (some thrusts negative) which
        # rolls the ball until the drone is upright.
        tau = -self.kp * e_R - self.kd * omega_body
        return 0.0, tau


class FlightController:
    """Cascaded position/attitude flight controller."""

    def __init__(self) -> None:
        g = config.FlightGains
        self.kp_pos = g.KP_POS
        self.kp_vel = g.KP_VEL
        self.ki_vel = g.KI_VEL
        self.kp_att = g.KP_ATT
        self.kd_rate = g.KD_RATE
        self.vel_i = np.zeros(3)

    def compute_control(self,
                        pos: np.ndarray,
                        pos_d: np.ndarray,
                        vel: np.ndarray,
                        vel_d: np.ndarray,
                        acc_d: np.ndarray,
                        r_mat: np.ndarray,
                        omega_body: np.ndarray,
                        yaw_d: float,
                        dt: float) -> Tuple[float, np.ndarray]:
        # --- Outer loop: position -> velocity target ------------------------
        vel_target = -self.kp_pos * (pos - pos_d) + vel_d

        # --- Velocity -> desired force vector (world frame) -----------------
        vel_err = vel - vel_target
        self.vel_i = np.clip(self.vel_i + vel_err * dt, -2.0, 2.0)
        f_des = (-self.kp_vel * vel_err
                 - self.ki_vel * self.vel_i
                 + np.array([0.0, 0.0, config.GRAVITY]) * config.MASS
                 + acc_d * config.MASS)

        # --- Thrust magnitude = projection of f_des onto body z -------------
        T = float(np.dot(f_des, r_mat[:, 2]))
        T = max(0.1, T)

        # --- Desired attitude: body z along f_des, heading = yaw_d ----------
        z_b = f_des / np.linalg.norm(f_des)
        x_c = np.array([np.cos(yaw_d), np.sin(yaw_d), 0.0])
        y_b = np.cross(z_b, x_c)
        y_b /= np.linalg.norm(y_b)
        x_b = np.cross(y_b, z_b)
        r_d = np.column_stack((x_b, y_b, z_b))

        # --- Attitude + rate loop -> body torque ----------------------------
        e_R = _vee(0.5 * (r_d.T @ r_mat - r_mat.T @ r_d))
        tau = -self.kp_att * e_R - self.kd_rate * omega_body
        return T, tau


class LandingController:
    """Gentle constant-velocity descent that holds horizontal position.

    The previous version drove the *position* target to z=0 with the full
    flight gain, so the velocity target blew up to ~ -2 m/s and the drone
    slammed down. Here we command a bounded descent *velocity* directly (zero
    vertical position error), and ease that speed to near zero close to the
    ground, so touchdown is soft.
    """

    def __init__(self) -> None:
        self.flight_ctrl = FlightController()
        self.touchdown_xy = None

    def reset(self, pos: np.ndarray) -> None:
        """Latch the horizontal touchdown point and clear flight integrator."""
        self.touchdown_xy = pos[:2].copy()
        self.flight_ctrl.vel_i[:] = 0.0

    def compute_control(self, pos, vel, r_mat, omega_body, dt):
        if self.touchdown_xy is None:
            self.touchdown_xy = pos[:2].copy()

        g = config.LandingGains
        # Height above the resting height (center at CAGE_RADIUS on the floor).
        h = pos[2] - config.CAGE_RADIUS
        v_des = g.DESCENT_SPEED
        if h < g.SLOWDOWN_HEIGHT:
            frac = max(g.MIN_SPEED_FRAC, h / g.SLOWDOWN_HEIGHT)
            v_des = g.DESCENT_SPEED * frac

        # Zero vertical position error (pos_d z = current z) so the vertical
        # velocity target equals v_des exactly -> smooth, bounded descent.
        pos_d = np.array([self.touchdown_xy[0], self.touchdown_xy[1], pos[2]])
        vel_d = np.array([0.0, 0.0, v_des])
        return self.flight_ctrl.compute_control(
            pos=pos, pos_d=pos_d, vel=vel, vel_d=vel_d,
            acc_d=np.zeros(3), r_mat=r_mat, omega_body=omega_body,
            yaw_d=0.0, dt=dt)