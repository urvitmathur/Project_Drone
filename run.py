"""Keyboard-teleoperated runner for the CAROLLINE caged rolling drone.

CONTROLS
--------
  Modes:
    1  PRE-TAKEOFF   reorient the drone upright on the ground
    2  ROLLING       omnidirectional ground rolling  (drive with I/J/K/L)
    3  FLY           take off / hover / fly           (move with I/J/K/L, U/O)
    4  LAND          controlled vertical descent
    0  STOP          cut all motors

  Movement (I/J/K/L in the WORLD frame):
    I  forward  (+x)      K  backward (-x)
    J  left     (+y)      L  right    (-y)
    SPACE  stop moving / hold position
    U  climb (FLY only)   O  descend (FLY only)
    P  print diagnostics + save run_diagnostics.png (also auto-saved on exit)

Notes:
  * The MuJoCo passive viewer only reports key *presses* (no key-release),
    so movement keys latch: press I to roll forward until you press SPACE or K.
  * In ROLLING, I/J/K/L set a cardinal velocity command (overwrite).
  * In FLY, I/J/K/L nudge the target position; U/O change target altitude.
"""

import os

import numpy as np
import mujoco
import mujoco.viewer
import scipy.spatial.transform as transform

import config
from controllers import (RollingController, PreTakeoffController,
                         FlightController, LandingController)
from telemetry import TelemetryLogger
from diagnostics import Diagnostics


MODE_PRE_TAKEOFF = "PRE_TAKEOFF"
MODE_ROLLING = "ROLLING"
MODE_FLY = "FLY"
MODE_LAND = "LAND"
MODE_STOP = "STOP"

# Diagnostics are written next to this script, regardless of where you launch
# python from, so they are always easy to find.
DIAG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "run_diagnostics.png")

ROLL_SPEED = config.RollingGains.V_MAX     # m/s cardinal roll command
FLY_XY_STEP = 0.25                          # m per key press
FLY_Z_STEP = 0.15                           # m per key press


class CarollineSimulator:
    def __init__(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"MuJoCo XML not found: {model_path}")

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        self.telemetry = TelemetryLogger()
        self.roll_ctrl = RollingController()
        self.pre_takeoff_ctrl = PreTakeoffController()
        self.flight_ctrl = FlightController()
        self.land_ctrl = LandingController()

        # Data-driven control allocation (reads geometry + drag from model).
        n = 4
        sites = np.array([self.model.site_pos[self.model.site(f"thrust{i}").id]
                          for i in range(1, n + 1)])
        drag = np.array([self.model.actuator_gear[
                             self.model.actuator(f"motor{i}").id][5]
                         for i in range(1, n + 1)])
        A = np.vstack([np.ones(n), sites[:, 1], -sites[:, 0], drag])
        self._alloc_inv = np.linalg.inv(A)
        self._ctrl_lo = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_hi = self.model.actuator_ctrlrange[:, 1].copy()

        self.diag = Diagnostics(self._ctrl_lo, self._ctrl_hi,
                                config.CAGE_RADIUS)

        # Teleop state (mutated by the key callback).
        self.mode = MODE_PRE_TAKEOFF
        self.roll_vel_target = np.zeros(2)   # set by keys (world [vx, vy])
        self.roll_vel_cmd = np.zeros(2)      # slew-limited actual command
        self.flight_target = np.array([0.0, 0.0,
                                       config.ALTITUDE_TAKEOFF_TARGET])

    def resolve_mixer(self, thrust_cmd, torque_cmd):
        motors = self._alloc_inv @ np.concatenate([[thrust_cmd], torque_cmd])
        return np.clip(motors, self._ctrl_lo, self._ctrl_hi)

    def extract_drone_states(self):
        qpos = self.data.qpos[:7]
        qvel = self.data.qvel[:6]
        pos = qpos[:3].copy()

        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, qpos[3:7])
        r_mat = R.reshape(3, 3)

        euler = np.zeros(3)  # [yaw, pitch, roll]
        euler[0] = np.arctan2(r_mat[1, 0], r_mat[0, 0])
        euler[1] = np.arctan2(-r_mat[2, 0], np.hypot(r_mat[2, 1], r_mat[2, 2]))
        euler[2] = np.arctan2(r_mat[2, 1], r_mat[2, 2])

        vel = qvel[:3].copy()
        omega = qvel[3:6].copy()

        contact_force = 0.0
        for i in range(self.data.ncon):
            c = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, c)
            contact_force += abs(c[0])
        return pos, vel, r_mat, omega, contact_force, euler

    def _key_callback(self, keycode):
        k = chr(keycode) if 0 <= keycode < 0x110000 else ""

        if k == "1":
            self.mode = MODE_PRE_TAKEOFF
            print("[MODE] PRE-TAKEOFF (reorienting upright)")
        elif k == "2":
            self.mode = MODE_ROLLING
            self.roll_vel_target = np.zeros(2)
            self.roll_vel_cmd = np.zeros(2)
            self.roll_ctrl.reset()
            print("[MODE] ROLLING (drive with I/J/K/L, SPACE to stop)")
        elif k == "3":
            self.mode = MODE_FLY
            pos = self.data.qpos[:3].copy()
            self.flight_target = np.array([pos[0], pos[1],
                                           config.ALTITUDE_TAKEOFF_TARGET])
            self.flight_ctrl.vel_i[:] = 0.0
            print("[MODE] FLY (I/J/K/L move, U/O altitude)")
        elif k == "4":
            self.mode = MODE_LAND
            self.land_ctrl.reset(self.data.qpos[:3].copy())
            print("[MODE] LAND (descending)")
        elif k == "0":
            self.mode = MODE_STOP
            print("[MODE] STOP (motors off)")

        elif k == "I":
            if self.mode == MODE_ROLLING:
                self.roll_vel_target = np.array([ROLL_SPEED, 0.0])
            elif self.mode == MODE_FLY:
                self.flight_target[0] += FLY_XY_STEP
        elif k == "K":
            if self.mode == MODE_ROLLING:
                self.roll_vel_target = np.array([-ROLL_SPEED, 0.0])
            elif self.mode == MODE_FLY:
                self.flight_target[0] -= FLY_XY_STEP
        elif k == "J":
            if self.mode == MODE_ROLLING:
                self.roll_vel_target = np.array([0.0, ROLL_SPEED])
            elif self.mode == MODE_FLY:
                self.flight_target[1] += FLY_XY_STEP
        elif k == "L":
            if self.mode == MODE_ROLLING:
                self.roll_vel_target = np.array([0.0, -ROLL_SPEED])
            elif self.mode == MODE_FLY:
                self.flight_target[1] -= FLY_XY_STEP
        elif k == " ":
            if self.mode == MODE_ROLLING:
                self.roll_vel_target = np.zeros(2)
            elif self.mode == MODE_FLY:
                pos = self.data.qpos[:3].copy()
                self.flight_target[:2] = pos[:2]
        elif k == "U" and self.mode == MODE_FLY:
            self.flight_target[2] += FLY_Z_STEP
        elif k == "O" and self.mode == MODE_FLY:
            self.flight_target[2] = max(config.CAGE_RADIUS,
                                        self.flight_target[2] - FLY_Z_STEP)
        elif k == "P":
            # Print metrics + save a chart of the run so far.
            self.diag.report()
            self.diag.plot(DIAG_PATH)

    def execute_simulation(self):
        print(__doc__)
        try:
            with mujoco.viewer.launch_passive(
                    self.model, self.data,
                    key_callback=self._key_callback) as viewer:

                init = transform.Rotation.from_euler(
                    'zyx', [0.0, 90.0, 0.0], degrees=True).as_quat()
                self.data.qpos[3:7] = np.array([init[3], init[0],
                                                init[1], init[2]])
                self.data.qpos[2] = config.CAGE_RADIUS
                mujoco.mj_forward(self.model, self.data)

                while viewer.is_running():
                    dt = self.model.opt.timestep
                    pos, vel, r_mat, omega, contact_force, euler = \
                        self.extract_drone_states()

                    thrust_cmd, torque_cmd = 0.0, np.zeros(3)
                    pos_err = np.zeros(3)

                    if self.mode == MODE_PRE_TAKEOFF:
                        thrust_cmd, torque_cmd = \
                            self.pre_takeoff_ctrl.compute_control(r_mat, omega)
                        pos_err = np.array([0.0, 0.0, 1.0 - r_mat[2, 2]])

                    elif self.mode == MODE_ROLLING:
                        # Ramp the actual command toward the key-set target so a
                        # key press does not step the setpoint and jerk it.
                        delta = self.roll_vel_target - self.roll_vel_cmd
                        max_dv = config.RollingGains.ACCEL_LIMIT * dt
                        dist = np.linalg.norm(delta)
                        if dist > max_dv:
                            self.roll_vel_cmd = self.roll_vel_cmd + delta * (max_dv / dist)
                        else:
                            self.roll_vel_cmd = self.roll_vel_target.copy()
                        thrust_cmd, torque_cmd = self.roll_ctrl.velocity_to_thrust(
                            self.roll_vel_cmd, r_mat, omega, dt)
                        pos_err[:2] = self.roll_vel_cmd - vel[:2]

                    elif self.mode == MODE_FLY:
                        thrust_cmd, torque_cmd = self.flight_ctrl.compute_control(
                            pos=pos, pos_d=self.flight_target, vel=vel,
                            vel_d=np.zeros(3), acc_d=np.zeros(3), r_mat=r_mat,
                            omega_body=omega, yaw_d=0.0, dt=dt)
                        pos_err = pos - self.flight_target

                    elif self.mode == MODE_LAND:
                        thrust_cmd, torque_cmd = self.land_ctrl.compute_control(
                            pos=pos, vel=vel, r_mat=r_mat, omega_body=omega, dt=dt)
                        pos_err = np.array([0.0, 0.0, pos[2] - config.CAGE_RADIUS])

                    elif self.mode == MODE_STOP:
                        self.data.ctrl[:4] = 0.0
                        mujoco.mj_step(self.model, self.data)
                        viewer.sync()
                        continue

                    self.data.ctrl[:4] = self.resolve_mixer(thrust_cmd, torque_cmd)
                    mujoco.mj_step(self.model, self.data)

                    self.telemetry.log(mode=self.mode, pos=pos, euler=euler,
                                       vel=vel, ctrl=self.data.ctrl[:4],
                                       error_pos=pos_err)
                    # Diagnostics: log a velocity command only in ROLLING mode.
                    vel_cmd_xy = self.roll_vel_cmd if self.mode == MODE_ROLLING else None
                    self.diag.record(self.data.time, self.mode, pos, vel,
                                     vel_cmd_xy, omega, r_mat, self.data.ctrl[:4])
                    viewer.sync()
        except KeyboardInterrupt:
            print("\n[run] interrupted — writing diagnostics before exit.")
        finally:
            # Always dump a final report + chart, however the run ended.
            self.diag.report()
            self.diag.plot(DIAG_PATH)


if __name__ == "__main__":
    sim = CarollineSimulator(model_path="scene_cage.xml")
    sim.execute_simulation()