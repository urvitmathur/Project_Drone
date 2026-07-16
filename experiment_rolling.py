"""Autonomous ground-locomotion experiment for CAROLLINE.

This reproduces the bench test shown in the reference photo: the caged
drone starts upright on a green pad, rolls in a straight line across the
mat, and stops on a red goal pad. It uses exactly the same controllers,
gains and physical constants as the teleop runner (run.py) -- only the
mission logic (autonomous waypoint instead of keyboard) and the scene
(experiment_rolling.xml, with start/goal pads instead of the ramp) differ.

WHAT IT DOES
------------
  1. PRE_TAKEOFF  : reorients the cage upright on the start pad
                    (PreTakeoffController, same as run.py).
  2. ROLLING      : drives the sphere from the start pad to the goal pad
                    using RollingController.compute_control(), which turns
                    the position error into a desired ground velocity and
                    then into motor torques via the paper's rolling law.
  3. On arrival (or timeout) it stops the motors, prints a pass/fail
     summary, and saves an "actual vs desired" tracking chart.

USAGE
-----
    python experiment_rolling.py                  # opens the MuJoCo viewer
    python experiment_rolling.py --headless        # no viewer, just runs+plots
    python experiment_rolling.py --duration 40      # cap sim time (s)

OUTPUT
------
    experiment_rolling_diagnostics.png   -- actual vs desired position,
                                             velocity, position error and
                                             the ground trajectory with the
                                             start/goal pads marked.
"""

import argparse
import os
import time
import traceback

import numpy as np
import mujoco
import mujoco.viewer

import config
from controllers import RollingController, PreTakeoffController

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==============================================================================
# EXPERIMENT WAYPOINTS  (must match the pad centers in experiment_rolling.xml)
# ==============================================================================
START_XY = np.array([-1.8, -1.5])
GOAL_XY = np.array([1.8, 1.5])
ARRIVAL_RADIUS = 0.15          # m, same tolerance MissionManager uses
DEFAULT_DURATION = 60.0        # s, safety timeout if the goal is never reached

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "experiment_rolling.xml")
CHART_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "experiment_rolling_diagnostics.png")

MODE_PRE_TAKEOFF = "PRE_TAKEOFF"
MODE_ROLLING = "ROLLING"
MODE_DONE = "DONE"


class RollingExperiment:
    """Runs the START-pad -> GOAL-pad rolling test and records tracking data."""

    def __init__(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"MuJoCo XML not found: {model_path}")

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        self.pre_takeoff_ctrl = PreTakeoffController()
        self.roll_ctrl = RollingController()

        # Data-driven control allocation, identical to run.py: read geometry
        # and drag straight from the compiled model instead of hardcoding
        # arm lengths / motor signs.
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

        self.mode = MODE_PRE_TAKEOFF
        self.goal_xy = GOAL_XY.copy()

        # ------------------------------------------------------------
        # Logged data (actual vs desired), filled in by run()
        # ------------------------------------------------------------
        self.t_log = []
        self.mode_log = []
        self.pos_log = []            # actual [x, y, z]
        self.vel_log = []            # actual [vx, vy, vz]
        self.vel_cmd_log = []        # desired ground velocity [vx, vy]
        self.pos_err_log = []        # goal - actual, xy only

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

        vel = qvel[:3].copy()
        omega = qvel[3:6].copy()
        return pos, vel, r_mat, omega

    def _step_controller(self, pos, vel, r_mat, omega, dt):
        """One control step. Returns (thrust_cmd, torque_cmd, vel_cmd_xy)."""
        upright = r_mat[2, 2] > (1.0 - config.ORIENTATION_TOLERANCE)
        slow = np.linalg.norm(vel) < config.STATIONARY_VELOCITY

        if self.mode == MODE_PRE_TAKEOFF:
            thrust_cmd, torque_cmd = self.pre_takeoff_ctrl.compute_control(
                r_mat, omega)
            if upright and slow:
                print("[TRANSITION] PRE_TAKEOFF done -> ROLLING")
                self.mode = MODE_ROLLING
                self.roll_ctrl.reset()
            return thrust_cmd, torque_cmd, None

        elif self.mode == MODE_ROLLING:
            thrust_cmd, torque_cmd = self.roll_ctrl.compute_control(
                p_xy=pos[:2], p_xy_d=self.goal_xy, dp_xy=vel[:2],
                r_mat=r_mat, omega_body=omega, dt=dt)
            # Recover the desired ground velocity for logging (same law the
            # controller itself used internally).
            v_d = -self.roll_ctrl.kp_pos * (pos[:2] - self.goal_xy)
            speed = np.linalg.norm(v_d)
            if speed > self.roll_ctrl.v_max:
                v_d = v_d * (self.roll_ctrl.v_max / speed)

            if np.linalg.norm(pos[:2] - self.goal_xy) < ARRIVAL_RADIUS:
                print("[TRANSITION] ROLLING done -> GOAL REACHED")
                self.mode = MODE_DONE
            return thrust_cmd, torque_cmd, v_d

        else:  # MODE_DONE
            return 0.0, np.zeros(3), np.zeros(2)

    def run(self, duration: float, headless: bool) -> None:
        print(__doc__)
        print(f"[experiment] START pad = {START_XY}, GOAL pad = {self.goal_xy}")

        # Spawn upright on the start pad (matches experiment_rolling.xml).
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qpos[0:2] = START_XY
        self.data.qpos[2] = config.CAGE_RADIUS
        mujoco.mj_forward(self.model, self.data)

        viewer_ctx = (mujoco.viewer.launch_passive(self.model, self.data)
                     if not headless else None)

        done_at = None
        last_print = -1.0
        wall_start = time.perf_counter()

        try:
            while True:
                dt = self.model.opt.timestep

                # In viewer mode we do NOT auto-stop or auto-close once the
                # goal is reached -- the drone just holds position on the pad
                # so you can watch it, and the window stays open until you
                # close it yourself. In headless mode we still need a stop
                # condition, so we exit shortly after arrival there.
                if headless and self.data.time >= duration:
                    print(f"[experiment] Timeout at t={self.data.time:.1f}s "
                         f"-- goal not reached.")
                    break

                pos, vel, r_mat, omega = self.extract_drone_states()
                thrust_cmd, torque_cmd, vel_cmd_xy = self._step_controller(
                    pos, vel, r_mat, omega, dt)

                if self.mode == MODE_DONE and done_at is None:
                    done_at = self.data.time
                    print(f"[experiment] On goal pad at t={done_at:.1f}s "
                         f"-- holding position.")
                    if not headless:
                        print("[experiment] Close the viewer window when "
                             "you're ready to see the tracking chart.")

                self.data.ctrl[:4] = self.resolve_mixer(thrust_cmd, torque_cmd)
                mujoco.mj_step(self.model, self.data)

                self.t_log.append(self.data.time)
                self.mode_log.append(self.mode)
                self.pos_log.append(pos.copy())
                self.vel_log.append(vel.copy())
                self.vel_cmd_log.append(
                    vel_cmd_xy.copy() if vel_cmd_xy is not None
                    else np.array([np.nan, np.nan]))
                self.pos_err_log.append(self.goal_xy - pos[:2])

                # Console telemetry twice a second, so you can see the
                # controller is actually doing something even if the GUI
                # control panel is confusing/slow to refresh.
                if self.data.time - last_print >= 0.5:
                    last_print = self.data.time
                    print(f"[t={self.data.time:6.2f}s] mode={self.mode:12s} "
                         f"pos=({pos[0]:+.2f},{pos[1]:+.2f}) "
                         f"|v|={np.linalg.norm(vel[:2]):.2f} m/s  "
                         f"ctrl={np.array2string(self.data.ctrl[:4], precision=1)}")

                if viewer_ctx is not None:
                    if not viewer_ctx.is_running():
                        break
                    viewer_ctx.sync()
                    # Real-time pacing: without this, mj_step() runs far
                    # faster than wall-clock time and the whole maneuver can
                    # finish before you ever see it move.
                    target_wall = wall_start + self.data.time
                    lag = target_wall - time.perf_counter()
                    if lag > 0:
                        time.sleep(lag)

                if headless and done_at is not None and \
                        (self.data.time - done_at) > 1.5:
                    break
        except KeyboardInterrupt:
            print("\n[experiment] interrupted by user.")
        except Exception:
            # Never fail silently -- print the full traceback so a real bug
            # (bad geom/actuator name, singular matrix, etc.) is visible
            # instead of leaving a frozen, unexplained viewer window.
            print("\n[experiment] CRASHED -- see traceback below:")
            traceback.print_exc()
        finally:
            if viewer_ctx is not None:
                viewer_ctx.close()
            self._report()
            self._plot()

    # =========================================================================
    # Reporting
    # =========================================================================

    def _report(self) -> None:
        if not self.t_log:
            print("[experiment] No data recorded.")
            return

        pos = np.array(self.pos_log)
        err = np.array(self.pos_err_log)
        final_err = np.linalg.norm(err[-1])
        reached_goal = MODE_DONE in self.mode_log
        distance = np.sum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))

        print("\n" + "=" * 60)
        print("EXPERIMENT_ROLLING SUMMARY")
        print("=" * 60)
        print(f"Result            : {'GOAL REACHED' if reached_goal else 'TIMEOUT'}")
        print(f"Duration          : {self.t_log[-1]:.2f} s")
        print(f"Ground distance   : {distance:.2f} m")
        print(f"Start pad         : {START_XY}")
        print(f"Goal pad          : {self.goal_xy}")
        print(f"Final position    : [{pos[-1, 0]:.2f}, {pos[-1, 1]:.2f}]")
        print(f"Final tracking err: {final_err:.3f} m")
        print("=" * 60 + "\n")

    # =========================================================================
    # Actual vs desired chart
    # =========================================================================

    def _plot(self) -> None:
        if not self.t_log:
            return

        t = np.array(self.t_log)
        pos = np.array(self.pos_log)
        vel = np.array(self.vel_log)
        vcmd = np.array(self.vel_cmd_log)
        err = np.array(self.pos_err_log)

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        ((ax_traj, ax_pos), (ax_vel, ax_err)) = axes

        # ------------------------------------------------------------
        # Ground trajectory: actual path vs straight-line desired path,
        # with the start (green) / goal (red) pads marked.
        # ------------------------------------------------------------
        ax_traj.plot(pos[:, 0], pos[:, 1], color="tab:blue", lw=2,
                    label="Actual path")
        ax_traj.plot([START_XY[0], self.goal_xy[0]],
                    [START_XY[1], self.goal_xy[1]],
                    color="gray", ls="--", lw=1.5, label="Desired (straight line)")
        ax_traj.scatter(*START_XY, s=250, color="limegreen", edgecolor="k",
                       marker="o", zorder=5, label="START pad")
        ax_traj.scatter(*self.goal_xy, s=250, color="red", edgecolor="k",
                       marker="o", zorder=5, label="GOAL pad")
        ax_traj.set_title("Ground Trajectory: Actual vs Desired")
        ax_traj.set_xlabel("X [m]")
        ax_traj.set_ylabel("Y [m]")
        ax_traj.axis("equal")
        ax_traj.grid(alpha=0.3)
        ax_traj.legend(fontsize=8, loc="best")

        # ------------------------------------------------------------
        # Position vs time: actual x, y vs the fixed goal target.
        # ------------------------------------------------------------
        ax_pos.plot(t, pos[:, 0], color="tab:blue", label="Actual X")
        ax_pos.axhline(self.goal_xy[0], color="tab:blue", ls="--", alpha=0.6,
                      label="Desired X (goal)")
        ax_pos.plot(t, pos[:, 1], color="tab:orange", label="Actual Y")
        ax_pos.axhline(self.goal_xy[1], color="tab:orange", ls="--", alpha=0.6,
                      label="Desired Y (goal)")
        ax_pos.set_title("Position Tracking")
        ax_pos.set_xlabel("Time [s]")
        ax_pos.set_ylabel("Position [m]")
        ax_pos.grid(alpha=0.3)
        ax_pos.legend(fontsize=8, loc="best")

        # ------------------------------------------------------------
        # Velocity vs time: actual ground velocity vs commanded velocity
        # (the RollingController's P-law output before rate limiting).
        # ------------------------------------------------------------
        ax_vel.plot(t, vel[:, 0], color="tab:blue", lw=1.5, label="Actual Vx")
        ax_vel.plot(t, vcmd[:, 0], color="tab:blue", ls="--", lw=1.2,
                   alpha=0.8, label="Desired Vx")
        ax_vel.plot(t, vel[:, 1], color="tab:orange", lw=1.5, label="Actual Vy")
        ax_vel.plot(t, vcmd[:, 1], color="tab:orange", ls="--", lw=1.2,
                   alpha=0.8, label="Desired Vy")
        ax_vel.set_title("Ground Velocity: Actual vs Desired")
        ax_vel.set_xlabel("Time [s]")
        ax_vel.set_ylabel("Velocity [m/s]")
        ax_vel.grid(alpha=0.3)
        ax_vel.legend(fontsize=8, loc="best")

        # ------------------------------------------------------------
        # Position error magnitude vs time (distance remaining to goal).
        # ------------------------------------------------------------
        err_norm = np.linalg.norm(err, axis=1)
        ax_err.plot(t, err_norm, color="tab:red", lw=2)
        ax_err.axhline(ARRIVAL_RADIUS, color="black", ls="--",
                      label=f"Arrival tol. ({ARRIVAL_RADIUS} m)")
        ax_err.set_title("Distance to Goal")
        ax_err.set_xlabel("Time [s]")
        ax_err.set_ylabel("Error [m]")
        ax_err.grid(alpha=0.3)
        ax_err.legend(fontsize=8, loc="best")

        fig.suptitle("CAROLLINE -- experiment_rolling (Ground Locomotion Test)",
                     fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(CHART_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"[experiment] Actual-vs-desired chart saved to: {CHART_PATH}")


def main():
    parser = argparse.ArgumentParser(description="CAROLLINE ground-locomotion experiment")
    parser.add_argument("--headless", action="store_true",
                        help="Run without the MuJoCo viewer (faster, for CI/batch runs).")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help=f"Max sim time before timing out (default {DEFAULT_DURATION}s).")
    args = parser.parse_args()

    exp = RollingExperiment(model_path=MODEL_PATH)
    exp.run(duration=args.duration, headless=args.headless)


if __name__ == "__main__":
    main()