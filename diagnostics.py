"""
===============================================================================
CAROLLINE Diagnostics Module
===============================================================================

Author : Pawan Kumar
Project: CAROLLINE
Purpose:
    Records every simulation timestep and produces publication-quality
    diagnostics for rolling, flight and hybrid locomotion.

The diagnostics answer five engineering questions:

1. Did the mission complete?
2. Was the controller stable?
3. How accurately was the vehicle tracking commands?
4. How efficiently were the motors used?
5. Is the robot suitable for real-world deployment?

Later sections of this file generate:

    • Mission timeline
    • Rolling velocity tracking
    • Position tracking error
    • Motor utilisation
    • Attitude evolution
    • Ground trajectory
    • Flight trajectory
    • Summary report

===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


# =============================================================================
# Mission Phases
# =============================================================================

GROUND_PHASES = (
    "PRE_TAKEOFF",
    "ROLLING",
    "LANDED_RECOVER",
)

AIR_PHASES = (
    "TAKEOFF",
    "FLIGHT",
    "LANDING",
)


# =============================================================================
# Phase Information
# =============================================================================

@dataclass
class PhaseInfo:

    name: str
    start: float
    end: float

    @property
    def duration(self):

        return self.end - self.start


# =============================================================================
# Diagnostics Class
# =============================================================================

class Diagnostics:

    """
    Complete experiment recorder.

    Stores all simulation data and computes statistics once the run
    has finished.

    Nothing expensive is calculated during simulation.
    Everything is computed afterwards.
    """

    def __init__(
        self,
        ctrl_lo: np.ndarray,
        ctrl_hi: np.ndarray,
        cage_radius: float,
    ):

        self.ctrl_lo = np.asarray(ctrl_lo, dtype=float)
        self.ctrl_hi = np.asarray(ctrl_hi, dtype=float)

        self.cage_radius = cage_radius

        # ------------------------------------------------------------
        # Time
        # ------------------------------------------------------------

        self.time: List[float] = []

        # ------------------------------------------------------------
        # Mission mode
        # ------------------------------------------------------------

        self.mode: List[str] = []

        # ------------------------------------------------------------
        # States
        # ------------------------------------------------------------

        self.position: List[np.ndarray] = []

        self.velocity: List[np.ndarray] = []

        self.angular_velocity: List[np.ndarray] = []

        self.rotation_matrix: List[np.ndarray] = []

        # ------------------------------------------------------------
        # Commands
        # ------------------------------------------------------------

        self.velocity_command: List[np.ndarray] = []

        self.motor_commands: List[np.ndarray] = []

        # ------------------------------------------------------------
        # Derived quantities
        # ------------------------------------------------------------

        self.uprightness: List[float] = []

        self.roll: List[float] = []

        self.pitch: List[float] = []

        self.yaw: List[float] = []

        # ------------------------------------------------------------
        # Cached metrics
        # ------------------------------------------------------------

        self._metrics = None

        self._phase_cache = None

    # =========================================================================
    # Record Simulation Step
    # =========================================================================

    def record(
        self,
        t,
        mode,
        pos,
        vel,
        vel_cmd_xy,
        omega_body,
        r_mat,
        motors,
    ):
        """
        Store one simulation timestep.

        Nothing is analysed here.
        Only raw data is stored.
        """

        self.time.append(float(t))

        self.mode.append(str(mode))

        p = np.asarray(pos, dtype=float)
        v = np.asarray(vel, dtype=float)
        w = np.asarray(omega_body, dtype=float)
        R = np.asarray(r_mat, dtype=float)
        m = np.asarray(motors, dtype=float)

        self.position.append(p)
        self.velocity.append(v)
        self.angular_velocity.append(w)
        self.rotation_matrix.append(R)
        self.motor_commands.append(m)

        # ------------------------------------------------------------
        # Desired rolling velocity
        # ------------------------------------------------------------

        if vel_cmd_xy is None:

            self.velocity_command.append(
                np.array([np.nan, np.nan], dtype=float)
            )

        else:

            self.velocity_command.append(
                np.asarray(vel_cmd_xy, dtype=float)
            )

        # ------------------------------------------------------------
        # Uprightness
        # ------------------------------------------------------------

        self.uprightness.append(float(R[2, 2]))

        # ------------------------------------------------------------
        # Roll Pitch Yaw
        # ------------------------------------------------------------

        roll, pitch, yaw = self._rotation_to_rpy(R)

        self.roll.append(roll)

        self.pitch.append(pitch)

        self.yaw.append(yaw)

    # =========================================================================
    # Rotation Matrix -> Roll Pitch Yaw
    # =========================================================================

    @staticmethod
    def _rotation_to_rpy(R):

        """
        Converts rotation matrix to Euler angles.

        Returns
        -------
        roll
        pitch
        yaw

        radians
        """

        pitch = np.arcsin(-R[2, 0])

        cp = np.cos(pitch)

        if abs(cp) < 1e-8:

            roll = 0.0

            yaw = np.arctan2(-R[0, 1], R[1, 1])

        else:

            roll = np.arctan2(R[2, 1], R[2, 2])

            yaw = np.arctan2(R[1, 0], R[0, 0])

        return roll, pitch, yaw

    # =========================================================================
    # Convert Lists to Arrays
    # =========================================================================

    def _arrays(self):

        return dict(

            t=np.asarray(self.time),

            mode=np.asarray(self.mode),

            pos=np.asarray(self.position),

            vel=np.asarray(self.velocity),

            omega=np.asarray(self.angular_velocity),

            motors=np.asarray(self.motor_commands),

            vcmd=np.asarray(self.velocity_command),

            r22=np.asarray(self.uprightness),

            roll=np.asarray(self.roll),

            pitch=np.asarray(self.pitch),

            yaw=np.asarray(self.yaw),
        )

    # =========================================================================
    # Phase Masks
    # =========================================================================

    def _phase_masks(self):

        """
        Boolean masks for every mission phase.

        Makes plotting and metrics much easier.
        """

        A = self._arrays()

        mode = A["mode"]

        masks = {

            "PRE_TAKEOFF": mode == "PRE_TAKEOFF",

            "ROLLING": mode == "ROLLING",

            "TAKEOFF": mode == "TAKEOFF",

            "FLIGHT": mode == "FLIGHT",

            "LANDING": mode == "LANDING",

            "LANDED_RECOVER": mode == "LANDED_RECOVER",

            "GROUND": np.isin(mode, GROUND_PHASES),

            "AIR": np.isin(mode, AIR_PHASES),

        }

        return masks
    
    # =========================================================================
    # Compute Metrics
    # =========================================================================

    def metrics(self):
        """
        Computes all performance metrics.

        Results are cached after the first call.
        """

        if self._metrics is not None:
            return self._metrics

        A = self._arrays()
        masks = self._phase_masks()

        t = A["t"]
        pos = A["pos"]
        vel = A["vel"]
        omega = A["omega"]
        motors = A["motors"]
        vcmd = A["vcmd"]

        if len(t) < 2:
            return {}

        # ------------------------------------------------------------
        # Time step
        # ------------------------------------------------------------

        dt = np.diff(t)

        dt[dt <= 0] = np.median(dt)

        # ------------------------------------------------------------
        # Basic motion
        # ------------------------------------------------------------

        speed = np.linalg.norm(vel[:, :2], axis=1)

        body_rate = np.linalg.norm(omega, axis=1)

        distance = np.sum(

            np.linalg.norm(

                np.diff(pos[:, :2], axis=0),

                axis=1,

            )

        )

        mission_duration = t[-1] - t[0]

        # ------------------------------------------------------------
        # Ground distance
        # ------------------------------------------------------------

        gmask = masks["GROUND"]

        ground_distance = 0.0

        idx = np.where(gmask)[0]

        if len(idx) > 2:

            ground_distance = np.sum(

                np.linalg.norm(

                    np.diff(pos[idx, :2], axis=0),

                    axis=1,

                )

            )

        # ------------------------------------------------------------
        # Flight distance
        # ------------------------------------------------------------

        fmask = masks["AIR"]

        idx = np.where(fmask)[0]

        flight_distance = 0.0

        if len(idx) > 2:

            flight_distance = np.sum(

                np.linalg.norm(

                    np.diff(pos[idx, :3], axis=0),

                    axis=1,

                )

            )

        # ------------------------------------------------------------
        # Rolling velocity tracking
        # ------------------------------------------------------------

        rmask = masks["ROLLING"]

        valid = rmask & (~np.isnan(vcmd[:, 0]))

        if np.any(valid):

            err = vcmd[valid] - vel[valid, :2]

            rmse = np.sqrt(

                np.mean(err ** 2, axis=0)

            )

            mean_error = np.mean(

                np.linalg.norm(err, axis=1)

            )

            peak_error = np.max(

                np.linalg.norm(err, axis=1)

            )

            tail = err[int(0.75 * len(err)):]

            steady = np.mean(

                np.abs(tail),

                axis=0,

            )

        else:

            rmse = np.array([np.nan, np.nan])

            steady = np.array([np.nan, np.nan])

            mean_error = np.nan

            peak_error = np.nan

        # ------------------------------------------------------------
        # Speed statistics
        # ------------------------------------------------------------

        average_speed = np.mean(speed)

        maximum_speed = np.max(speed)

        maximum_body_rate = np.max(body_rate)

        # ------------------------------------------------------------
        # Motor utilisation
        # ------------------------------------------------------------

        span = np.maximum(self.ctrl_hi - self.ctrl_lo, 1e-6)

        utilisation = (

            np.abs(motors)

            / np.maximum(np.abs(self.ctrl_hi), 1e-6)

        )

        average_utilisation = float(

            np.mean(utilisation)

        )

        peak_utilisation = float(

            np.max(utilisation)

        )

        # ------------------------------------------------------------
        # Motor saturation
        # ------------------------------------------------------------

        near_hi = motors >= (

            self.ctrl_hi - 0.01 * span

        )

        near_lo = motors <= (

            self.ctrl_lo + 0.01 * span

        )

        saturation = float(

            np.mean(

                np.any(

                    near_hi | near_lo,

                    axis=1,

                )

            )

        )

        # ------------------------------------------------------------
        # Motor chatter
        # ------------------------------------------------------------

        dctrl = np.diff(motors, axis=0)

        chatter = np.mean(

            np.abs(

                dctrl

            )

            / dt[:, None]

        )

        # ------------------------------------------------------------
        # Height statistics
        # ------------------------------------------------------------

        z = pos[:, 2]

        ground_height = z[gmask]

        if len(ground_height):

            mean_ground_height = np.mean(ground_height)

            std_ground_height = np.std(ground_height)

        else:

            mean_ground_height = np.nan

            std_ground_height = np.nan

        # ------------------------------------------------------------
        # Vertical bounce
        # ------------------------------------------------------------

        if np.count_nonzero(gmask) > 5:

            vz = vel[gmask, 2]

            bounce_std = np.std(vz)

            bounce_peak = np.max(

                np.abs(vz)

            )

        else:

            bounce_std = np.nan

            bounce_peak = np.nan

        # ------------------------------------------------------------
        # Attitude
        # ------------------------------------------------------------

        roll_deg = np.rad2deg(A["roll"])

        pitch_deg = np.rad2deg(A["pitch"])

        yaw_deg = np.rad2deg(A["yaw"])

        tilt = np.rad2deg(

            np.arccos(

                np.clip(

                    A["r22"],

                    -1,

                    1,

                )

            )

        )

        max_roll = np.max(

            np.abs(roll_deg)

        )

        max_pitch = np.max(

            np.abs(pitch_deg)

        )

        max_tilt = np.max(

            tilt

        )

        mean_uprightness = np.mean(

            A["r22"][gmask]

        )

        # ------------------------------------------------------------
        # Control effort
        # ------------------------------------------------------------

        effort = np.sum(

            np.sum(

                np.abs(motors),

                axis=1,

            )[:-1]

            * dt

        )

        # ------------------------------------------------------------
        # Mission completion
        # ------------------------------------------------------------

        phases_completed = {

            phase: bool(np.any(mask))

            for phase, mask in masks.items()

            if phase not in ("GROUND", "AIR")

        }

        mission_success = all(

            phases_completed.values()

        )

        # ------------------------------------------------------------
        # Store metrics
        # ------------------------------------------------------------

        self._metrics = {

            "duration": mission_duration,

            "distance": distance,

            "ground_distance": ground_distance,

            "flight_distance": flight_distance,

            "average_speed": average_speed,

            "maximum_speed": maximum_speed,

            "maximum_body_rate": maximum_body_rate,

            "rmse": rmse,

            "steady_error": steady,

            "mean_error": mean_error,

            "peak_error": peak_error,

            "average_motor_utilisation": average_utilisation,

            "peak_motor_utilisation": peak_utilisation,

            "motor_saturation": saturation,

            "motor_chatter": chatter,

            "ground_height": mean_ground_height,

            "ground_height_std": std_ground_height,

            "bounce_std": bounce_std,

            "bounce_peak": bounce_peak,

            "max_roll": max_roll,

            "max_pitch": max_pitch,

            "max_tilt": max_tilt,

            "uprightness": mean_uprightness,

            "control_effort": effort,

            "mission_success": mission_success,

            "phases_completed": phases_completed,

        }

        return self._metrics
    
    # =========================================================================
    # Performance Report
    # =========================================================================

    def report(self):

        M = self.metrics()

        if not M:

            print("[Diagnostics] No data recorded.")

            return

        print()
        print("=" * 72)
        print("                     CAROLLINE PERFORMANCE REPORT")
        print("=" * 72)

        # ============================================================
        # Mission
        # ============================================================

        print("\nMISSION SUMMARY")
        print("-" * 72)

        print(f"Mission duration           : {M['duration']:.2f} s")

        print(f"Total distance             : {M['distance']:.2f} m")

        print(f"Ground distance            : {M['ground_distance']:.2f} m")

        print(f"Flight distance            : {M['flight_distance']:.2f} m")

        print(f"Average speed              : {M['average_speed']:.2f} m/s")

        print(f"Maximum speed              : {M['maximum_speed']:.2f} m/s")

        # ============================================================
        # Mission Status
        # ============================================================

        print("\nMISSION EXECUTION")
        print("-" * 72)

        phases = M["phases_completed"]

        for phase in [

            "PRE_TAKEOFF",

            "ROLLING",

            "TAKEOFF",

            "FLIGHT",

            "LANDING",

            "LANDED_RECOVER",

        ]:

            tick = "✓" if phases.get(phase, False) else "✗"

            print(f"{tick} {phase}")

        if M["mission_success"]:

            print("\nOverall Mission : SUCCESS")

        else:

            print("\nOverall Mission : INCOMPLETE")

        # ============================================================
        # Tracking
        # ============================================================

        print("\nROLLING CONTROLLER")
        print("-" * 72)

        if not np.isnan(M["rmse"][0]):

            print(

                f"Velocity RMSE (x)          : {M['rmse'][0]:.3f} m/s"

            )

            print(

                f"Velocity RMSE (y)          : {M['rmse'][1]:.3f} m/s"

            )

            print(

                f"Mean tracking error        : {M['mean_error']:.3f} m/s"

            )

            print(

                f"Peak tracking error        : {M['peak_error']:.3f} m/s"

            )

            print(

                f"Steady-state error (x)     : {M['steady_error'][0]:.3f} m/s"

            )

            print(

                f"Steady-state error (y)     : {M['steady_error'][1]:.3f} m/s"

            )

        else:

            print("No rolling data recorded.")

        # ============================================================
        # Stability
        # ============================================================

        print("\nSTABILITY")
        print("-" * 72)

        print(

            f"Maximum body rate          : {M['maximum_body_rate']:.2f} rad/s"

        )

        print(

            f"Maximum roll               : {M['max_roll']:.2f} deg"

        )

        print(

            f"Maximum pitch              : {M['max_pitch']:.2f} deg"

        )

        print(

            f"Maximum tilt               : {M['max_tilt']:.2f} deg"

        )

        print(

            f"Average uprightness        : {M['uprightness']:.3f}"

        )

        print(

            f"Ground height              : {M['ground_height']:.3f} m"

        )

        print(

            f"Ground height variation    : {1000*M['ground_height_std']:.1f} mm"

        )

        print(

            f"Vertical bounce            : {1000*M['bounce_std']:.1f} mm/s"

        )

        # ============================================================
        # Actuators
        # ============================================================

        print("\nACTUATORS")
        print("-" * 72)

        print(

            f"Average utilisation        : {100*M['average_motor_utilisation']:.1f} %"

        )

        print(

            f"Peak utilisation           : {100*M['peak_motor_utilisation']:.1f} %"

        )

        print(

            f"Motor saturation           : {100*M['motor_saturation']:.2f} %"

        )

        print(

            f"Motor chatter              : {M['motor_chatter']:.2f} N/s"

        )

        print(

            f"Control effort             : {M['control_effort']:.1f} N.s"

        )

        # ============================================================
        # Overall Assessment
        # ============================================================

        print("\nOVERALL ASSESSMENT")
        print("-" * 72)

        score = 100.0

        if M["motor_saturation"] > 0.10:

            score -= 15

        if M["peak_error"] > 0.25:

            score -= 20

        if M["max_tilt"] > 45:

            score -= 15

        if M["bounce_std"] > 0.05:

            score -= 10

        if score >= 90:

            verdict = "EXCELLENT"

        elif score >= 75:

            verdict = "GOOD"

        elif score >= 60:

            verdict = "ACCEPTABLE"

        else:

            verdict = "POOR"

        print(f"Performance Score          : {score:.1f}/100")

        print(f"Overall Rating             : {verdict}")

        print()

        if verdict == "EXCELLENT":

            print("✓ Stable controller")

            print("✓ Accurate tracking")

            print("✓ Efficient actuator usage")

            print("✓ Suitable for real-world testing")

        elif verdict == "GOOD":

            print("✓ Mission successful")

            print("✓ Minor controller improvements possible")

        elif verdict == "ACCEPTABLE":

            print("• Controller functional")

            print("• Requires tuning")

        else:

            print("• Significant instability detected")

            print("• Review controller gains")

        print()

        print("=" * 72)

    # =========================================================================
    # Publication Quality Plots
    # =========================================================================

    def plot(self, path="carolline_report.png"):

        if len(self.time) < 2:

            print("[Diagnostics] Nothing to plot.")

            return

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        A = self._arrays()

        M = self.metrics()

        masks = self._phase_masks()

        t = A["t"]

        pos = A["pos"]

        vel = A["vel"]

        motors = A["motors"]

        vcmd = A["vcmd"]

        # ============================================================
        # Figure Layout
        # ============================================================

        fig = plt.figure(

            figsize=(16,14),

            constrained_layout=True

        )

        gs = fig.add_gridspec(

            4,

            2,

            height_ratios=[0.4,1,1,1]

        )

        axTimeline = fig.add_subplot(gs[0,:])

        axVelocity = fig.add_subplot(gs[1,0])

        axMotor = fig.add_subplot(gs[1,1])

        axAttitude = fig.add_subplot(gs[2,0])

        axHeight = fig.add_subplot(gs[2,1])

        axTrajectory = fig.add_subplot(gs[3,0])

        axSummary = fig.add_subplot(gs[3,1])

        fig.suptitle(

            "CAROLLINE Experimental Diagnostics",

            fontsize=18,

            fontweight="bold"

        )

        # ============================================================
        # Mission Timeline
        # ============================================================

        colours = {

            "PRE_TAKEOFF":"lightgray",

            "ROLLING":"royalblue",

            "TAKEOFF":"gold",

            "FLIGHT":"limegreen",

            "LANDING":"orange",

            "LANDED_RECOVER":"firebrick",

        }

        y = 0

        for phase,color in colours.items():

            mask = masks[phase]

            if np.any(mask):

                idx = np.where(mask)[0]

                axTimeline.axvspan(

                    t[idx[0]],

                    t[idx[-1]],

                    color=color,

                    alpha=0.6,

                    label=phase

                )

        axTimeline.set_xlim(

            t[0],

            t[-1]

        )

        axTimeline.set_ylim(

            0,

            1

        )

        axTimeline.set_yticks([])

        axTimeline.set_xlabel("Time [s]")

        axTimeline.set_title(

            "Mission Timeline"

        )

        handles,labels = axTimeline.get_legend_handles_labels()

        bylabel = dict(zip(labels,handles))

        axTimeline.legend(

            bylabel.values(),

            bylabel.keys(),

            loc="upper right",

            ncol=3,

            fontsize=8

        )

        # ============================================================
        # Rolling Velocity Tracking
        # ============================================================

        rmask = masks["ROLLING"]

        valid = rmask & (~np.isnan(vcmd[:,0]))

        if np.any(valid):

            tt = t[valid]

            axVelocity.plot(

                tt,

                vel[valid,0],

                lw=2,

                label="Actual $v_x$"

            )

            axVelocity.plot(

                tt,

                vcmd[valid,0],

                "--",

                lw=2,

                label="Desired $v_x$"

            )

            axVelocity.plot(

                tt,

                vel[valid,1],

                lw=2,

                label="Actual $v_y$"

            )

            axVelocity.plot(

                tt,

                vcmd[valid,1],

                "--",

                lw=2,

                label="Desired $v_y$"

            )

            axVelocity.text(

                0.02,

                0.95,

                f"RMSEx = {M['rmse'][0]:.3f} m/s\n"

                f"RMSEy = {M['rmse'][1]:.3f} m/s",

                transform=axVelocity.transAxes,

                verticalalignment="top",

                bbox=dict(

                    facecolor="white",

                    alpha=0.9

                )

            )

        axVelocity.grid(alpha=0.3)

        axVelocity.legend(fontsize=8)

        axVelocity.set_title(

            "Rolling Velocity Tracking"

        )

        axVelocity.set_ylabel(

            "Velocity [m/s]"

        )

        axVelocity.set_xlabel(

            "Time [s]"

        )

        # ============================================================
        # Motor Utilisation
        # ============================================================

        utilisation = (
            np.abs(motors)
            / np.maximum(np.abs(self.ctrl_hi), 1e-6)
        )

        colours = [
            "tab:blue",
            "tab:orange",
            "tab:green",
            "tab:red",
        ]

        for i in range(motors.shape[1]):

            axMotor.plot(
                t,
                100 * utilisation[:, i],
                lw=1.8,
                color=colours[i],
                label=f"Motor {i+1}",
            )

        # Safe region

        axMotor.axhspan(
            0,
            80,
            color="limegreen",
            alpha=0.10,
        )

        # Warning region

        axMotor.axhspan(
            80,
            100,
            color="gold",
            alpha=0.15,
        )

        # Saturation

        axMotor.axhline(
            100,
            color="red",
            ls="--",
            lw=1.5,
        )

        axMotor.set_ylim(0,110)

        axMotor.set_title(
            "Motor Utilisation"
        )

        axMotor.set_ylabel("% Maximum Thrust")

        axMotor.set_xlabel("Time [s]")

        axMotor.grid(alpha=0.3)

        axMotor.legend(
            fontsize=8,
            ncol=2,
        )

        axMotor.text(

            0.02,

            0.95,

            f"Average = {100*M['average_motor_utilisation']:.1f}%\n"
            f"Peak = {100*M['peak_motor_utilisation']:.1f}%\n"
            f"Saturation = {100*M['motor_saturation']:.2f}%",

            transform=axMotor.transAxes,

            verticalalignment="top",

            bbox=dict(
                facecolor="white",
                alpha=0.90,
            ),
        )

        # ============================================================
        # Vehicle Attitude
        # ============================================================

        roll = np.rad2deg(A["roll"])

        pitch = np.rad2deg(A["pitch"])

        tilt = np.rad2deg(
            np.arccos(
                np.clip(
                    A["r22"],
                    -1,
                    1,
                )
            )
        )

        axAttitude.plot(
            t,
            roll,
            lw=2,
            label="Roll",
        )

        axAttitude.plot(
            t,
            pitch,
            lw=2,
            label="Pitch",
        )

        axAttitude.plot(
            t,
            tilt,
            lw=2,
            color="black",
            label="Tilt",
        )

        axAttitude.axhline(
            15,
            color="orange",
            ls="--",
            lw=1,
        )

        axAttitude.axhline(
            45,
            color="red",
            ls="--",
            lw=1,
        )

        axAttitude.grid(alpha=0.3)

        axAttitude.legend(
            fontsize=8,
        )

        axAttitude.set_title(
            "Vehicle Attitude"
        )

        axAttitude.set_ylabel("Angle [deg]")

        axAttitude.set_xlabel("Time [s]")

        axAttitude.text(

            0.02,

            0.95,

            f"Max Roll = {M['max_roll']:.1f}°\n"
            f"Max Pitch = {M['max_pitch']:.1f}°\n"
            f"Max Tilt = {M['max_tilt']:.1f}°",

            transform=axAttitude.transAxes,

            verticalalignment="top",

            bbox=dict(
                facecolor="white",
                alpha=0.90,
            ),
        )

        # ============================================================
        # Height Stability
        # ============================================================

        axHeight.plot(
            t,
            pos[:,2],
            color="tab:green",
            lw=2,
            label="Body Height",
        )

        axHeight.axhline(

            self.cage_radius,

            color="black",

            ls="--",

            label="Rest Height",

        )

        # Shade airborne periods

        if np.any(masks["AIR"]):

            idx = np.where(masks["AIR"])[0]

            axHeight.axvspan(

                t[idx[0]],

                t[idx[-1]],

                color="skyblue",

                alpha=0.20,

            )

        axHeight.grid(alpha=0.3)

        axHeight.legend(fontsize=8)

        axHeight.set_title(
            "Body Height"
        )

        axHeight.set_ylabel("Height [m]")

        axHeight.set_xlabel("Time [s]")

        axHeight.text(

            0.02,

            0.95,

            f"Mean Ground Height = {M['ground_height']:.3f} m\n"
            f"Std = {1000*M['ground_height_std']:.1f} mm\n"
            f"Bounce = {1000*M['bounce_std']:.1f} mm/s",

            transform=axHeight.transAxes,

            verticalalignment="top",

            bbox=dict(
                facecolor="white",
                alpha=0.90,
            ),
        )
        # ============================================================
        # Ground Trajectory
        # ============================================================

        ground = masks["GROUND"]

        if np.any(ground):

            idx = np.where(ground)[0]

            gx = pos[idx,0]
            gy = pos[idx,1]

            axTrajectory.plot(
                gx,
                gy,
                lw=2,
                color="tab:purple",
                label="Ground Path",
            )

            axTrajectory.scatter(
                gx[0],
                gy[0],
                s=80,
                color="green",
                marker="o",
                label="Start",
                zorder=5,
            )

            axTrajectory.scatter(
                gx[-1],
                gy[-1],
                s=80,
                color="red",
                marker="X",
                label="End",
                zorder=5,
            )

            # Direction arrows every 40 samples

            step = 40

            for i in range(0,len(gx)-step,step):

                axTrajectory.arrow(

                    gx[i],
                    gy[i],

                    gx[i+step]-gx[i],
                    gy[i+step]-gy[i],

                    width=0.005,

                    head_width=0.05,

                    alpha=0.35,

                    color="gray",

                    length_includes_head=True,

                )

        axTrajectory.grid(alpha=0.30)

        axTrajectory.axis("equal")

        axTrajectory.set_title(

            "Ground Trajectory"

        )

        axTrajectory.set_xlabel("X Position [m]")

        axTrajectory.set_ylabel("Y Position [m]")

        axTrajectory.legend(fontsize=8)

        axTrajectory.text(

            0.02,

            0.95,

            f"Ground Distance = {M['ground_distance']:.2f} m",

            transform=axTrajectory.transAxes,

            verticalalignment="top",

            bbox=dict(

                facecolor="white",

                alpha=0.90,

            )

        )

        # ============================================================
        # Summary Dashboard
        # ============================================================

        axSummary.axis("off")

        score = 100

        if M["motor_saturation"] > 0.10:

            score -= 10

        if M["peak_error"] > 0.20:

            score -= 15

        if M["max_tilt"] > 25:

            score -= 10

        if M["bounce_std"] > 0.04:

            score -= 10

        if score > 95:

            rating = "EXCELLENT"

        elif score > 85:

            rating = "VERY GOOD"

        elif score > 70:

            rating = "GOOD"

        else:

            rating = "NEEDS TUNING"

        dashboard = f"""

CAROLLINE PERFORMANCE

────────────────────────────

Mission

Duration        {M['duration']:.1f} s

Distance        {M['distance']:.1f} m

Avg Speed       {M['average_speed']:.2f} m/s

Peak Speed      {M['maximum_speed']:.2f} m/s

────────────────────────────

Tracking

RMSE X          {M['rmse'][0]:.3f}

RMSE Y          {M['rmse'][1]:.3f}

Peak Error      {M['peak_error']:.3f}

────────────────────────────

Actuators

Utilisation     {100*M['average_motor_utilisation']:.1f} %

Saturation      {100*M['motor_saturation']:.2f} %

Chatter         {M['motor_chatter']:.2f}

────────────────────────────

Stability

Max Roll        {M['max_roll']:.1f}°

Max Pitch       {M['max_pitch']:.1f}°

Max Tilt        {M['max_tilt']:.1f}°

Bounce          {1000*M['bounce_std']:.1f} mm/s

────────────────────────────

Overall Rating

{rating}

Performance

{score}/100

"""

        axSummary.text(

            0.02,

            0.98,

            dashboard,

            va="top",

            fontsize=10,

            family="monospace",

            bbox=dict(

                facecolor="#F5F5F5",

                edgecolor="black",

                boxstyle="round",

            )

        )

        # ============================================================
        # Save Figure
        # ============================================================

        fig.savefig(

            path,

            dpi=250,

            bbox_inches="tight",

        )

        plt.close(fig)

        print()

        print("="*70)

        print("Diagnostics figure saved")

        print(path)

        print("="*70)

