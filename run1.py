"""run.py - Simulation entry point and orchestrator for CAROLLINE.

This module owns everything that touches the MuJoCo runtime and nothing else:

* Loading the model and extracting the physical parameters used by the
  controllers.
* Assembling the controller stack, mission manager and telemetry.
* Building a :class:`~config.VehicleState` from ``MjData`` each step.
* Running the interactive viewer (with keyboard control) or a scripted
  headless mission.
* Applying the mission manager's command, stepping physics, rendering and
  logging.

Control mathematics and mission logic live in their own modules; ``run.py``
only wires them to the simulator.

Keyboard controls (viewer)
--------------------------
    I / K : increase / decrease forward velocity command
    J / L : increase / decrease lateral velocity command
    X     : stop (zero the velocity command)
    T     : request pre-takeoff (from rolling)
    F     : force flight mode
    G     : request landing
    Backspace : reset to grounded rolling
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Ensure the directory containing this file is importable, so the sibling
# modules (config, controllers, ...) resolve even when run.py is launched from
# another working directory or from an IDE/debugger that does not add the
# script's folder to ``sys.path`` automatically.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import mujoco
import numpy as np

from config import (
    FlightGains,
    MissionConfig,
    RobotParams,
    RollingGains,
    SimConfig,
    VehicleState,
)
from controllers import (
    FlightController,
    LandingController,
    PreTakeoffController,
    RollingController,
)
from mission_manager import MissionManager, Mode
from telemetry import Telemetry


# =====================================================================
# MODEL PARAMETER EXTRACTION
# =====================================================================
def build_robot_params(model: mujoco.MjModel, data: mujoco.MjData) -> RobotParams:
    """Extract CAROLLINE's physical parameters from the compiled model.

    Computes the total mass, the assembly inertia about its centre of mass
    (rotated into the body frame, paper Eq. 5), the propeller arm positions,
    the drag-to-thrust factor, the sphere radius and the actuator limits.

    Args:
        model: The compiled MuJoCo model.
        data: An associated data instance (reset and forward-evaluated here).

    Returns:
        A populated :class:`RobotParams`.
    """
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    # Total mass and centre of mass of the whole assembly.
    total_mass = 0.0
    com = np.zeros(3)
    for i in range(1, model.nbody):
        total_mass += model.body_mass[i]
        com += model.body_mass[i] * data.xipos[i]
    com /= total_mass

    # World-frame inertia about the assembly centre of mass (parallel axis).
    inertia_world = np.zeros((3, 3))
    for i in range(1, model.nbody):
        orientation = data.ximat[i].reshape(3, 3)
        inertia_local = orientation @ np.diag(model.body_inertia[i]) @ orientation.T
        offset = data.xipos[i] - com
        inertia_world += inertia_local + model.body_mass[i] * (
            float(offset @ offset) * np.eye(3) - np.outer(offset, offset)
        )

    rotation_body = data.body("cage").xmat.reshape(3, 3)
    inertia_body = rotation_body.T @ inertia_world @ rotation_body

    sphere_radius = float(model.geom("cage_collision").size[0])

    cage_position = data.body("cage").xpos
    arms = np.array([
        rotation_body.T @ (data.site(f"thrust{k}").xpos - cage_position)
        for k in range(1, 5)
    ])

    mu = float(abs(model.actuator_gear[model.actuator("t1").id, 5]))
    torque_limit = float(model.actuator_ctrlrange[model.actuator("tx").id, 1])
    thrust_limit = float(model.actuator_ctrlrange[model.actuator("t1").id, 1])
    gravity = float(abs(model.opt.gravity[2])) or 9.81

    return RobotParams(
        mass=total_mass,
        inertia_body=inertia_body,
        thrust_arms=arms,
        mu=mu,
        sphere_radius=sphere_radius,
        gravity=gravity,
        torque_limit=torque_limit,
        thrust_limit=thrust_limit,
    )


def print_parameters(params: RobotParams) -> None:
    """Print a concise summary of the extracted robot parameters.

    Args:
        params: The parameters to report.
    """
    print("\n==============================")
    print("CAROLLINE PARAMETERS")
    print("==============================")
    print(f"Mass          : {params.mass:.3f} kg")
    print(f"Sphere radius : {params.sphere_radius:.3f} m")
    print(f"Inertia diag  : {np.round(np.diag(params.inertia_body), 4)}")
    print(f"mu            : {params.mu:.4f}")
    print(f"Hover/motor   : {params.hover_thrust_per_motor:.2f} N")
    print(f"Torque limit  : {params.torque_limit:.2f} N*m")
    print(f"Thrust limit  : {params.thrust_limit:.2f} N")
    print("==============================\n")


# =====================================================================
# STACK ASSEMBLY
# =====================================================================
def build_mission_manager(params: RobotParams) -> MissionManager:
    """Construct the controller stack and mission manager.

    Args:
        params: The robot parameters shared by all controllers.

    Returns:
        A fully wired :class:`MissionManager`.
    """
    rolling_gains = RollingGains()
    flight_gains = FlightGains()
    mission = MissionConfig()

    rolling = RollingController(params, rolling_gains)
    pretakeoff = PreTakeoffController(params, rolling_gains)
    flight = FlightController(params, flight_gains)
    landing = LandingController(flight, flight_gains, mission)

    return MissionManager(
        rolling=rolling,
        pretakeoff=pretakeoff,
        flight=flight,
        landing=landing,
        mission=mission,
        rolling_gains=rolling_gains,
    )


# =====================================================================
# STATE / APPLICATION HELPERS
# =====================================================================
def read_state(data: mujoco.MjData) -> VehicleState:
    """Build a :class:`VehicleState` from the current simulation data.

    Args:
        data: The MuJoCo data instance.

    Returns:
        A snapshot of the vehicle state for the controllers.
    """
    return VehicleState(
        time=float(data.time),
        position=data.body("cage").xpos.copy(),
        velocity=data.qvel[0:3].copy(),
        rotation=data.body("x2").xmat.reshape(3, 3).copy(),
        omega_body=data.sensor("body_gyro").data.copy(),
        quaternion=data.body("x2").xquat.copy(),
    )


def has_diverged(data: mujoco.MjData) -> bool:
    """Return whether the simulation state contains non-finite values.

    Args:
        data: The MuJoCo data instance.

    Returns:
        ``True`` if any position or velocity component is NaN or infinite.
    """
    return not (
        np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
    )


def soft_reset(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    manager: MissionManager,
    ground_altitude: float,
) -> None:
    """Reset the simulation to grounded rolling.

    Args:
        model: The MuJoCo model.
        data: The MuJoCo data instance.
        manager: The mission manager to reset.
        ground_altitude: Altitude of the sphere centre when resting (m).
    """
    mujoco.mj_resetData(model, data)
    data.qpos[2] = ground_altitude
    mujoco.mj_forward(model, data)
    manager.reset()


def apply_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    manager: MissionManager,
    telemetry: Telemetry,
) -> None:
    """Run one control-and-log step (without advancing physics).

    Args:
        model: The MuJoCo model.
        data: The MuJoCo data instance.
        manager: The mission manager.
        telemetry: The telemetry logger.
    """
    state = read_state(data)
    command = manager.step(state)
    data.ctrl[:] = command.as_ctrl_vector()
    telemetry.record(state, command, manager.mode.value, manager.velocity_command)


# =====================================================================
# VIEWER LOOP
# =====================================================================
def run_viewer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    manager: MissionManager,
    telemetry: Telemetry,
    sim_config: SimConfig,
) -> None:
    """Run the interactive MuJoCo viewer with keyboard mission control.

    Args:
        model: The MuJoCo model.
        data: The MuJoCo data instance.
        manager: The mission manager.
        telemetry: The telemetry logger.
        sim_config: Simulation configuration.
    """
    import mujoco.viewer

    step = manager.velocity_step  # keyboard velocity increment

    def key_callback(key: int) -> None:
        """Translate a key press into a mission-manager command."""
        if key == ord("I"):
            manager.nudge_velocity(delta_x=step)
        elif key == ord("K"):
            manager.nudge_velocity(delta_x=-step)
        elif key == ord("J"):
            manager.nudge_velocity(delta_y=step)
        elif key == ord("L"):
            manager.nudge_velocity(delta_y=-step)
        elif key == ord("X"):
            manager.stop()
        elif key == ord("T"):
            manager.request_takeoff()
        elif key == ord("F"):
            manager.request_flight()
        elif key == ord("G"):
            manager.request_landing()
        elif key == 259:  # backspace
            soft_reset(model, data, manager, MissionConfig().ground_altitude)
        print(f"[mode={manager.mode.value:>10s} Vd={np.round(manager.velocity_command, 2)}"
              f" z={data.qpos[2]:.2f}]")

    soft_reset(model, data, manager, MissionConfig().ground_altitude)

    with mujoco.viewer.launch_passive(
        model, data, key_callback=key_callback
    ) as viewer:
        while viewer.is_running():
            loop_start = time.time()
            apply_step(model, data, manager, telemetry)
            mujoco.mj_step(model, data)
            if has_diverged(data):
                print("[warn] diverged -> reset")
                soft_reset(model, data, manager, MissionConfig().ground_altitude)
            viewer.sync()
            if sim_config.realtime:
                remaining = model.opt.timestep - (time.time() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)


# =====================================================================
# HEADLESS MISSION (scripted full cycle for testing / CI)
# =====================================================================
def run_headless(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    manager: MissionManager,
    telemetry: Telemetry,
    sim_config: SimConfig,
) -> None:
    """Run a scripted mission exercising every mode without a viewer.

    The scripted timeline is: roll forward, pre-takeoff, climb-and-hover flight,
    then land and return to rolling.

    Args:
        model: The MuJoCo model.
        data: The MuJoCo data instance.
        manager: The mission manager.
        telemetry: The telemetry logger.
        sim_config: Simulation configuration.
    """
    soft_reset(model, data, manager, MissionConfig().ground_altitude)

    dt = model.opt.timestep
    total_steps = int(sim_config.headless_seconds / dt)

    # Time-based schedule (seconds). Takeoff is requested early so the vehicle
    # is still on flat ground rather than on the demonstration ramp.
    takeoff_time = 1.0
    land_time = 0.70 * sim_config.headless_seconds
    flight_velocity_added = False

    manager.nudge_velocity(delta_x=float(sim_config.headless_velocity[0]))

    for _ in range(total_steps):
        now = float(data.time)
        if takeoff_time <= now < takeoff_time + dt:
            manager.request_takeoff()
        if manager.mode == Mode.FLY and not flight_velocity_added:
            manager.nudge_velocity(delta_x=0.6)  # demonstrate forward flight
            flight_velocity_added = True
        if land_time <= now < land_time + dt:
            manager.request_landing()

        apply_step(model, data, manager, telemetry)
        mujoco.mj_step(model, data)

        if has_diverged(data):
            print("[warn] diverged -> reset")
            soft_reset(model, data, manager, MissionConfig().ground_altitude)


# =====================================================================
# MAIN
# =====================================================================
def main() -> None:
    """Parse arguments, build the stack and run the simulation."""
    parser = argparse.ArgumentParser(description="CAROLLINE MuJoCo simulator")
    parser.add_argument("--model", default=SimConfig.model_path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=SimConfig.headless_seconds)
    parser.add_argument("--no-console", action="store_true",
                        help="suppress throttled console telemetry")
    parser.add_argument("--plot", action="store_true",
                        help="write a telemetry plot after a headless run")
    args = parser.parse_args()

    # Resolve a relative model path against this script's directory so the
    # scene is found no matter which working directory the user launches from.
    model_path = args.model
    if not os.path.isabs(model_path) and not os.path.exists(model_path):
        model_path = os.path.join(_THIS_DIR, model_path)

    sim_config = SimConfig(
        model_path=model_path,
        headless_seconds=args.seconds,
    )

    print(f"\nLoading model: {sim_config.model_path}")
    model = mujoco.MjModel.from_xml_path(sim_config.model_path)
    data = mujoco.MjData(model)

    if model.nu != 4:
        print("[warn] expected 4 actuators (t1 t2 t3 t4), "
              f"found {model.nu}")

    params = build_robot_params(model, data)
    print_parameters(params)

    manager = build_mission_manager(params)
    telemetry = Telemetry(params, sim_config, console=not args.no_console)

    try:
        if args.headless:
            run_headless(model, data, manager, telemetry, sim_config)
            if args.plot:
                telemetry.plot()
        else:
            run_viewer(model, data, manager, telemetry, sim_config)
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()