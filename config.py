"""Configuration for the CAROLLINE simulation environment.

All physical constants below were read back from the *compiled* MuJoCo
model (scene_cage.xml), not guessed. If you change the XML masses,
geoms or cage radius, re-measure and update these numbers.
"""

import numpy as np

# ==============================================================================
# PHYSICAL CONSTANTS  (measured from the compiled model)
# ==============================================================================
# Total mass of the whole rigid assembly (drone + cage). The old value of
# 1.625 kg was ~43% too low, which broke hover thrust and gravity comp.
MASS: float = 2.325          # kg

GRAVITY: float = 9.80665     # m/s^2

# Sphere collision geom size in the XML is 0.40, NOT 0.28. The old value made
# run.py spawn the ball 0.10 m inside the floor, launching it on step 0.
CAGE_RADIUS: float = 0.40    # m

# Diagonal of the rotational inertia about the assembly COM (kg*m^2),
# read from the compiled model's mass matrix. Old value [0.022,0.022,0.035]
# was ~4-5x too small.
INERTIA: np.ndarray = np.array([0.105, 0.093, 0.125])

# COM sits slightly above the geometric cage center (rotors are mounted high).
# Height of COM above the ground contact point ~= CAGE_RADIUS for control.
COM_HEIGHT: float = 0.4308   # m (informational)


# ==============================================================================
# CONTROLLER GAINS
# ==============================================================================
class RollingGains:
    """Gains for the sphere-rolling ground controller (paper Eq. 12-18)."""
    # Outer position -> desired ground velocity (P)
    KP_POS: float = 1.2
    # Cap on commanded ground speed (m/s). Paper drives at ~0.5 m/s.
    V_MAX: float = 0.6
    # Angular-velocity tracking gain (drives sphere omega to omega_d).
    # Lower = gentler, less abrupt take-up of a new velocity command.
    KW: float = 3.8
    # Integral gain on the angular-velocity error. A pure proportional law has
    # a large steady-state error on inclines (it can only make torque from an
    # error), so it stalls on ramps. The integral builds the extra holding
    # torque to overcome gravity and lets the drone climb slopes.
    KI_W: float = 4.0
    # Anti-windup clamp on the angular-velocity integrator (rad/s).
    I_CLAMP: float = 3.0
    # Slew limit on the teleop velocity command (m/s^2). The keyboard sets a
    # target velocity; the actual command ramps toward it at this rate so a
    # key press does not step the setpoint and jerk the drone.
    ACCEL_LIMIT: float = 0.8
    # Optional downward pressing thrust for traction (N). 0 = pure paper form.
    F_PRESS: float = 0.0


class PreTakeoffGains:
    """SO(3) attitude-recovery gains (paper Eq. 19-20)."""
    KP_SO3: np.ndarray = np.array([10.0, 10.0, 6.0])
    KD_SO3: np.ndarray = np.array([2.5, 2.5, 1.5])


class FlightGains:
    """Cascaded 3D flight controller gains."""
    KP_POS: np.ndarray = np.array([1.8, 1.8, 2.0])
    KP_VEL: np.ndarray = np.array([3.5, 3.5, 5.0])
    KI_VEL: np.ndarray = np.array([0.1, 0.1, 0.2])
    # Attitude (SO(3)) and body-rate gains
    KP_ATT: np.ndarray = np.array([12.0, 12.0, 4.0])
    KD_RATE: np.ndarray = np.array([1.0, 1.0, 0.6])


class LandingGains:
    # Steady descent speed while landing (m/s, negative = downward).
    DESCENT_SPEED: float = -0.30
    # Height above the resting height at which descent starts easing off (m).
    SLOWDOWN_HEIGHT: float = 0.25
    # Fraction of DESCENT_SPEED kept at the very end (avoids stalling before
    # touchdown while still being gentle).
    MIN_SPEED_FRAC: float = 0.15


# ==============================================================================
# STATE TRANSITION THRESHOLDS
# ==============================================================================
ORIENTATION_TOLERANCE: float = 0.05     # 1 - R[2,2] tolerance for "upright"
STATIONARY_VELOCITY: float = 0.05       # m/s
TOUCHDOWN_FORCE_THRESHOLD: float = 2.0  # N
ALTITUDE_TAKEOFF_TARGET: float = 1.0    # m


# ==============================================================================
# MISSION WAYPOINTS  (kept on flat ground, clear of the ramp at x~2.0)
# ==============================================================================
WAYPOINTS_ROLLING: list = [
    np.array([-1.0, 0.0]),
    np.array([-1.0, 1.0]),
    np.array([0.0, 1.0]),
    np.array([0.0, 0.0]),
]

WAYPOINTS_FLIGHT: list = [
    np.array([0.0, 0.0, 1.0]),
    np.array([1.0, 0.0, 1.2]),
    np.array([1.0, 1.0, 1.5]),
    np.array([0.0, 0.0, 1.0]),
]