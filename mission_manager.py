"""High-level finite state machine for CAROLLINE."""

from enum import Enum, auto

import numpy as np

import config


class MissionState(Enum):
    PRE_TAKEOFF = auto()     # reorient to upright on the ground (Eq. 19-20)
    ROLLING = auto()         # 2D omnidirectional rolling (Eq. 12-18)
    TAKEOFF = auto()         # vertical liftoff
    FLIGHT = auto()          # 3D waypoint flight
    LANDING = auto()         # controlled descent
    LANDED_RECOVER = auto()  # re-stabilise upright after landing


class MissionManager:
    def __init__(self) -> None:
        self.state = MissionState.PRE_TAKEOFF
        self._rolling_waypoints = config.WAYPOINTS_ROLLING
        self._flight_waypoints = config.WAYPOINTS_FLIGHT
        self.waypoint_index = 0

    def update_state(self, pos, vel, rot_matrix, contact_force):
        z_align = rot_matrix[2, 2]   # body-z . world-z ; 1.0 == upright
        upright = z_align > (1.0 - config.ORIENTATION_TOLERANCE)
        slow = np.linalg.norm(vel) < config.STATIONARY_VELOCITY

        if self.state == MissionState.PRE_TAKEOFF:
            if upright and slow:
                print("[TRANSITION] PRE_TAKEOFF done -> ROLLING")
                self.state = MissionState.ROLLING
                self.waypoint_index = 0

        elif self.state == MissionState.ROLLING:
            target = self._rolling_waypoints[self.waypoint_index]
            if np.linalg.norm(pos[:2] - target) < 0.15:
                self.waypoint_index += 1
                if self.waypoint_index >= len(self._rolling_waypoints):
                    print("[TRANSITION] ROLLING done -> TAKEOFF")
                    self.state = MissionState.TAKEOFF
                    self.waypoint_index = 0

        elif self.state == MissionState.TAKEOFF:
            if pos[2] >= config.ALTITUDE_TAKEOFF_TARGET:
                print("[TRANSITION] Altitude reached -> FLIGHT")
                self.state = MissionState.FLIGHT
                self.waypoint_index = 0

        elif self.state == MissionState.FLIGHT:
            target = self._flight_waypoints[self.waypoint_index]
            if np.linalg.norm(pos - target) < 0.15:
                self.waypoint_index += 1
                if self.waypoint_index >= len(self._flight_waypoints):
                    print("[TRANSITION] FLIGHT done -> LANDING")
                    self.state = MissionState.LANDING

        elif self.state == MissionState.LANDING:
            if (contact_force > config.TOUCHDOWN_FORCE_THRESHOLD
                    and pos[2] < config.CAGE_RADIUS + 0.05):
                print("[TRANSITION] Touchdown -> LANDED_RECOVER")
                self.state = MissionState.LANDED_RECOVER

        elif self.state == MissionState.LANDED_RECOVER:
            if upright and slow:
                print("[TRANSITION] Recovered -> ROLLING")
                self.state = MissionState.ROLLING
                self.waypoint_index = 0

        return self.state

    def get_current_target(self, current_pos):
        if self.state == MissionState.ROLLING:
            wp = self._rolling_waypoints[self.waypoint_index]
            return np.array([wp[0], wp[1], config.CAGE_RADIUS])
        if self.state == MissionState.TAKEOFF:
            return np.array([current_pos[0], current_pos[1],
                             config.ALTITUDE_TAKEOFF_TARGET])
        if self.state == MissionState.FLIGHT:
            return self._flight_waypoints[self.waypoint_index]
        return np.zeros(3)