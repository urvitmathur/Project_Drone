"""Telemetry logging for CAROLLINE states."""

import time
from typing import Dict, List, Any

import numpy as np


class TelemetryLogger:
    def __init__(self) -> None:
        self.timestamps: List[float] = []
        self.modes: List[str] = []
        self.positions: List[np.ndarray] = []
        self.attitudes_euler: List[np.ndarray] = []
        self.velocities: List[np.ndarray] = []
        self.control_inputs: List[np.ndarray] = []
        self.errors_pos: List[np.ndarray] = []
        self._start_time = time.time()
        self._last_print_time = 0.0
        self._print_interval = 0.25   # 4 Hz console output

    def log(self, mode, pos, euler, vel, ctrl, error_pos) -> None:
        t = time.time() - self._start_time
        self.timestamps.append(t)
        self.modes.append(mode)
        self.positions.append(pos.copy())
        self.attitudes_euler.append(euler.copy())
        self.velocities.append(vel.copy())
        self.control_inputs.append(ctrl.copy())
        self.errors_pos.append(error_pos.copy())
        if t - self._last_print_time >= self._print_interval:
            self._print_terminal_status(t, mode, pos, euler, error_pos)
            self._last_print_time = t

    def _print_terminal_status(self, t, mode, pos, euler, err) -> None:
        # euler is [yaw, pitch, roll] in radians
        yaw, pitch, roll = np.degrees(euler)
        print(
            f"[T={t:6.2f}s] | Mode: {mode:14s} | "
            f"Pos: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]m | "
            f"Att(r,p,y): [{roll:.1f}, {pitch:.1f}, {yaw:.1f}]deg | "
            f"Err: [{err[0]:.2f}, {err[1]:.2f}, {err[2]:.2f}]"
        )

    def get_summary_statistics(self) -> Dict[str, Any]:
        if not self.timestamps:
            return {}
        errs = np.array(self.errors_pos)
        return {
            "duration_sec": self.timestamps[-1],
            "final_position": self.positions[-1],
            "rmse_position_error": np.sqrt(np.mean(errs ** 2, axis=0)),
            "peak_velocity": np.max([np.linalg.norm(v) for v in self.velocities]),
            "mode_transitions": len(set(self.modes)),
        }