"""
motor_model.py

Physics-based motor model for CAROLLINE.

This module converts motor commands into thrust and reaction
torque for MuJoCo.

Author: ChatGPT
"""

from dataclasses import dataclass
import numpy as np


# ---------------------------------------------------------
# Motor Parameters
# ---------------------------------------------------------

@dataclass
class MotorParameters:

    # thrust coefficient (N/(rad/s)^2)
    kf: float = 8.5e-6

    # drag coefficient (Nm/(rad/s)^2)
    km: float = 1.6e-7

    # rotor inertia
    J: float = 8.5e-6

    # maximum speed
    max_rpm: float = 12000.0

    # first-order motor response
    tau: float = 0.03


# ---------------------------------------------------------
# Single Motor
# ---------------------------------------------------------

class Motor:

    def __init__(self, params: MotorParameters):

        self.params = params

        self.rpm = 0.0

        self.command = 0.0

    # -----------------------------------------------------

    def set_command(self, cmd: float):

        """
        cmd ∈ [-1,1]

        negative = reverse spin
        positive = forward spin
        """

        self.command = np.clip(cmd, -1.0, 1.0)

    # -----------------------------------------------------

    def update(self, dt):

        target = self.command * self.params.max_rpm

        self.rpm += (target - self.rpm) * dt / self.params.tau

    # -----------------------------------------------------

    @property
    def omega(self):

        return self.rpm * 2.0 * np.pi / 60.0

    # -----------------------------------------------------

    @property
    def thrust(self):

        """
        Bidirectional thrust

        Positive RPM -> positive thrust
        Negative RPM -> negative thrust
        """

        return self.params.kf * self.omega * abs(self.omega)

    # -----------------------------------------------------

    @property
    def reaction_torque(self):

        return self.params.km * self.omega * abs(self.omega)


# ---------------------------------------------------------
# Quadrotor Motor System
# ---------------------------------------------------------

class QuadMotorModel:

    def __init__(self):

        self.params = MotorParameters()

        self.motors = [
            Motor(self.params),
            Motor(self.params),
            Motor(self.params),
            Motor(self.params),
        ]

        # rotation directions
        #
        # +1 = CCW
        # -1 = CW

        self.spin = np.array([-1, 1, -1, 1])

    # -----------------------------------------------------

    def set_commands(self, commands):

        for motor, cmd in zip(self.motors, commands):

            motor.set_command(cmd)

    # -----------------------------------------------------

    def update(self, dt):

        for motor in self.motors:

            motor.update(dt)

    # -----------------------------------------------------

    def get_thrusts(self):

        return np.array([m.thrust for m in self.motors])

    # -----------------------------------------------------

    def get_reaction_torques(self):

        torque = []

        for motor, direction in zip(self.motors, self.spin):

            torque.append(direction * motor.reaction_torque)

        return np.array(torque)

    # -----------------------------------------------------

    def total_thrust(self):

        return np.sum(self.get_thrusts())

    # -----------------------------------------------------

    def total_yaw_torque(self):

        return np.sum(self.get_reaction_torques())
    
    # -----------------------------------------------------

    def actuator_commands(self):
        """
        Convert motor RPM into MuJoCo actuator commands.

        Returns
        -------
        ndarray (4,)
        """

        commands = []

        for motor in self.motors:

            commands.append(
                motor.command * 13.0
            )

        return np.array(commands)