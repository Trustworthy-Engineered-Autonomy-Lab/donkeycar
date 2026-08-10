"""One-step kinematic bicycle prediction for simulator telemetry."""

import math


def _wrap_radians(angle):
    """Wrap an angle to the interval [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _unity_yaw_to_heading(yaw_degrees):
    """Convert Unity yaw degrees to a mathematical X/Z-plane heading."""
    return _wrap_radians(math.pi / 2.0 - math.radians(yaw_degrees))


def _heading_to_unity_yaw(heading_radians):
    """Convert a mathematical X/Z-plane heading to Unity yaw degrees."""
    return math.degrees(math.pi / 2.0 - heading_radians) % 360.0


class BicycleNextStatePredictor:
    """Predict the next ``[x, z, yaw, speed]`` simulator state.

    The equations are the same one-step Euler update used by PIWM's
    ``BicycleDynamics`` module. This adapter converts DonkeyCar's normalized
    steering and Unity yaw convention into the physical quantities expected by
    those equations. It is intentionally stateless and does not affect control.
    """

    def __init__(self, dt=0.05, wheelbase=0.20025,
                 max_steering_degrees=16.0):
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if wheelbase <= 0.0:
            raise ValueError("wheelbase must be positive")
        if max_steering_degrees <= 0.0:
            raise ValueError("max_steering_degrees must be positive")

        self.dt = float(dt)
        self.wheelbase = float(wheelbase)
        self.max_steering_radians = math.radians(max_steering_degrees)

    @staticmethod
    def _missing_prediction():
        return (None, None, None, None, None)

    def run(self, pos_x, pos_z, yaw, speed, steering, acceleration,
            sim_time):
        """Return ``x_next, z_next, yaw_next, speed_next, prediction_dt``.

        ``steering`` is the normalized action actually selected by the
        simulator wrapper after latency handling. ``acceleration`` is the
        simulator's body-forward Z acceleration. A missing simulator time marks
        startup telemetry, for which no prediction is logged.
        """
        values = (pos_x, pos_z, yaw, speed, steering, acceleration)
        if sim_time is None or any(value is None for value in values):
            return self._missing_prediction()

        try:
            x, z, yaw_degrees, velocity, normalized_steering, accel = (
                float(value) for value in values
            )
        except (TypeError, ValueError):
            return self._missing_prediction()

        if not all(math.isfinite(value)
                   for value in (x, z, yaw_degrees, velocity,
                                 normalized_steering, accel)):
            return self._missing_prediction()

        heading = _unity_yaw_to_heading(yaw_degrees)

        # Positive DonkeyCar steering increases Unity yaw. Mathematical
        # heading is counterclockwise from +X, so its steering sign is opposite.
        steering_radians = (
            -normalized_steering * self.max_steering_radians
        )

        next_x = x + velocity * math.cos(heading) * self.dt
        next_z = z + velocity * math.sin(heading) * self.dt
        next_heading = _wrap_radians(
            heading
            + velocity / self.wheelbase
            * math.tan(steering_radians)
            * self.dt
        )
        next_speed = velocity + accel * self.dt
        next_yaw = _heading_to_unity_yaw(next_heading)

        return next_x, next_z, next_yaw, next_speed, self.dt
