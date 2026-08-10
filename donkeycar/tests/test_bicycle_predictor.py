import csv
import math
import tempfile
import unittest
from pathlib import Path

from donkeycar.parts.bicycle_predictor import BicycleNextStatePredictor
from donkeycar.parts.run_logger import RunLogger


class BicycleNextStatePredictorTest(unittest.TestCase):
    def test_straight_prediction_uses_unity_xz_coordinates(self):
        predictor = BicycleNextStatePredictor(dt=0.05)

        next_x, next_z, next_yaw, next_speed, prediction_dt = predictor.run(
            pos_x=2.0,
            pos_z=3.0,
            yaw=0.0,
            speed=2.0,
            steering=0.0,
            acceleration=1.0,
            sim_time=1.0,
        )

        self.assertAlmostEqual(next_x, 2.0)
        self.assertAlmostEqual(next_z, 3.1)
        self.assertAlmostEqual(next_yaw, 0.0)
        self.assertAlmostEqual(next_speed, 2.05)
        self.assertAlmostEqual(prediction_dt, 0.05)

    def test_yaw_ninety_degrees_moves_along_positive_x(self):
        predictor = BicycleNextStatePredictor(dt=0.05)

        next_x, next_z, _, _, _ = predictor.run(
            pos_x=2.0,
            pos_z=3.0,
            yaw=90.0,
            speed=2.0,
            steering=0.0,
            acceleration=0.0,
            sim_time=1.0,
        )

        self.assertAlmostEqual(next_x, 2.1)
        self.assertAlmostEqual(next_z, 3.0)

    def test_positive_donkeycar_steering_increases_unity_yaw(self):
        predictor = BicycleNextStatePredictor(dt=0.05)

        _, _, next_yaw, _, _ = predictor.run(
            pos_x=0.0,
            pos_z=0.0,
            yaw=0.0,
            speed=1.0,
            steering=1.0,
            acceleration=0.0,
            sim_time=1.0,
        )

        expected_yaw_change = math.degrees(
            1.0 / predictor.wheelbase
            * math.tan(predictor.max_steering_radians)
            * predictor.dt
        )
        self.assertAlmostEqual(next_yaw, expected_yaw_change)

    def test_startup_telemetry_does_not_emit_a_prediction(self):
        predictor = BicycleNextStatePredictor()

        self.assertEqual(
            predictor.run(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
            (None, None, None, None, None),
        )

    def test_run_logger_writes_bicycle_prediction_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory) / "run"
            logger = RunLogger(
                log_dir=str(run_dir),
                run_id=3,
                anomaly_type="steering_bias",
                intensity_param=0.1,
                anomaly_flag="steering_bias",
                anomaly_intensities={"steering_bias": 0.1},
            )

            logger.run(
                0.1, 0.2,
                0.1, 0.3,
                0.3, 0.3,
                0.2, 0.3,
                1.0, 2.0, 3.0, 0.01, 1.5, 0.2,
                0.0, 0.4, 90.0, 0.0, 0.0,
                2.1, 3.0, 91.0, 1.52, 0.05,
                "none",
            )
            logger.shutdown()

            with open(run_dir / "log_3.csv", newline="") as log_file:
                rows = list(csv.DictReader(log_file))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["pred_next_pos_x"], "2.1")
            self.assertEqual(rows[0]["pred_next_pos_z"], "3.0")
            self.assertEqual(rows[0]["pred_next_yaw"], "91.0")
            self.assertEqual(rows[0]["pred_next_speed"], "1.52")
            self.assertEqual(rows[0]["prediction_dt"], "0.05")


if __name__ == "__main__":
    unittest.main()
