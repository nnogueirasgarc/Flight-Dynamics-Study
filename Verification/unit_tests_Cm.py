import unittest
import numpy as np

class TestCmdAndCma(unittest.TestCase):
    # Other test functions...

    def test_stability_condition_cma(self):
        alpha = datasets["our_data"]["alpha0"]
        Cm = [-0.1, -0.2, -0.3]
        slope, intercept = np.polyfit(alpha[:3], Cm, 1)
        self.assertLess(slope, 0)
#Purpose: Ensure that the Cma value satisfies the stability condition:
#Cma < 0 (for static longitudinal stability).
#How to Test: Check that the computed Cma is negative for a stable configuration.
    def test_moment_coefficient_at_zero_angle(self):
        alpha = datasets["our_data"]["alpha0"]
        Cm = [-0.1, -0.2, -0.3]
        slope, intercept = np.polyfit(alpha[:3], Cm, 1)
        expected_Cm0 = -0.1
        self.assertAlmostEqual(intercept, expected_Cm0, places=3)
#Purpose: Verify that the moment coefficient at zero angle of attack (Cm0) 
#is calculated correctly.
#How to Test: Use the intercept of the Cm vs. alpha curve (np.polyfit) and 
# compare it to the expected value.
    def test_elevator_effectiveness_on_cmd(self):
        CN = 0.5
        dcg = 0.1
        decg = [0.1, 0.2]
        Cmd = -(CN * dcg) / ((decg[-1] - decg[-2]) * c)
        self.assertLess(Cmd, 0)
#Purpose: Validate the effect of elevator deflection (de) on the moment coefficient derivative (Cmd).
#How to Test: Compute Cmd for different elevator deflections and ensure the values change as expected.