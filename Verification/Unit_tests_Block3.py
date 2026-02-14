import unittest
import scipy.io
import numpy as np
import pandas as pd
from unittest.mock import patch
import sys
import os
from math import isclose

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import Cmd_and_Cma
from Cmd_and_Cma import compute_pressure, compute_mach_number, compute_true_velocity, temp_correction, compute_V_equivalent, compute_V_reduced, compute_CMDE, compute_Vt_Veq_Ver, compute_reduced_elevator_def, compute_reduced_control_force
from Cmd_and_Cma import datasets

class TestComputations(unittest.TestCase):

    def test_compute_pressure(self):
        self.assertTrue(isclose(compute_pressure(1000), 89874.6, rel_tol=1e-3))

    def test_compute_true_velocity(self):
        self.assertTrue(isclose(compute_true_velocity(0.44, 275), 145.5, rel_tol=1e-2))

    def test_compute_V_reduced(self):
        self.assertTrue(isclose(compute_V_reduced(150, 60500, 59000), 152.2, rel_tol=1e-2))

    def test_compute_Vt_Veq_Ver(self):
        Vt, VEq, VEr = compute_Vt_Veq_Ver(datasets["our_data"])
        self.assertEqual(len(Vt), 7)
        self.assertEqual(len(VEq), 7)
        self.assertEqual(len(VEr), 7)

    def test_compute_reduced_elevator_def(self):
        Cmde = compute_CMDE(datasets["our_data"])
        DEqrl = compute_reduced_elevator_def(Cmde, datasets["our_data"])
        self.assertEqual(len(DEqrl), 7)

    def test_compute_reduced_control_force(self):
        Ferl = compute_reduced_control_force(datasets["our_data"])
        self.assertEqual(len(Ferl), 7)

    def test_edge_cases(self):
        self.assertTrue(isclose(compute_pressure(0), 101325.0, rel_tol=1e-3))
        self.assertTrue(isclose(compute_mach_number(101325.0, 0), 0.0, rel_tol=1e-2))

if __name__ == '__main__':
    unittest.main()
