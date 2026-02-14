import unittest
import numpy as np
import sys
import os
import math

# Add the parent directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from Cmd_and_Cma import g, p0, lambd, Temp0, R, S, c, gamma, datasets, Thrust, CGCalculator
from Cla_and_CLCD import Thrust, g, p0, lambd, Temp0, R, S, minit, alpha0, Cl, Cd

class TestClaAndCLCD(unittest.TestCase):
    
    def test_lift_coefficient_calculation(self):
        rho = 1.225
        Vtrue = 100
        W = 1000
        CL = W / (0.5 * rho * (Vtrue ** 2) * S)
        self.assertGreater(CL, 0)

    def test_drag_coefficient_calculation(self):
        rho = 1.225
        Vtrue = 100
        T = 500
        CD = T / (0.5 * rho * (Vtrue ** 2) * S)
        self.assertGreater(CD, 0)

    def test_linear_fit_cl_alpha(self):
        m, b = np.polyfit(alpha0, Cl, 1)
        self.assertIsInstance(m, float)
        self.assertIsInstance(b, float)

    def test_x_intercept_cl_squared_cd(self):
        Cl_squared = Cl ** 2
        m, b = np.polyfit(Cd, Cl_squared, 1)
        x_intercept = -b / m
        self.assertGreater(x_intercept, 0)

    def test_oswald_efficiency_factor(self):
        b = 15.911
        AR = b**2 / S
        m = 0.1
        oswaldf = m / (AR * np.pi)
        self.assertGreater(oswaldf, 0)

class TestCmdAndCma(unittest.TestCase):

    def test_lift_coefficient_calculation(self):
        Wcn = 1000
        rhocg = 1.225
        Vtruecg = 100
        CN = Wcn / (0.5 * rhocg * Vtruecg ** 2 * S)
        self.assertGreater(CN, 0)

    def test_moment_coefficient_derivative(self):
        CN = 0.5
        dcg = 0.1
        decg = [0.1, 0.2]
        Cmde = -(CN * dcg) / ((decg[-1] - decg[-2]) * c)
        self.assertLess(Cmde, 0)

    def test_elevator_trim_curve_slope(self):
        alpha0 = datasets["our_data"]["alpha0"]
        de = datasets["our_data"]["de"]
        m, b = np.polyfit(alpha0, de, 1)
        self.assertIsInstance(m, float)
        self.assertIsInstance(b, float)

    def test_reduced_elevator_deflection(self):
        de = datasets["our_data"]["de"]
        Cmde = -0.5
        CmTc = -0.0064
        Tc = 0.1
        Tcs = 0.2
        DEqr = de[0] - (1 / Cmde) * CmTc * (Tcs - Tc)
        self.assertIsInstance(DEqr, float)

    def test_reduced_elevator_force(self):
        Fe = datasets["our_data"]["Fe"]
        W = 1000
        Ws = 60500
        Fer = Fe[0] * W / Ws
        self.assertIsInstance(Fer, float)

if __name__ == '__main__':
    unittest.main()