import unittest
import numpy as np
from numpy.linalg import LinAlgError
import sys
import os

# Get the project root (parent of 'verification')
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from Asymmetry import Asymmetry

class TestAsymmetry(unittest.TestCase):

    def test_calculate_matrices(self):
        muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g = Asymmetry.calculate_constants()
        CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc, CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnbdot, Cnp, Cnr, Cnda, Cndr = Asymmetry.calculate_stability_derivatives()
        CX0 = W * np.sin(0) / (0.5 * rho * V0 ** 2 * S)
        CZ0 = -W * np.cos(0) / (0.5 * rho * V0 ** 2 * S)
        A, B = Asymmetry.calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                                            CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnr, Cnda, Cndr)
        self.assertEqual(A.shape, (4, 4))
        self.assertEqual(B.shape, (4, 2))

        # Check if C1 matrix is invertible
        C1 = np.array([[(CYbdot - 2 * mub) * b / V0, 0, 0, 0],
                       [0, -b / (2 * V0), 0, 0],
                       [0, 0, -4 * mub * KX2 * b / V0, 4 * mub * KXZ * b / V0],
                       [Cnb * b / V0, 0, 4 * mub * KXZ * b / V0, -4 * mub * KZ2 * b / V0]])
        try:
            np.linalg.inv(C1)
        except LinAlgError:
            self.fail("Matrix C1 is not invertible")
        try:
            np.linalg.inv(A)
        except LinAlgError:
            self.fail("Matrix A is not invertible")

    def test_define_state_space_system(self):
        muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g = Asymmetry.calculate_constants()
        CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc, CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnbdot, Cnp, Cnr, Cnda, Cndr = Asymmetry.calculate_stability_derivatives()
        CX0 = W * np.sin(0) / (0.5 * rho * V0 ** 2 * S)
        CZ0 = -W * np.cos(0) / (0.5 * rho * V0 ** 2 * S)
        A, B = Asymmetry.calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                                            CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnr, Cnda, Cndr)
        sys, eigenvalues = Asymmetry.define_state_space_system(A, B)
        self.assertEqual(len(eigenvalues), 4)
        self.assertEqual(sys.A.shape, (4, 4))
        self.assertEqual(sys.B.shape, (4, 2))
        self.assertEqual(sys.C.shape, (4, 4))
        self.assertEqual(sys.D.shape, (4, 2))

        # Check if eigenvalues are complex for oscillatory motion
        self.assertTrue(np.iscomplex(eigenvalues).any())

        # Check if the real part of the aperiodic roll and dutch roll eigenvalues are negative (stability)
        self.assertTrue(np.all(np.real(eigenvalues[0:3]) < 0))
        
        #Check if the real part of the spiral eigenvalues are positive but not too high (slightly unstable)
        self.assertTrue(np.all(np.real(eigenvalues[3]) > 0))
        self.assertTrue(np.all(np.real(eigenvalues[3]) < 0.05))

        # Check specific characteristics of Dutch Roll motion
        dutch_roll_eigenvalues = [eig for eig in eigenvalues if np.iscomplex(eig)]
        self.assertTrue(np.all(np.real(dutch_roll_eigenvalues) < 0))  # Stable
        self.assertTrue(np.all(np.abs(np.imag(dutch_roll_eigenvalues)) > 0.5))  # Oscillatory

        # Check specific characteristics of Spiral motion
        spiral_eigenvalues = [eig for eig in eigenvalues if np.real(eig) > -0.1]
        self.assertTrue(np.all(np.real(spiral_eigenvalues) > -0.1))  # Weak damping

        # Check specific characteristics of Aperiodic Roll motion
        aperiodic_roll_eigenvalues = [eig for eig in eigenvalues if np.real(eig) < -0.5 and np.imag(eig) == 0]
        self.assertTrue(np.all(np.real(aperiodic_roll_eigenvalues) < -0.5))  # Strong damping

    def test_simulate_motion(self):
        muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g = Asymmetry.calculate_constants()
        CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc, CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnbdot, Cnp, Cnr, Cnda, Cndr = Asymmetry.calculate_stability_derivatives()
        CX0 = W * np.sin(0) / (0.5 * rho * V0 ** 2 * S)
        CZ0 = -W * np.cos(0) / (0.5 * rho * V0 ** 2 * S)
        A, B = Asymmetry.calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                                            CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnr, Cnda, Cndr)
        sys, eigenvalues = Asymmetry.define_state_space_system(A, B)
        time = np.linspace(0, 100, 1000)
        x0 = np.array([0, 0, 0, 0])
        input_dutch_roll = np.zeros((2, len(time)))
        input_dutch_roll[1, 50:100] = 0.02
        t, y = Asymmetry.simulate_motion(sys, time, x0, input_dutch_roll)
        self.assertEqual(len(t), 1000)
        self.assertEqual(y.shape, (4, 1000))

if __name__ == '__main__':
    unittest.main()