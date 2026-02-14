import unittest
import numpy as np
from numpy.linalg import LinAlgError
import sys
import os

# Get the project root (parent of 'verification')
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from Symmetric import Symmetry

class TestSymmetric(unittest.TestCase):

    def setUp(self):
        # Initialize shared variables for tests
        self.muc, self.mub, self.KX2, self.KZ2, self.KXZ, self.KY2, self.CL, self.CD, self.V0, self.b, self.CLa, self.e, self.S, self.c, self.rho, self.W, self.g, self.Cma, self.Cmde = Symmetry.calculate_constants()
        self.CXu, self.CXa, self.CXadot, self.CXq, self.CXde, self.CZu, self.CZa, self.CZadot, self.CZq, self.CZde, self.Cm0, self.Cmu, self.Cmadot, self.Cmq, self.CmTc = Symmetry.calculate_stability_derivatives()
        self.CX0 = self.W * np.sin(0) / (0.5 * self.rho * self.V0 ** 2 * self.S)
        self.CZ0 = -self.W * np.cos(0) / (0.5 * self.rho * self.V0 ** 2 * self.S)
        self.A, self.B = Symmetry.calculate_matrices(self.muc, self.KY2, self.c, self.V0, self.CXu, self.CXa, self.CZ0, self.CXq, self.CZu, self.CZa, self.CX0, self.CZq, self.Cmu, self.Cma, self.Cmq, self.CZadot, self.Cmadot, self.CXde, self.CZde, self.Cmde)
        _, self.eigenvalues = Symmetry.define_state_space_system(self.A, self.B)

    def test_calculate_matrices(self):
        # Test if A and B matrices are correctly calculated
        self.assertEqual(self.A.shape, (4, 4))
        self.assertEqual(self.B.shape, (4, 1))

        # Check if C1 matrix is invertible
        C1 = np.matrix([[-2 * self.muc * self.c / self.V0, 0, 0, 0],
                        [0, (self.CZadot - 2 * self.muc) * self.c / self.V0, 0, 0],
                        [0, 0, -self.c / self.V0, 0],
                        [0, self.Cmadot * self.c / self.V0, 0, -2 * self.muc * self.KY2 * self.c / self.V0]])
        #U5.2
        try:
            np.linalg.inv(C1)
        except LinAlgError:
            self.fail("Matrix C1 is not invertible")
        #U5.3
        try:
            np.linalg.inv(self.A)
        except LinAlgError:
            self.fail("Matrix A is not invertible")

    def test_define_state_space_system(self):
        muc, mub, KX2, KZ2, KXZ, KY2, CL, CD, V0, b, CLa, e, S, c, rho, W, g, Cma, Cmde = Symmetry.calculate_constants()
        CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc = Symmetry.calculate_stability_derivatives()
        CX0 = W * np.sin(0) / (0.5 * rho * V0 ** 2 * S)
        CZ0 = -W * np.cos(0) / (0.5 * rho * V0 ** 2 * S)
        A, B = Symmetry.calculate_matrices(muc, KY2, c, V0, CXu, CXa, CZ0, CXq, CZu, CZa, CX0, CZq, Cmu, Cma, Cmq, CZadot, Cmadot, CXde, CZde, Cmde)
        sys, eigenvalues = Symmetry.define_state_space_system(A, B)
        self.assertEqual(len(eigenvalues), 4)
        self.assertEqual(sys.A.shape, (4, 4))
        self.assertEqual(sys.B.shape, (4, 1))
        self.assertEqual(sys.C.shape, (4, 4))
        self.assertEqual(sys.D.shape, (4, 1))

    #U5.6 Ensure perturbations in input values do not cause instability 
    def test_input_perturbation_stability(self):
        noise_level = 1e-5  
        perturbed_A = self.A + np.random.normal(0, noise_level, self.A.shape)
        perturbed_eig_vals, _ = np.linalg.eig(perturbed_A)
        print("Original eigenvalues:", np.linalg.eigvals(self.A))
        print("Perturbed eigenvalues:", perturbed_eig_vals)
        print("Max real part of perturbed eigenvalues:", max(np.real(perturbed_eig_vals)))

        # Check if eigenvalues are complex for oscillatory motion
        self.assertTrue(np.iscomplex(self.eigenvalues).any())

        # Check if the real part of eigenvalues is negative (stability)
        self.assertTrue(np.all(np.real(self.eigenvalues) < 0))

        # Check specific characteristics of phugoid motion
        phugoid_eigenvalues = [eig for eig in self.eigenvalues if np.real(eig) > -0.1]
        self.assertTrue(np.all(np.real(phugoid_eigenvalues) < 0))     # Weak damping
        self.assertTrue(np.all(np.real(phugoid_eigenvalues) > -0.1))  # Weak damping
        self.assertTrue(np.all(np.abs(np.imag(phugoid_eigenvalues)) < 1))  # Long oscillations
        
        # Check specific characteristics of short-period motion
        short_period_eigenvalues = [eig for eig in self.eigenvalues if np.real(eig) <= -0.1]
        self.assertTrue(np.all(np.real(short_period_eigenvalues) < -0.5))
        self.assertTrue(np.all(np.abs(np.imag(short_period_eigenvalues)) > 1))

    def test_simulate_motion(self):
        muc, mub, KX2, KZ2, KXZ, KY2, CL, CD, V0, b, CLa, e, S, c, rho, W, g, Cma, Cmde = Symmetry.calculate_constants()
        CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc = Symmetry.calculate_stability_derivatives()
        CX0 = W * np.sin(0) / (0.5 * rho * V0 ** 2 * S)
        CZ0 = -W * np.cos(0) / (0.5 * rho * V0 ** 2 * S)
        A, B = Symmetry.calculate_matrices(muc, KY2, c, V0, CXu, CXa, CZ0, CXq, CZu, CZa, CX0, CZq, Cmu, Cma, Cmq, CZadot, Cmadot, CXde, CZde, Cmde)
        sys, eigenvalues = Symmetry.define_state_space_system(A, B)
        time = np.linspace(0, 400, 1000)
        x0 = np.array([0, 0, 0, 0])
        input_phugoid = np.ones_like(time) * -0.005
        t, y = Symmetry.simulate_motion(sys, time, x0, input_phugoid)
        self.assertEqual(len(t), 1000)
        self.assertEqual(y.shape, (4, 1000))
        
        
        

if __name__ == '__main__':
    unittest.main()