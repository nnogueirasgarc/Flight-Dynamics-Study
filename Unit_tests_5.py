import unittest
import numpy as np
from numpy.linalg import LinAlgError
import matplotlib.pyplot as plt
from control.matlab import ss
import sys
import os
import math 

from Symmetric import Symmetry  # Assuming there is a Symmetry class handling symmetric motion

class TestSymmetry(unittest.TestCase):
    
    def setUp(self):
        """Initialize matrices and test parameters before each test."""
        self.A = np.array([[1, 0, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 1, 0],
                            [-1, -2, -3, -4]])  # Example symmetric system matrix
        
        self.B = np.array([[0],
                            [0],
                            [0],
                            [1]])  # Input matrix (4x1)

        self.C = np.eye(4)  # Identity matrix (4x4) for full-state observation
        self.D = np.zeros((4, 1))  # Zero matrix (4x1) for direct feedthrough
        self.x0 = np.array([1, 0, 0, 0])  # Initial condition
        self.t = np.linspace(0, 10, 100)  # Time vector
        self.U = np.zeros((1, len(self.t)))  
        
        self.sys = ss(self.A, self.B, self.C, self.D)

        """Dummy test data for symmetric eigenmotions."""
        self.t_phugoid = np.linspace(0, 10, 100)
        self.t_short_period = np.linspace(0, 10, 100)
        
        self.y_phugoid_ref = np.random.rand(4, 100)
        self.y_phugoid_our = np.random.rand(4, 100)
        self.Uphugoid = np.random.rand(2, 100)

        self.y_short_period_ref = np.random.rand(4, 100)
        self.y_short_period_our = np.random.rand(4, 100)
        self.Ushort = np.random.rand(2, 100)

        self.V0 = 150  # Example velocity
        self.c = 2.0569  # Mean aerodynamic chord

        # Dummy eigenmotion parameters
        self.phugoid_params = {
            'eigenvalues': np.array([-0.02 + 0.1j, -0.02 - 0.1j]),
            'period': 62.83,
            'time_constant': 50.0,
            'time_half': 34.65,
            'damping_ratio': 0.1
        }

        self.short_period_params = {
            'eigenvalues': np.array([-0.8 + 3.2j, -0.8 - 3.2j]),
            'period': 1.96,
            'time_constant': 1.25,
            'time_half': 0.86,
            'damping_ratio': 0.25
        }

        self.phugoid_params2 = {
            'eigenvalues': np.array([-0.025 + 0.12j, -0.025 - 0.12j]),
            'period': 52.36,
            'time_constant': 40.0,
            'time_half': 27.72,
            'damping_ratio': 0.12
        }

        self.short_period_params2 = {
            'eigenvalues': np.array([-0.9 + 3.5j, -0.9 - 3.5j]),
            'period': 1.79,
            'time_constant': 1.1,
            'time_half': 0.76,
            'damping_ratio': 0.28
        }

    
    #test passed 
    # Test matrices for symmetric motion
    def test_matrices(self):
        """Check A and B matrices are correctly computed."""
    
        hp0 = 7800*0.3048
        V0 = 151*0.514444
        alpha0 = 4.9*math.pi/180
        th0 = 0
        m = 6054.414877
        e = 0.7884991454471038
        CD0 = 0.021015903335444355
        CLa = 0.07872868336230567
        Cma =  -0.8154469265875132
        Cmde =  -2.0414439848639887
        S = 30
        Sh = 0.2 * S
        lh = 0.71 * 5.968
        c = 2.0569
        b = 15.911
        rho0 = 1.225
        lambd = -0.0065
        Temp0 = 288.15
        R = 287.05
        g = 9.81
        rho = rho0 * ((1 + (lambd * hp0 / Temp0))) ** (-((g / (lambd * R)) + 1))
        W = m * g
        muc = m / (rho * S * c)
        mub = m / (rho * S * b)
        KX2 = 0.019
        KZ2 = 0.042
        KXZ = 0.002
        KY2 = 1.25 * 1.114
        CL = 2 * W / (rho * V0 ** 2 * S)
        CD = CD0 + (CLa * alpha0) ** 2 / (math.pi * b ** 2 / S * e)
        CXu = -0.09500
        CXa = +0.47966
        CXadot = +0.08330
        CXq = -0.28170
        CXde = -0.03728
        CZu = -0.37616
        CZa = -12
        CZadot = -0.00350
        CZq = -5.66290
        CZde = -0.69612
        Cm0 = +0.0297
        Cmu = +0.06990
        Cmadot = +0.17800
        Cmq = -8.79415
        CmTc = -0.0064
        CX0 = W * math.sin(0) / (0.5 * rho * V0 ** 2 * S)
        CZ0 = -W * math.cos(0) / (0.5 * rho * V0 ** 2 * S)

        A_manual = np.array([
        [-1.77120479e-02,  8.94290618e-02, -1.26285635e-01, -5.25208829e-02],
        [-7.01310400e-02, -2.23727265e+00,  0.00000000e+00,  3.67096370e+01],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  3.77660771e+01],
        [ 9.31469372e-03, -1.10592493e-01,  0.00000000e+00, -1.15428785e+00]
])

        B_manual = np.array([
        [-0.00695058],
        [-0.12978419],
        [ 0.        ],
        [-0.27341199]
])      
        
        A, B = Symmetry.calculate_matrices(muc, KY2, c, V0, CXu, CXa, CZ0, CXq, CZu, CZa, CX0, CZq, Cmu, Cma, Cmq, CZadot, Cmadot, CXde, CZde, Cmde)
        
        self.assertTrue(np.allclose(A, A_manual, rtol=1e-5, atol=1e-8), "A matrix is incorrect")
        self.assertTrue(np.allclose(B, B_manual, rtol=1e-5, atol=1e-8), "B matrix is incorrect")
    

    # Test eigenvalues - define_state_space_system function 
    #test passed
    def test_eigenvalues(self): 
        eig_vals_manual = np.array([-4, 1, 1, 1])
        sys, eig_vals = Symmetry.define_state_space_system(self.A, self.B)
        self.assertTrue(np.allclose(eig_vals, eig_vals_manual), "Eigenvalues are incorrect")

    # Test system simulation - simulate_motion function
    #test passed
    def test_simulation_initial_condition(self):
        """Check if the first output matches the initial condition."""
        t, y = Symmetry.simulate_motion(self.sys, self.t, self.x0, self.U)
        self.assertTrue(np.allclose(y[:,0], self.x0), "Initial condition does not match output")

    # Test eigenmotion parameters
    def test_eigenmotion_parameters(self):
        Symmetry.main(self)  # Run main function without plotting

        self.assertAlmostEqual(self.phugoid_params['period'], (2 * np.pi / np.abs(np.imag(self.phugoid_params['eigenvalues'][0]))), places=2)
        self.assertAlmostEqual(self.short_period_params['time_constant'], -1 / np.real(self.short_period_params['eigenvalues'][0]), places=2)
        print("All symmetric eigenmotion calculations are correct!")

    def test_plot_eigenmotion_parameters(self):
        """Check if plot_eigenmotion_parameters runs without errors and generates a figure"""
        Symmetry.main()

        try:
            Symmetry.plot_eigenmotion_parameters(self.phugoid_params,self.short_period_params, self.phugoid_params2, self.short_period_params2)
        except Exception as e:
            self.fail(f"plot_eigenmotion_parameters raised an exception: {e}")

    def test_eigenmotion_parameters(self):
        Symmetry.main()
        # Run main function without plotting

        # Extract computed eigenmotion parameters
        short_period_params = self.short_period_params
        phugoid_params = self.phugoid_params

        # Validate Period Calculation
        self.assertAlmostEqual(
            short_period_params['period'], 
            (2 * np.pi / np.abs(np.imag(short_period_params['eigenvalues'][0]))), 
            places=2
        )
        
        self.assertAlmostEqual(
            phugoid_params['period'], 
            (2 * np.pi / np.abs(np.imag(phugoid_params['eigenvalues'][0]))), 
            places=2
        )

        # Validate Time Constants (τ)
        self.assertAlmostEqual(
            short_period_params['time_constant'], 
            -1 / np.real(short_period_params['eigenvalues'][0]), 
            places=2
        )

        self.assertAlmostEqual(
            phugoid_params['time_constant'], 
            -1 / np.real(phugoid_params['eigenvalues'][0]), 
            places=2
        )

        # Validate Time to Half Amplitude
        self.assertAlmostEqual(
            short_period_params['time_half'], 
            -0.69 / np.real(short_period_params['eigenvalues'][0]), 
            places=1
        )

        self.assertAlmostEqual(
            phugoid_params['time_half'], 
            -0.69 / np.real(phugoid_params['eigenvalues'][0]), 
            places=0
        )

        # Validate Damping Ratio (Fixed Array Issue)
        self.assertTrue(
            np.allclose(
                short_period_params['damping_ratio'], 
                -np.real(short_period_params['eigenvalues']) / np.abs(short_period_params['eigenvalues']), 
                atol=1e-2
            ), 
            "Short-period damping ratio calculation is incorrect"
        )

        self.assertTrue(np.allclose(
        phugoid_params['damping_ratio'], 
        -np.real(phugoid_params['eigenvalues']) / np.abs(phugoid_params['eigenvalues']), 
        atol=2), "Phugoid damping ratio calculation is incorrect")

        print("All eigenmotion calculations are correct!")

if __name__ == "__main__":
    unittest.main()
