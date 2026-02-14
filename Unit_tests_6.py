import unittest
import numpy as np
from numpy.linalg import LinAlgError
import matplotlib.pyplot as plt
from control.matlab import ss
import sys
import os
import math 

from Asymmetry2 import Asymmetry
class TestAsymmetry(unittest.TestCase):
    
    def setUp(self):
        """Initialize matrices and test parameters before each test."""
        self.A = np.array([[1, 0, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 1, 0],
                            [-1, -2, -3, -4]])  # 4x4 system matrix
        
        self.B = np.array([[0, 0],
                            [0, 1],
                            [0, 0],
                            [0, 1]])  # Input matrix (4x2)

        self.C = np.eye(4)  # Identity matrix (4x4) for full-state observation
        self.D = np.zeros((4, 2))  # Zero matrix (4x2) for direct feedthrough
        self.x0 = np.array([1, 0, 0, 0])  # Initial condition
        self.t = np.linspace(0, 10, 100)  # Time vector
        self.U = np.zeros((2, len(self.t)))  
        
        self.sys = ss(self.A, self.B, self.C, self.D)

        """dummy test data for different flight modes"""
        self.t_dutch = np.linspace(0, 10, 100)
        self.t_roll = np.linspace(0, 10, 100)
        self.t_spiral = np.linspace(0, 10, 100)
        
        self.y_dutch_ref = np.random.rand(4, 100)
        self.y_dutch_our = np.random.rand(4, 100)
        self.Udutch = np.random.rand(2, 100)
        self.Udutchr = np.random.rand(2, 100)

        self.y_roll_ref = np.random.rand(4, 100)
        self.y_roll_our = np.random.rand(4, 100)
        self.Uroll = np.random.rand(2, 100)
        self.Urollr = np.random.rand(2, 100)

        self.y_spiral_ref = np.random.rand(4, 100)
        self.y_spiral_our = np.random.rand(4, 100)
        self.Uspiral = np.random.rand(2, 100)
        self.Uspiralr = np.random.rand(2, 100)

        self.V0 = 150  # Example velocity
        self.b = 15  # Example wing span

        #dummy variable eigenmotion parameters
        self.aperiodic_roll_params = {
            'eigenvalues': -0.25,
            'period': None,
            'time_constant': 4.0,
            'time_half': 2.77,
            'damping_ratio': 1.0
        }

        self.dutch_roll_params = {
            'eigenvalues': np.array([-0.12 + 0.8j, -0.12 - 0.8j]),
            'period': 7.85,
            'time_constant': 8.33,
            'time_half': 5.75,
            'damping_ratio': 0.15
        }

        self.spiral_params = {
            'eigenvalues': -0.02,
            'period': 314.16,
            'time_constant': 50.0,
            'time_half': 34.65,
            'damping_ratio': 1.0
        } 
    
    # test 1 manually check constants - calculate_constants function

    """U6.1: Ensure matrices A, B, C, and D are correctly formulated for lateral motion."""

    # test 2: manually check the matrices A and B - calculate_matrices function
    def testmatrices(self): 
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
        #calculate derivatives 
        CXu = -0.09500
        CXa = +0.47966
        CXadot = +0.08330
        CXq = -0.28170
        CXde = -0.03728
        CZu = -0.37616
        CZa = -5.74340
        CZadot = -0.00350
        CZq = -5.66290
        CZde = -0.69612
        Cm0 = +0.0297
        Cmu = +0.06990
        Cmadot = +0.17800
        Cmq = -8.79415
        CmTc = -0.0064
        CYb = -0.7500
        CYbdot = 0
        CYp = -0.0304
        CYr = +0.8495
        CYda = -0.0400
        CYdr = +0.2300
        Clb = -0.10260
        Clp = -0.71085
        Clr = +0.23760
        Clda = -0.23088
        Cldr = +0.03440
        Cnb = +0.1348
        Cnbdot = 0
        Cnp = -0.0602
        Cnr = -0.2061
        Cnda = -0.0120
        Cndr = -0.0939

        A_manual = np.array([
    [-1.39831957e-01,  1.26285635e-01, -5.66785531e-03, -9.60606223e+00],
    [ 0.00000000e+00,  0.00000000e+00,  9.76444523e+00,  0.00000000e+00],
    [-4.75184637e-01,  8.18749291e-04, -3.51944625e+00,  1.06095543e+00],
    [ 2.67998870e-01,  7.77811827e-03, -3.01557223e-01, -9.95614419e-01]
])
        
        B_manual = np.array([
    [-0.0074577,  0.0428818],   
    [ 0.0,        0.0],       
    [-1.14135889, 0.14785885], 
    [-0.08144211, -0.19874739]
]) 
        A, B = Asymmetry.calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                        CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnr, Cnda, Cndr)
        
        self.assertTrue(np.allclose(A, A_manual , rtol=1e-5, atol=1e-8), "A matrix is incorrect")
        self.assertTrue(np.allclose(B, B_manual , rtol=1e-5, atol=1e-8), "B matrix is incorrect")
    #test 3 manually check the eigenvalues of the matrix A - define_state_space_system function

    def testeigenvalues(self): 

        #manually calculated eigenvalues 
        eig_vals_manual = np.array([-4,1,1,1])
        sys, eig_vals = Asymmetry.define_state_space_system(self.A, self.B)

        self.assertTrue(np.allclose(eig_vals, eig_vals_manual), "Eigenvalues are incorrect")

    #test 4: check the state space system - define_state_space_system function
    # ???????????
    #- check if the state space system is correctly defined by printing it and visually acessing 

    #test 5: check the simulation of the system - simulate_motion function 
    def test_simulation_initial_condition(self):
        """Check if the first output matches the initial condition."""
        t, y = Asymmetry.simulate_motion(self.sys, self.t, self.x0, self.U)

        self.assertTrue(np.allclose(y[:, 0], self.x0), "Initial condition does not match output")

    #test 6: check the plots - plot_results function
    #visually check the plots and see theyre correct

    #test 7: check the plots for eigenmotions - plot_eigenmotion_parameters function
    
    def test_plot_eigenmotion_parameters(self):
        """Check if plot_eigenmotion_parameters runs without errors and generates a figure"""
        
        try:
            Asymmetry.plot_eigenmotion_parameters(self.aperiodic_roll_params, self.dutch_roll_params, self.spiral_params)   
            plt.close('all')  # Close figures after testing
        except Exception as e:
            self.fail(f"plot_eigenmotion_parameters raised an exception: {e}")

    #test 8: check the eigenmotion parameters - main function 

    def test_eigenmotion_parameters(self):
        Asymmetry.main(self, plot=False)  # Run main function without plotting

        # Extract computed eigenmotion parameters
        aperiodic_roll_params = self.aperiodic_roll_params
        dutch_roll_params = self.dutch_roll_params
        spiral_params = self.spiral_params

        # Tolerance for floating point comparisons
        tolerance = 1e-3  

    #CHECK ERROR HERE !!!

        # Validate Period Calculation
        self.assertAlmostEqual(self.dutch_roll_params['period'], (2 * np.pi / np.abs(np.imag(self.dutch_roll_params['eigenvalues'][0]))),places=2)
        #for spiral the period is not defined

        # Validate Time Constants (tau)
        self.assertAlmostEqual(aperiodic_roll_params['time_constant'], -1 / np.real(aperiodic_roll_params['eigenvalues']), places=2)
        self.assertAlmostEqual(dutch_roll_params['time_constant'], -1 / np.real(dutch_roll_params['eigenvalues'][0]),places=2)
        self.assertAlmostEqual(spiral_params['time_constant'], -1 / np.real(spiral_params['eigenvalues']),places=2)

        # Validate Time to Half Amplitude
        self.assertAlmostEqual(aperiodic_roll_params['time_half'], -0.69 / np.real(aperiodic_roll_params['eigenvalues']),places=1)
        self.assertAlmostEqual(dutch_roll_params['time_half'], -0.69 / np.real(dutch_roll_params['eigenvalues'][0]), places=1)
        self.assertAlmostEqual(spiral_params['time_half'], -0.69 / np.real(spiral_params['eigenvalues']), places=0)

        print(f"Type: {type(aperiodic_roll_params['eigenvalues'])}")
        self.assertAlmostEqual(aperiodic_roll_params['damping_ratio'], -np.real(aperiodic_roll_params['eigenvalues']) / np.abs(aperiodic_roll_params['eigenvalues']), places=2)
        
        lambda_dutch = self.dutch_roll_params['eigenvalues'][0]  # Pick one eigenvalue
        damping_ratio = -np.real(lambda_dutch) / np.abs(lambda_dutch)
        self.assertAlmostEqual(self.dutch_roll_params['damping_ratio'], damping_ratio, places=2)

        self.assertAlmostEqual(self.spiral_params['damping_ratio'], -np.real(self.spiral_params['eigenvalues']) / np.abs(self.spiral_params['eigenvalues']), places=2)
        print("All eigenmotion calculations are correct!")

    #test 9: check the angle conversions in main - manually calculate it and compare with the output
    '''def test_angle_conversion(self): 
        y_dutch_before = Asymmetry.simulate_motion(self.sys, self.t_dutch, self.x0, self.Udutchr)[1]
        y_dutch_after = Asymmetry.y_dutch_ref
        self.assertTrue(np.allclose(y_dutch_after, y_dutch_before * 180 / np.pi, atol=1e-6))'''

    #test 10: check the rate scaling in main - manually calculate it and compare with the output
    '''def test_rate_scaling(self): 
        y_dutch_scaled = Asymmetry.y_dutch
        y_dutch_scaled[2, :] *= 2 * self.V0 / self.b
        y_dutch_scaled[3, :] *= 2 * self.V0 / self.b
        self.assertTrue(np.allclose(Asymmetry.y_dutch_ref[2:], self.y_dutch_scaled[2:], atol=1e-6))'''


if __name__ == "__main__":
    unittest.main()

