import unittest
import numpy as np
from Cla_and_CLCD import (
    compute_cl, compute_cd, cl_alpha_curve, cl_squared_cd_curve,
    calculate_oswaldf, process_data, recalc_cd, cl_cd_curve, datasets
)

class TestAerodynamicsCalculations(unittest.TestCase):
    def setUp(self):
        self.selected_data = datasets["our_data"]
        self.Cl, self.Cd, self.alpha0 = process_data(self.selected_data)
    
    def test_compute_cl(self):
        W = 50000 
        Vtrue = 100  
        rho = 1.225  
        S = 30  
        expected_cl = W / (0.5 * rho * Vtrue**2 * S)
        self.assertAlmostEqual(compute_cl(W, Vtrue, rho, S), expected_cl, places=5)
    
    def test_compute_cd(self):
        T = 1000  
        Vtrue = 100  
        rho = 1.225  
        S = 30  
        expected_cd = T / (0.5 * rho * Vtrue**2 * S)
        self.assertAlmostEqual(compute_cd(T, Vtrue, rho, S), expected_cd, places=5)
    
    def test_cl_alpha_curve(self):
        try:
            cl_alpha_curve(self.alpha0, self.Cl)
        except Exception as e:
            self.fail(f"cl_alpha_curve raised an exception: {e}")
    
    def test_cl_squared_cd_curve(self):
        try:
            CD0, oswaldf = cl_squared_cd_curve(self.Cd, self.Cl)
            self.assertIsInstance(CD0, float)
            self.assertIsInstance(oswaldf, float)
        except Exception as e:
            self.fail(f"cl_squared_cd_curve raised an exception: {e}")
    
    def test_calculate_oswaldf(self):
        AR = 10
        m = 0.02
        expected_oswaldf = m / (AR * np.pi)
        self.assertAlmostEqual(calculate_oswaldf(m, AR), expected_oswaldf, places=5)
    
    def test_recalc_cd(self):
        CD0, oswaldf = cl_squared_cd_curve(self.Cd, self.Cl)
        Cdnew = recalc_cd(CD0, oswaldf, self.Cl, self.selected_data)
        self.assertEqual(len(Cdnew), len(self.Cl))
    
    def test_cl_cd_curve(self):
        try:
            cl_cd_curve(self.Cd, self.Cl)
        except Exception as e:
            self.fail(f"cl_cd_curve raised an exception: {e}")

    def test_process_data(self):
        """Test the process_data function."""
        Cl, Cd, alpha0 = process_data(self.selected_data)

        self.assertIsInstance(Cl, np.ndarray, "Cl should be a numpy array.")
        self.assertIsInstance(Cd, np.ndarray, "Cd should be a numpy array.")
        self.assertIsInstance(alpha0, np.ndarray, "alpha0 should be a numpy array.")

        self.assertEqual(len(Cl), len(self.selected_data["Tempm"]), "Length of Cl should match the input data.")
        self.assertEqual(len(Cd), len(self.selected_data["Tempm"]), "Length of Cd should match the input data.")
        self.assertEqual(len(alpha0), len(self.selected_data["alpha0"]), "Length of alpha0 should match the input data.")

        self.assertFalse(np.isnan(Cl).any(), "Cl should not contain NaN values.")
        self.assertFalse(np.isnan(Cd).any(), "Cd should not contain NaN values.")
        self.assertTrue((Cl > 0).all(), "Cl values should be positive.")
        self.assertTrue((Cd > 0).all(), "Cd values should be positive.")
        np.testing.assert_array_equal(alpha0, np.array(self.selected_data["alpha0"]), "alpha0 should match the input data.")

if __name__ == "__main__":
    unittest.main()
