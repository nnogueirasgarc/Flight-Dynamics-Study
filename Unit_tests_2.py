import unittest
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from cg_excursion import CGCalculator  # Assuming the main code is in 'cg_excursion.py'

class TestCGCalculator(unittest.TestCase):
    def setUp(self):
        # Sample data for testing
        self.df = pd.DataFrame({
            'time': np.arange(0, 3600, 10),
            'lh_engine_FU': np.linspace(0, 500, 360),
            'rh_engine_FU': np.linspace(0, 500, 360)
        })
        
        self.df_ref = self.df.copy()
        
        self.dfuel = pd.DataFrame({
            'mass_fuel': np.linspace(0, 5000, 10),
            'moment_due_fuel': np.linspace(0, 200000, 10)
        })
        
        self.mass_passengers = [91, 75, 56, 67, 69, 76, 81, 81, 62]
        self.mass_passengers_ref = [101, 90, 70, 79, 69, 75, 82, 82, 67]
        
        self.cg_calc = CGCalculator(self.mass_passengers, self.df, False, 2700)
        self.cg_calc.dfuel = self.dfuel  # Injecting test fuel data
        
        self.cg_calc_ref = CGCalculator(self.mass_passengers_ref, self.df_ref, True, 2800)
        self.cg_calc_ref.dfuel = self.dfuel

    def test_initialization(self):
        """Test if CGCalculator initializes correctly."""
        self.assertEqual(self.cg_calc.bem, 9197)
        self.assertEqual(self.cg_calc.convert_kg_to_lbs, 2.20462)
        self.assertEqual(self.cg_calc.convert_inches_to_meters, 0.0254)

    def test_mass_conversion(self):
        """Test if passenger masses are converted to lbs correctly."""
        converted_masses = [mass * 2.20462 for mass in self.mass_passengers]
        self.cg_calc.calculate_change_cg()
        self.assertAlmostEqual(self.cg_calc.mass_pass[0], converted_masses[0], places=2)

    def test_fuel_interpolation(self):
        """Test if fuel interpolation is accurate."""
        moment_interpolator = interp1d(self.dfuel["mass_fuel"], self.dfuel["moment_due_fuel"], kind='linear')
        test_value = moment_interpolator(2500)
        self.assertAlmostEqual(test_value, 100000, delta=1000)

    def test_calculate_change_cg(self):
        """Test overall CG shift calculation."""
        self.cg_calc.calculate_change_cg()
        self.cg_calc_ref.calculate_change_cg()
        self.assertTrue(-0.1 < CGCalculator.delta_cg < 0.1)
        self.assertTrue(-0.1 < CGCalculator.delta_cg_ref < 0.1)

    def test_verify_cg(self):
        """Test CG verification method for valid conditions."""
        self.cg_calc.verify_cg(-0.05, [-0.01, -0.02, -0.03])  # Should pass without assertion errors
        with self.assertRaises(AssertionError):
            self.cg_calc.verify_cg(0.15, [0.02, 0.03])  # Should fail due to excessive CG shift

if __name__ == "__main__":
    unittest.main()