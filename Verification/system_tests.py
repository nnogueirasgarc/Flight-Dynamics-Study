import unittest
import numpy as np
from calculate_eigenmotions import calculate_eigenmotions

class TestEigenmotions(unittest.TestCase):

    def setUp(self):
        # Define the parameters and expected results for each eigenmotion
        self.params = {
            'aperiodic_roll': {
                'expected_eigenvalues': np.array([-0.1]),
                'expected_period': None,
                'expected_time_constant': 10.0,
                'expected_time_half': 6.93,
                'expected_damping_ratio': 1.0
            },
            'dutch_roll': {
                'expected_eigenvalues': np.array([-0.05 + 0.1j, -0.05 - 0.1j]),
                'expected_period': 62.83,
                'expected_time_constant': 20.0,
                'expected_time_half': 13.86,
                'expected_damping_ratio': 0.5
            },
            'spiral_motion': {
                'expected_eigenvalues': np.array([-0.01]),
                'expected_period': None,
                'expected_time_constant': 100.0,
                'expected_time_half': 69.3,
                'expected_damping_ratio': 1.0
            },
            'phugoid': {
                'expected_eigenvalues': np.array([-0.02 + 0.03j, -0.02 - 0.03j]),
                'expected_period': 209.44,
                'expected_time_constant': 50.0,
                'expected_time_half': 34.65,
                'expected_damping_ratio': 0.4
            },
            'short_period': {
                'expected_eigenvalues': np.array([-0.5 + 1.0j, -0.5 - 1.0j]),
                'expected_period': 6.28,
                'expected_time_constant': 2.0,
                'expected_time_half': 1.39,
                'expected_damping_ratio': 0.5
            }
        }

    def test_aperiodic_roll(self):
        results = calculate_eigenmotions('aperiodic_roll')
        self.assertTrue(np.allclose(results['eigenvalues'], self.params['aperiodic_roll']['expected_eigenvalues']))
        self.assertAlmostEqual(results['time_constant'], self.params['aperiodic_roll']['expected_time_constant'])
        self.assertAlmostEqual(results['time_half'], self.params['aperiodic_roll']['expected_time_half'])
        self.assertAlmostEqual(results['damping_ratio'], self.params['aperiodic_roll']['expected_damping_ratio'])

    def test_dutch_roll(self):
        results = calculate_eigenmotions('dutch_roll')
        self.assertTrue(np.allclose(results['eigenvalues'], self.params['dutch_roll']['expected_eigenvalues']))
        self.assertAlmostEqual(results['period'], self.params['dutch_roll']['expected_period'])
        self.assertAlmostEqual(results['time_constant'], self.params['dutch_roll']['expected_time_constant'])
        self.assertAlmostEqual(results['time_half'], self.params['dutch_roll']['expected_time_half'])
        self.assertAlmostEqual(results['damping_ratio'], self.params['dutch_roll']['expected_damping_ratio'])

    def test_spiral_motion(self):
        results = calculate_eigenmotions('spiral_motion')
        self.assertTrue(np.allclose(results['eigenvalues'], self.params['spiral_motion']['expected_eigenvalues']))
        self.assertAlmostEqual(results['time_constant'], self.params['spiral_motion']['expected_time_constant'])
        self.assertAlmostEqual(results['time_half'], self.params['spiral_motion']['expected_time_half'])
        self.assertAlmostEqual(results['damping_ratio'], self.params['spiral_motion']['expected_damping_ratio'])

    def test_phugoid(self):
        results = calculate_eigenmotions('phugoid')
        self.assertTrue(np.allclose(results['eigenvalues'], self.params['phugoid']['expected_eigenvalues']))
        self.assertAlmostEqual(results['period'], self.params['phugoid']['expected_period'])
        self.assertAlmostEqual(results['time_constant'], self.params['phugoid']['expected_time_constant'])
        self.assertAlmostEqual(results['time_half'], self.params['phugoid']['expected_time_half'])
        self.assertAlmostEqual(results['damping_ratio'], self.params['phugoid']['expected_damping_ratio'])

    def test_short_period(self):
        results = calculate_eigenmotions('short_period')
        self.assertTrue(np.allclose(results['eigenvalues'], self.params['short_period']['expected_eigenvalues']))
        self.assertAlmostEqual(results['period'], self.params['short_period']['expected_period'])
        self.assertAlmostEqual(results['time_constant'], self.params['short_period']['expected_time_constant'])
        self.assertAlmostEqual(results['time_half'], self.params['short_period']['expected_time_half'])
        self.assertAlmostEqual(results['damping_ratio'], self.params['short_period']['expected_damping_ratio'])

if __name__ == '__main__':
    unittest.main()