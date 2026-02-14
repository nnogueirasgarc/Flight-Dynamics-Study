import unittest
import scipy.io
import numpy as np
import pandas as pd
from unittest.mock import patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import data_extraction
from data_extraction import extract_data


class TestExtractData(unittest.TestCase):

    @patch("scipy.io.loadmat")  # Mock loadmat to avoid actual file dependency
    def test_valid_mat_file(self, mock_loadmat):
        """Test that extract_data correctly extracts data from a valid .mat file."""
        mock_flightdata = type("MockFlightData", (object,), {
            "_fieldnames": ["altitude", "speed"],
            "altitude": type("MockField", (object,), {"data": np.array([1000, 2000, 3000])}),
            "speed": type("MockField", (object,), {"data": np.array([250, 260, 270])}),
        })()
        mock_loadmat.return_value = {"flightdata": mock_flightdata}

        df = extract_data("mock_file.mat")

        self.assertEqual(df.shape, (3, 2))  # 3 rows, 2 columns
        self.assertIn("altitude", df.columns)
        self.assertIn("speed", df.columns)
        self.assertTrue(np.all(df["altitude"] == [1000, 2000, 3000]))

    @patch("scipy.io.loadmat")
    def test_missing_field(self, mock_loadmat):
        """Test handling of missing fields in .mat files."""
        mock_flightdata = type("MockFlightData", (object,), {
            "_fieldnames": ["altitude", "missing_field"],
            "altitude": type("MockField", (object,), {"data": np.array([1000, 2000])}),
            "missing_field": None,  # Simulating missing data
        })()
        mock_loadmat.return_value = {"flightdata": mock_flightdata}

        df = extract_data("mock_file.mat")

        self.assertIn("missing_field", df.columns)
        self.assertIsNone(df["missing_field"][0])  # Should be None

    @patch("scipy.io.loadmat")
    def test_empty_flightdata(self, mock_loadmat):
        """Test function behavior when 'flightdata' is missing or empty."""
        mock_loadmat.return_value = {}  # No 'flightdata' key

        with self.assertRaises(KeyError):  # Expecting an error
            extract_data("mock_file.mat")


    
if __name__ == "__main__":
    unittest.main()


