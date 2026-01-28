import unittest
import os
from vle_logic import load_data, build_lookup, get_details_by_csc

class TestVLEApp(unittest.TestCase):
    def setUp(self):
        # Ensure we can find the data file relative to this script or CWD
        self.data = load_data("vle_data.json")
        self.lookup = build_lookup(self.data)

    def test_load_data(self):
        self.assertIsInstance(self.data, dict)
        self.assertIn("Dr gurbinder", self.data)
        self.assertTrue(len(self.data) > 0)

    def test_lookup_valid_csc(self):
        # 154215650019 GAURAV SINGLA under Dr gurbinder
        csc_id = "154215650019"
        expected_smo = "Dr gurbinder"
        expected_vle = "GAURAV SINGLA"

        result = get_details_by_csc(csc_id, self.lookup)
        self.assertIsNotNone(result, f"CSC ID {csc_id} not found in lookup")
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], expected_smo)
        self.assertEqual(result[1], expected_vle)
        self.assertTrue(result[2].startswith("http"))

    def test_lookup_another_csc(self):
        # 257632720016 INDERJEET SINGH under Dr Kawaljeet
        csc_id = "257632720016"
        result = get_details_by_csc(csc_id, self.lookup)
        self.assertEqual(result[0], "Dr Kawaljeet")
        self.assertEqual(result[1], "INDERJEET SINGH")

    def test_harbinder_split(self):
        # 213343140010 DEEPAK ARORA should be found under Dr. Harbinder
        # This tests if the second block of VLEs was correctly parsed.
        csc_id = "213343140010"
        result = get_details_by_csc(csc_id, self.lookup)
        self.assertIsNotNone(result, "Failed to find VLE from second block of Dr. Harbinder")
        self.assertEqual(result[0], "Dr. Harbinder")
        self.assertEqual(result[1], "DEEPAK ARORA")
        self.assertTrue(result[2].startswith("http"))

    def test_lookup_invalid_csc(self):
        result = get_details_by_csc("000000000000", self.lookup)
        self.assertIsNone(result)

if __name__ == "__main__":
    unittest.main()
