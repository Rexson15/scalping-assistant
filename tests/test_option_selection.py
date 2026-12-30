import unittest

from option_selection import is_within_spot_range


class OptionSelectionTests(unittest.TestCase):
    def test_range_includes_both_300_point_boundaries(self):
        self.assertTrue(is_within_spot_range(23700.0, 24000.0))
        self.assertTrue(is_within_spot_range(24300.0, 24000.0))

    def test_range_excludes_strikes_beyond_300_points(self):
        self.assertFalse(is_within_spot_range(23699.0, 24000.0))
        self.assertFalse(is_within_spot_range(24301.0, 24000.0))

    def test_range_excludes_strike_when_spot_is_missing(self):
        self.assertFalse(is_within_spot_range(24000.0, None))


if __name__ == "__main__":
    unittest.main()
