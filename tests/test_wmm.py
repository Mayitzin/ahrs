#!/usr/bin/env python3
import os
import unittest
import numpy as np
import ahrs

class TestWMM(unittest.TestCase):
    """
    Test Magnetic Field estimation with provided values.

    WMM 2015 uses a CSV test file with values split with semicolons, whereas
    the WMM 2020 uses a TXT file with values split with spaces. The position of
    their values is different. The following table shows their differences:

    =====  =================  =================  =================
    Index  CSV File (WM2015)  TXT File (WM2020)  TXT File (WM2025)
    =====  =================  =================  =================
    0      date               date               date
    1      height (km)        height (km)        height (km)
    2      latitude (deg)     latitude (deg)     latitude (deg)
    3      longitude (deg)    longitude (deg)    longitude (deg)
    4      X (nT)             D (deg)            X (nT)
    5      Y (nT)             I (deg)            Y (nT)
    6      Z (nT)             H (nT)             Z (nT)
    7      H (nT)             X (nT)             H (nT)
    8      F (nT)             Y (nT)             F (nT)
    9      I (deg)            Z (nT)             Inclination (deg)
    10     D (deg)            F (nT)             Declination (deg)
    11     GV (deg)           dD/dt (deg/year)   GV (deg)
    12     Xdot (nT/yr)       dI/dt (deg/year)   Xdot (nT/yr)
    13     Ydot (nT/yr)       dH/dt (nT/year)    Ydot (nT/yr)
    14     Zdot (nT/yr)       dX/dt (nT/year)    Zdot (nT/yr)
    15     Hdot (nT/yr)       dY/dt (nT/year)    Hdot (nT/yr)
    16     Fdot (nT/yr)       dZ/dt (nT/year)    Fdot (nT/yr)
    17     dI/dt (deg/year)   dF/dt (nT/year)    Idot (deg/year)
    18     dD/dt (deg/year)   -/-                Ddot (deg/year)
    =====  =================  =================  =================

    """
    def _load_test_values(self, filename: str) -> np.ndarray:
        """
        Load test values from file.

        Parameters
        ----------
        filename : str
            Path to file with test values.

        Returns
        -------
        data : dict
            Dictionary with the test values.
        """
        if not filename.endswith(('.csv', '.txt')):
            raise TypeError("File type is not supported. Try a csv or txt file.")
        keys = ["date", "height", "latitude", "longitude", "X", "Y", "Z", "H",
                "F", "I", "D", "GV", "dX", "dY", "dZ", "dH", "dF", "dI", "dD"]
        if filename.endswith('.csv'):
            data = np.genfromtxt(filename, delimiter=';', skip_header=1)
            if data.shape[1] < 19:
                raise ValueError(f"File '{filename}' has incomplete data.")
        elif filename.endswith('.txt'):
            data = np.genfromtxt(filename, skip_header=1, comments='#')
            if data.shape[1] < 18:
                raise ValueError(f"File '{filename}' has incomplete data.")
            if '2020' in filename:
                keys = ["date", "height", "latitude", "longitude", "D", "I",
                        "H", "X", "Y", "Z", "F", "dD", "dI", "dH", "dX", "dY",
                        "dZ", "dF"]
        return dict(zip(keys, data.T))

    def setUp(self):
        self.wmm = ahrs.utils.WMM()
        self.base_path = os.path.dirname(os.path.abspath(__file__))

    def tearDown(self) -> None:
        del self.wmm

    def test_wmm2015(self):
        test_values = self._load_test_values(os.path.join(self.base_path, "../ahrs/utils/WMM2015/WMM2015_test_values.csv"))
        num_tests = len(test_values['date'])
        for i in range(num_tests):
            self.wmm.magnetic_field(test_values['latitude'][i], test_values['longitude'][i], test_values['height'][i], date=test_values['date'][i])
            self.assertAlmostEqual(test_values['X'][i], self.wmm.X, 1, f"Expected {test_values['X'][i]:.1f}, result {self.wmm.X:.1f}")
            self.assertAlmostEqual(test_values['Y'][i], self.wmm.Y, 1, f"Expected {test_values['Y'][i]:.1f}, result {self.wmm.Y:.1f}")
            self.assertAlmostEqual(test_values['Z'][i], self.wmm.Z, 1, f"Expected {test_values['Z'][i]:.1f}, result {self.wmm.Z:.1f}")
            self.assertAlmostEqual(test_values['I'][i], self.wmm.I, 2, f"Expected {test_values['I'][i]:.2f}, result {self.wmm.I:.2f}")
            self.assertAlmostEqual(test_values['D'][i], self.wmm.D, 2, f"Expected {test_values['D'][i]:.2f}, result {self.wmm.D:.2f}")
            self.assertAlmostEqual(test_values['GV'][i], self.wmm.GV, 2, f"Expected {test_values['GV'][i]:.2f}, result {self.wmm.GV:.2f}")

    def test_wmm2020(self):
        test_values = self._load_test_values(os.path.join(self.base_path, "../ahrs/utils/WMM2020/WMM2020_TEST_VALUES.txt"))
        num_tests = len(test_values['date'])
        for i in range(num_tests):
            self.wmm.magnetic_field(test_values['latitude'][i], test_values['longitude'][i], test_values['height'][i], date=test_values['date'][i])
            self.assertAlmostEqual(test_values['X'][i], self.wmm.X, 1, f"Expected {test_values['X'][i]:.1f}, result {self.wmm.X:.1f}")
            self.assertAlmostEqual(test_values['Y'][i], self.wmm.Y, 1, f"Expected {test_values['Y'][i]:.1f}, result {self.wmm.Y:.1f}")
            self.assertAlmostEqual(test_values['Z'][i], self.wmm.Z, 1, f"Expected {test_values['Z'][i]:.1f}, result {self.wmm.Z:.1f}")
            self.assertAlmostEqual(test_values['I'][i], self.wmm.I, 2, f"Expected {test_values['I'][i]:.2f}, result {self.wmm.I:.2f}")
            self.assertAlmostEqual(test_values['D'][i], self.wmm.D, 2, f"Expected {test_values['D'][i]:.2f}, result {self.wmm.D:.2f}")

    def test_wmm2025(self):
        test_values = self._load_test_values(os.path.join(self.base_path, "../ahrs/utils/WMM2025/WMM2025_TEST_VALUES.txt"))
        num_tests = len(test_values['date'])
        for i in range(num_tests):
            self.wmm.magnetic_field(test_values['latitude'][i], test_values['longitude'][i], test_values['height'][i], date=test_values['date'][i])
            self.assertAlmostEqual(test_values['X'][i], self.wmm.X, 1, f"Expected {test_values['X'][i]:.1f}, result {self.wmm.X:.1f}")
            self.assertAlmostEqual(test_values['Y'][i], self.wmm.Y, 1, f"Expected {test_values['Y'][i]:.1f}, result {self.wmm.Y:.1f}")
            self.assertAlmostEqual(test_values['Z'][i], self.wmm.Z, 1, f"Expected {test_values['Z'][i]:.1f}, result {self.wmm.Z:.1f}")
            self.assertAlmostEqual(test_values['I'][i], self.wmm.I, 2, f"Expected {test_values['I'][i]:.2f}, result {self.wmm.I:.2f}")
            self.assertAlmostEqual(test_values['D'][i], self.wmm.D, 2, f"Expected {test_values['D'][i]:.2f}, result {self.wmm.D:.2f}")

    def test_enu_frame(self):
        # The frame changes the axes of the vector, but not the inclination, declination and intensities
        test_values = self._load_test_values(os.path.join(self.base_path, "../ahrs/utils/WMM2025/WMM2025_TEST_VALUES.txt"))
        wmm = ahrs.utils.WMM(frame='ENU')
        for i in range(len(test_values['date'])):
            for model in (self.wmm, wmm):
                model.magnetic_field(test_values['latitude'][i], test_values['longitude'][i], test_values['height'][i], date=test_values['date'][i])
            self.assertAlmostEqual(self.wmm.GV, wmm.GV, 2)
            self.assertAlmostEqual(test_values['Y'][i], wmm.X, 1)
            self.assertAlmostEqual(test_values['X'][i], wmm.Y, 1)
            self.assertAlmostEqual(-test_values['Z'][i], wmm.Z, 1)
            self.assertAlmostEqual(test_values['H'][i], wmm.H, 1)
            self.assertAlmostEqual(test_values['F'][i], wmm.F, 1)
            self.assertAlmostEqual(test_values['I'][i], wmm.I, 2)
            self.assertAlmostEqual(test_values['D'][i], wmm.D, 2)

    def test_equator_and_prime_meridian_in_constructor(self):
        test_values = self._load_test_values(os.path.join(self.base_path, "../ahrs/utils/WMM2025/WMM2025_TEST_VALUES.txt"))
        on_zero = np.flatnonzero((test_values['latitude'] == 0.0) | (test_values['longitude'] == 0.0))
        self.assertGreater(len(on_zero), 0)
        for i in on_zero:
            wmm = ahrs.utils.WMM(date=test_values['date'][i], latitude=test_values['latitude'][i], longitude=test_values['longitude'][i], height=test_values['height'][i])
            for element in ['X', 'Y', 'Z', 'H', 'F']:
                self.assertIsNotNone(wmm.magnetic_elements[element])
                self.assertAlmostEqual(test_values[element][i], wmm.magnetic_elements[element], 1)

    def test_field_again_without_date(self):
        # Without a date the model keeps its own, and a second call gives the same field
        for latitude, longitude in ((0.0, 0.0), (48.0, 11.0)):
            wmm = ahrs.utils.WMM(date=2025.0, latitude=latitude, longitude=longitude, height=0.0)
            expected = ahrs.utils.WMM(date=2025.0, latitude=10.0, longitude=20.0, height=0.0)
            for _ in range(2):
                wmm.magnetic_field(10.0, 20.0, height=0.0, date=None)
                for element in ['X', 'Y', 'Z']:
                    self.assertAlmostEqual(expected.magnetic_elements[element], wmm.magnetic_elements[element], 6)

if __name__ == '__main__':
    unittest.main()
