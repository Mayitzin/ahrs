#!/usr/bin/env python3
import unittest
import numpy as np
import ahrs

THRESHOLD = 0.5

# Generate random attitudes
SENSOR_DATA = ahrs.Sensors(num_samples=1000, in_degrees=False)
REFERENCE_QUATERNIONS = SENSOR_DATA.quaternions
REFERENCE_ROTATIONS = SENSOR_DATA.rotations

class TestTRIAD(unittest.TestCase):
    def setUp(self) -> None:
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_multiple_values(self):
        triad = ahrs.filters.TRIAD(self.accelerometers, self.magnetometers, v1=SENSOR_DATA.reference_gravitational_vector, v2=SENSOR_DATA.reference_magnetic_vector)
        triad_rotations = np.transpose(triad.A, (0, 2, 1))
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS, triad_rotations)), THRESHOLD)

    def test_wrong_frame(self):
        self.assertRaises(TypeError, ahrs.filters.TRIAD, frame=1.0)
        self.assertRaises(TypeError, ahrs.filters.TRIAD, frame=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.TRIAD, frame='Up')

    def test_wrong_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.TRIAD, w1=1.0)
        self.assertRaises(TypeError, ahrs.filters.TRIAD, w2=1.0)
        self.assertRaises(TypeError, ahrs.filters.TRIAD, w1=1.0, w2=2.0)
        self.assertRaises(TypeError, ahrs.filters.TRIAD, w1="[1., 2., 3.]", w2="[2., 3., 4.]")
        self.assertRaises(TypeError, ahrs.filters.TRIAD, w1=True)
        self.assertRaises(TypeError, ahrs.filters.TRIAD, w2=True)
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[1.0, 2.0], w2=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=np.copy(1.0), w2=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[2.0, 3.0, 4.0], w2=np.copy(1.0))
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=np.zeros(3), w2=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[2.0, 3.0, 4.0], w2=np.zeros(3))
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[1., 2., 3.], w2=[2., 3., 4.], v1=[1.0, 2.0], v2=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[1., 2., 3.], w2=[2., 3., 4.], v1=np.copy(1.0), v2=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[1., 2., 3.], w2=[2., 3., 4.], v1=[2.0, 3.0, 4.0], v2=np.copy(1.0))
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[1., 2., 3.], w2=[2., 3., 4.], v1=np.zeros(3), v2=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.TRIAD, w1=[1., 2., 3.], w2=[2., 3., 4.], v1=[2.0, 3.0, 4.0], v2=np.zeros(3))

class TestSAAM(unittest.TestCase):
    def setUp(self) -> None:
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_single_values(self):
        saam_quaternion = ahrs.Quaternion(ahrs.filters.SAAM(self.accelerometers[0], self.magnetometers[0]).Q)
        self.assertLess(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS[0], saam_quaternion.conjugate), THRESHOLD)

    def test_single_values_as_rotation(self):
        saam_rotation = ahrs.filters.SAAM(self.accelerometers[0], self.magnetometers[0], representation='rotmat').A
        self.assertLess(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS[0], saam_rotation.T), THRESHOLD)

    def test_multiple_values(self):
        saam_quaternions = ahrs.QuaternionArray(ahrs.filters.SAAM(self.accelerometers, self.magnetometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, saam_quaternions.conjugate())), THRESHOLD)

    def test_multiple_values_as_rotations(self):
        saam_rotations = ahrs.filters.SAAM(self.accelerometers, self.magnetometers, representation='rotmat').A
        saam_rotations = np.transpose(saam_rotations, (0, 2, 1))
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS, saam_rotations)), THRESHOLD)

    def test_wrong_input_vectors_in_method_estimate(self):
        saam = ahrs.filters.SAAM()
        self.assertIsNone(saam.estimate(acc=self.accelerometers[0], mag=[0., 0., 0.]))
        self.assertIsNone(saam.estimate(acc=[0., 0., 0.], mag=self.magnetometers[0]))
        self.assertIsNone(saam.estimate(acc=[0., 0., 0.], mag=[0., 0., 0.]))

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.SAAM, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.SAAM, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_representation(self):
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=self.accelerometers, mag=self.magnetometers, representation=1.0)
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=self.accelerometers, mag=self.magnetometers, representation=['quaternion'])
        self.assertRaises(TypeError, ahrs.filters.SAAM, acc=self.accelerometers, mag=self.magnetometers, representation=None)
        self.assertRaises(ValueError, ahrs.filters.SAAM, acc=self.accelerometers, mag=self.magnetometers, representation='axisangle')
        self.assertRaises(ValueError, ahrs.filters.SAAM, acc=self.accelerometers, mag=self.magnetometers, representation='rpy')
        self.assertRaises(ValueError, ahrs.filters.SAAM, acc=self.accelerometers, mag=self.magnetometers, representation='DCM')
        self.assertRaises(AttributeError, getattr, ahrs.filters.SAAM(self.accelerometers, self.magnetometers, representation='quaternion'), 'A')

class TestFAMC(unittest.TestCase):
    def setUp(self) -> None:
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_single_values(self):
        quaternion_famc = ahrs.Quaternion(ahrs.filters.FAMC(self.accelerometers[0], self.magnetometers[0]).Q)
        self.assertLess(ahrs.utils.metrics.qad(quaternion_famc, REFERENCE_QUATERNIONS[0]), THRESHOLD)

    def test_multiple_values(self):
        quaternions_famc = ahrs.QuaternionArray(ahrs.filters.FAMC(self.accelerometers, self.magnetometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(quaternions_famc, REFERENCE_QUATERNIONS)), THRESHOLD)

    def test_wrong_input_vectors_in_method_estimate(self):
        famc = ahrs.filters.FAMC()
        self.assertIsNone(famc.estimate(acc=self.accelerometers[0], mag=[0., 0., 0.]))
        self.assertIsNone(famc.estimate(acc=[0., 0., 0.], mag=self.magnetometers[0]))
        self.assertIsNone(famc.estimate(acc=[0., 0., 0.], mag=[0., 0., 0.]))

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.FAMC, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.FAMC, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FAMC, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_attribute_access(self):
        self.assertRaises(AttributeError, getattr, ahrs.filters.FAMC(self.accelerometers[0], self.magnetometers[0]), 'A')

class TestFLAE(unittest.TestCase):
    def setUp(self) -> None:
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_multiple_values(self):
        orientation = ahrs.filters.FLAE(self.accelerometers, self.magnetometers)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(orientation.Q, REFERENCE_QUATERNIONS)), THRESHOLD)

    def test_multiple_values_method_eig(self):
        orientation = ahrs.filters.FLAE(self.accelerometers, self.magnetometers, method='eig')
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(orientation.Q, REFERENCE_QUATERNIONS)), THRESHOLD)

    def test_multiple_values_method_newton(self):
        orientation = ahrs.filters.FLAE(self.accelerometers, self.magnetometers, method='newton')
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(orientation.Q, REFERENCE_QUATERNIONS)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.FLAE, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.FLAE, acc=[1.0, 2.0, 3.0], mag=[2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.FLAE, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.FLAE, acc=[1.0, 2.0, 3.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FLAE, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])
        self.assertRaises(ValueError, ahrs.filters.FLAE, acc=[0.0, 0.0, 0.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.FLAE, acc=[1.0, 2.0, 3.0], mag=[0.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.FLAE, acc=[0.0, 0.0, 0.0], mag=[0.0, 0.0, 0.0])

    def test_wrong_input_vectors_in_method_estimate(self):
        flae = ahrs.filters.FLAE()
        self.assertRaises(TypeError, flae.estimate, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, flae.estimate, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, flae.estimate, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, flae.estimate, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, flae.estimate, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, flae.estimate, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, flae.estimate, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, flae.estimate, acc=[1.0, 2.0, 3.0], mag=[2.0, 3.0])
        self.assertRaises(ValueError, flae.estimate, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, flae.estimate, acc=[1.0, 2.0, 3.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(TypeError, flae.estimate, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, flae.estimate, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, flae.estimate, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, flae.estimate, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])
        self.assertRaises(ValueError, flae.estimate, acc=[0.0, 0.0, 0.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, flae.estimate, acc=[1.0, 2.0, 3.0], mag=[0.0, 0.0, 0.0])
        self.assertRaises(ValueError, flae.estimate, acc=[0.0, 0.0, 0.0], mag=[0.0, 0.0, 0.0])

    def test_wrong_method(self):
        self.assertRaises(TypeError, ahrs.filters.FLAE, self.accelerometers, self.magnetometers, method=1)
        self.assertRaises(TypeError, ahrs.filters.FLAE, self.accelerometers, self.magnetometers, method=3.14159)
        self.assertRaises(TypeError, ahrs.filters.FLAE, self.accelerometers, self.magnetometers, method=False)
        self.assertRaises(TypeError, ahrs.filters.FLAE, self.accelerometers, self.magnetometers, method=None)
        self.assertRaises(TypeError, ahrs.filters.FLAE, self.accelerometers, self.magnetometers, method=['symbolic'])
        self.assertRaises(TypeError, ahrs.filters.FLAE, self.accelerometers, self.magnetometers, method=('symbolic',))
        self.assertRaises(ValueError, ahrs.filters.FLAE, self.accelerometers, self.magnetometers, method='some_method')

class TestQUEST(unittest.TestCase):
    def setUp(self) -> None:
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_multiple_values(self):
        quest = ahrs.filters.QUEST(self.accelerometers, self.magnetometers)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, quest.Q)), THRESHOLD)

    def test_different_magnetic_references(self):
        sq22 = np.sqrt(2)/2
        quest = ahrs.filters.QUEST(None, None, magnetic_dip=-45)
        np.testing.assert_almost_equal(quest.m_q, np.array([sq22, 0, -sq22]))
        quest = ahrs.filters.QUEST(None, None, magnetic_dip=-45.0)
        np.testing.assert_almost_equal(quest.m_q, np.array([sq22, 0, -sq22]))
        quest = ahrs.filters.QUEST(None, None, magnetic_dip=[1, 0, -1])
        np.testing.assert_almost_equal(quest.m_q, np.array([sq22, 0, -sq22]))
        quest = ahrs.filters.QUEST(None, None, magnetic_dip=None)
        wmm = ahrs.utils.WMM(latitude=ahrs.MUNICH_LATITUDE, longitude=ahrs.MUNICH_LONGITUDE, height=ahrs.MUNICH_HEIGHT)
        np.testing.assert_almost_equal(quest.m_q, np.array([wmm.X, wmm.Y, wmm.Z])/np.linalg.norm([wmm.X, wmm.Y, wmm.Z]))

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.QUEST, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.QUEST, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.QUEST, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_magnetic_dip(self):
        self.assertRaises(TypeError, ahrs.filters.QUEST, self.accelerometers, self.magnetometers, magnetic_dip='34.5')
        self.assertRaises(TypeError, ahrs.filters.QUEST, self.accelerometers, self.magnetometers, magnetic_dip=False)
        self.assertRaises(TypeError, ahrs.filters.QUEST, self.accelerometers, self.magnetometers, magnetic_dip=['34.5'])
        self.assertRaises(TypeError, ahrs.filters.QUEST, self.accelerometers, self.magnetometers, magnetic_dip=('34.5',))
        self.assertRaises(TypeError, ahrs.filters.QUEST, self.accelerometers, self.magnetometers, magnetic_dip=[None, None, None])
        self.assertRaises(ValueError, ahrs.filters.QUEST, self.accelerometers, self.magnetometers, magnetic_dip=[34.5])

class TestDavenport(unittest.TestCase):
    def setUp(self) -> None:
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_single_values(self):
        orientation = ahrs.filters.Davenport(self.accelerometers[0], self.magnetometers[0])
        self.assertLess(ahrs.utils.metrics.qad(orientation.Q, REFERENCE_QUATERNIONS[0]), THRESHOLD)

    def test_multiple_values(self):
        orientation = ahrs.filters.Davenport(self.accelerometers, self.magnetometers)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(orientation.Q, REFERENCE_QUATERNIONS)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Davenport, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.Davenport, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Davenport, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

class TestAQUA(unittest.TestCase):
    def setUp(self) -> None:
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_acc(self):
        my_sensors = ahrs.Sensors(num_samples=1000, yaw=0.0, span=(0, np.pi/2))
        aqua_quaternions = ahrs.QuaternionArray(ahrs.filters.AQUA(acc=my_sensors.accelerometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(my_sensors.quaternions, aqua_quaternions.conjugate())), THRESHOLD)

    def test_gyr_acc(self):
        aqua = ahrs.filters.AQUA(gyr=self.gyroscopes, acc=self.accelerometers)
        aqua_quaternions = ahrs.QuaternionArray(aqua.Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, aqua_quaternions.conjugate())), THRESHOLD)

    def test_gyr_acc_mag(self):
        aqua = ahrs.filters.AQUA(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers)
        aqua_quaternions = ahrs.QuaternionArray(aqua.Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, aqua_quaternions.conjugate())), THRESHOLD)

    def test_acc_mag(self):
        aqua = ahrs.filters.AQUA(acc=self.accelerometers, mag=self.magnetometers)
        aqua_quaternions = ahrs.QuaternionArray(aqua.Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, aqua_quaternions.conjugate())), THRESHOLD)

    def test_single_sample(self):
        aqua = ahrs.filters.AQUA(acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertLess(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS[0], ahrs.Quaternion(aqua.Q).conjugate), THRESHOLD)
        aqua = ahrs.filters.AQUA(gyr=self.gyroscopes[0], acc=self.accelerometers[0])
        self.assertLess(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS[0], ahrs.Quaternion(aqua.Q).conjugate), THRESHOLD)
        aqua = ahrs.filters.AQUA(gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertLess(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS[0], ahrs.Quaternion(aqua.Q).conjugate), THRESHOLD)

    def test_method_estimate(self):
        aqua = ahrs.filters.AQUA()
        quaternion = ahrs.Quaternion(aqua.estimate(acc=self.accelerometers[0], mag=self.magnetometers[0]))
        self.assertLess(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS[0], quaternion.conjugate), THRESHOLD)

    def test_slerp_I(self):
        # Interpolation between given quaternions and identity quaternion.
        # See https://ahrs.readthedocs.io/en/latest/filters/aqua.html#ahrs.filters.aqua.slerp_I
        slerp_threshold = 0.9
        # SLERP at one third of arc length between quaternions
        alpha = 1/3
        # Interpolate between [1, 0, 0, 0] and [0, 0, 0, 1]
        interpolated_quaternion = ahrs.filters.aqua.slerp_I(np.array([0., 0., 0., 1]), alpha, slerp_threshold)
        expected_quaternion = np.array([np.cos(np.pi/6), 0., 0., 0.5])
        np.testing.assert_almost_equal(interpolated_quaternion, expected_quaternion)
        # Interpolate between [1, 0, 0, 0] and [0, 0, -1, 0]
        interpolated_quaternion = ahrs.filters.aqua.slerp_I(np.array([0., 0., -1., 0.]), alpha, slerp_threshold)
        expected_quaternion = np.array([np.cos(np.pi/6), 0., -0.5, 0.])
        np.testing.assert_almost_equal(interpolated_quaternion, expected_quaternion)
        # SLERP at half of arc length between quaternions
        alpha = 1/2
        sq22 = np.sqrt(2)/2     # ~ 0.7071
        # SLERP between [1, 0, 0, 0] and [0, 0, 0, 1]
        interpolated_quaternion = ahrs.filters.aqua.slerp_I(np.array([0., 0., 0., 1]), alpha, slerp_threshold)
        expected_quaternion = np.array([sq22, 0., 0., sq22])
        np.testing.assert_almost_equal(interpolated_quaternion, expected_quaternion)
        # SLERP between [1, 0, 0, 0] and [0, 0, -1, 0]
        interpolated_quaternion = ahrs.filters.aqua.slerp_I(np.array([0., 0., -1., 0.]), alpha, slerp_threshold)
        expected_quaternion = np.array([sq22, 0., -sq22, 0.])
        np.testing.assert_almost_equal(interpolated_quaternion, expected_quaternion)
        # LERP (qw > 0.5) between [1, 0, 0, 0] and [0.7071, 0, 0, 0.7071]
        slerp_threshold = 0.5
        input_quaternion = np.array([sq22, 0., 0., sq22])   # Normalized [1, 0, 0, 1]
        interpolated_quaternion = ahrs.filters.aqua.slerp_I(input_quaternion, alpha, slerp_threshold)
        expected_quaternion = np.array([(1+sq22)/2, 0., 0., sq22/2])
        expected_quaternion /= np.linalg.norm(expected_quaternion)
        np.testing.assert_almost_equal(interpolated_quaternion, expected_quaternion)

    def test_adaptive_gain(self):
        acc = np.copy(SENSOR_DATA.reference_gravitational_vector)
        self.assertEqual(ahrs.filters.aqua.adaptive_gain(acc), 0.1)
        acc = np.copy(SENSOR_DATA.reference_gravitational_vector) + [1., 1., 1.]
        self.assertLess(ahrs.filters.aqua.adaptive_gain(acc), 0.1)
        self.assertGreater(ahrs.filters.aqua.adaptive_gain(acc), 0.0)
        acc = np.copy(SENSOR_DATA.reference_gravitational_vector) + [2., 2., 2.]
        self.assertEqual(ahrs.filters.aqua.adaptive_gain(acc), 0.0)
        acc = np.copy(SENSOR_DATA.reference_gravitational_vector)
        new_alpha_bar = 1.0
        self.assertEqual(ahrs.filters.aqua.adaptive_gain(acc, alpha_bar=new_alpha_bar), 1.0)
        acc = np.copy(SENSOR_DATA.reference_gravitational_vector) + [2., 2., 2.]
        self.assertEqual(ahrs.filters.aqua.adaptive_gain(acc, alpha_bar=new_alpha_bar), 0.0)

    def test_wrong_value_for_adaptive_gain(self):
        self.assertRaises(ValueError, ahrs.filters.aqua.adaptive_gain, SENSOR_DATA.reference_gravitational_vector, t1=1.0, t2=0.5)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc='self.accelerometers', mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag='self.magnetometers')
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=[[1., 2., 3.]], mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=[[1., 2., 3.]])

    def test_wrong_input_vectors_in_method_estimate(self):
        aqua = ahrs.filters.AQUA()
        self.assertRaises(TypeError, aqua.estimate, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, aqua.estimate, acc=self.accelerometers[0], mag=2.0)
        self.assertRaises(TypeError, aqua.estimate, acc=1.0, mag=self.magnetometers[0])
        self.assertRaises(TypeError, aqua.estimate, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, aqua.estimate, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, aqua.estimate, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(TypeError, aqua.estimate, acc='self.accelerometers', mag=self.magnetometers)
        self.assertRaises(TypeError, aqua.estimate, acc=self.accelerometers[0], mag='self.magnetometers')
        self.assertRaises(ValueError, aqua.estimate, acc=self.accelerometers, mag=self.magnetometers[0])
        self.assertRaises(ValueError, aqua.estimate, acc=[0., 0., 0.], mag=self.magnetometers[0])
        self.assertRaises(ValueError, aqua.estimate, acc=self.accelerometers[0], mag=self.magnetometers)
        self.assertRaises(ValueError, aqua.estimate, acc=self.accelerometers[0], mag=[0., 0., 0.])
        self.assertRaises(ValueError, aqua.estimate, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, aqua.estimate, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, aqua.estimate, acc=[[1., 2., 3.]], mag=self.magnetometers[0])
        self.assertRaises(ValueError, aqua.estimate, acc=self.accelerometers[0], mag=[[1., 2., 3.]])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frequency=-100.0)

    def test_wrong_input_frame(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frame=[100.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frame=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frame=True)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, frame='NWU')

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, Dt=-0.01)

    def test_wrong_input_alpha(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, alpha="1.0")
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, alpha=[1.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, alpha=(1.0,))
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, alpha=True)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, alpha=0.0)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, alpha=-1.0)

    def test_wrong_input_beta(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, beta="1.0")
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, beta=[1.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, beta=(1.0,))
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, beta=True)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, beta=0.0)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, beta=-1.0)

    def test_wrong_input_threshold(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, threshold="1.0")
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, threshold=[1.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, threshold=(1.0,))
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, threshold=True)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, threshold=0.0)
        self.assertRaises(ValueError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, threshold=-1.0)

    def test_wrong_input_adaptive(self):
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, adaptive=1.0)
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, adaptive="1.0")
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, adaptive=[1.0])
        self.assertRaises(TypeError, ahrs.filters.AQUA, acc=self.accelerometers, mag=self.magnetometers, adaptive=(1.0,))

class TestFQA(unittest.TestCase):
    def setUp(self) -> None:
        self.accelerometers = -np.copy(SENSOR_DATA.accelerometers)  # FQA's reference frame is NWU: g = [0, 0, -1]
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_acc_mag(self):
        fqa = ahrs.filters.FQA(acc=self.accelerometers, mag=self.magnetometers)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, fqa.Q)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.FQA, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=[1.0, 2.0, 3.0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=self.accelerometers, mag=self.magnetometers, mag_ref=1.0)
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=self.accelerometers, mag=self.magnetometers, mag_ref="1.0")
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=self.accelerometers, mag=self.magnetometers, mag_ref=['1.0', '2.0', '3.0'])
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=self.accelerometers, mag=self.magnetometers, mag_ref=('1.0', '2.0', '3.0'))
        self.assertRaises(ValueError, ahrs.filters.FQA, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.FQA, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.FQA, acc=self.accelerometers, mag=self.magnetometers, mag_ref=[1.0])
        self.assertRaises(ValueError, ahrs.filters.FQA, acc=self.accelerometers, mag=self.magnetometers, mag_ref=(1.0,))
        self.assertRaises(ValueError, ahrs.filters.FQA, acc=self.accelerometers, mag=self.magnetometers, mag_ref=np.zeros(3))

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.FQA, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

class TestMadgwick(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_imu(self):
        madgwick_quaternions = ahrs.QuaternionArray(ahrs.filters.Madgwick(gyr=self.gyroscopes, acc=self.accelerometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, madgwick_quaternions)), THRESHOLD)

    def test_marg(self):
        madgwick_quaternions = ahrs.QuaternionArray(ahrs.filters.Madgwick(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        madgwick_quaternions.rotate_by(madgwick_quaternions[0]*np.array([1.0, -1.0, -1.0, -1.0]), inplace=True)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, madgwick_quaternions)), THRESHOLD)

    def test_zeroed_magnetometer(self):
        # It returns estimation with Gyro and Acc only
        madgwick_quaternions_imu = ahrs.QuaternionArray(ahrs.filters.Madgwick(gyr=self.gyroscopes, acc=self.accelerometers).Q)
        zeroed_magnetometers = np.zeros_like(self.magnetometers)
        zeroed_magnetometers[0] = self.magnetometers[0]     # Initial mag value used for initial quaternion estimation
        madgwick_quaternions_marg = ahrs.QuaternionArray(ahrs.filters.Madgwick(gyr=self.gyroscopes, acc=self.accelerometers, mag=zeroed_magnetometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(madgwick_quaternions_imu, madgwick_quaternions_marg)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=1.0, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr="self.gyroscopes", acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=True, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc="self.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=True)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes[:2], acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0], mag=[2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes[:10], acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers[:10], mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers[:10])

    def test_wrong_input_in_updateIMU(self):
        madgwick = ahrs.filters.Madgwick()
        np.testing.assert_almost_equal(madgwick.updateIMU(q=[1., 0., 0., 0.], gyr=[0., 0., 0.], acc=self.accelerometers[0]), [1., 0., 0., 0.])
        self.assertRaises(TypeError, madgwick.updateIMU, q=None, gyr=self.gyroscopes[0], acc=self.accelerometers[0])
        self.assertRaises(TypeError, madgwick.updateIMU, q=[1., 0., 0., 0.], gyr=None, acc=self.accelerometers[0])
        self.assertRaises(TypeError, madgwick.updateIMU, q=[1., 0., 0., 0.], gyr=self.gyroscopes[0], acc=None)

    def test_wrong_input_in_updateMARG(self):
        madgwick = ahrs.filters.Madgwick()
        np.testing.assert_almost_equal(madgwick.updateMARG(q=[1., 0., 0., 0.], gyr=[0., 0., 0.], acc=self.accelerometers[0], mag=self.magnetometers[0]), [1., 0., 0., 0.])
        self.assertRaises(TypeError, madgwick.updateMARG, q=None, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, madgwick.updateMARG, q=[1., 0., 0., 0.], gyr=None, acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, madgwick.updateMARG, q=[1., 0., 0., 0.], gyr=self.gyroscopes[0], acc=None, mag=self.magnetometers[0])
        self.assertRaises(TypeError, madgwick.updateMARG, q=[1., 0., 0., 0.], gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=None)

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=['1.0', 2.0, 3.0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=['1.0', '2.0', '3.0'], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes[0], acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes[0], acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=-100.0)

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=-0.01)

    def test_wrong_input_gain(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain="0.1")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain=True)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain="0.1")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=True)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain=-0.1)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=-0.1)

    def test_wrong_input_gain_imu(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_imu="0.1")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_imu=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_imu=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_imu=True)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_imu="0.1")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_imu=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_imu=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_imu=True)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_imu=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_imu=-0.1)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_imu=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_imu=-0.1)

    def test_wrong_input_gain_marg(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_marg="0.1")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_marg=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_marg=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_marg=True)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_marg="0.1")
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_marg=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_marg=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_marg=True)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_marg=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, gain_marg=-0.1)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_marg=0.0)
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain_marg=-0.1)

    def test_wrong_initial_quaternion(self):
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1.0)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=True)
        self.assertRaises(TypeError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0])
        self.assertRaises(ValueError, ahrs.filters.Madgwick, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=np.zeros(4))

class TestMahony(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_imu(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.Mahony(gyr=self.gyroscopes, acc=self.accelerometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_marg(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.Mahony(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        orientation.rotate_by(orientation[0]*np.array([1.0, -1.0, -1.0, -1.0]), inplace=True)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=1.0, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr="self.gyroscopes", acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=True, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc="self.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=True)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes[:2], acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=['1.0', 2.0, 3.0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=['1.0', '2.0', '3.0'], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes[0], acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes[0], acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=-100.0)

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=-0.01)

    def test_wrong_input_kP(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_P="0.01")
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_P=[0.01])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_P=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_P=True)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_P=0.0)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_P=-0.01)

    def test_wrong_input_kI(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_I="0.01")
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_I=[0.01])
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_I=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_I=True)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_I=0.0)
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, k_I=-0.01)

    def test_wrong_initial_quaternion(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1.0)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=True)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0])
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=np.zeros(4))

    def test_wrong_initial_bias(self):
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, b0=1)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, b0=1.0)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, b0=True)
        self.assertRaises(TypeError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, b0="[0.0, 0.0, 0.0]")
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, b0=[0.0])
        self.assertRaises(ValueError, ahrs.filters.Mahony, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, b0=np.zeros(4))

class TestFourati(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_estimation(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.Fourati(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        orientation.rotate_by(orientation[0]*np.array([1.0, -1.0, -1.0, -1.0]), inplace=True)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=1.0, acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr="self.gyroscopes", acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=True, acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes[:2], acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=['1.0', 2.0, 3.0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=['1.0', '2.0', '3.0'], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes[0], acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes[0], acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=-100.0)

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=-0.01)

    def test_wrong_input_gain(self):
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, gain="0.1")
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, gain=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, gain=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, gain=True)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain="0.1")
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=[0.1])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=(0.1,))
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=True)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, gain=0.0)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, gain=-0.1)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=0.0)
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, gain=-0.1)

    def test_wrong_magnetic_dip(self):
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_dip='34.5')
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_dip=False)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_dip=['34.5'])
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_dip=('34.5',))

    def test_wrong_initial_quaternion(self):
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1.0)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=True)
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(TypeError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=['1.0', '0.0', '0.0', '0.0'])
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0])
        self.assertRaises(ValueError, ahrs.filters.Fourati, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=np.zeros(4))

class TestEKF(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_gyr_acc(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.EKF(gyr=self.gyroscopes, acc=self.accelerometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_gyr_acc_mag(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.EKF(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=1.0, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr="self.gyroscopes", acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=True, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc="self.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=True)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes[:2], acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=np.zeros(3), mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=np.zeros(3))

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=['1.0', 2.0, 3.0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=['1.0', '2.0', '3.0'], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes[0], acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes[0], acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=-100.0)

    def test_wrong_input_frame(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=1)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=1.0)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=True)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=['NED'])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=('NED',))
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame='NWU')

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=-0.01)

    def test_wrong_initial_quaternion(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1.0)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=True)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=np.zeros(4))

    def test_wrong_magnetic_reference(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref='34.5')
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=False)
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=['34.5'])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=('34.5',))
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[1.0, 2.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[[1.0], [2.0], [3.0]])

    def test_wrong_initial_state_covariance_matrix(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, P=1)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, P=1.0)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, P=True)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, P="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, P=[1.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, P=[1.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, P=np.eye(5, 4))

    def test_wrong_spectral_noises_array(self):
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, noises=1)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, noises=1.0)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, noises=True)
        self.assertRaises(TypeError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, noises="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, noises=[1.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, noises=[1.0, 2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.EKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, noises=np.eye(5, 4))

class TestUKF(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_gyr_acc(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.UKF(gyr=self.gyroscopes, acc=self.accelerometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_gyr_acc_mag(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.UKF(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=1.0, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr="self.gyroscopes", acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=True, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc="self.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=True)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.UKF, gyr=self.gyroscopes[:2], acc=self.accelerometers, mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=np.zeros(3), mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.UKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=np.zeros(3))

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=['1.0', 2.0, 3.0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=['1.0', '2.0', '3.0'], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes[0], acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes[0], acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.UKF, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

class TestTilt(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_acc_mag(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.Tilt(acc=self.accelerometers, mag=self.magnetometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_acc_mag_return_rotmat(self):
        tilt = ahrs.filters.Tilt(acc=SENSOR_DATA.accelerometers, mag=SENSOR_DATA.magnetometers, representation='rotmat')
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS, tilt.Q)), THRESHOLD)

    def test_acc_only(self):
        sensors = ahrs.Sensors(num_samples=1000, in_degrees=False, yaw=0.0, span=(-np.pi/2, np.pi/2))
        tilt = ahrs.filters.Tilt(acc=sensors.accelerometers)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(sensors.quaternions, tilt.Q)), THRESHOLD)

    def test_acc_only_return_angles(self):
        sensors = ahrs.Sensors(num_samples=1000, in_degrees=False, yaw=0.0, span=(-np.pi/2, np.pi/2))
        tilt = ahrs.filters.Tilt(acc=sensors.accelerometers, representation='angles')
        self.assertLess(np.nanmean(ahrs.utils.metrics.rmse(sensors.angular_positions, tilt.Q)), THRESHOLD)
        self.assertLess(np.nanmean(ahrs.utils.metrics.rmse(sensors.angular_positions, tilt.angles)), THRESHOLD)

    def test_acc_only_return_rotmat(self):
        sensors = ahrs.Sensors(num_samples=1000, in_degrees=False, yaw=0.0, span=(-np.pi/2, np.pi/2))
        tilt = ahrs.filters.Tilt(acc=sensors.accelerometers, representation='rotmat')
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(sensors.rotations, tilt.Q)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc="self.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=True)
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Tilt, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.Tilt, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.Tilt, acc=np.zeros(3), mag=self.magnetometers[0])
        self.assertRaises(ValueError, ahrs.filters.Tilt, acc=self.accelerometers[0], mag=np.zeros(3))

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_zero_magnetic_field(self):
        self.assertRaises(ValueError, ahrs.filters.Tilt, acc=self.accelerometers[0], mag=np.zeros(3))
        tilt = ahrs.filters.Tilt()
        self.assertRaises(ValueError, tilt.estimate, acc=self.accelerometers[0], mag=np.zeros(3))

    def test_method_estimate(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.Tilt(acc=self.accelerometers, mag=self.magnetometers).Q)
        orientation_as_angles = ahrs.filters.Tilt(acc=self.accelerometers, mag=self.magnetometers, representation='angles').Q
        orientation_as_rotmat = ahrs.filters.Tilt(acc=self.accelerometers, mag=self.magnetometers, representation='rotmat').Q
        tilt = ahrs.filters.Tilt()
        first_estimation_quaternion = tilt.estimate(acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(orientation[0], first_estimation_quaternion)), THRESHOLD)
        first_estimation_angles = tilt.estimate(acc=self.accelerometers[0], mag=self.magnetometers[0], representation='angles')
        self.assertLess(np.nanmean(ahrs.utils.metrics.rmse(orientation_as_angles[0], first_estimation_angles)), THRESHOLD)
        first_estimation_rotmat = tilt.estimate(acc=self.accelerometers[0], mag=self.magnetometers[0], representation='rotmat')
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(orientation_as_rotmat[0], first_estimation_rotmat)), THRESHOLD)

    def test_wrong_representation(self):
        self.assertRaises(TypeError, ahrs.filters.Tilt, representation=1)
        self.assertRaises(TypeError, ahrs.filters.Tilt, acc=self.accelerometers, mag=self.magnetometers, representation=1)
        self.assertRaises(ValueError, ahrs.filters.Tilt, representation="some_representation")
        self.assertRaises(ValueError, ahrs.filters.Tilt, acc=self.accelerometers, mag=self.magnetometers, representation="some_representation")

class TestComplementary(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.sensors_no_yaw = ahrs.Sensors(num_samples=1000, in_degrees=False, yaw=0.0, span=(-np.pi/2, np.pi/2))
        self.sensors = ahrs.Sensors(num_samples=1000, in_degrees=False, span=(-np.pi/2, np.pi/2))

    def test_imu(self):
        orientation = ahrs.filters.Complementary(gyr=self.sensors_no_yaw.gyroscopes, acc=self.sensors_no_yaw.accelerometers)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(self.sensors_no_yaw.quaternions, orientation.Q)), THRESHOLD)

    def test_marg(self):
        orientation = ahrs.filters.Complementary(gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(self.sensors.quaternions, orientation.Q)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=1.0, acc=self.sensors.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr="self.sensors.gyroscopes", acc=self.sensors.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=True, acc=self.sensors.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc="self.sensors.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=True)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=1.0, mag=self.sensors.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc="self.sensors.accelerometers", mag="self.sensors.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=self.sensors.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[:2], acc=self.sensors.accelerometers, mag=self.sensors.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=np.zeros(3), mag=self.sensors.magnetometers[0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=self.sensors.accelerometers[0], mag=np.zeros(3))

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=['1.0', 2.0, 3.0], acc=self.sensors.accelerometers[0], mag=self.sensors.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=['1.0', '2.0', '3.0'], acc=self.sensors.accelerometers[0], mag=self.sensors.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=self.sensors.accelerometers[0], mag=self.sensors.magnetometers[0], q0=['1.0', '0.0', '0.0', '0.0'])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes[0], acc=self.sensors.accelerometers[0], mag=self.sensors.magnetometers[0], q0=['1.0', 0.0, 0.0, 0.0])

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, frequency=-100.0)

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, Dt=-0.01)

    def test_wrong_input_gain(self):
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, gain="0.01")
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, gain=[0.01])
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, gain=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, gain=True)
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, gain=-0.01)
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, gain=1.01)

    def test_wrong_initial_quaternion(self):
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=1)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=1.0)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=True)
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(TypeError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=['1.0', '0.0', '0.0', '0.0'])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=[1.0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=[1.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=[1.0, 2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=np.zeros(4))
        self.assertRaises(ValueError, ahrs.filters.Complementary, gyr=self.sensors.gyroscopes, acc=self.sensors.accelerometers, mag=self.sensors.magnetometers, q0=np.identity(4))

class TestOLEQ(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_estimation(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.OLEQ(acc=self.accelerometers, mag=self.magnetometers).Q)
        orientation.rotate_by(orientation[0]*np.array([1.0, -1.0, -1.0, -1.0]), inplace=True)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_setting_reference_frames(self):
        oleq = ahrs.filters.OLEQ(magnetic_ref=[0.0, 0.0, 1.0])
        np.testing.assert_array_equal(oleq.m_ref, [0.0, 0.0, 1.0])
        oleq = ahrs.filters.OLEQ(magnetic_ref=np.array([0.0, 0.0, 1.0]))
        np.testing.assert_array_equal(oleq.m_ref, [0.0, 0.0, 1.0])
        oleq = ahrs.filters.OLEQ(magnetic_ref=[0.0, 0.0, 1.0], frame='ENU')
        np.testing.assert_array_equal(oleq.m_ref, [0.0, 0.0, 1.0])
        oleq = ahrs.filters.OLEQ(magnetic_ref=[0.0, 0.0, 1.0], frame='NED')
        np.testing.assert_array_equal(oleq.m_ref, [0.0, 0.0, 1.0])
        sq2 = np.sqrt(2)/2
        oleq = ahrs.filters.OLEQ(magnetic_ref=-45.0)
        np.testing.assert_almost_equal(oleq.m_ref, [-sq2, 0.0, sq2])
        oleq = ahrs.filters.OLEQ(magnetic_ref=-45.0, frame='ENU')
        np.testing.assert_almost_equal(oleq.m_ref, [0.0, sq2, sq2])

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc="self.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=True)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(TypeError, ahrs.filters.OLEQ, weights='1.0')
        self.assertRaises(TypeError, ahrs.filters.OLEQ, weights=['1.0', '1.0'])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=np.zeros(3), mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=np.zeros(3))

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])

    def test_wrong_magnetic_reference(self):
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref='34.5')
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=False)
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=['34.5'])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=('34.5',))
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[1.0, 2.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[0.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[[1.0], [2.0], [3.0]])

    def test_wrong_input_frame(self):
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, frame=1)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, frame=1.0)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, frame=True)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, frame=['NED'])
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, frame=('NED',))
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, frame='NWU')

    def test_wrong_weights(self):
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=1)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=1.0)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=True)
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights="[1.0, 1.0]")
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=['1.0', '1.0'])
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=['1.0', 1.0])
        self.assertRaises(TypeError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=[1.0, '1.0'])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=[[1.0], [1.0]])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=[[1.0, 1.0]])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=[1.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=[0.5, -0.5])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=[0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.OLEQ, acc=self.accelerometers, mag=self.magnetometers, weights=np.zeros(4))

    def test_method_estimate(self):
        oleq = ahrs.filters.OLEQ()
        self.assertIsNone(oleq.estimate(acc=self.accelerometers[0], mag=[0., 0., 0.]))
        self.assertIsNone(oleq.estimate(acc=[0., 0., 0.], mag=self.magnetometers[0]))

class TestROLEQ(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_estimation(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.ROLEQ(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        orientation.rotate_by(orientation[0]*np.array([1.0, -1.0, -1.0, -1.0]), inplace=True)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc="self.accelerometers")
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=True)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0, 4.0], mag=[2.0, 3.0, 4.0, 5.0])

    def test_wrong_input_vector_types(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=['1.0', 2.0, 3.0], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=['1.0', '2.0', '3.0'], acc=self.accelerometers[0], mag=self.magnetometers[0])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes[0], acc=['1.0', 2.0, 3.0], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes[0], acc=['1.0', '2.0', '3.0'], mag=[2.0, 3.0, 4.0])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes[0], acc=[1.0, 2.0, 3.0], mag=['2.0', '3.0', '4.0'])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=self.magnetometers[0], q0=['1.0', '0.0', '0.0', '0.0'])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=self.magnetometers[0], q0=['1.0', 0.0, 0.0, 0.0])

    def test_wrong_magnetic_reference(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref='34.5')
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=False)
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=['34.5'])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=('34.5',))
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[1.0, 2.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[0.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, magnetic_ref=[[1.0], [2.0], [3.0]])

    def test_wrong_input_frame(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=1)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=1.0)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=True)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=['NED'])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame=('NED',))
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frame='NWU')

    def test_wrong_weights(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=1)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=1.0)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=True)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights="[1.0, 1.0]")
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=['1.0', '1.0'])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=['1.0', 1.0])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=[1.0, '1.0'])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=[[1.0], [1.0]])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=[[1.0, 1.0]])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=[1.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=[0.5, -0.5])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=[0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, weights=np.zeros(4))

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, frequency=-100.0)

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, Dt=-0.01)

    def test_wrong_initial_quaternion(self):
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=1.0)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=True)
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=['1.0', '0.0', '0.0', '0.0'])
        self.assertRaises(TypeError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=['1.0', 0.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=[1.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.ROLEQ, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers, q0=np.zeros(4))

class TestFKF(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_estimation(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.FKF(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        orientation.rotate_by(orientation[0]*np.array([1.0, -1.0, -1.0, -1.0]), inplace=True)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=1.0, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc="self.accelerometers", mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=True, mag=self.magnetometers)
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=1.0, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc="self.accelerometers", mag="self.magnetometers")
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=self.accelerometers[0], mag=True)
        self.assertRaises(TypeError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=True, mag=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=[1.0, 2.0, 3.0], mag=self.magnetometers)
        self.assertRaises(ValueError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=self.accelerometers, mag=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.filters.FKF, gyr=self.gyroscopes, acc=[1.0, 2.0], mag=[2.0, 3.0, 4.0])

class TestAngular(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.reference_angular_positions = ahrs.QuaternionArray(SENSOR_DATA.quaternions).to_angles()
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)

    def test_estimation(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.AngularRate(gyr=self.gyroscopes).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)
        orientation = ahrs.filters.AngularRate(gyr=self.gyroscopes, representation='angles').W
        self.assertLess(np.nanmean(ahrs.utils.metrics.euclidean(self.reference_angular_positions, orientation)), THRESHOLD)
        orientation = ahrs.filters.AngularRate(gyr=self.gyroscopes, representation='rotmat').R
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS, orientation)), THRESHOLD)

    def test_estimation_method_closed(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.AngularRate(gyr=self.gyroscopes, method='closed', representation='quaternion').Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)
        orientation = ahrs.filters.AngularRate(gyr=self.gyroscopes, method='closed', representation='angles').W
        self.assertLess(np.nanmean(ahrs.utils.metrics.euclidean(self.reference_angular_positions, orientation)), THRESHOLD)
        orientation = ahrs.filters.AngularRate(gyr=self.gyroscopes, method='closed', representation='rotmat').R
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS, orientation)), THRESHOLD)

    def test_estimation_method_series(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.AngularRate(gyr=self.gyroscopes, method='series', representation='quaternion').Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)
        orientation = ahrs.filters.AngularRate(gyr=self.gyroscopes, method='series', representation='angles').W
        self.assertLess(np.nanmean(ahrs.utils.metrics.euclidean(self.reference_angular_positions, orientation)), THRESHOLD)
        orientation = ahrs.filters.AngularRate(gyr=self.gyroscopes, method='series', representation='rotmat').R
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS, orientation)), THRESHOLD)

    def test_series_high_order_matches_closed(self):
        angular_rate = ahrs.filters.AngularRate()
        q = np.array([0.5, 0.1, -0.7, 0.3])
        gyr = np.array([0.8, -0.5, 0.33])
        closed = angular_rate.update(q, gyr, method='closed')
        series = angular_rate.update(q, gyr, method='series', order=4)
        self.assertLess(np.linalg.norm(series - closed), 1e-12)

    def test_wrong_input_gyroscope_types(self):
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=1.0)
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr="self.gyroscopes")
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=True)
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=['1.0', '2.0', '3.0'])

    def test_wrong_input_gyroscope_values(self):
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=[1.0, 2.0])
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=np.zeros(4))

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, frequency=(100.0,))
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=self.gyroscopes, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=self.gyroscopes, frequency=-100.0)

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, Dt=[0.01])
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, Dt=(0.01,))
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=self.gyroscopes, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=self.gyroscopes, Dt=-0.01)

    def test_wrong_initial_quaternion(self):
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, q0=1)
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, q0=1.0)
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, q0=True)
        self.assertRaises(TypeError, ahrs.filters.AngularRate, gyr=self.gyroscopes, q0="[1.0, 0.0, 0.0, 0.0]")
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=self.gyroscopes, q0=[1.0])
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=self.gyroscopes, q0=[0.0, 0.0, 0.0])
        self.assertRaises(ValueError, ahrs.filters.AngularRate, gyr=self.gyroscopes, q0=np.zeros(4))

class TestEcompass(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers)

    def test_estimation(self):
        orientation = ahrs.common.orientation.ecompass(a=self.accelerometers[0], m=self.magnetometers[0], frame='NED')
        self.assertLess(np.nanmean(ahrs.utils.metrics.chordal(REFERENCE_ROTATIONS[0], orientation)), THRESHOLD)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.common.orientation.ecompass, a=1.0, m=self.magnetometers)
        self.assertRaises(TypeError, ahrs.common.orientation.ecompass, a="self.accelerometers", m=self.magnetometers)
        self.assertRaises(TypeError, ahrs.common.orientation.ecompass, a=True, m=self.magnetometers)
        self.assertRaises(TypeError, ahrs.common.orientation.ecompass, a=self.accelerometers, m=2.0)
        self.assertRaises(TypeError, ahrs.common.orientation.ecompass, a=self.accelerometers, m="self.magnetometers")
        self.assertRaises(TypeError, ahrs.common.orientation.ecompass, a=self.accelerometers[0], m=True)
        self.assertRaises(TypeError, ahrs.common.orientation.ecompass, a=True, m=[1.0, 2.0, 3.0])
        self.assertRaises(ValueError, ahrs.common.orientation.ecompass, a=[1.0, 2.0], m=self.magnetometers)
        self.assertRaises(ValueError, ahrs.common.orientation.ecompass, a=[1.0, 2.0, 3.0, 4.0], m=self.magnetometers)
        self.assertRaises(ValueError, ahrs.common.orientation.ecompass, a=self.accelerometers, m=[2.0, 3.0, 4.0])
        self.assertRaises(ValueError, ahrs.common.orientation.ecompass, a=self.accelerometers, m=[2.0, 3.0])

class TestVQF(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sensor data
        self.gyroscopes = np.copy(SENSOR_DATA.gyroscopes)
        self.accelerometers = np.copy(SENSOR_DATA.accelerometers)
        self.magnetometers = np.copy(SENSOR_DATA.magnetometers_enu)
        # Deterministic signals to compare against the reference implementation
        t = np.arange(0.0, 20.0, 0.01)
        self.ref_gyr = np.c_[0.3*np.sin(0.5*t), 0.2*np.cos(0.3*t), 0.4*np.sin(0.2*t)] + 0.01
        self.ref_acc = np.c_[2.0*np.sin(0.4*t), 2.0*np.cos(0.6*t), 9.81 + 0.5*np.sin(t)]
        self.ref_mag = np.c_[20.0*np.cos(0.25*t), 20.0*np.sin(0.25*t), -40.0 + 2.0*np.sin(0.1*t)]

    @staticmethod
    def _heading(q: np.ndarray) -> np.ndarray:
        return np.degrees(np.arctan2(2.0*(q[..., 0]*q[..., 3] + q[..., 1]*q[..., 2]), 1.0 - 2.0*(q[..., 2]**2 + q[..., 3]**2)))

    def test_imu(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.VQF(gyr=self.gyroscopes, acc=self.accelerometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_marg(self):
        orientation = ahrs.QuaternionArray(ahrs.filters.VQF(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers).Q)
        self.assertLess(np.nanmean(ahrs.utils.metrics.qad(REFERENCE_QUATERNIONS, orientation)), THRESHOLD)

    def test_reference_values(self):
        # Values computed with the reference implementation (vqf 2.1.2) of the authors
        quat_6d = ahrs.filters.VQF(gyr=self.ref_gyr, acc=self.ref_acc).Q
        np.testing.assert_allclose(quat_6d[[499, 999, 1999]], [
            [0.777438498168403, 0.360440577953259, 0.067230088623729, 0.511030416427461],
            [-0.094306955704683, 0.011253114553649, -0.413165549301219, 0.905689678857598],
            [-0.641575025436707, -0.159142612675565, -0.086633305660653, 0.74535212209867]], atol=1e-10)
        quat_9d = ahrs.filters.VQF(gyr=self.ref_gyr, acc=self.ref_acc, mag=self.ref_mag).Q
        np.testing.assert_allclose(quat_9d[[499, 999, 1999]], [
            [0.734107997489502, 0.353914241912234, 0.095822776119886, 0.57153141030946],
            [0.003245026420807, -0.033066250344975, -0.411993964524554, 0.910580620311564],
            [-0.558227628874332, -0.167491183152967, -0.069126003681079, 0.80966055451803]], atol=1e-10)

    def test_reference_implementation(self):
        try:
            from vqf import VQF as ReferenceVQF
        except ImportError:
            self.skipTest("Reference implementation 'vqf' is not installed")
        options = [
            ({}, {}),
            ({'motion_bias_est': False}, {'motionBiasEstEnabled': False}),
            ({'rest_bias_est': False}, {'restBiasEstEnabled': False}),
            ({'mag_dist_rejection': False}, {'magDistRejectionEnabled': False}),
            ({'tau_acc': 1.0, 'tau_mag': 3.0, 'rest_th_gyr': 3.0}, {'tauAcc': 1.0, 'tauMag': 3.0, 'restThGyr': 3.0}),
        ]
        for data in [(self.gyroscopes, self.accelerometers, self.magnetometers), (self.ref_gyr, self.ref_acc, self.ref_mag)]:
            gyr, acc, mag = [np.ascontiguousarray(x) for x in data]
            for frequency in [100.0, 400.0]:
                for params, ref_params in options:
                    with self.subTest(frequency=frequency, params=params):
                        reference = ReferenceVQF(1.0/frequency, **ref_params).updateBatch(gyr, acc, mag)
                        orientation = ahrs.filters.VQF(gyr=gyr, acc=acc, mag=mag, frequency=frequency, **params)
                        np.testing.assert_allclose(orientation.Q, reference['quat9D'], atol=1e-10)
                        np.testing.assert_allclose(orientation.gyro_bias, reference['bias'], atol=1e-10)
                        orientation = ahrs.filters.VQF(gyr=gyr, acc=acc, frequency=frequency, **params)
                        np.testing.assert_allclose(orientation.Q, reference['quat6D'], atol=1e-10)

    def test_update_matches_batch(self):
        batch = ahrs.filters.VQF(gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers)
        orientation = ahrs.filters.VQF()
        Q = np.zeros_like(batch.Q)
        for t in range(len(Q)):
            Q[t] = orientation.update(gyr=self.gyroscopes[t], acc=self.accelerometers[t], mag=self.magnetometers[t])
        np.testing.assert_array_equal(Q, batch.Q)
        np.testing.assert_array_equal(orientation.b, batch.gyro_bias[-1])
        # Reset starts over from the identity
        orientation.reset()
        np.testing.assert_array_equal(orientation.update(gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=self.magnetometers[0]), batch.Q[0])

    def test_gyro_bias_at_rest(self):
        rng = np.random.default_rng(42)
        bias = np.radians([0.5, -0.3, 0.2])
        gyroscopes = bias + rng.normal(0.0, np.radians(0.1), (2000, 3))
        accelerometers = np.array([0.0, 0.0, 9.81]) + rng.normal(0.0, 0.02, (2000, 3))
        orientation = ahrs.filters.VQF(gyr=gyroscopes, acc=accelerometers)
        self.assertTrue(orientation.rest_detected)
        np.testing.assert_allclose(orientation.gyro_bias[-1], bias, atol=np.radians(0.01))
        # Without bias estimation the bias stays at zero
        orientation = ahrs.filters.VQF(gyr=gyroscopes, acc=accelerometers, motion_bias_est=False, rest_bias_est=False)
        self.assertFalse(orientation.rest_detected)
        np.testing.assert_array_equal(orientation.gyro_bias, 0.0)

    def test_magnetic_disturbance_rejection(self):
        # Turn 300 degrees about the vertical axis in 10 s, then stay still for 20 s.
        frequency = 100.0
        t = np.arange(0.0, 30.0, 1/frequency)
        rate = np.radians(30.0)
        heading = np.where(t < 10.0, rate*t, rate*10.0)
        gyroscopes = np.c_[np.zeros_like(t), np.zeros_like(t), np.where(t < 10.0, rate, 0.0)]
        accelerometers = np.tile([0.0, 0.0, 9.81], (len(t), 1))
        def to_sensor_frame(m, psi):
            return np.c_[np.cos(psi)*m[0] + np.sin(psi)*m[1], -np.sin(psi)*m[0] + np.cos(psi)*m[1], np.full_like(psi, m[2])]
        magnetometers = to_sensor_frame([0.0, 20.0, -40.0], heading)
        # A magnetic disturbance between 20 s and 25 s
        disturbed = (t >= 20.0) & (t < 25.0)
        magnetometers[disturbed] = to_sensor_frame([30.0, 10.0, -40.0], heading[disturbed])
        before, after = int(19.99*frequency), int(24.99*frequency)
        orientation = ahrs.filters.VQF(gyr=gyroscopes, acc=accelerometers, mag=magnetometers, frequency=frequency)
        headings = self._heading(orientation.Q)
        self.assertLess(abs(headings[before] - -60.0), 1.0)
        self.assertLess(abs(headings[after] - headings[before]), 1.0)
        orientation = ahrs.filters.VQF(gyr=gyroscopes, acc=accelerometers, mag=magnetometers, frequency=frequency, mag_dist_rejection=False)
        headings = self._heading(orientation.Q)
        self.assertGreater(abs(headings[after] - headings[before]), 10.0)

    def test_wrong_input_vectors(self):
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=1.0, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr="self.gyroscopes", acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=True, acc=self.accelerometers)
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=1.0)
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, mag=2.0)
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, mag="self.magnetometers")
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes[:10], acc=self.accelerometers)
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, mag=self.magnetometers[:10])
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes[:, :2], acc=self.accelerometers[:, :2])
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes[0], acc=self.accelerometers[0])

    def test_wrong_input_in_update(self):
        orientation = ahrs.filters.VQF()
        self.assertRaises(TypeError, orientation.update, gyr=None, acc=self.accelerometers[0])
        self.assertRaises(TypeError, orientation.update, gyr=self.gyroscopes[0], acc=None)
        self.assertRaises(TypeError, orientation.update, gyr=self.gyroscopes[0], acc=['1.0', 2.0, 3.0])
        self.assertRaises(ValueError, orientation.update, gyr=self.gyroscopes[0], acc=[1.0, 2.0])
        self.assertRaises(ValueError, orientation.update, gyr=self.gyroscopes[0], acc=self.accelerometers[0], mag=[1.0, 2.0, 3.0, 4.0])
        self.assertRaises(ValueError, orientation.update, gyr=self.gyroscopes, acc=self.accelerometers)

    def test_wrong_input_frequency(self):
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, frequency="100.0")
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, frequency=[100.0])
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, frequency=True)
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, frequency=0.0)
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, frequency=-100.0)

    def test_wrong_input_Dt(self):
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, Dt="0.01")
        self.assertRaises(TypeError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, Dt=True)
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, Dt=0.0)
        self.assertRaises(ValueError, ahrs.filters.VQF, gyr=self.gyroscopes, acc=self.accelerometers, Dt=-0.01)

    def test_wrong_input_parameters(self):
        self.assertRaises(TypeError, ahrs.filters.VQF, tau_acc="3.0")
        self.assertRaises(ValueError, ahrs.filters.VQF, tau_acc=0.0)
        self.assertRaises(TypeError, ahrs.filters.VQF, tau_mag=[9.0])
        self.assertRaises(TypeError, ahrs.filters.VQF, rest_th_gyr="2.0")
        self.assertRaises(TypeError, ahrs.filters.VQF, bias_clip=True)
        self.assertRaises(ValueError, ahrs.filters.VQF, rest_filter_tau=-0.5)
        self.assertRaises(TypeError, ahrs.filters.VQF, motion_bias_est=1)
        self.assertRaises(TypeError, ahrs.filters.VQF, rest_bias_est="True")
        self.assertRaises(TypeError, ahrs.filters.VQF, mag_dist_rejection=None)
        self.assertRaises(TypeError, ahrs.filters.VQF, tauAcc=3.0)

if __name__ == '__main__':
    unittest.main()
