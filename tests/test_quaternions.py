#!/usr/bin/env python3
import unittest
import itertools
import numpy as np
import ahrs

# Often used constants
SQ22 = np.sqrt(2)/2
COS_SQ22 = np.cos(SQ22)
SIN_SQ22 = np.sin(SQ22)
EXP_SQ22 = np.exp(SQ22)

class TestQuaternion(unittest.TestCase):
    def setUp(self) -> None:
        # Identity Quaternion
        self.q0 = ahrs.Quaternion()
        # Versor from 3D array
        self.vector3 = np.random.random(3)-0.5
        self.q3 = ahrs.Quaternion(self.vector3)
        self.vector3 /= np.linalg.norm(self.vector3)
        # Versor from 4D array
        self.vector4 = np.random.random(4)-0.5
        self.q4 = ahrs.Quaternion(self.vector4)
        self.vector4 /= np.linalg.norm(self.vector4)
        self.decimal_precision = 15

    def test_identity_quaternion(self):
        self.assertEqual(self.q0.w, 1.0)
        self.assertEqual(self.q0.x, 0.0)
        self.assertEqual(self.q0.y, 0.0)
        self.assertEqual(self.q0.z, 0.0)
        np.testing.assert_equal(self.q0.v, np.zeros(3))

    def test_conjugate(self):
        qc = self.q4.conjugate
        self.assertAlmostEqual(qc[0], self.q4.w, places=self.decimal_precision)
        self.assertAlmostEqual(qc[1], -self.q4.x, places=self.decimal_precision)
        self.assertAlmostEqual(qc[2], -self.q4.y, places=self.decimal_precision)
        self.assertAlmostEqual(qc[3], -self.q4.z, places=self.decimal_precision)
        np.testing.assert_almost_equal(qc[1:], -self.q4.v, decimal=self.decimal_precision)

    def test_conj(self):
        qc = self.q4.conj
        self.assertAlmostEqual(qc[0], self.q4.w, places=self.decimal_precision)
        self.assertAlmostEqual(qc[1], -self.q4.x, places=self.decimal_precision)
        self.assertAlmostEqual(qc[2], -self.q4.y, places=self.decimal_precision)
        self.assertAlmostEqual(qc[3], -self.q4.z, places=self.decimal_precision)
        np.testing.assert_almost_equal(qc[1:], -self.q4.v, decimal=self.decimal_precision)

    def test_inverse(self):
        qi = self.q4.inverse
        self.assertAlmostEqual(qi[0], self.q4.w, places=self.decimal_precision)
        self.assertAlmostEqual(qi[1], -self.q4.x, places=self.decimal_precision)
        self.assertAlmostEqual(qi[2], -self.q4.y, places=self.decimal_precision)
        self.assertAlmostEqual(qi[3], -self.q4.z, places=self.decimal_precision)
        np.testing.assert_almost_equal(qi[1:], -self.q4.v, decimal=self.decimal_precision)
        # Not versor
        qn = ahrs.Quaternion([1.0, 2.0, 3.0, 4.0], versor=False)
        expected_inverse = np.array([1.0, -2.0, -3.0, -4.0])/np.linalg.norm([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_almost_equal(qn.inverse, expected_inverse, decimal=self.decimal_precision)

    def test_inv(self):
        qi = self.q4.inv
        self.assertAlmostEqual(qi[0], self.q4.w, places=self.decimal_precision)
        self.assertAlmostEqual(qi[1], -self.q4.x, places=self.decimal_precision)
        self.assertAlmostEqual(qi[2], -self.q4.y, places=self.decimal_precision)
        self.assertAlmostEqual(qi[3], -self.q4.z, places=self.decimal_precision)
        np.testing.assert_almost_equal(qi[1:], -self.q4.v, decimal=self.decimal_precision)
        # Not versor
        qn = ahrs.Quaternion([1.0, 2.0, 3.0, 4.0], versor=False)
        expected_inverse = np.array([1.0, -2.0, -3.0, -4.0])/np.linalg.norm([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_almost_equal(qn.inv, expected_inverse, decimal=self.decimal_precision)

    def test_is_pure(self):
        self.assertFalse(self.q0.is_pure())
        self.assertTrue(self.q3.is_pure())
        self.assertFalse(self.q4.is_pure())

    def test_is_real(self):
        self.assertTrue(self.q0.is_real())
        self.assertFalse(self.q3.is_real())
        self.assertFalse(self.q4.is_real())

    def test_is_versor(self):
        self.assertTrue(self.q0.is_versor())
        self.assertTrue(self.q3.is_versor())
        self.assertTrue(self.q4.is_versor())

    def test_is_identity(self):
        self.assertTrue(self.q0.is_identity())
        self.assertFalse(self.q3.is_identity())
        self.assertFalse(self.q4.is_identity())

    def test_versor_from_3d_array(self):
        self.assertAlmostEqual(self.q3.w, 0.0, places=self.decimal_precision)
        self.assertAlmostEqual(self.q3.x, self.vector3[0], places=self.decimal_precision)
        self.assertAlmostEqual(self.q3.y, self.vector3[1], places=self.decimal_precision)
        self.assertAlmostEqual(self.q3.z, self.vector3[2], places=self.decimal_precision)
        np.testing.assert_almost_equal(self.q3.v, self.vector3, decimal=self.decimal_precision)

    def test_versor_from_4d_array(self):
        self.assertAlmostEqual(self.q4.w, self.vector4[0], places=self.decimal_precision)
        self.assertAlmostEqual(self.q4.x, self.vector4[1], places=self.decimal_precision)
        self.assertAlmostEqual(self.q4.y, self.vector4[2], places=self.decimal_precision)
        self.assertAlmostEqual(self.q4.z, self.vector4[3], places=self.decimal_precision)
        np.testing.assert_almost_equal(self.q4.v, self.vector4[1:], decimal=self.decimal_precision)

    def test_wrong_input_array(self):
        self.assertRaises(TypeError, ahrs.Quaternion, True)
        self.assertRaises(TypeError, ahrs.Quaternion, 3.0)
        self.assertRaises(TypeError, ahrs.Quaternion, "[1.0, 2.0, 3.0, 4.0]")
        self.assertRaises(ValueError, ahrs.Quaternion, np.random.random((6, 3)))
        self.assertRaises(ValueError, ahrs.Quaternion, np.random.random((6, 4)))
        self.assertRaises(ValueError, ahrs.Quaternion, np.random.random(2))
        self.assertRaises(ValueError, ahrs.Quaternion, np.random.random(2).tolist())
        self.assertRaises(ValueError, ahrs.Quaternion, np.zeros(3))

    def test_wrong_input_dcm(self):
        self.assertRaises(TypeError, ahrs.Quaternion, dcm=3)
        self.assertRaises(TypeError, ahrs.Quaternion, dcm=3.0)
        self.assertRaises(TypeError, ahrs.Quaternion, dcm="np.identity(3)")
        self.assertRaises(ValueError, ahrs.Quaternion, dcm=np.random.random((3, 3)))
        self.assertRaises(ValueError, ahrs.Quaternion, dcm=-np.identity(3))

    def test_random_attitudes(self):
        q = ahrs.Quaternion(random=True)
        self.assertEqual(q.shape, (4,))
        self.assertTrue(np.all(np.abs(np.linalg.norm(q)-1) < 1e-15))

    def test_rpy(self):
        np.testing.assert_almost_equal(ahrs.Quaternion(rpy=[np.pi, 0, 0]).to_array(), [0.0, 1.0, 0.0, 0.0], decimal=self.decimal_precision)
        np.testing.assert_almost_equal(ahrs.Quaternion(rpy=[0, np.pi, 0]).to_array(), [0.0, 0.0, 1.0, 0.0], decimal=self.decimal_precision)
        np.testing.assert_almost_equal(ahrs.Quaternion(rpy=[0, 0, np.pi]).to_array(), [0.0, 0.0, 0.0, 1.0], decimal=self.decimal_precision)
        np.testing.assert_almost_equal(ahrs.Quaternion(rpy=[np.pi/2, 0, 0]).to_array(), [SQ22, SQ22, 0.0, 0.0], decimal=self.decimal_precision)
        np.testing.assert_almost_equal(ahrs.Quaternion(rpy=[0, np.pi/2, 0]).to_array(), [SQ22, 0.0, SQ22, 0.0], decimal=self.decimal_precision)
        np.testing.assert_almost_equal(ahrs.Quaternion(rpy=[0, 0, np.pi/2]).to_array(), [SQ22, 0.0, 0.0, SQ22], decimal=self.decimal_precision)
        # Older calls using 'angles' instead of 'rpy'. Just for compatibility
        np.testing.assert_almost_equal(ahrs.Quaternion(angles=[np.pi/2, 0, 0]).to_array(), [SQ22, SQ22, 0.0, 0.0], decimal=self.decimal_precision)
        np.testing.assert_almost_equal(ahrs.Quaternion(angles=[0, np.pi/2, 0]).to_array(), [SQ22, 0.0, SQ22, 0.0], decimal=self.decimal_precision)
        np.testing.assert_almost_equal(ahrs.Quaternion(angles=[0, 0, np.pi/2]).to_array(), [SQ22, 0.0, 0.0, SQ22], decimal=self.decimal_precision)

    def test_exponential(self):
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 0]).exponential, [1, 0, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 1, 0, 0]).exponential, [np.cos(1), np.sin(1), 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 1, 0]).exponential, [np.cos(1), 0, np.sin(1), 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 0, 1]).exponential, [np.cos(1), 0, 0, np.sin(1)])
        np.testing.assert_allclose(ahrs.Quaternion([1, 1, 0, 0]).exponential, np.array([COS_SQ22, SIN_SQ22, 0, 0])*EXP_SQ22)
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 1, 0]).exponential, np.array([COS_SQ22, 0, SIN_SQ22, 0])*EXP_SQ22)
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 1]).exponential, np.array([COS_SQ22, 0, 0, SIN_SQ22])*EXP_SQ22)

    def test_exp(self):
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 0]).exp, [1, 0, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 1, 0, 0]).exp, [np.cos(1), np.sin(1), 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 1, 0]).exp, [np.cos(1), 0, np.sin(1), 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 0, 1]).exp, [np.cos(1), 0, 0, np.sin(1)])
        np.testing.assert_allclose(ahrs.Quaternion([1, 1, 0, 0]).exp, np.array([COS_SQ22, SIN_SQ22, 0, 0])*EXP_SQ22)
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 1, 0]).exp, np.array([COS_SQ22, 0, SIN_SQ22, 0])*EXP_SQ22)
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 1]).exp, np.array([COS_SQ22, 0, 0, SIN_SQ22])*EXP_SQ22)

    def test_logarithm(self):
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 0]).logarithm, [0, 0, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 1, 0, 0]).logarithm, [0, np.pi/2, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 1, 0]).logarithm, [0, 0, np.pi/2, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 0, 1]).logarithm, [0, 0, 0, np.pi/2])
        np.testing.assert_allclose(ahrs.Quaternion([1, 1, 0, 0]).logarithm, [0, np.pi/4, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 1, 0]).logarithm, [0, 0, np.pi/4, 0])
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 1]).logarithm, [0, 0, 0, np.pi/4])

    def test_log(self):
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 0]).log, [0, 0, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 1, 0, 0]).log, [0, np.pi/2, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 1, 0]).log, [0, 0, np.pi/2, 0])
        np.testing.assert_allclose(ahrs.Quaternion([0, 0, 0, 1]).log, [0, 0, 0, np.pi/2])
        np.testing.assert_allclose(ahrs.Quaternion([1, 1, 0, 0]).log, [0, np.pi/4, 0, 0])
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 1, 0]).log, [0, 0, np.pi/4, 0])
        np.testing.assert_allclose(ahrs.Quaternion([1, 0, 0, 1]).log, [0, 0, 0, np.pi/4])

    def test_str(self):
        self.assertEqual(str(self.q0), "(1.0000 +0.0000i +0.0000j +0.0000k)")
        self.assertEqual(str(self.q3), f"(0.0000 {self.vector3[0]:+.4f}i {self.vector3[1]:+.4f}j {self.vector3[2]:+.4f}k)")
        self.assertEqual(str(self.q4), f"({self.vector4[0]:-.4f} {self.vector4[1]:+.4f}i {self.vector4[2]:+.4f}j {self.vector4[3]:+.4f}k)")
        self.assertEqual(str(ahrs.Quaternion([0, 0, 0, 1], order='S')), "(0.0000i +0.0000j +0.0000k +1.0000)")
        self.assertEqual(str(ahrs.Quaternion([1, 0, 0, 1], order='S')), "(0.7071i +0.0000j +0.0000k +0.7071)")

    def test_addition(self):
        p = ahrs.Quaternion([0.0, 1.0, 0.0, 0.0])
        q = ahrs.Quaternion([0.0, 0.0, 1.0, 0.0])
        r = ahrs.Quaternion([0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose((p+p).to_array(), [0.0, 1.0, 0.0, 0.0])
        np.testing.assert_allclose((p+q).to_array(), [0.0, SQ22, SQ22, 0.0])
        np.testing.assert_allclose((q+r).to_array(), [0.0, 0.0, SQ22, SQ22])
        np.testing.assert_allclose((r+p).to_array(), [0.0, SQ22, 0.0, SQ22])

    def test_subtraction(self):
        p = ahrs.Quaternion([0.0, 1.0, 0.0, 0.0])
        q = ahrs.Quaternion([0.0, 0.0, 1.0, 0.0])
        r = ahrs.Quaternion([0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose((p-q).to_array(), [0.0, SQ22, -SQ22, 0.0])
        np.testing.assert_allclose((q-r).to_array(), [0.0, 0.0, SQ22, -SQ22])
        np.testing.assert_allclose((r-p).to_array(), [0.0, -SQ22, 0.0, SQ22])

    def test_multiplication(self):
        p = ahrs.Quaternion([1., 0., 0., 0.])
        q = ahrs.Quaternion([1., 0., 1., 0.])
        r = ahrs.Quaternion([0., 0., 1., 0.])
        np.testing.assert_allclose(p*q, [SQ22, 0, SQ22, 0])
        np.testing.assert_allclose(p*r, [0, 0, 1, 0])
        np.testing.assert_allclose(q*r, [-SQ22, 0, SQ22, 0])
        np.testing.assert_allclose(p*np.array([0., 0., 1., 0.]), [0, 0, 1, 0])
        np.testing.assert_allclose(q*np.array([0., 0., 1., 0.]), [-SQ22, 0, SQ22, 0])
        # Non-unitary vector (non-versor)
        np.testing.assert_allclose(p*np.array([1., 0., 1., 0.]), [1, 0, 1, 0])
        np.testing.assert_allclose(q*np.array([1., 0., 1., 0.]), [0, 0, np.sqrt(2), 0])
        np.testing.assert_allclose(r*np.array([1., 0., 1., 0.]), [-1, 0, 1, 0])

    def test_matrix_multiplication(self):
        p = ahrs.Quaternion([1., 0., 0., 0.])
        q = ahrs.Quaternion([1., 0., 1., 0.])
        r = ahrs.Quaternion([0., 0., 1., 0.])
        np.testing.assert_allclose(p @ q, np.array([SQ22, 0, SQ22, 0]))
        np.testing.assert_allclose(p @ r, np.array([0, 0, 1, 0]))
        np.testing.assert_allclose(q @ r, np.array([-SQ22, 0, SQ22, 0]))
        np.testing.assert_allclose(p @ np.array([0., 0., 1., 0.]), np.array([0, 0, 1, 0]))
        np.testing.assert_allclose(q @ np.array([0., 0., 1., 0.]), np.array([-SQ22, 0, SQ22, 0]))
        # Non-unitary vector (non-versor)
        np.testing.assert_allclose(p @ np.array([1., 0., 1., 0.]), np.array([1, 0, 1, 0]))
        np.testing.assert_allclose(q @ np.array([1., 0., 1., 0.]), np.array([0, 0, np.sqrt(2), 0]))
        np.testing.assert_allclose(r @ np.array([1., 0., 1., 0.]), np.array([-1, 0, 1, 0]))

    def test_normalize(self):
        q = ahrs.Quaternion([1., 0., 1., 0.], versor=False)
        q.normalize()
        np.testing.assert_allclose(q.to_array(), [SQ22, 0, SQ22, 0])

    def test_mult_L(self):
        p = ahrs.Quaternion([1., 0., 0., 0.])
        q = ahrs.Quaternion([1., 0., 1., 0.])
        r = ahrs.Quaternion([0., 0., 1., 0.])
        skewed_matrix = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]])
        np.testing.assert_allclose(p.mult_L(), np.identity(4))
        np.testing.assert_allclose(q.mult_L(), SQ22 * (skewed_matrix + np.identity(4)))
        np.testing.assert_allclose(r.mult_L(), skewed_matrix)

    def test_mult_R(self):
        p = ahrs.Quaternion([1., 0., 0., 0.])
        q = ahrs.Quaternion([1., 0., 1., 0.])
        r = ahrs.Quaternion([0., 0., 1., 0.])
        skewed_matrix = np.array([[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]])
        np.testing.assert_allclose(p.mult_R(), np.identity(4))
        np.testing.assert_allclose(q.mult_R(), SQ22 * (skewed_matrix + np.identity(4)))
        np.testing.assert_allclose(r.mult_R(), skewed_matrix)

    def test_rotate(self):
        q = ahrs.Quaternion([1., 0., 0., 0.])
        np.testing.assert_allclose(q.rotate([1., 0., 0.]), [1., 0., 0.])
        np.testing.assert_allclose(q.rotate([0., 1., 0.]), [0., 1., 0.])
        np.testing.assert_allclose(q.rotate([1., 2., 3.]), [1., 2., 3.])
        q = ahrs.Quaternion([1., 0., 1., 0.])
        np.testing.assert_allclose(q.rotate([1., 0., 0.]), [0., 0., -1.], atol=self.decimal_precision)
        np.testing.assert_allclose(q.rotate([0., 1., 0.]), [0., 1., 0.])
        np.testing.assert_allclose(q.rotate([1., 2., 3.]), [3., 2., -1.])
        q = ahrs.Quaternion([0., 0., 1., 0.])
        np.testing.assert_allclose(q.rotate([1., 0., 0.]), [-1., 0., 0.])
        np.testing.assert_allclose(q.rotate([0., 1., 0.]), [0., 1., 0.])
        np.testing.assert_allclose(q.rotate([1., 2., 3.]), [-1., 2., -3.])

    def test_rotate_2d_array(self):
        q = ahrs.Quaternion([1., 0., 0., 0.])
        np.testing.assert_allclose(q.rotate([[1., 2.], [3., 4.], [5., 6.]]), np.array([[1., 2.], [3., 4.], [5., 6.]]))
        q = ahrs.Quaternion([1., 0., 1., 0.])
        np.testing.assert_allclose(q.rotate([[1., 2.], [3., 4.], [5., 6.]]), np.array([[5., 6.], [3., 4.], [-1., -2.]]))
        q = ahrs.Quaternion([0., 0., 1., 0.])
        np.testing.assert_allclose(q.rotate([[1., 2.], [3., 4.], [5., 6.]]), np.array([[-1., -2.], [3., 4.], [-5., -6.]]))

    def test_wrong_input_rotate(self):
        q = ahrs.Quaternion([1., 0., 0., 0.])
        self.assertRaises(ValueError, q.rotate, [1., 2.])
        self.assertRaises(ValueError, q.rotate, [1., 2., 3., 4.])
        self.assertRaises(ValueError, q.rotate, [[1., 2.], [3., 4.]])

class TestQuaternionArray(unittest.TestCase):
    def setUp(self) -> None:
        self.Q0 = ahrs.QuaternionArray()
        self.Q1 = ahrs.QuaternionArray(np.identity(4))
        self.decimal_precision = 15

    def test_identity_quaternion(self):
        self.assertEqual(self.Q0.w, [1.0])
        self.assertEqual(self.Q0.x, [0.0])
        self.assertEqual(self.Q0.y, [0.0])
        self.assertEqual(self.Q0.z, [0.0])
        np.testing.assert_equal(self.Q0.v, np.atleast_2d(np.zeros(3)))

    def test_4_by_4_array(self):
        np.testing.assert_equal(self.Q1.w, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_equal(self.Q1.x, [0.0, 1.0, 0.0, 0.0])
        np.testing.assert_equal(self.Q1.y, [0.0, 0.0, 1.0, 0.0])
        np.testing.assert_equal(self.Q1.z, [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_equal(self.Q1.v, np.eye(4, 3, k=-1))

    def test_quaternion_average(self):
        # Create 10 continuous quaternions representing rotations around the
        # Z-axis between 0 and 90 degrees and average them. The mean quaternion
        # must be equal to the quaternion representing a rotation of 45 degrees
        # around the Z-axis.
        Q = ahrs.QuaternionArray([ahrs.Quaternion(rpy=np.array([0.0, 0.0, x])*ahrs.DEG2RAD) for x in range(0, 100, 10)])
        np.testing.assert_almost_equal(Q.average(), ahrs.Quaternion(rpy=np.array([0.0, 0.0, 45.0])*ahrs.DEG2RAD), decimal=self.decimal_precision)

    def test_wrong_input_array(self):
        self.assertRaises(TypeError, ahrs.QuaternionArray, True)
        self.assertRaises(TypeError, ahrs.QuaternionArray, 3.0)
        self.assertRaises(TypeError, ahrs.QuaternionArray, "[[1.0, 2.0, 3.0, 4.0]]")
        self.assertRaises(ValueError, ahrs.QuaternionArray, np.random.random(4))
        self.assertRaises(ValueError, ahrs.QuaternionArray, [[1., 2., 3., 4.], [1., 2., 3.]])

    def test_is_pure(self):
        Q = ahrs.QuaternionArray([[0., 1., 2., 3.], [1., 2., 3., 4.], [0., 0., 0., 1.]])
        self.assertListEqual(Q.is_pure().tolist(), [True, False, True])

    def test_is_real(self):
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 2., 3., 4.], [-1., 0., 0., 0.]])
        self.assertListEqual(Q.is_real().tolist(), [True, False, True])

    def test_is_versor(self):
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 2., 3., 4.], [0., 0., 0., 1.]], versors=False)
        self.assertListEqual(Q.is_versor().tolist(), [True, False, True])
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 2., 3., 4.], [0., 0., 0., 1.]])
        self.assertListEqual(Q.is_versor().tolist(), [True, True, True])

    def test_is_identity(self):
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 2., 3., 4.], [0., 0., 0., 1.]])
        self.assertListEqual(Q.is_identity().tolist(), [True, False, False])
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [-1., 0., 0., 0.], [2., 0., 0., 0.]])
        self.assertListEqual(Q.is_identity().tolist(), [True, False, True])

    def test_conjugate(self):
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 2., 3., 4.], [0., 0., 0., 1.]])
        Q_conj = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., -2., -3., -4.], [0., 0., 0., -1.]])
        np.testing.assert_almost_equal(Q.conjugate(), Q_conj, decimal=self.decimal_precision)

    def test_conj(self):
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 2., 3., 4.], [0., 0., 0., 1.]])
        Q_conj = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., -2., -3., -4.], [0., 0., 0., -1.]])
        np.testing.assert_almost_equal(Q.conj(), Q_conj, decimal=self.decimal_precision)

    def test_to_DCM(self):
        R = self.Q1.to_DCM()
        np.testing.assert_equal(R[0], np.identity(3))
        np.testing.assert_equal(R[1], np.diag([1., -1., -1.]))
        np.testing.assert_equal(R[2], np.diag([-1., 1., -1.]))
        np.testing.assert_equal(R[3], np.diag([-1., -1., 1.]))

    def test_slerp_nan(self):
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
        Q[1] = np.nan
        Q_slerp = Q.slerp_nan(inplace=False)
        expected_interpolation = np.array([[1, 0, 0, 0],
                                           [SQ22, 0, 0, SQ22],
                                           [0, 0, 0, 1]])
        np.testing.assert_almost_equal(Q_slerp, expected_interpolation)

    def test_slerp_nan_without_gaps(self):
        Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [0., 0., 0., 1.]])
        original = Q.to_array().copy()
        result = Q.slerp_nan(inplace=False)
        self.assertFalse(np.shares_memory(result, Q))
        np.testing.assert_array_equal(result, original)
        self.assertIsNone(Q.slerp_nan())
        np.testing.assert_array_equal(Q.to_array(), original)

    def test_slerp_nan_unbounded_gap(self):
        for index in (0, -1):
            with self.subTest(index=index):
                Q = ahrs.QuaternionArray([[1., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
                Q[index] = np.nan
                original = Q.to_array().copy()
                np.testing.assert_array_equal(Q.slerp_nan(inplace=False), original)
                self.assertIsNone(Q.slerp_nan())
                np.testing.assert_array_equal(Q.to_array(), original)

    def test_slerp_nan_only_fills_bounded_gaps(self):
        # Yaw in 20 degree steps, with two interior gaps and missing endpoints.
        half_yaw = np.deg2rad(np.arange(8)*10.)
        expected = np.zeros((8, 4))
        expected[:, 0] = np.cos(half_yaw)
        expected[:, 3] = np.sin(half_yaw)
        Q = ahrs.QuaternionArray(expected)
        Q[[0, 2, 3, 5, 7]] = np.nan
        original = Q.to_array().copy()
        expected[[0, 7]] = np.nan
        np.testing.assert_allclose(Q.slerp_nan(inplace=False), expected)
        np.testing.assert_array_equal(Q.to_array(), original)
        self.assertIsNone(Q.slerp_nan())
        np.testing.assert_allclose(Q.to_array(), expected)

    def test_slerp_nan_all_missing(self):
        Q = ahrs.QuaternionArray(np.tile([1., 0., 0., 0.], (3, 1)))
        Q[:] = np.nan
        self.assertTrue(np.isnan(Q.slerp_nan(inplace=False)).all())
        self.assertIsNone(Q.slerp_nan())
        self.assertTrue(np.isnan(Q.to_array()).all())

    def test_slerp_nan_sign_changes_leave_input_untouched(self):
        expected = np.tile([1., 0., 0., 0.], (6, 1))
        Q = ahrs.QuaternionArray(expected)
        Q[1] = np.nan
        Q[[2, 4]] *= -1
        Q[5, 2] = expected[5, 2] = np.nan  # Preserve the partially missing last row.
        original = Q.to_array().copy()
        np.testing.assert_array_equal(Q.slerp_nan(inplace=False), expected)
        np.testing.assert_array_equal(Q.to_array(), original)
        self.assertIsNone(Q.slerp_nan())
        np.testing.assert_array_equal(Q.to_array(), expected)

class TestSLERP(unittest.TestCase):
    def setUp(self) -> None:
        self.q1 = ahrs.Quaternion([1.0, 0.0, 0.0, 0.0])
        self.q2 = ahrs.Quaternion([0.0, 0.0, 0.0, 1.0])
        self.q3 = ahrs.Quaternion([1.0, 0.0, 0.0, 1.0])
        self.q4 = ahrs.Quaternion([1.0, 0.0, 1.0, 0.0])
        self.q5 = ahrs.Quaternion([1.0, 0.0, 0.0, 0.95])

    def test_slerp_interpolations(self):
        q_slerp = ahrs.common.quaternion.slerp(self.q1, self.q2, [0, 0.5, 1])
        expected_interpolation = np.array([[1, 0, 0, 0],
                                           [SQ22, 0, 0, SQ22],
                                           [0, 0, 0, 1]])
        np.testing.assert_almost_equal(q_slerp, expected_interpolation)
        q_slerp = ahrs.common.quaternion.slerp(self.q3, -self.q4, [0, 0.5, 1])
        expected_interpolation = np.array([[SQ22, 0, 0, SQ22],
                                           [1/np.sqrt(1.5), 0, 0.5/np.sqrt(1.5), 0.5/np.sqrt(1.5)],
                                           [SQ22, 0, SQ22, 0]])
        np.testing.assert_almost_equal(q_slerp, expected_interpolation)

    def test_lerp_interpolations(self):
        q_slerp = ahrs.common.quaternion.slerp(self.q3, self.q5, [0, 0.5, 1])
        midq = np.array([(self.q3[0]+self.q5[0])/2, 0., 0., (self.q3[3]+self.q5[3])/2])
        midq /= np.linalg.norm(midq)
        expected_interpolation = np.vstack((self.q3, midq, self.q5))
        np.testing.assert_almost_equal(q_slerp, expected_interpolation)

class TestRandomAttitudes(unittest.TestCase):
    def setUp(self) -> None:
        self.num_attitudes = 10

    def test_one_random_attitude(self):
        q = ahrs.common.quaternion.random_attitudes(1)
        self.assertEqual(q.shape, (4,))
        rotmat = ahrs.common.quaternion.random_attitudes(1, representation="rotmat")
        self.assertEqual(rotmat.shape, (3, 3))
        self.assertTrue(np.allclose(np.linalg.det(rotmat), 1))
        self.assertTrue(np.allclose(rotmat@rotmat.T, np.identity(3)))

    def test_many_random_attitudes(self):
        q = ahrs.common.quaternion.random_attitudes(self.num_attitudes)
        self.assertEqual(q.shape, (self.num_attitudes, 4))
        self.assertTrue(np.all(np.abs(np.linalg.norm(q, axis=1)-1) < 1e-15))
        rotmats = ahrs.common.quaternion.random_attitudes(self.num_attitudes, representation="rotmat")
        self.assertEqual(rotmats.shape, (self.num_attitudes, 3, 3))
        self.assertTrue(np.allclose(np.linalg.det(rotmats), np.ones(self.num_attitudes)))
        self.assertTrue(np.allclose([x@x.T for x in rotmats], np.identity(3)))

    def test_wrong_input(self):
        self.assertRaises(ValueError, ahrs.common.quaternion.random_attitudes, 0)
        self.assertRaises(ValueError, ahrs.common.quaternion.random_attitudes, -1)
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, [10])
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, (10,))
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, np.array([10]))
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, 1.0)
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, "10")
        self.assertRaises(ValueError, ahrs.common.quaternion.random_attitudes, 10, representation="euler")
        self.assertRaises(ValueError, ahrs.common.quaternion.random_attitudes, 10, representation="dcm")
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, 10, representation=0)
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, 10, representation=1.0)
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, 10, representation=["quaternion"])
        self.assertRaises(TypeError, ahrs.common.quaternion.random_attitudes, 10, representation=("quaternion",))

class TestTransformationQuaternionToAngles(unittest.TestCase):
    def setUp(self) -> None:
        self.q1 = ahrs.Quaternion([ np.sqrt(2)/2, np.sqrt(2)/2, 0.0, 0.0])  # (qw, qx, qy, qz) order

    def test_quaternion_to_angles(self):
        np.testing.assert_almost_equal(self.q1.to_angles(), [0., 0., np.pi/2], decimal=15)
        np.testing.assert_almost_equal(self.q1.to_angles(seq='ZYZ'), [-np.pi/2, np.pi/2, np.pi/2], decimal=15)
        np.testing.assert_almost_equal(self.q1.to_angles(seq='zyz'), [np.pi/2, np.pi/2, -np.pi/2], decimal=15)
        np.testing.assert_almost_equal(self.q1.to_angles(seq='xyz'), [np.pi/2, 0., 0.], decimal=15)

    def test_quaternion_to_angles_reconstructs_orientation(self):
        def rot(axis, angle):
            c, s = np.cos(angle), np.sin(angle)
            return {'x': np.array([[1., 0., 0.], [0., c, -s], [0., s, c]]),
                    'y': np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]),
                    'z': np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])}[axis]
        rng = np.random.default_rng(42)
        sequences = [''.join(s) for s in itertools.product('xyz', repeat=3) if s[0] != s[1] and s[1] != s[2]]
        for seq in sequences + [s.upper() for s in sequences]:
            for _ in range(20):
                q = ahrs.Quaternion(rng.normal(size=4))
                R = np.eye(3)
                for axis, angle in zip(seq.lower(), q.to_angles(seq=seq)):
                    R = rot(axis, angle) @ R if seq.islower() else R @ rot(axis, angle)
                np.testing.assert_almost_equal(R, q.to_DCM(), decimal=7, err_msg=seq)

    def test_quaternion_to_angles_wrong_sequences(self):
        for seq in ['ZY', 'ZYXX', 'ZZY', 'ABC', 'zYX']:
            self.assertRaises(ValueError, self.q1.to_angles, seq)

if __name__ == "__main__":
    unittest.main()
