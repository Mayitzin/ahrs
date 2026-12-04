# -*- coding: utf-8 -*-
"""
The Versatile Quaternion-based Filter (VQF) by Daniel Laidig and Thomas Seel
:cite:p:`laidig2023` estimates the orientation of an IMU from gyroscope,
accelerometer and, optionally, magnetometer samples. Besides the orientation,
it estimates the gyroscope bias (both at rest and during motion), detects when
the sensor is at rest, and detects and rejects magnetic disturbances.

Instead of correcting the orientation directly with every accelerometer
sample, VQF separates the problem in three parts:

1. **Strapdown integration** of the angular rates.
2. **Inclination correction** using low-pass filtered accelerations in an
   *almost inertial* frame.
3. **Heading correction** using the magnetic field, which only changes the
   heading, so magnetic disturbances never affect the inclination.

Frames
------

VQF uses four coordinate frames:

- :math:`\\mathcal{S}_i`: the sensor frame at the time step :math:`i`.
- :math:`\\mathcal{I}_i`: an almost inertial frame, obtained by integrating
  the angular rates. It only drifts slowly with the gyroscope errors.
- :math:`\\mathcal{E}_i`: an inclination-corrected frame whose z-axis points
  up, but with an arbitrary heading. The 6D (magnetometer-free) orientation
  is expressed relative to it.
- :math:`\\mathcal{E}`: the East-North-Up (ENU) earth frame. The 9D
  orientation is expressed relative to it.

The resulting orientation is
:math:`\\mathbf{q}_{9D} = \\mathbf{q}_\\delta\\otimes\\mathbf{q}_\\mathrm{acc}\\otimes\\mathbf{q}_\\mathrm{gyr}`,
where :math:`\\mathbf{q}_\\mathrm{gyr}` comes from the strapdown integration,
:math:`\\mathbf{q}_\\mathrm{acc}` from the inclination correction and
:math:`\\mathbf{q}_\\delta` from the heading correction. Without a
magnetometer, the 6D orientation
:math:`\\mathbf{q}_{6D} = \\mathbf{q}_\\mathrm{acc}\\otimes\\mathbf{q}_\\mathrm{gyr}`
is returned.

Strapdown Integration
---------------------

With a sampling period :math:`T`, the bias-corrected angular rate
:math:`\\boldsymbol\\omega = \\boldsymbol\\omega_y - \\hat{\\mathbf{b}}`
is integrated exactly, assuming it is constant during the sampling period:

.. math::
    \\mathbf{q}_{\\mathrm{gyr}, i} = \\mathbf{q}_{\\mathrm{gyr}, i-1} \\otimes
    \\begin{bmatrix}
    \\cos\\frac{\\|\\boldsymbol\\omega\\|T}{2} \\\\
    \\sin\\frac{\\|\\boldsymbol\\omega\\|T}{2} \\frac{\\boldsymbol\\omega}{\\|\\boldsymbol\\omega\\|}
    \\end{bmatrix}

Inclination Correction
----------------------

The accelerometer sample is rotated into the almost inertial frame
:math:`\\mathcal{I}_i`, where the gravitational acceleration is (almost)
constant and the accelerations caused by motion average out:

.. math::
    {}^{\\mathcal{I}_i}\\mathbf{a} =
    \\mathbf{q}_{\\mathrm{gyr}, i} \\otimes \\mathbf{a}_i \\otimes \\mathbf{q}_{\\mathrm{gyr}, i}^*

This vector is low-pass filtered with a second-order Butterworth filter whose
time constant is :math:`\\tau_\\mathrm{acc}`. Filtering in an inertial frame,
instead of the sensor frame, does not delay the orientation estimate during
fast motions. The filtered vector is brought to :math:`\\mathcal{E}_i` with the
previous correction, and normalized:

.. math::
    \\bar{\\mathbf{a}} =
    \\frac{\\mathbf{q}_\\mathrm{acc} \\otimes {}^{\\mathcal{I}_i}\\bar{\\mathbf{a}} \\otimes \\mathbf{q}_\\mathrm{acc}^*}
    {\\|{}^{\\mathcal{I}_i}\\bar{\\mathbf{a}}\\|}

Then :math:`\\mathbf{q}_\\mathrm{acc}` is updated with the shortest rotation
that aligns :math:`\\bar{\\mathbf{a}}` with the vertical axis
:math:`[0, 0, 1]^T`:

.. math::
    \\mathbf{q}_\\mathrm{acc} \\leftarrow
    \\begin{bmatrix}
    \\sqrt{\\frac{\\bar{a}_z + 1}{2}} \\\\
    \\frac{\\bar{a}_y}{2q_w} \\\\
    -\\frac{\\bar{a}_x}{2q_w} \\\\
    0
    \\end{bmatrix}
    \\otimes \\mathbf{q}_\\mathrm{acc}

Heading Correction
------------------

The magnetometer sample is rotated into :math:`\\mathcal{E}_i` with the 6D
orientation. Its horizontal components give the heading disagreement
:math:`\\delta_\\mathrm{mag}` with the current heading offset :math:`\\delta`,
which is corrected with a first-order filter of time constant
:math:`\\tau_\\mathrm{mag}`:

.. math::
    \\begin{array}{rcl}
    {}^{\\mathcal{E}_i}\\mathbf{m} &=& \\mathbf{q}_{6D} \\otimes \\mathbf{m}_i \\otimes \\mathbf{q}_{6D}^* \\\\
    \\delta_\\mathrm{mag} &=& \\mathrm{atan2}({}^{\\mathcal{E}_i}m_x, {}^{\\mathcal{E}_i}m_y) - \\delta \\\\
    \\delta &\\leftarrow& \\delta + k_\\mathrm{mag}\\,\\delta_\\mathrm{mag}
    \\qquad k_\\mathrm{mag} = 1 - e^{-T/\\tau_\\mathrm{mag}}
    \\end{array}

so that :math:`\\mathbf{q}_\\delta = [\\cos\\frac{\\delta}{2}, 0, 0, \\sin\\frac{\\delta}{2}]^T`
rotates :math:`\\mathcal{E}_i` into the ENU frame. During the first
:math:`\\tau_\\mathrm{mag}` seconds the gain is increased to converge quickly
from the unknown initial heading.

Gyroscope Bias Estimation
-------------------------

The bias is estimated with a Kalman filter whose state is the bias
:math:`\\hat{\\mathbf{b}}` itself.

- **During motion**, the inclination correction rate, i.e. the horizontal
  components of :math:`\\bar{\\mathbf{a}}` divided by :math:`T`, is caused by
  gyroscope errors, and is used as a measurement of the horizontal components
  of the bias in :math:`\\mathcal{E}_i`. The vertical component of the bias is
  not observable from the accelerometer and is only slowly forgotten.
- **At rest**, detected when the deviations of the low-pass filtered angular
  rates and accelerations stay below thresholds for at least
  ``rest_min_t`` seconds, the low-pass filtered angular rate directly measures
  all three components of the bias.

Magnetic Disturbance Rejection
------------------------------

The norm and the dip angle of the magnetic field in :math:`\\mathcal{E}_i`
are compared with a reference that is learned while the field is
undisturbed. If they deviate by more than ``mag_norm_th`` (relative) or
``mag_dip_th`` (degrees), the field is considered disturbed and the heading
correction is paused, for at most ``mag_max_rejection_time`` seconds. A new,
stable magnetic field is accepted as the new reference after ``mag_new_time``
seconds of motion.

This module is a port of the authors' MIT-licensed reference implementation
(`github.com/dlaidig/vqf <https://github.com/dlaidig/vqf>`_, Copyright 2021
Daniel Laidig), restricted to a single sampling rate for all sensors, and
gives the same results.

"""

import math
import numpy as np
from ..utils.core import _assert_numerical_iterable
from ..utils.core import _assert_numerical_positive_variable

EPS = np.finfo(float).eps

# Default values of the tuning parameters given as keyword arguments. See the
# docstring of the class VQF for their description.
VQF_DEFAULT_PARAMETERS = {
    'bias_sigma_init': 0.5,
    'bias_forgetting_time': 100.0,
    'bias_clip': 2.0,
    'bias_sigma_motion': 0.1,
    'bias_vertical_forgetting_factor': 0.0001,
    'bias_sigma_rest': 0.03,
    'rest_min_t': 1.5,
    'rest_filter_tau': 0.5,
    'rest_th_gyr': 2.0,
    'rest_th_acc': 0.5,
    'mag_current_tau': 0.05,
    'mag_ref_tau': 20.0,
    'mag_norm_th': 0.1,
    'mag_dip_th': 10.0,
    'mag_new_time': 20.0,
    'mag_new_first_time': 5.0,
    'mag_new_min_gyr': 20.0,
    'mag_min_undisturbed_time': 0.5,
    'mag_max_rejection_time': 60.0,
    'mag_rejection_factor': 2.0,
}


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2])


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate the vector ``v`` with the quaternion ``q``: q * [0, v] * q^*."""
    w, x, y, z = q
    return np.array([
        (1 - 2*y*y - 2*z*z)*v[0] + 2*v[1]*(y*x - w*z) + 2*v[2]*(w*y + z*x),
        2*v[0]*(w*z + y*x) + v[1]*(1 - 2*x*x - 2*z*z) + 2*v[2]*(y*z - x*w),
        2*v[0]*(z*x - w*y) + 2*v[1]*(w*x + z*y) + v[2]*(1 - 2*x*x - 2*y*y)])


def _quat_apply_delta(q: np.ndarray, delta: float) -> np.ndarray:
    """Rotate the quaternion ``q`` about the vertical axis by ``delta`` radians."""
    c = math.cos(delta/2)
    s = math.sin(delta/2)
    return np.array([c*q[0] - s*q[3], c*q[1] - s*q[2], c*q[2] + s*q[1], c*q[3] + s*q[0]])


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = math.sqrt(v.dot(v))
    return v/norm if norm != 0.0 else v


def _gain_from_tau(tau: float, Ts: float) -> float:
    """Gain of a first-order low-pass filter with time constant ``tau``."""
    if tau < 0:
        return 0.0      # Disable update
    if tau == 0.0:
        return 1.0      # No filtering
    return 1.0 - math.exp(-Ts/tau)


def _filter_coefficients(tau: float, Ts: float) -> tuple:
    """
    Coefficients of a second-order Butterworth low-pass filter.

    The cutoff frequency is :math:`f_c = \\frac{\\sqrt{2}}{2\\pi\\tau}`. If
    :math:`\\tau < T/2`, the filter is replaced by a direct passthrough to
    avoid instability.
    """
    if tau < Ts/2:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0])
    fc = math.sqrt(2) / (2.0 * math.pi * tau)
    C = math.tan(math.pi*fc*Ts)
    D = C**2 + math.sqrt(2)*C + 1
    b0 = C*C/D
    a1 = 2*(C**2 - 1)/D
    a2 = (1 - math.sqrt(2)*C + C**2)/D
    return np.array([b0, 2*b0, b0]), np.array([a1, a2])


def _filter_vector(x: np.ndarray, tau: float, Ts: float, b: np.ndarray, a: np.ndarray, state: np.ndarray) -> np.ndarray:
    """
    Low-pass filter step of a vector, with averaging-based initialization.

    During the first ``tau`` seconds, the output is the mean of all previous
    samples. After that, the filter state is initialized with that mean as
    steady state, and the Butterworth filter is applied. The 2-by-N array
    ``state`` is modified in place.
    """
    if np.isnan(state[0, 0]):
        # Initialization: state[0, 1] counts the samples, state[1] holds their sum.
        if np.isnan(state[0, 1]):
            state[0, 1] = 0.0
            state[1, :] = 0.0
        state[0, 1] += 1
        state[1, :] += x
        y = state[1]/state[0, 1]
        if state[0, 1]*Ts >= tau:
            # Steady state for y = x = mean
            state[0] = y*(1 - b[0])
            state[1] = y*(b[2] - a[1])
        return y
    # Direct form II transposed
    y = b[0]*x + state[0]
    state[0] = b[1]*x - a[0]*y + state[1]
    state[1] = b[2]*x - a[1]*y
    return y


class VQF:
    """
    Versatile Quaternion-based Filter.

    Parameters
    ----------
    gyr : numpy.ndarray, default: None
        N-by-3 array with measurements of angular velocity in rad/s.
    acc : numpy.ndarray, default: None
        N-by-3 array with measurements of acceleration in m/s^2.
    mag : numpy.ndarray, default: None
        N-by-3 array with measurements of magnetic field, in any unit.
    frequency : float, default: 100.0
        Sampling frequency in Herz. All sensors must be sampled at this rate.
    Dt : float, default: 0.01
        Sampling step in seconds. Inverse of sampling frequency. If given, it
        overrides the value of ``frequency``.
    tau_acc : float, default: 3.0
        Time constant, in seconds, of the low-pass filter of the
        accelerations in the almost inertial frame. Small values give a fast
        but noisy inclination correction.
    tau_mag : float, default: 9.0
        Time constant, in seconds, of the heading correction with the
        magnetometer.
    motion_bias_est : bool, default: True
        Estimate the gyroscope bias during motion.
    rest_bias_est : bool, default: True
        Detect rest and estimate the gyroscope bias at rest.
    mag_dist_rejection : bool, default: True
        Detect and reject magnetic disturbances.

    Other Parameters
    ----------------
    bias_sigma_init : float, default: 0.5
        Standard deviation, in °/s, of the initial bias estimation uncertainty.
    bias_forgetting_time : float, default: 100.0
        Time, in seconds, in which the bias estimation uncertainty grows from
        0 to 0.1 °/s.
    bias_clip : float, default: 2.0
        Maximum expected gyroscope bias, in °/s. The bias estimate and its
        corrections are clipped to it.
    bias_sigma_motion : float, default: 0.1
        Standard deviation, in °/s, of the bias measurement during motion.
    bias_vertical_forgetting_factor : float, default: 0.0001
        Forgetting factor of the unobservable vertical bias component during
        motion, relative to ``bias_sigma_motion``.
    bias_sigma_rest : float, default: 0.03
        Standard deviation, in °/s, of the bias measurement at rest.
    rest_min_t : float, default: 1.5
        Time, in seconds, the thresholds must be met before rest is detected.
    rest_filter_tau : float, default: 0.5
        Time constant, in seconds, of the low-pass filters of the rest
        detection.
    rest_th_gyr : float, default: 2.0
        Threshold, in °/s, of the angular rate deviation for rest detection.
    rest_th_acc : float, default: 0.5
        Threshold, in m/s^2, of the acceleration deviation for rest detection.
    mag_current_tau : float, default: 0.05
        Time constant, in seconds, of the low-pass filter of the current norm
        and dip angle of the magnetic field.
    mag_ref_tau : float, default: 20.0
        Time constant, in seconds, of the adaptation of the reference norm and
        dip angle of the magnetic field.
    mag_norm_th : float, default: 0.1
        Relative threshold of the magnetic field norm for disturbance
        detection.
    mag_dip_th : float, default: 10.0
        Threshold, in degrees, of the magnetic dip angle for disturbance
        detection.
    mag_new_time : float, default: 20.0
        Time, in seconds, of motion with a stable magnetic field before it is
        accepted as the new reference.
    mag_new_first_time : float, default: 5.0
        Same as ``mag_new_time``, for the first reference after start-up.
    mag_new_min_gyr : float, default: 20.0
        Minimum angular rate, in °/s, counted as motion to accept a new
        magnetic field.
    mag_min_undisturbed_time : float, default: 0.5
        Time, in seconds, the magnetic field must be undisturbed before the
        heading correction is used again.
    mag_max_rejection_time : float, default: 60.0
        Maximum time, in seconds, the heading correction is paused. After
        this, the field is used with a reduced gain.
    mag_rejection_factor : float, default: 2.0
        Factor dividing the heading correction gain after the maximum
        rejection time, and scaling the recovery of the rejection time.

    Attributes
    ----------
    gyr : numpy.ndarray
        N-by-3 array with N gyroscope samples.
    acc : numpy.ndarray
        N-by-3 array with N accelerometer samples.
    mag : numpy.ndarray
        N-by-3 array with N magnetometer samples.
    frequency : float
        Sampling frequency in Herz.
    Dt : float
        Sampling step in seconds. Inverse of sampling frequency.
    Q : numpy.ndarray
        N-by-4 array with the estimated quaternions, if sensor data was given
        at construction.
    gyro_bias : numpy.ndarray
        N-by-3 array with the estimated gyroscope biases, in rad/s, if sensor
        data was given at construction.
    q : numpy.ndarray
        Current orientation: the 9D quaternion if a magnetometer sample was
        given in the last update, the 6D quaternion otherwise.
    b : numpy.ndarray
        Current estimate of the gyroscope bias, in rad/s.
    delta : float
        Current heading offset, in radians, between the 6D and the 9D
        orientations.
    rest_detected : bool
        Whether the sensor is currently detected at rest.
    mag_dist_detected : bool
        Whether the magnetic field is currently detected as disturbed.

    Raises
    ------
    ValueError
        When dimension of input arrays ``gyr``, ``acc`` or ``mag`` are not
        equal.

    Notes
    -----
    The estimated quaternions are in the Hamilton convention, with the scalar
    part first, and describe the orientation of the sensor frame with respect
    to the **ENU** earth frame (x pointing East, y North, and z Up). Thus,
    they rotate vectors from the sensor frame to the earth frame.

    The filter starts from the identity quaternion and converges within its
    time constants: the inclination during the first ``tau_acc`` seconds, and
    the heading during the first ``tau_mag`` seconds. No initial orientation
    ``q0`` is needed.

    The filter coefficients are computed from the sampling step and the
    tuning parameters when the object is created, so they cannot be changed
    afterwards. Create a new object to use other values.

    Examples
    --------
    Assuming we have 3-axis sensor data in N-by-3 arrays, sampled at 100 Hz,
    we can give them to the filter, and the estimated quaternions are stored
    in the attribute ``Q``:

    >>> from ahrs.filters import VQF
    >>> orientation = VQF(gyr=gyro_data, acc=acc_data)                  # 6D (IMU)
    >>> orientation.Q.shape
    (1000, 4)
    >>> orientation = VQF(gyr=gyro_data, acc=acc_data, mag=mag_data)    # 9D (MARG)

    The estimated gyroscope bias of each sample is stored in the attribute
    ``gyro_bias``:

    >>> orientation.gyro_bias.shape
    (1000, 3)

    A different sampling frequency is set with ``frequency`` (or its inverse
    ``Dt``), and the tuning parameters as keyword arguments:

    >>> orientation = VQF(gyr=gyro_data, acc=acc_data, frequency=400.0, tau_acc=1.0, rest_th_gyr=1.0)

    VQF keeps an internal state (besides the quaternion), so samples are
    processed one at a time with the method :meth:`update`, which returns the
    current orientation:

    .. code:: python

        orientation = VQF(frequency=100.0)
        Q = np.zeros((num_samples, 4))
        for t in range(num_samples):
            Q[t] = orientation.update(gyr=gyro_data[t], acc=acc_data[t], mag=mag_data[t])

    """
    def __init__(self,
            gyr: np.ndarray = None,
            acc: np.ndarray = None,
            mag: np.ndarray = None,
            frequency: float = 100.0,
            tau_acc: float = 3.0,
            tau_mag: float = 9.0,
            motion_bias_est: bool = True,
            rest_bias_est: bool = True,
            mag_dist_rejection: bool = True,
            **kwargs) -> None:
        self.gyr: np.ndarray = gyr
        self.acc: np.ndarray = acc
        self.mag: np.ndarray = mag
        self.frequency: float = frequency
        self.Dt: float = kwargs.pop('Dt', 1.0/self.frequency if self.frequency else 0.01)
        self.tau_acc: float = tau_acc
        self.tau_mag: float = tau_mag
        self.motion_bias_est: bool = motion_bias_est
        self.rest_bias_est: bool = rest_bias_est
        self.mag_dist_rejection: bool = mag_dist_rejection
        unknown_parameters = set(kwargs) - set(VQF_DEFAULT_PARAMETERS)
        if unknown_parameters:
            raise TypeError(f"Unknown parameter(s): {', '.join(sorted(unknown_parameters))}.")
        for name, default_value in VQF_DEFAULT_PARAMETERS.items():
            setattr(self, name, kwargs.get(name, default_value))
        self._assert_validity_of_inputs()
        self._set_coefficients()
        self.reset()
        # Estimate all orientations if sensor data is given
        if self.gyr is not None and self.acc is not None:
            self.Q, self.gyro_bias = self._compute_all()

    def _assert_validity_of_inputs(self) -> None:
        """Asserts the validity of the inputs."""
        for item in ['frequency', 'Dt', 'tau_acc', 'bias_forgetting_time', 'rest_filter_tau', 'mag_rejection_factor']:
            _assert_numerical_positive_variable(getattr(self, item), item)
        for item in VQF_DEFAULT_PARAMETERS:
            value = getattr(self, item)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Parameter '{item}' must be int or float. Got {type(value)}.")
        if isinstance(self.tau_mag, bool) or not isinstance(self.tau_mag, (int, float)):
            raise TypeError(f"Parameter 'tau_mag' must be int or float. Got {type(self.tau_mag)}.")
        for item in ['motion_bias_est', 'rest_bias_est', 'mag_dist_rejection']:
            if not isinstance(getattr(self, item), bool):
                raise TypeError(f"Parameter '{item}' must be a boolean. Got {type(getattr(self, item))}.")

    def _set_coefficients(self) -> None:
        """Computes the filter coefficients from the parameters and the sampling step."""
        Ts = self.Dt
        self._acc_lp_b, self._acc_lp_a = _filter_coefficients(self.tau_acc, Ts)
        self._k_mag = _gain_from_tau(self.tau_mag, Ts)
        # Bias covariances are scaled by 100 (in units of (0.01 °/s)^2) for numerical stability
        self._bias_p0 = (self.bias_sigma_init*100.0)**2
        # The system noise increases the variance from 0 to (0.1 °/s)^2 in bias_forgetting_time seconds
        self._bias_v = (0.1*100.0)**2*Ts/self.bias_forgetting_time
        p_motion = (self.bias_sigma_motion*100.0)**2
        self._bias_motion_w = p_motion**2/self._bias_v + p_motion
        self._bias_vertical_w = self._bias_motion_w/max(self.bias_vertical_forgetting_factor, 1e-10)
        p_rest = (self.bias_sigma_rest*100.0)**2
        self._bias_rest_w = p_rest**2/self._bias_v + p_rest
        self._rest_lp_b, self._rest_lp_a = _filter_coefficients(self.rest_filter_tau, Ts)
        self._k_mag_ref = _gain_from_tau(self.mag_ref_tau, Ts)
        if self.mag_current_tau > 0:
            self._mag_norm_dip_lp_b, self._mag_norm_dip_lp_a = _filter_coefficients(self.mag_current_tau, Ts)

    def reset(self) -> None:
        """Resets the state of the filter, as if it was just created."""
        self._q_gyr = np.array([1.0, 0.0, 0.0, 0.0])
        self._q_acc = np.array([1.0, 0.0, 0.0, 0.0])
        self.delta = 0.0
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.b = np.zeros(3)
        self._bias_P = self._bias_p0*np.eye(3)
        self.rest_detected = False
        self.mag_dist_detected = True
        # Low-pass filter states (NaN until initialized)
        self._acc_lp_state = np.full((2, 3), np.nan)
        self._motion_bias_R_lp_state = np.full((2, 9), np.nan)
        self._motion_bias_b_lp_state = np.full((2, 2), np.nan)
        self._rest_gyr_lp_state = np.full((2, 3), np.nan)
        self._rest_acc_lp_state = np.full((2, 3), np.nan)
        self._mag_norm_dip_lp_state = np.full((2, 2), np.nan)
        # Rest detection
        self._rest_t = 0.0
        self._rest_last_gyr_lp = np.zeros(3)
        # Magnetic heading correction and disturbance rejection
        self._k_mag_init = 1.0
        self._mag_ref_norm = 0.0
        self._mag_ref_dip = 0.0
        self._mag_undisturbed_t = 0.0
        self._mag_reject_t = self.mag_max_rejection_time
        self._mag_candidate_norm = -1.0
        self._mag_candidate_dip = 0.0
        self._mag_candidate_t = 0.0

    @property
    def quat_6d(self) -> np.ndarray:
        """Current 6D (magnetometer-free) orientation, with arbitrary heading."""
        return _quat_multiply(self._q_acc, self._q_gyr)

    @property
    def quat_9d(self) -> np.ndarray:
        """Current 9D orientation, with respect to the ENU frame."""
        return _quat_apply_delta(self.quat_6d, self.delta)

    def _compute_all(self) -> tuple:
        """
        Estimate the quaternions given all data.

        Attributes ``gyr``, ``acc`` and, optionally, ``mag`` must contain data.

        Returns
        -------
        Q : numpy.ndarray
            N-by-4 Array with all estimated quaternions, where N is the number
            of samples.
        B : numpy.ndarray
            N-by-3 Array with all estimated gyroscope biases.

        """
        _assert_numerical_iterable(self.gyr, 'Angular velocity vector')
        _assert_numerical_iterable(self.acc, 'Gravitational acceleration vector')
        self.gyr = np.array(self.gyr, dtype=float)
        self.acc = np.array(self.acc, dtype=float)
        if self.acc.shape != self.gyr.shape:
            raise ValueError("acc and gyr are not the same size")
        if self.gyr.ndim != 2 or self.gyr.shape[1] != 3:
            raise ValueError(f"gyr and acc must be N-by-3 arrays. Got {self.gyr.shape}")
        if self.mag is not None:
            _assert_numerical_iterable(self.mag, 'Geomagnetic field vector')
            self.mag = np.array(self.mag, dtype=float)
            if self.mag.shape != self.gyr.shape:
                raise ValueError("mag and gyr are not the same size")
        num_samples = len(self.gyr)
        Q = np.zeros((num_samples, 4))
        B = np.zeros((num_samples, 3))
        for t in range(num_samples):
            Q[t] = self._step(self.gyr[t], self.acc[t], None if self.mag is None else self.mag[t])
            B[t] = self.b
        return Q, B

    def update(self, gyr: np.ndarray, acc: np.ndarray, mag: np.ndarray = None) -> np.ndarray:
        """
        Update the orientation with a new sample.

        Parameters
        ----------
        gyr : numpy.ndarray
            Sample of tri-axial Gyroscope in rad/s.
        acc : numpy.ndarray
            Sample of tri-axial Accelerometer in m/s^2.
        mag : numpy.ndarray, default: None
            Sample of tri-axial Magnetometer, in any unit.

        Returns
        -------
        q : numpy.ndarray
            Estimated quaternion: the 9D orientation if ``mag`` is given, the
            6D orientation otherwise.

        Examples
        --------
        >>> orientation = VQF(frequency=100.0)
        >>> Q = np.zeros((num_samples, 4))
        >>> for t in range(num_samples):
        ...     Q[t] = orientation.update(gyr=gyro_data[t], acc=acc_data[t])

        """
        for item, name in [(gyr, 'gyr'), (acc, 'acc'), (mag, 'mag')]:
            if item is None and name == 'mag':
                continue
            _assert_numerical_iterable(item, name)
            if np.shape(item) != (3,):
                raise ValueError(f"{name} must be an array with 3 elements. Got shape {np.shape(item)}")
        return self._step(np.array(gyr, dtype=float), np.array(acc, dtype=float),
                          None if mag is None else np.array(mag, dtype=float))

    def _step(self, gyr: np.ndarray, acc: np.ndarray, mag: np.ndarray = None) -> np.ndarray:
        """Filter update with validated float arrays of 3 elements."""
        self._update_gyr(gyr)
        self._update_acc(acc)
        if mag is None:
            self.q = self.quat_6d
        else:
            self._update_mag(mag)
            self.q = self.quat_9d
        return self.q

    def _update_gyr(self, gyr: np.ndarray) -> None:
        """Rest detection and strapdown integration of the angular rate."""
        Ts = self.Dt
        if self.rest_bias_est or self.mag_dist_rejection:
            gyr_lp = _filter_vector(gyr, self.rest_filter_tau, Ts, self._rest_lp_b, self._rest_lp_a, self._rest_gyr_lp_state)
            deviation = gyr - gyr_lp
            squared_deviation = deviation.dot(deviation)
            bias_clip = math.radians(self.bias_clip)
            if squared_deviation >= math.radians(self.rest_th_gyr)**2 or np.max(np.abs(gyr_lp)) > bias_clip:
                self._rest_t = 0.0
                self.rest_detected = False
            self._rest_last_gyr_lp = gyr_lp
        # Strapdown integration of the bias-corrected angular rate
        gyr_no_bias = gyr - self.b
        gyr_norm = math.sqrt(gyr_no_bias.dot(gyr_no_bias))
        if gyr_norm > EPS:
            angle = gyr_norm*Ts
            s = math.sin(angle/2)/gyr_norm
            gyr_step = np.array([math.cos(angle/2), *(s*gyr_no_bias)])
            self._q_gyr = _normalize(_quat_multiply(self._q_gyr, gyr_step))

    def _update_acc(self, acc: np.ndarray) -> None:
        """Rest detection, inclination correction and gyroscope bias estimation."""
        if not acc.any():
            return      # Ignore [0, 0, 0] samples
        Ts = self.Dt
        if self.rest_bias_est:
            acc_lp = _filter_vector(acc, self.rest_filter_tau, Ts, self._rest_lp_b, self._rest_lp_a, self._rest_acc_lp_state)
            deviation = acc - acc_lp
            if deviation.dot(deviation) >= self.rest_th_acc**2:
                self._rest_t = 0.0
                self.rest_detected = False
            else:
                self._rest_t += Ts
                if self._rest_t >= self.rest_min_t:
                    self.rest_detected = True
        # Low-pass filter the acceleration in the almost inertial frame
        acc_inertial = _quat_rotate(self._q_gyr, acc)
        acc_lp = _filter_vector(acc_inertial, self.tau_acc, Ts, self._acc_lp_b, self._acc_lp_a, self._acc_lp_state)
        # Bring it to the inclination-corrected frame, and align it with the vertical axis
        acc_earth = _normalize(_quat_rotate(self._q_acc, acc_lp))
        q_w = math.sqrt((acc_earth[2] + 1)/2)
        if q_w > 1e-6:
            q_corr = np.array([q_w, 0.5*acc_earth[1]/q_w, -0.5*acc_earth[0]/q_w, 0.0])
        else:
            q_corr = np.array([0.0, 1.0, 0.0, 0.0])
        self._q_acc = _normalize(_quat_multiply(q_corr, self._q_acc))
        if self.motion_bias_est or self.rest_bias_est:
            self._update_bias(acc_earth)

    def _update_bias(self, acc_earth: np.ndarray) -> None:
        """Kalman filter update of the gyroscope bias estimate."""
        Ts = self.Dt
        bias_clip = math.radians(self.bias_clip)
        b = self.b
        w, x, y, z = self.quat_6d
        # Rotation matrix (row-major) of the 6D orientation
        R = np.array([
            1 - 2*y*y - 2*z*z, 2*(y*x - w*z), 2*(w*y + z*x),
            2*(w*z + y*x), 1 - 2*x*x - 2*z*z, 2*(y*z - x*w),
            2*(z*x - w*y), 2*(w*x + z*y), 1 - 2*x*x - 2*y*y])
        # Horizontal components of R*b
        bias_lp = np.array([R[0:3].dot(b), R[3:6].dot(b)])
        # Low-pass filter R and R*b like the accelerations
        R = _filter_vector(R, self.tau_acc, Ts, self._acc_lp_b, self._acc_lp_a, self._motion_bias_R_lp_state)
        bias_lp = _filter_vector(bias_lp, self.tau_acc, Ts, self._acc_lp_b, self._acc_lp_a, self._motion_bias_b_lp_state)
        # Measurement error and covariance
        if self.rest_detected and self.rest_bias_est:
            e = self._rest_last_gyr_lp - b
            R = np.eye(3)
            W = np.full(3, self._bias_rest_w)
        elif self.motion_bias_est:
            e = np.array([
                -acc_earth[1]/Ts + bias_lp[0] - R[0:3].dot(b),
                acc_earth[0]/Ts + bias_lp[1] - R[3:6].dot(b),
                -R[6:9].dot(b)])
            R = R.reshape((3, 3))
            W = np.array([self._bias_motion_w, self._bias_motion_w, self._bias_vertical_w])
        else:
            e = None
        # P = P + V (also when there is no measurement update)
        for i in range(3):
            if self._bias_P[i, i] < self._bias_p0:
                self._bias_P[i, i] += self._bias_v
        if e is not None:
            e = np.clip(e, -bias_clip, bias_clip)
            # K = P R^T (W + R P R^T)^-1
            K = self._bias_P @ R.T @ np.linalg.inv(np.diag(W) + R @ self._bias_P @ R.T)
            self.b = np.clip(b + K @ e, -bias_clip, bias_clip)
            self._bias_P = self._bias_P - K @ R @ self._bias_P

    def _update_mag(self, mag: np.ndarray) -> None:
        """Magnetic disturbance detection and heading correction."""
        if not mag.any():
            return      # Ignore [0, 0, 0] samples
        Ts = self.Dt
        mag_earth = _quat_rotate(self.quat_6d, mag)
        if self.mag_dist_rejection:
            self._detect_magnetic_disturbance(mag_earth)
        # Heading disagreement, wrapped to [-pi, pi]
        disagreement = math.atan2(mag_earth[0], mag_earth[1]) - self.delta
        if disagreement > np.pi:
            disagreement -= 2*np.pi
        elif disagreement < -np.pi:
            disagreement += 2*np.pi
        k = self._rejection_gain() if self.mag_dist_rejection else self._k_mag
        # Fast initial convergence: gain is at least 1/N during the first tau_mag seconds
        if self._k_mag_init != 0.0:
            k = max(k, self._k_mag_init)
            self._k_mag_init = self._k_mag_init/(self._k_mag_init + 1)
            if self._k_mag_init*self.tau_mag < Ts:
                self._k_mag_init = 0.0
        self.delta += k*disagreement
        if self.delta > np.pi:
            self.delta -= 2*np.pi
        elif self.delta < -np.pi:
            self.delta += 2*np.pi

    def _rejection_gain(self) -> float:
        """Heading correction gain, paused or reduced while the magnetic field is disturbed."""
        if not self.mag_dist_detected:
            self._mag_reject_t = max(self._mag_reject_t - self.mag_rejection_factor*self.Dt, 0.0)
            return self._k_mag
        if self._mag_reject_t <= self.mag_max_rejection_time:
            self._mag_reject_t += self.Dt
            return 0.0
        return self._k_mag/self.mag_rejection_factor

    def _detect_magnetic_disturbance(self, mag_earth: np.ndarray) -> None:
        """Compares the norm and dip angle of the magnetic field with the reference."""
        Ts = self.Dt
        norm = math.sqrt(mag_earth.dot(mag_earth))
        norm_dip = np.array([norm, -math.asin(mag_earth[2]/norm)])
        if self.mag_current_tau > 0:
            norm_dip = _filter_vector(norm_dip, self.mag_current_tau, Ts, self._mag_norm_dip_lp_b,
                                      self._mag_norm_dip_lp_a, self._mag_norm_dip_lp_state)
        dip_th = math.radians(self.mag_dip_th)
        # Disturbance detection
        if abs(norm_dip[0] - self._mag_ref_norm) < self.mag_norm_th*self._mag_ref_norm and \
                abs(norm_dip[1] - self._mag_ref_dip) < dip_th:
            self._mag_undisturbed_t += Ts
            if self._mag_undisturbed_t >= self.mag_min_undisturbed_time:
                self.mag_dist_detected = False
                self._mag_ref_norm += self._k_mag_ref*(norm_dip[0] - self._mag_ref_norm)
                self._mag_ref_dip += self._k_mag_ref*(norm_dip[1] - self._mag_ref_dip)
        else:
            self._mag_undisturbed_t = 0.0
            self.mag_dist_detected = True
        # Acceptance of a new magnetic field
        if abs(norm_dip[0] - self._mag_candidate_norm) < self.mag_norm_th*self._mag_candidate_norm and \
                abs(norm_dip[1] - self._mag_candidate_dip) < dip_th:
            gyr_lp_norm = math.sqrt(self._rest_last_gyr_lp.dot(self._rest_last_gyr_lp))
            if gyr_lp_norm >= math.radians(self.mag_new_min_gyr):
                self._mag_candidate_t += Ts
            self._mag_candidate_norm += self._k_mag_ref*(norm_dip[0] - self._mag_candidate_norm)
            self._mag_candidate_dip += self._k_mag_ref*(norm_dip[1] - self._mag_candidate_dip)
            if self.mag_dist_detected and (self._mag_candidate_t >= self.mag_new_time or (
                    self._mag_ref_norm == 0.0 and self._mag_candidate_t >= self.mag_new_first_time)):
                self._mag_ref_norm = self._mag_candidate_norm
                self._mag_ref_dip = self._mag_candidate_dip
                self.mag_dist_detected = False
                self._mag_undisturbed_t = self.mag_min_undisturbed_time
        else:
            self._mag_candidate_t = 0.0
            self._mag_candidate_norm = norm_dip[0]
            self._mag_candidate_dip = norm_dip[1]
