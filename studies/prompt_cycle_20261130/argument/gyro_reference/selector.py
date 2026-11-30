"""Unlabelled scale choice from a known-unit gyroscope and paired source measurements."""
import numpy as np

G = 9.80665


def _log_rms(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] != 6 or x.shape[2] == 0:
        raise ValueError('Expected nonempty windows with shape (N,6,T)')
    if not np.isfinite(x).all():
        raise ValueError('Sensor data must be finite')
    return tuple(np.log(np.maximum(np.sqrt(np.mean(v*v, axis=(1,2))),1e-12))
                 for v in (x[:,:3],x[:,3:]))


def fit_reference(source_si):
    """Return log acceleration and gyroscope RMS for corresponding SI source windows."""
    return _log_rms(source_si)


def scale_scores(reference, target_received):
    """Return candidate loss for incoming units under factors 1 and 9.80665."""
    source_acc, source_gyro = reference
    acc, gyro = _log_rms(target_received)
    expected = []
    for v in gyro:
        nearby = np.argsort(np.abs(source_gyro-v),kind='stable')[:64]
        expected.append(np.median(source_acc[nearby]))
    residual = np.median(acc-np.asarray(expected))
    return {factor: float(abs(residual+np.log(factor))) for factor in (1.0,G)}


def choose_scale(reference, target_received):
    """Choose a multiplier for only the three incoming accelerometer channels."""
    scores = scale_scores(reference,target_received)
    return min(scores,key=scores.get)


def fit_ratio(source_si):
    """Return one source scalar: median log(acceleration RMS / angular-rate RMS)."""
    acc, gyro = _log_rms(source_si)
    return float(np.median(acc-gyro))


def choose_ratio(source_log_ratio, target_received):
    """Choose scale from a target batch and the scalar returned by fit_ratio."""
    acc, gyro = _log_rms(target_received)
    residual = np.median(acc-gyro)-source_log_ratio
    return min((1.0,G),key=lambda factor: abs(residual+np.log(factor)))
