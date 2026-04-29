"""
har_inference.py — On-device inference module (runs inside Chaquopy)
====================================================================
Loads best_model_v3.pkl and provides predict() function that:
  1. Accepts raw sensor arrays (256 samples × 13 channels + baro_cumulative)
  2. Extracts 117 features matching the training pipeline exactly
  3. Scales features with the bundled StandardScaler (BUG FIX 3)
  4. Runs hierarchical classification (Stage 1 + Stage 2)
  5. Returns predicted label + confidence scores

Called from Kotlin via Chaquopy's Python-Java bridge.
"""

import numpy as np
from scipy import signal, stats
from scipy.fft import fft, fftfreq
import pickle
import os
import traceback

# ─── Configuration (must match training pipeline v3) ────────────────────────
RESAMPLE_HZ = 50
WINDOW_SIZE = 256
FREQ_BANDS = [(0, 1), (1, 3), (3, 5), (5, 25)]

# Butterworth low-pass for barometer: 2nd order, 1 Hz cutoff at 50 Hz
_BARO_B, _BARO_A = signal.butter(2, 1.0, fs=RESAMPLE_HZ, btype='low')

# ─── Globals ────────────────────────────────────────────────────────────────
_model = None
_scaler = None          # BUG FIX 3: was missing — raw features were fed unscaled
_label_encoder = None   # Decodes integer predictions → string labels
_feature_names = None
_class_names = []       # NEW: expose model.classes_ so Kotlin can verify bar order
_is_loaded = False
_load_error = None
_baro_history = []      # NEW: keep track of past barometer means for stair validation
_current_state = None   # NEW: tracks the locked state for hysteresis

# Channel indices in the raw 13-channel input
ACC_X, ACC_Y, ACC_Z = 0, 1, 2
GYR_X, GYR_Y, GYR_Z = 3, 4, 5
MAG_X, MAG_Y, MAG_Z = 6, 7, 8
RV_X, RV_Y, RV_Z = 9, 10, 11
BARO = 12


# ─── Model Loading ─────────────────────────────────────────────────────────

def load_model(model_path):
    """Load best_model_v3.pkl. Call once at app start."""
    global _model, _scaler, _label_encoder, _feature_names, _class_names, _is_loaded, _load_error
    try:
        with open(model_path, 'rb') as f:
            bundle = pickle.load(f)

        _model = bundle['classifier']

        # BUG FIX 3: load and store the scaler so features are properly
        # normalised at inference time, matching what was done during training.
        # The original code silently dropped bundle['scaler'] here, which meant
        # predict() was feeding raw (un-scaled) features into the model.
        _scaler = bundle['scaler']

        # Load label encoder to decode integer predictions → string labels
        _label_encoder = bundle.get('label_encoder', None)

        _feature_names = bundle.get('feature_names', [])

        # Expose class order from the fitted model so Kotlin can verify that
        # DISPLAY_CLASSES in MainActivity matches the predict_proba column order.
        # Expose human-readable class names. If we have a label encoder,
        # use it to decode the integer classes; otherwise fall back to str().
        try:
            if _label_encoder is not None:
                _class_names = [str(c) for c in _label_encoder.classes_]
            else:
                _class_names = [str(c) for c in _model.classes_]
        except AttributeError:
            _class_names = []

        _is_loaded = True
        _load_error = None
        return (
            f"OK: {bundle.get('model_name', 'unknown')}, "
            f"{len(_feature_names)} features, "
            f"classes={_class_names}"
        )
    except Exception as e:
        _is_loaded = False
        _load_error = str(e)
        return f"ERROR: {e}"


def is_loaded():
    return _is_loaded


def get_load_error():
    return _load_error or ""


def get_feature_count():
    return len(_feature_names) if _feature_names else 0


def get_class_names():
    """
    Returns the class label list in the order used by predict_proba columns.
    Kotlin should compare this against DISPLAY_CLASSES to verify bar mapping.
    """
    return _class_names


# ─── Feature Extraction (exact port of training pipeline v3) ───────────────

def _time_domain_features(sig):
    """4 features: mean, variance, std, mean_crossing_rate."""
    mean_val = float(np.mean(sig))
    return [
        mean_val,
        float(np.var(sig)),
        float(np.std(sig)),
        float(np.sum(np.diff(np.sign(sig - mean_val)) != 0) / len(sig)),
    ]


def _spectral_features(sig, fs=RESAMPLE_HZ):
    """9 features: peak_freq, band_energy_B1..B4, 3 ratios, spectral_entropy."""
    n = len(sig)
    freqs = fftfreq(n, d=1/fs)[:n//2]
    spectrum = np.abs(fft(sig))[:n//2]
    spectrum_norm = spectrum / (spectrum.sum() + 1e-9)

    feats = []
    # Peak frequency
    feats.append(float(freqs[np.argmax(spectrum)]) if len(freqs) > 0 else 0.0)

    # Band energies B1–B4
    band_energies = []
    for lo, hi in FREQ_BANDS:
        mask = (freqs > lo) & (freqs <= hi)
        energy = float(np.sum(spectrum[mask] ** 2))
        feats.append(energy)
        band_energies.append(energy)

    # Band ratios
    feats.append(band_energies[0] / (band_energies[1] + 1e-9))
    feats.append(band_energies[2] / (band_energies[3] + 1e-9))
    feats.append((band_energies[0] + band_energies[1]) /
                 (band_energies[2] + band_energies[3] + 1e-9))

    # Spectral entropy
    feats.append(float(stats.entropy(spectrum_norm + 1e-9)))

    return feats


def _extract_features(raw, baro_cumulative):
    """
    Extract 117 features from one window.

    Args:
        raw: numpy array [256, 13] — 13 raw sensor channels
        baro_cumulative: numpy array [256] — session-relative pressure offset

    Returns:
        numpy array [117] — feature vector in training order
    """
    features = []

    # ── ACCELEROMETER: gravity projection ────────────────────────────────
    accel = raw[:, ACC_X:ACC_Z+1]  # [256, 3]
    gravity_est = accel.mean(axis=0)
    g_norm = gravity_est / (np.linalg.norm(gravity_est) + 1e-9)

    n = len(accel)
    vert = np.zeros(n)
    horiz = np.zeros(n)
    for i in range(n):
        v_i = np.dot(accel[i], g_norm)
        h_vec = accel[i] - v_i * g_norm
        vert[i] = v_i
        horiz[i] = np.linalg.norm(h_vec)

    accel_mag = np.linalg.norm(accel, axis=1)

    # accel_vertical: 4 TD + 9 spectral = 13
    features.extend(_time_domain_features(vert))
    features.extend(_spectral_features(vert))

    # accel_horiz: 4 TD + 9 spectral = 13
    features.extend(_time_domain_features(horiz))
    features.extend(_spectral_features(horiz))

    # accel_mag: 4 TD + 9 spectral = 13
    features.extend(_time_domain_features(accel_mag))
    features.extend(_spectral_features(accel_mag))

    # accel_cross_corr: 1
    if np.std(vert) > 1e-6 and np.std(horiz) > 1e-6:
        features.append(float(np.corrcoef(vert, horiz)[0, 1]))
    else:
        features.append(0.0)

    # Vertical accel asymmetry: 5
    vert_mean = np.mean(vert)
    pos_peaks = vert[vert > vert_mean]
    neg_peaks = vert[vert < vert_mean]
    features.append(float(pos_peaks.mean()) if len(pos_peaks) > 0 else 0.0)
    features.append(float(neg_peaks.mean()) if len(neg_peaks) > 0 else 0.0)
    features.append(features[-2] + features[-1])  # asymmetry = pos_mean + neg_mean
    features.append(float(pos_peaks.std()) if len(pos_peaks) > 1 else 0.0)
    features.append(float(neg_peaks.std()) if len(neg_peaks) > 1 else 0.0)

    # ── GYROSCOPE: per-axis (TD+spectral) + magnitude (TD only) ─────────
    for col in [GYR_X, GYR_Y, GYR_Z]:
        sig = raw[:, col]
        features.extend(_time_domain_features(sig))
        features.extend(_spectral_features(sig))

    gyro_mag = np.linalg.norm(raw[:, GYR_X:GYR_Z+1], axis=1)
    features.extend(_time_domain_features(gyro_mag))

    # ── MAGNETOMETER: per-axis (TD only) + magnitude (var, mean) ────────
    for col in [MAG_X, MAG_Y, MAG_Z]:
        sig = raw[:, col]
        features.extend(_time_domain_features(sig))

    mag_mag = np.linalg.norm(raw[:, MAG_X:MAG_Z+1], axis=1)
    features.append(float(np.var(mag_mag)))
    features.append(float(np.mean(mag_mag)))

    # ── ROTATION VECTOR: per-axis (mean, var) ───────────────────────────
    for col in [RV_X, RV_Y, RV_Z]:
        sig = raw[:, col]
        features.append(float(np.mean(sig)))
        features.append(float(np.var(sig)))

    # ── BAROMETER: Butterworth filtered features ────────────────────────
    baro_raw = raw[:, BARO]
    try:
        baro_filt = signal.filtfilt(_BARO_B, _BARO_A, baro_raw)
    except Exception:
        baro_filt = baro_raw  # fallback if filtfilt fails on short/constant data

    features.append(float(np.var(baro_filt)))                          # baro__variance
    slope = np.polyfit(np.arange(len(baro_filt)), baro_filt, 1)[0]
    features.append(float(slope) * RESAMPLE_HZ)                       # baro__trend (hPa/s)
    baro_diff = np.diff(baro_filt)
    features.append(float(np.mean(baro_diff)))                         # baro__diff_mean
    features.append(float(np.var(baro_diff)))                          # baro__diff_variance

    # ── BAROMETER CUMULATIVE: session-relative offset features ──────────
    baro_cum = baro_cumulative
    features.append(float(np.mean(baro_cum)))                          # cum_mean
    features.append(float(baro_cum[0]))                                # cum_start
    features.append(float(baro_cum[-1]))                               # cum_end
    cum_slope = np.polyfit(np.arange(len(baro_cum)), baro_cum, 1)[0]
    features.append(float(cum_slope) * RESAMPLE_HZ)                   # cum_trend
    features.append(float(baro_cum.max() - baro_cum.min()))            # cum_range

    # ── Replace NaN/Inf ─────────────────────────────────────────────────
    result = np.array(features, dtype=np.float32)
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return result


# ─── Admission Control ──────────────────────────────────────────────────────

def admission_control(accel_3col):
    """
    Returns True if window should be processed.
    Skip if max(std per accel axis) < 1e-4 (pure noise / static).
    """
    accel = np.array(accel_3col)
    if accel.ndim == 1:
        return True
    return float(accel.std(axis=0).max()) >= 1e-4


# ─── Inference ──────────────────────────────────────────────────────────────

def predict(raw_data_flat, baro_cumulative_flat, num_samples=256, num_channels=13):
    """
    Full pipeline: admission control → feature extraction → scale → predict.

    Args:
        raw_data_flat: flat list/array of length num_samples * num_channels (row-major)
        baro_cumulative_flat: flat list/array of length num_samples
        num_samples: window size (256)
        num_channels: sensor channels (13)

    Returns:
        dict with keys: 'label', 'confidence', 'scores_list', 'feature_count', 'error'
    """
    if not _is_loaded:
        return {'label': 'ERROR', 'confidence': 0.0, 'scores_list': [],
                'feature_count': 0, 'error': 'Model not loaded'}

    try:
        num_samples = int(num_samples)
        num_channels = int(num_channels)

        # Convert Java float[] → numpy directly (Chaquopy arrays support the buffer protocol)
        raw = np.array(raw_data_flat, dtype=np.float32).reshape(num_samples, num_channels)
        baro_cum = np.array(baro_cumulative_flat, dtype=np.float32)

        # Update barometer history for stair trend validation
        global _baro_history
        _baro_history.append(float(np.mean(baro_cum)))
        if len(_baro_history) > 5:
            _baro_history.pop(0)

        # Admission control
        accel = raw[:, ACC_X:ACC_Z+1]
        if accel.std(axis=0).max() < 1e-4:
            return {'label': 'SKIP', 'confidence': 0.0, 'scores_list': [],
                    'feature_count': 0, 'error': 'Admission control: static window'}

        # Feature extraction (117 features)
        features = _extract_features(raw, baro_cum)

        # BUG FIX 3: scale features before prediction.
        # Training ran StandardScaler.fit_transform() before fitting the model,
        # so inference must apply the same transform. Without this, each feature
        # is on a wildly different scale and predictions are garbage even when
        # the model loads successfully.
        X = features.reshape(1, -1)
        X_scaled = _scaler.transform(X)

        pred = _model.predict(X_scaled)
        raw_pred = pred[0]

        # Confidence — try predict_proba, fall back to 1.0
        confidence = 1.0
        scores_list = []
        try:
            proba = _model.predict_proba(X_scaled)
            scores_list = proba[0].tolist()
            
            # Force raw_pred to match the argmax of predict_proba so the
            # predicted label always agrees with the highest confidence bar.
            best_idx = int(np.argmax(scores_list))
            raw_pred = _model.classes_[best_idx]
            confidence = float(scores_list[best_idx])
            
            # --- Apply Hysteresis (State Lock) ---
            global _current_state
            if _current_state is None:
                _current_state = raw_pred
                
            HYSTERESIS_THRESHOLD = 0.60
            if raw_pred != _current_state:
                if confidence < HYSTERESIS_THRESHOLD:
                    # Reject state change, lock to current state
                    try:
                        locked_idx = list(_model.classes_).index(_current_state)
                        # Swap scores to make the locked state visually win in the UI bars
                        temp = scores_list[best_idx]
                        scores_list[best_idx] = scores_list[locked_idx]
                        scores_list[locked_idx] = temp
                        
                        raw_pred = _current_state
                        best_idx = locked_idx
                        confidence = float(scores_list[best_idx])
                    except ValueError:
                        _current_state = raw_pred
                else:
                    # Confident enough to change state
                    _current_state = raw_pred
                    
        except (AttributeError, NotImplementedError):
            confidence = 1.0
            scores_list = []

        # The model was trained with LabelEncoder so classes_ are integers [0,1,2,3].
        # Decode back to string label using the label_encoder from the bundle.
        if _label_encoder is not None:
            try:
                label = str(_label_encoder.inverse_transform([int(raw_pred)])[0])
            except Exception:
                label = str(raw_pred)
        else:
            label = str(raw_pred)

        # --- Apply double verification for STATIONARY ---
        # If the model predicts STATIONARY, verify against actual accelerometer changes.
        if label == "STATIONARY" and len(scores_list) > 0:
            accel = raw[:, ACC_X:ACC_Z+1]
            accel_mag = np.linalg.norm(accel, axis=1)
            accel_std = float(np.std(accel_mag))
            
            # "Not enough changes" / "no movement" threshold.
            # An accel_std < 0.1 m/s^2 represents a device held very steady or resting.
            # An accel_std >= 0.3 m/s^2 represents definite active movement.
            is_genuinely_stationary = (accel_std < 0.1)
            
            is_valid_stationary = True
            # Reject if there is definite movement, regardless of confidence
            if accel_std >= 0.3:
                is_valid_stationary = False
            # Or reject if confidence is low AND it's not genuinely stationary
            elif confidence < 0.55 and not is_genuinely_stationary:
                is_valid_stationary = False
                
            if not is_valid_stationary:
                try:
                    # Find which index in predict_proba corresponds to STATIONARY
                    stat_idx = -1
                    for i, cls_val in enumerate(_model.classes_):
                        if _label_encoder is not None:
                            cls_str = str(_label_encoder.inverse_transform([int(cls_val)])[0])
                        else:
                            cls_str = str(cls_val)
                        if cls_str == "STATIONARY":
                            stat_idx = i
                            break
                    
                    if stat_idx != -1:
                        # Exclude STATIONARY from the scores
                        scores_copy = list(scores_list)
                        scores_copy[stat_idx] = -1.0
                        
                        # Find the new best class
                        best_idx = int(np.argmax(scores_copy))
                        best_raw_pred = _model.classes_[best_idx]
                        
                        # Update label and confidence
                        confidence = float(scores_copy[best_idx])
                        if _label_encoder is not None:
                            label = str(_label_encoder.inverse_transform([int(best_raw_pred)])[0])
                        else:
                            label = str(best_raw_pred)
                except Exception:
                    pass # Fallback to original prediction if this fails

        # --- Apply barometer trend check for STAIRS ---
        # Reject STAIRS UP / STAIRS DOWN if barometer history doesn't support it.
        # We look at the change over the stored history (up to 5 windows, ~10-15 seconds)
        if label in ["STAIRS UP", "STAIRS DOWN"] and len(_baro_history) >= 3:
            # Calculate the trend: current mean minus the oldest mean in history
            baro_diff = _baro_history[-1] - _baro_history[0]
            
            # Pressure DECREASES when going UP (higher altitude = lower pressure)
            # Pressure INCREASES when going DOWN (lower altitude = higher pressure)
            # Threshold of 0.015 hPa roughly corresponds to 12 cm change
            TREND_THRESHOLD = 0.015
            
            is_valid_stair = True
            if label == "STAIRS UP" and baro_diff > -TREND_THRESHOLD:
                is_valid_stair = False
            elif label == "STAIRS DOWN" and baro_diff < TREND_THRESHOLD:
                is_valid_stair = False
                
            if not is_valid_stair:
                # Reject the stair prediction and fallback to the next best non-stair class
                if len(scores_list) > 0:
                    scores_copy = list(scores_list)
                    
                    # Zero out the stair probabilities
                    for i, cls_val in enumerate(_model.classes_):
                        if _label_encoder is not None:
                            cls_str = str(_label_encoder.inverse_transform([int(cls_val)])[0])
                        else:
                            cls_str = str(cls_val)
                        if cls_str in ["STAIRS UP", "STAIRS DOWN"]:
                            scores_copy[i] = 0.0
                            
                    best_idx = int(np.argmax(scores_copy))
                    best_raw_pred = _model.classes_[best_idx]
                    
                    confidence = float(scores_copy[best_idx])
                    if _label_encoder is not None:
                        label = str(_label_encoder.inverse_transform([int(best_raw_pred)])[0])
                    else:
                        label = str(best_raw_pred)
                    
                    # Update scores_list so UI reflects the overridden prediction
                    total_score = sum(scores_copy)
                    if total_score > 0:
                        scores_list = [s / total_score for s in scores_copy]

        return {
            'label': label,
            'confidence': confidence,
            'scores_list': scores_list,
            'feature_count': len(features),
            'error': None
        }
    except Exception as e:
        tb = traceback.format_exc()
        return {
            'label': 'ERROR',
            'confidence': 0.0,
            'scores_list': [],
            'feature_count': 0,
            'error': f'{type(e).__name__}: {str(e)}\n{tb}'
        }

