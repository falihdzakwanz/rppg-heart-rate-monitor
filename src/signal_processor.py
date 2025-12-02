"""
Signal Processor Module
Implements dual-window signal processing with adaptive filtering and BPM estimation
"""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks, butter, filtfilt
from collections import deque
import logging
import config
from utils import calculate_sqi, calculate_snr

logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    Processes rPPG signals with dual-window approach for fast and accurate BPM estimation
    """

    def __init__(self, fps):
        self.fps = fps

        # Calculate buffer sizes based on FPS
        self.fast_window_size = int(fps * config.WINDOW_FAST_DURATION)
        self.slow_window_size = int(fps * config.WINDOW_SLOW_DURATION)

        # Dual circular buffers
        self.buffer_fast = deque(maxlen=self.fast_window_size)
        self.buffer_slow = deque(maxlen=self.slow_window_size)

        # Timestamps for update intervals
        self.last_fast_update = 0
        self.last_slow_update = 0
        self.frame_count = 0

        # BPM estimates
        self.bpm_fast = None
        self.bpm_slow = None
        self.bpm_active = None  # Currently displayed BPM

        # Quality metrics
        self.sqi_fast = 0.0
        self.sqi_slow = 0.0
        self.snr_fast = 0.0
        self.snr_slow = 0.0
        self.confidence_fast = 0.0
        self.confidence_slow = 0.0

        # Temporal smoothing (EMA)
        self.bpm_ema = None
        self.ema_alpha = config.EMA_ALPHA if config.ENABLE_TEMPORAL_SMOOTHING else 1.0

        # Hold BPM during motion
        self.last_valid_bpm = None
        self.frames_holding = 0
        self.max_hold_frames = int(fps * config.MOTION_HOLD_DURATION)

        # Bandpass filter design
        self.design_bandpass_filter()

        logger.info(
            f"SignalProcessor initialized: FPS={fps}, FastWindow={self.fast_window_size}, SlowWindow={self.slow_window_size}"
        )

    def design_bandpass_filter(self):
        """
        Design Butterworth bandpass filter for physiological frequency range
        """
        nyquist = self.fps / 2.0
        low = config.BANDPASS_LOW / nyquist
        high = config.BANDPASS_HIGH / nyquist

        # Ensure frequencies are in valid range (0, 1)
        low = np.clip(low, 0.001, 0.999)
        high = np.clip(high, 0.001, 0.999)

        if high <= low:
            logger.error(f"Invalid filter range: low={low}, high={high}")
            high = low + 0.1

        try:
            self.b, self.a = butter(config.FILTER_ORDER, [low, high], btype="band")
            logger.debug(
                f"Bandpass filter designed: {config.BANDPASS_LOW}-{config.BANDPASS_HIGH} Hz"
            )
        except Exception as e:
            logger.error(f"Filter design failed: {e}")
            self.b, self.a = None, None

    def detrend_signal(self, signal_data, method="smoothness_priors"):
        """
        Remove baseline wander from signal

        Args:
            signal_data: Input signal
            method: 'smoothness_priors' or 'polynomial'

        Returns:
            detrended: Signal with baseline removed
        """
        if signal_data is None or len(signal_data) < 10:
            return signal_data

        signal_array = np.array(signal_data)

        if method == "polynomial":
            # Polynomial detrending
            x = np.arange(len(signal_array))
            coeffs = np.polyfit(x, signal_array, config.POLYNOMIAL_ORDER)
            trend = np.polyval(coeffs, x)
            detrended = signal_array - trend

        else:  # smoothness_priors (simple moving average baseline)
            # Use large window for baseline estimation
            window = min(len(signal_array) // 4, 50)
            if window < 3:
                window = 3

            # Calculate moving average as baseline
            kernel = np.ones(window) / window
            baseline = np.convolve(signal_array, kernel, mode="same")
            detrended = signal_array - baseline

        return detrended

    def apply_bandpass_filter(self, signal_data):
        """
        Apply bandpass filter to signal

        Args:
            signal_data: Input signal

        Returns:
            filtered: Bandpass filtered signal
        """
        if signal_data is None:
            return signal_data

        if self.b is None or self.a is None:
            logger.warning("Bandpass filter not available")
            return signal_data

        signal_array = np.array(signal_data)

        # Minimum length for filtfilt: 3 * (max(len(b), len(a)) - 1) + 1
        # For Butterworth order 4: typically needs ~30 samples minimum
        min_length = max(len(self.b), len(self.a)) * 3

        if len(signal_array) < min_length:
            logger.debug(
                f"Signal too short for filtering: {len(signal_array)} < {min_length}"
            )
            return signal_array

        try:
            # Zero-phase filtering with explicit padlen to avoid errors
            padlen = min(len(self.b) * 3, len(signal_array) // 2)
            filtered = filtfilt(self.b, self.a, signal_array, padlen=padlen)
            return filtered
        except Exception as e:
            logger.error(f"Filtering failed: {e}")
            return signal_array

    def process_signal(self, signal_data):
        """
        Complete signal processing pipeline

        Args:
            signal_data: Raw signal data

        Returns:
            processed: Processed signal
        """
        if signal_data is None or len(signal_data) < 10:
            return signal_data

        # Step 1: Detrending
        if config.USE_DETRENDING:
            detrended = self.detrend_signal(signal_data, config.DETRENDING_METHOD)
        else:
            detrended = signal_data

        # Step 2: Bandpass filtering
        filtered = self.apply_bandpass_filter(detrended)

        return filtered

    def estimate_bpm_fft(self, signal_data):
        """
        Estimate BPM using FFT peak detection

        Args:
            signal_data: Processed signal

        Returns:
            bpm: Estimated BPM
            confidence: Confidence score (0-1)
            freq_peak: Peak frequency in Hz
        """
        if signal_data is None or len(signal_data) < self.fps:
            return None, 0.0, 0.0

        signal_array = np.array(signal_data)

        # Calculate FFT
        fft_result = np.fft.rfft(signal_array)
        fft_magnitude = np.abs(fft_result)
        fft_freqs = np.fft.rfftfreq(len(signal_array), 1.0 / self.fps)

        # Focus on physiological frequency range
        valid_idx = np.where(
            (fft_freqs >= config.BANDPASS_LOW) & (fft_freqs <= config.BANDPASS_HIGH)
        )

        if len(valid_idx[0]) == 0:
            return None, 0.0, 0.0

        valid_freqs = fft_freqs[valid_idx]
        valid_magnitude = fft_magnitude[valid_idx]

        # Find peak frequency
        peak_idx = np.argmax(valid_magnitude)
        freq_peak = valid_freqs[peak_idx]

        # Convert to BPM
        bpm = freq_peak * 60.0

        # Calculate confidence based on peak prominence
        peak_magnitude = valid_magnitude[peak_idx]
        mean_magnitude = np.mean(valid_magnitude)

        if mean_magnitude > 0:
            prominence = peak_magnitude / mean_magnitude
            confidence = min(prominence / 10.0, 1.0)  # Normalize
        else:
            confidence = 0.0

        return bpm, confidence, freq_peak

    def estimate_bpm_peaks(self, signal_data):
        """
        Estimate BPM using time-domain peak detection

        Args:
            signal_data: Processed signal

        Returns:
            bpm: Estimated BPM
            confidence: Confidence score (0-1)
        """
        if signal_data is None or len(signal_data) < self.fps:
            return None, 0.0

        signal_array = np.array(signal_data)

        # Find peaks with minimum distance constraint
        min_distance = int(
            self.fps * 60.0 / config.BPM_MAX
        )  # Minimum samples between peaks

        try:
            peaks, properties = find_peaks(
                signal_array,
                distance=min_distance,
                prominence=np.std(signal_array) * 0.3,
            )

            if len(peaks) < 2:
                return None, 0.0

            # Calculate intervals between peaks
            peak_intervals = np.diff(peaks)

            # Remove outliers
            median_interval = np.median(peak_intervals)
            valid_intervals = peak_intervals[
                (peak_intervals > median_interval * 0.5)
                & (peak_intervals < median_interval * 1.5)
            ]

            if len(valid_intervals) == 0:
                return None, 0.0

            # Calculate mean interval
            mean_interval = np.mean(valid_intervals)

            # Convert to BPM
            bpm = (self.fps * 60.0) / mean_interval

            # Calculate confidence based on interval consistency
            std_interval = np.std(valid_intervals)
            if mean_interval > 0:
                cv = std_interval / mean_interval
                confidence = 1.0 - min(cv, 1.0)
            else:
                confidence = 0.0

            return bpm, confidence

        except Exception as e:
            logger.error(f"Peak detection failed: {e}")
            return None, 0.0

    def validate_bpm(self, bpm):
        """
        Validate BPM is within physiological range

        Args:
            bpm: BPM value to validate

        Returns:
            valid: True if BPM is valid
        """
        if bpm is None:
            return False

        return config.BPM_MIN <= bpm <= config.BPM_MAX

    def cross_validate_bpm(self, bpm_fft, bpm_peaks):
        """
        Cross-validate BPM estimates from different methods

        Args:
            bpm_fft: BPM from FFT
            bpm_peaks: BPM from peak detection

        Returns:
            validated: Best BPM estimate
            agreement: True if methods agree
        """
        if not config.ENABLE_CROSS_VALIDATION:
            return bpm_fft, False

        if bpm_fft is None and bpm_peaks is None:
            return None, False

        if bpm_fft is None:
            return bpm_peaks, False

        if bpm_peaks is None:
            return bpm_fft, False

        # Check agreement
        diff = abs(bpm_fft - bpm_peaks)
        agreement = diff < config.CROSS_VALIDATION_TOLERANCE

        if agreement:
            # Average if they agree
            validated = (bpm_fft + bpm_peaks) / 2.0
        else:
            # Use FFT as primary (usually more robust)
            validated = bpm_fft

        return validated, agreement

    def apply_temporal_smoothing(self, bpm):
        """
        Apply exponential moving average smoothing

        Args:
            bpm: Current BPM estimate

        Returns:
            smoothed: Smoothed BPM
        """
        if bpm is None:
            return self.bpm_ema

        if self.bpm_ema is None:
            self.bpm_ema = bpm
        else:
            self.bpm_ema = self.ema_alpha * bpm + (1 - self.ema_alpha) * self.bpm_ema

        return self.bpm_ema

    def update_buffer(self, signal_value):
        """
        Add new signal value to buffers

        Args:
            signal_value: New signal value
        """
        self.buffer_fast.append(signal_value)
        self.buffer_slow.append(signal_value)
        self.frame_count += 1
        
        # Debug logging every 30 frames
        if self.frame_count % 30 == 0:
            logger.debug(f"[BUFFER] frame_count={self.frame_count}, buffer_fast={len(self.buffer_fast)}, buffer_slow={len(self.buffer_slow)}, signal_value={signal_value:.4f}")

    def should_update_fast(self):
        """Check if fast window should be updated"""
        buffer_size = len(self.buffer_fast)
        min_required = int(
            self.fast_window_size * 0.5
        )  # Same as estimate_bpm threshold

        # Need enough data first
        if buffer_size < min_required:
            logger.debug(f"[FAST_CHECK] buffer_size={buffer_size} < min_required={min_required}, skip update")
            return False

        # Check update interval based on buffer fill count, not global frame count
        update_interval_frames = int(self.fps * config.UPDATE_INTERVAL_FAST)
        frames_since_update = self.frame_count - self.last_fast_update

        # Force update on first valid buffer
        if self.last_fast_update == 0 and buffer_size >= min_required:
            logger.info(f"[FAST_CHECK] FIRST UPDATE! buffer_size={buffer_size}, frame_count={self.frame_count}")
            return True

        should_update = frames_since_update >= update_interval_frames
        logger.debug(f"[FAST_CHECK] frames_since_update={frames_since_update}, interval={update_interval_frames}, should_update={should_update}")
        return should_update

    def should_update_slow(self):
        """Check if slow window should be updated"""
        buffer_size = len(self.buffer_slow)
        min_required = int(
            self.slow_window_size * 0.7
        )  # Same as estimate_bpm threshold

        # Need enough data first
        if buffer_size < min_required:
            return False

        # Check update interval
        update_interval_frames = int(self.fps * config.UPDATE_INTERVAL_SLOW)
        frames_since_update = self.frame_count - self.last_slow_update

        # Force update on first valid buffer
        if self.last_slow_update == 0 and buffer_size >= min_required:
            return True

        return frames_since_update >= update_interval_frames

    def estimate_bpm(self, window="fast"):
        """
        Estimate BPM from specified window

        Args:
            window: 'fast' or 'slow'

        Returns:
            bpm: Estimated BPM
            sqi: Signal quality index
            snr: Signal-to-noise ratio
            confidence: Confidence score
        """
        buffer = self.buffer_fast if window == "fast" else self.buffer_slow
        window_size = (
            self.fast_window_size if window == "fast" else self.slow_window_size
        )

        # Need at least 50% of window filled for fast, 70% for slow
        if window == "fast":
            min_required = int(window_size * 0.5)  # 5 seconds for fast window
        else:
            min_required = int(window_size * 0.7)  # 21 seconds for slow window

        if len(buffer) < min_required:
            logger.debug(
                f"[ESTIMATE_{window.upper()}] buffer filling: {len(buffer)}/{window_size} frames ({len(buffer)/window_size*100:.1f}%), need {min_required}"
            )
            return None, 0.0, 0.0, 0.0

        logger.info(f"[ESTIMATE_{window.upper()}] Starting estimation with {len(buffer)} frames")

        # Convert to array
        raw_signal = np.array(list(buffer))
        logger.debug(f"[ESTIMATE_{window.upper()}] raw_signal: mean={np.mean(raw_signal):.4f}, std={np.std(raw_signal):.4f}")

        # Process signal
        processed_signal = self.process_signal(raw_signal)
        logger.debug(f"[ESTIMATE_{window.upper()}] processed_signal: mean={np.mean(processed_signal):.4f}, std={np.std(processed_signal):.4f}")

        # Amplify signal to improve detection (normalize to better range)
        signal_std = np.std(processed_signal)
        if signal_std > 0:
            processed_signal = (
                processed_signal / signal_std * 0.1
            )  # Scale to reasonable amplitude

        # Calculate quality metrics
        sqi = calculate_sqi(processed_signal, self.fps)
        snr = calculate_snr(processed_signal)
        
        logger.debug(f"[ESTIMATE_{window.upper()}] Quality: SQI={sqi:.3f}, SNR={snr:.1f}dB, thresholds: SQI>{config.SQI_THRESHOLD_LOW}, SNR>{config.SNR_THRESHOLD}")

        # Check if quality is sufficient
        if sqi < config.SQI_THRESHOLD_LOW or snr < config.SNR_THRESHOLD:
            logger.warning(f"[ESTIMATE_{window.upper()}] Quality too low: SQI={sqi:.3f}, SNR={snr:.1f}dB")
            return None, sqi, snr, 0.0

        # Estimate BPM using both methods
        bpm_fft, conf_fft, freq_peak = self.estimate_bpm_fft(processed_signal)
        bpm_peaks, conf_peaks = self.estimate_bpm_peaks(processed_signal)
        
        logger.debug(f"[ESTIMATE_{window.upper()}] FFT: BPM={bpm_fft}, conf={conf_fft:.3f}")
        logger.debug(f"[ESTIMATE_{window.upper()}] Peaks: BPM={bpm_peaks}, conf={conf_peaks:.3f}")

        # Cross-validate
        bpm, agreement = self.cross_validate_bpm(bpm_fft, bpm_peaks)
        logger.debug(f"[ESTIMATE_{window.upper()}] Cross-validation: BPM={bpm}, agreement={agreement}")

        # Validate physiological range
        if not self.validate_bpm(bpm):
            logger.warning(f"[ESTIMATE_{window.upper()}] BPM out of range: {bpm}")
            return None, sqi, snr, 0.0

        # Calculate combined confidence
        confidence = (conf_fft + conf_peaks) / 2.0 if agreement else conf_fft
        
        logger.info(f"[ESTIMATE_{window.upper()}] ✓ FINAL: BPM={bpm:.2f}, conf={confidence:.3f}")

        return bpm, sqi, snr, confidence
        bpm_fft, conf_fft, _ = self.estimate_bpm_fft(processed_signal)
        bpm_peaks, conf_peaks = self.estimate_bpm_peaks(processed_signal)

        # Cross-validate
        bpm, agreement = self.cross_validate_bpm(bpm_fft, bpm_peaks)

        # Validate physiological range
        if not self.validate_bpm(bpm):
            return None, sqi, snr, 0.0

        # Calculate combined confidence
        confidence = (conf_fft + conf_peaks) / 2.0 if agreement else conf_fft

        return bpm, sqi, snr, confidence

    def update_estimates(self):
        """
        Update BPM estimates for fast and slow windows

        Returns:
            results: Dictionary with all estimates and metrics
        """
        results = {
            "bpm_fast": self.bpm_fast,
            "bpm_slow": self.bpm_slow,
            "bpm_active": self.bpm_active,
            "sqi_fast": self.sqi_fast,
            "sqi_slow": self.sqi_slow,
            "snr_fast": self.snr_fast,
            "snr_slow": self.snr_slow,
            "confidence_fast": self.confidence_fast,
            "confidence_slow": self.confidence_slow,
            "updated": False,
        }

        updated = False

        # Update fast window
        if self.should_update_fast():
            logger.info(f"[UPDATE_FAST] Attempting BPM estimation, buffer_size={len(self.buffer_fast)}")
            bpm, sqi, snr, conf = self.estimate_bpm("fast")

            if bpm is not None:
                self.bpm_fast = self.apply_temporal_smoothing(bpm)
                self.sqi_fast = sqi
                self.snr_fast = snr
                self.confidence_fast = conf
                updated = True
                logger.info(f"[UPDATE_FAST] SUCCESS! BPM={self.bpm_fast:.2f}, SQI={sqi:.3f}, SNR={snr:.1f}dB, conf={conf:.3f}")
            else:
                logger.warning(f"[UPDATE_FAST] FAILED! BPM=None, SQI={sqi:.3f}, SNR={snr:.1f}dB")

            self.last_fast_update = self.frame_count
            logger.debug(f"[UPDATE_FAST] last_fast_update set to {self.last_fast_update}")

        # Update slow window
        if self.should_update_slow():
            bpm, sqi, snr, conf = self.estimate_bpm("slow")

            if bpm is not None:
                self.bpm_slow = bpm  # No smoothing for slow (already stable)
                self.sqi_slow = sqi
                self.snr_slow = snr
                self.confidence_slow = conf
                updated = True

            self.last_slow_update = self.frame_count

        # Intelligent switching between fast and slow
        self.select_active_bpm()

        results.update(
            {
                "bpm_fast": self.bpm_fast,
                "bpm_slow": self.bpm_slow,
                "bpm_active": self.bpm_active,
                "sqi_fast": self.sqi_fast,
                "sqi_slow": self.sqi_slow,
                "snr_fast": self.snr_fast,
                "snr_slow": self.snr_slow,
                "confidence_fast": self.confidence_fast,
                "confidence_slow": self.confidence_slow,
                "updated": updated,
            }
        )

        return results

    def select_active_bpm(self):
        """
        Select which BPM estimate to display based on quality metrics
        """
        # Priority: slow window if high quality, otherwise fast
        if self.bpm_slow is not None and self.sqi_slow > config.SQI_THRESHOLD_HIGH:
            self.bpm_active = self.bpm_slow
        elif self.bpm_fast is not None:
            self.bpm_active = self.bpm_fast
        elif self.bpm_slow is not None:
            self.bpm_active = self.bpm_slow
        # else keep previous active BPM

    def handle_motion(self, motion_detected):
        """
        Handle BPM display during motion

        Args:
            motion_detected: True if motion is detected

        Returns:
            display_bpm: BPM to display (held value or None)
            holding: True if holding previous value
        """
        if motion_detected:
            # Hold last valid BPM
            if self.bpm_active is not None:
                self.last_valid_bpm = self.bpm_active
                self.frames_holding = 0

            self.frames_holding += 1

            # Check if exceeded max hold duration
            if self.frames_holding > self.max_hold_frames:
                return None, False  # Stop displaying

            return self.last_valid_bpm, True
        else:
            # Resume normal operation
            self.frames_holding = 0
            return self.bpm_active, False

    def clear_buffers(self):
        """Clear all signal buffers and reset update trackers"""
        self.buffer_fast.clear()
        self.buffer_slow.clear()
        # Don't reset frame_count (global counter), only reset update timestamps
        self.last_fast_update = (
            self.frame_count
        )  # Set to current so next update requires interval
        self.last_slow_update = self.frame_count
        # Reset BPM estimates
        self.bpm_fast = None
        self.bpm_slow = None
        self.bpm_active = None
        self.bpm_ema = None
        logger.info("Signal buffers cleared")

    def get_raw_signals(self):
        """
        Get raw signal data for visualization

        Returns:
            fast_signal: Fast window signal
            slow_signal: Slow window signal
        """
        fast_signal = (
            np.array(list(self.buffer_fast)) if len(self.buffer_fast) > 0 else None
        )
        slow_signal = (
            np.array(list(self.buffer_slow)) if len(self.buffer_slow) > 0 else None
        )

        return fast_signal, slow_signal

    def get_processed_signals(self):
        """
        Get processed signal data for visualization

        Returns:
            fast_processed: Processed fast window signal
            slow_processed: Processed slow window signal
        """
        fast_raw, slow_raw = self.get_raw_signals()

        fast_processed = self.process_signal(fast_raw) if fast_raw is not None else None
        slow_processed = self.process_signal(slow_raw) if slow_raw is not None else None

        return fast_processed, slow_processed

    def get_fft_spectrum(self, window="fast"):
        """
        Get FFT spectrum for visualization

        Args:
            window: 'fast' or 'slow'

        Returns:
            freqs: Frequency array
            magnitude: Magnitude array
            peak_freq: Peak frequency in Hz
        """
        _, processed = self.get_processed_signals()
        signal_data = processed if window == "slow" else _

        if signal_data is None or len(signal_data) < self.fps:
            return None, None, None

        # Calculate FFT
        fft_result = np.fft.rfft(signal_data)
        magnitude = np.abs(fft_result)
        freqs = np.fft.rfftfreq(len(signal_data), 1.0 / self.fps)

        # Find peak in physiological range
        valid_idx = np.where(
            (freqs >= config.BANDPASS_LOW) & (freqs <= config.BANDPASS_HIGH)
        )

        if len(valid_idx[0]) > 0:
            valid_mag = magnitude[valid_idx]
            peak_idx = valid_idx[0][np.argmax(valid_mag)]
            peak_freq = freqs[peak_idx]
        else:
            peak_freq = None

        return freqs, magnitude, peak_freq
