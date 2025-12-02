"""
Utility functions for rPPG system
Includes logging setup and helper functions
"""

import logging
from logging.handlers import RotatingFileHandler
import os
from datetime import datetime
import csv
import numpy as np


def setup_logging(
    log_level_str="INFO", log_dir="logs", max_bytes=5 * 1024 * 1024, backup_count=3
):
    """
    Setup structured logging system with rotating file handler

    Args:
        log_level_str: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
        log_dir: Directory to store log files
        max_bytes: Maximum size of each log file before rotation
        backup_count: Number of backup log files to keep

    Returns:
        log_file: Path to the current log file
    """
    # Create logs directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Session log file with timestamp
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"rppg_session_{session_time}.log")

    # Convert string level to logging constant
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    # Configure formatter with detailed information
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(threadName)-15s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Rotating file handler (prevents huge log files)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    # Console handler for important messages (WARNING and above)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)

    # Configure root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Log the startup
    logging.info("=" * 80)
    logging.info(f"rPPG System Started - Session: {session_time}")
    logging.info(f"Log file: {log_file}")
    logging.info(f"Log level: {log_level_str}")
    logging.info("=" * 80)

    return log_file


class SignalDataLogger:
    """
    CSV logger for saving raw signal data for post-analysis
    """

    def __init__(self, log_dir="logs", enabled=False):
        self.enabled = enabled
        if not enabled:
            self.file = None
            self.writer = None
            return

        os.makedirs(log_dir, exist_ok=True)
        session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(log_dir, f"signal_data_{session_time}.csv")

        self.file = open(filepath, "w", newline="")
        self.writer = csv.writer(self.file)

        # Write header
        self.writer.writerow(
            [
                "timestamp",
                "raw_signal",
                "filtered_signal",
                "bpm_fast",
                "bpm_slow",
                "bpm_active",
                "sqi",
                "snr",
                "motion_flag",
                "lighting_status",
            ]
        )

        logging.info(f"Signal data logger initialized: {filepath}")

    def log_data(
        self,
        timestamp,
        raw_signal,
        filtered_signal,
        bpm_fast,
        bpm_slow,
        bpm_active,
        sqi,
        snr,
        motion_flag,
        lighting_status,
    ):
        """Log a single data point"""
        if not self.enabled or self.writer is None:
            return

        self.writer.writerow(
            [
                timestamp,
                raw_signal,
                filtered_signal,
                bpm_fast,
                bpm_slow,
                bpm_active,
                sqi,
                snr,
                motion_flag,
                lighting_status,
            ]
        )

    def close(self):
        """Close the CSV file"""
        if self.file is not None:
            self.file.close()
            logging.info("Signal data logger closed")


def calculate_snr(signal, noise_band_low=0.1, noise_band_high=0.5):
    """
    Calculate Signal-to-Noise Ratio in dB

    Args:
        signal: Input signal
        noise_band_low: Lower frequency for noise estimation (Hz)
        noise_band_high: Higher frequency for noise estimation (Hz)

    Returns:
        snr_db: SNR in decibels
    """
    if len(signal) < 10:
        return 0.0

    # Simple SNR estimation: ratio of signal power to noise power
    signal_power = np.mean(signal**2)
    noise_power = np.var(signal)

    if noise_power == 0:
        return 100.0  # Very high SNR

    snr = signal_power / noise_power
    snr_db = 10 * np.log10(snr) if snr > 0 else 0.0

    return snr_db


def calculate_sqi(signal, fs, target_bpm=None):
    """
    Calculate Signal Quality Index based on signal characteristics

    Args:
        signal: Input signal
        fs: Sampling frequency
        target_bpm: Optional target BPM for quality assessment

    Returns:
        sqi: Signal Quality Index (0-1, higher is better)
    """
    if len(signal) < fs:  # Need at least 1 second of data
        return 0.0

    # Calculate multiple quality metrics

    # 1. SNR-based quality
    snr = calculate_snr(signal)
    snr_quality = min(snr / 20.0, 1.0)  # Normalize to 0-1

    # 2. Signal variance (consistent amplitude is good)
    signal_std = np.std(signal)
    signal_mean = np.mean(np.abs(signal))
    if signal_mean > 0:
        cv = signal_std / signal_mean  # Coefficient of variation
        variance_quality = 1.0 - min(cv / 2.0, 1.0)
    else:
        variance_quality = 0.0

    # 3. Periodicity check (rPPG should be periodic)
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(signal, distance=int(fs * 0.5))  # At least 0.5s between peaks
    if len(peaks) > 2:
        # Check peak-to-peak interval consistency
        peak_intervals = np.diff(peaks)
        interval_std = np.std(peak_intervals)
        interval_mean = np.mean(peak_intervals)
        if interval_mean > 0:
            periodicity_quality = 1.0 - min(interval_std / interval_mean, 1.0)
        else:
            periodicity_quality = 0.0
    else:
        periodicity_quality = 0.0

    # Combine metrics with weights
    sqi = 0.4 * snr_quality + 0.3 * variance_quality + 0.3 * periodicity_quality

    return np.clip(sqi, 0.0, 1.0)


def format_time(seconds):
    """Format seconds into human-readable time string"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def moving_average(data, window_size):
    """Calculate moving average with given window size"""
    if len(data) < window_size:
        return data

    cumsum = np.cumsum(np.insert(data, 0, 0))
    return (cumsum[window_size:] - cumsum[:-window_size]) / window_size
