"""
Lighting Handler Module
Handles lighting preprocessing and sudden change detection
"""

import cv2
import numpy as np
import logging
import config

logger = logging.getLogger(__name__)


class LightingHandler:
    """
    Handles lighting normalization and change detection
    """

    def __init__(self, clip_limit=None, tile_size=None, brightness_threshold=None):
        self.clip_limit = clip_limit or config.CLAHE_CLIP_LIMIT
        self.tile_size = tile_size or config.CLAHE_TILE_SIZE
        self.brightness_threshold = (
            brightness_threshold or config.BRIGHTNESS_CHANGE_THRESHOLD
        )

        # Create CLAHE object
        self.clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=self.tile_size
        )

        # Track brightness history
        self.brightness_history = []
        self.max_history = 30  # Keep last 30 frames

        # Lighting status
        self.sudden_change_detected = False
        self.frames_since_change = 0

        logger.info(
            f"LightingHandler initialized: CLAHE(clip={self.clip_limit}, tile={self.tile_size})"
        )

    def apply_clahe(self, frame):
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)

        Args:
            frame: Input BGR frame

        Returns:
            enhanced_frame: Frame with enhanced contrast
        """
        # Convert to YUV color space
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)

        # Apply CLAHE to Y channel (luminance)
        yuv[:, :, 0] = self.clahe.apply(yuv[:, :, 0])

        # Convert back to BGR
        enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

        return enhanced

    def calculate_brightness(self, frame):
        """
        Calculate average brightness of frame

        Args:
            frame: Input BGR frame

        Returns:
            brightness: Average brightness value (0-255)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculate mean brightness
        brightness = np.mean(gray)

        return brightness

    def detect_sudden_change(self, frame):
        """
        Detect sudden lighting changes

        Args:
            frame: Current BGR frame

        Returns:
            change_detected: True if sudden change detected
            change_magnitude: Magnitude of brightness change
        """
        current_brightness = self.calculate_brightness(frame)

        # Add to history
        self.brightness_history.append(current_brightness)
        if len(self.brightness_history) > self.max_history:
            self.brightness_history.pop(0)

        # Need at least 2 frames to detect change
        if len(self.brightness_history) < 2:
            return False, 0.0

        # Calculate change from previous frame
        brightness_change = abs(current_brightness - self.brightness_history[-2])

        # Check if change exceeds threshold
        change_detected = brightness_change > self.brightness_threshold

        if change_detected:
            logger.warning(
                f"Sudden lighting change detected: {brightness_change:.1f} (threshold: {self.brightness_threshold})"
            )
            self.sudden_change_detected = True
            self.frames_since_change = 0
        else:
            self.frames_since_change += 1

        return change_detected, brightness_change

    def is_in_grace_period(self, fps, grace_duration=None):
        """
        Check if we're still in grace period after lighting change

        Args:
            fps: Current frame rate
            grace_duration: Grace period in seconds

        Returns:
            in_grace: True if still in grace period
        """
        if grace_duration is None:
            grace_duration = config.LIGHTING_GRACE_PERIOD

        grace_frames = int(fps * grace_duration)

        in_grace = self.sudden_change_detected and (
            self.frames_since_change < grace_frames
        )

        # Reset flag after grace period
        if self.frames_since_change >= grace_frames:
            self.sudden_change_detected = False

        return in_grace

    def preprocess_frame(self, frame, fps):
        """
        Complete preprocessing pipeline

        Args:
            frame: Input BGR frame
            fps: Current FPS for grace period calculation

        Returns:
            processed_frame: Preprocessed frame
            lighting_ok: True if lighting is stable
            brightness: Current brightness value
        """
        # Apply CLAHE enhancement
        enhanced_frame = self.apply_clahe(frame)

        # Detect sudden changes
        change_detected, change_mag = self.detect_sudden_change(frame)

        # Check grace period
        in_grace = self.is_in_grace_period(fps)

        # Lighting is OK if no change and not in grace period
        lighting_ok = not in_grace

        current_brightness = (
            self.brightness_history[-1] if self.brightness_history else 0
        )

        return enhanced_frame, lighting_ok, current_brightness

    def normalize_roi_lighting(self, roi):
        """
        Normalize lighting in ROI

        Args:
            roi: Input ROI (BGR)

        Returns:
            normalized_roi: Lighting-normalized ROI
        """
        if roi is None or roi.size == 0:
            return roi

        # Convert to float for processing
        roi_float = roi.astype(np.float32)

        # Normalize each channel independently
        for c in range(3):
            channel = roi_float[:, :, c]
            mean = np.mean(channel)
            std = np.std(channel)

            if std > 0:
                roi_float[:, :, c] = (channel - mean) / std

        return roi_float

    def get_status(self):
        """
        Get current lighting status

        Returns:
            status: Dictionary with lighting information
        """
        current_brightness = (
            self.brightness_history[-1] if self.brightness_history else 0
        )

        status = {
            "brightness": current_brightness,
            "sudden_change": self.sudden_change_detected,
            "frames_since_change": self.frames_since_change,
            "stable": not self.sudden_change_detected,
        }

        return status

    def reset(self):
        """Reset lighting handler state"""
        self.brightness_history.clear()
        self.sudden_change_detected = False
        self.frames_since_change = 0
        logger.debug("LightingHandler reset")
