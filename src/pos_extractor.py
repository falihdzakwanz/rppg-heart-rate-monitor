"""
POS (Plane-Orthogonal-to-Skin) Signal Extractor
Implements the POS algorithm for robust rPPG signal extraction
"""

import numpy as np
import logging
import config
from utils import calculate_sqi

logger = logging.getLogger(__name__)


class POSExtractor:
    """
    Extracts pulse signal using Plane-Orthogonal-to-Skin (POS) method
    More robust to motion artifacts than simple green channel extraction
    """

    def __init__(self, roi_weights=None):
        self.roi_weights = roi_weights or config.ROI_WEIGHTS
        self.roi_names = config.ROI_REGIONS

        # Ensure weights are normalized
        total_weight = sum(self.roi_weights)
        self.roi_weights = [w / total_weight for w in self.roi_weights]

        logger.info(
            f"POSExtractor initialized with weights: {dict(zip(self.roi_names, self.roi_weights))}"
        )

    def spatial_average_rgb(self, roi, skin_mask=None):
        """
        Calculate spatial average of RGB values in ROI

        Args:
            roi: Input ROI (BGR format from OpenCV)
            skin_mask: Optional binary mask for skin pixels

        Returns:
            rgb_mean: Mean RGB values [R, G, B]
        """
        if roi is None or roi.size == 0:
            logger.warning("[SPATIAL_AVG] ROI is None or empty")
            return None

        # Ensure ROI is 3-channel BGR
        if len(roi.shape) != 3 or roi.shape[2] != 3:
            logger.warning(
                f"[SPATIAL_AVG] ROI has invalid shape: {roi.shape}, expected (H, W, 3)"
            )
            return None

        # Debug: Log ROI statistics
        logger.debug(
            f"[SPATIAL_AVG] ROI shape={roi.shape}, dtype={roi.dtype}, BGR_mean={np.mean(roi, axis=(0,1))}"
        )
        logger.debug(
            f"[SPATIAL_AVG] skin_mask provided: {skin_mask is not None}, size={skin_mask.size if skin_mask is not None else 0}"
        )

        try:
            # Convert BGR to RGB
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

            logger.debug(
                f"[SPATIAL_AVG] RGB_mean_before_mask={np.mean(roi_rgb, axis=(0,1))}"
            )

            if skin_mask is not None and skin_mask.size > 0:
                logger.debug(f"[SPATIAL_AVG] Entering skin_mask path")
                # Use only skin pixels
                mask_3d = np.stack([skin_mask] * 3, axis=2)
                masked_roi = roi_rgb * (mask_3d > 0)

                # Count valid pixels
                valid_pixels = np.sum(skin_mask > 0)
                logger.debug(f"[SPATIAL_AVG] valid_pixels={valid_pixels}, mask_3d.shape={mask_3d.shape}, skin_mask unique={np.unique(skin_mask)[:5]}")

                if valid_pixels == 0:
                    # Fallback to full ROI if no skin pixels
                    logger.debug("No skin pixels, using full ROI")
                    rgb_mean = np.mean(roi_rgb, axis=(0, 1))
                else:
                    # Calculate mean only over skin pixels
                    rgb_sum = np.sum(masked_roi, axis=(0, 1))
                    rgb_mean = rgb_sum / valid_pixels
                    logger.debug(
                        f"[SPATIAL_AVG] Using skin mask: valid_pixels={valid_pixels}, rgb_mean={rgb_mean}"
                    )
            else:
                # Use full ROI
                rgb_mean = np.mean(roi_rgb, axis=(0, 1))
                logger.debug(f"[SPATIAL_AVG] Using full ROI: rgb_mean={rgb_mean}")

            logger.debug(f"[SPATIAL_AVG] Final output: {rgb_mean}")
            return rgb_mean.astype(np.float32)

        except Exception as e:
            logger.error(f"Error in spatial_average_rgb: {e}")
            return None
        else:
            # Use full ROI
            rgb_mean = np.mean(roi_rgb, axis=(0, 1))

        return rgb_mean.astype(np.float32)

    def normalize_rgb(self, rgb):
        """
        Normalize RGB values (zero mean, unit variance per channel)

        Args:
            rgb: RGB values [R, G, B]

        Returns:
            normalized_rgb: Normalized RGB values
        """
        if rgb is None:
            return None

        mean = np.mean(rgb)
        std = np.std(rgb)

        if std == 0:
            return rgb - mean

        return (rgb - mean) / std

    def extract_pos_signal_from_rgb(self, rgb_values):
        """
        Extract POS signal from RGB time series using the POS algorithm

        The POS algorithm projects RGB signals onto a plane orthogonal to the skin tone
        to extract the pulse signal while suppressing motion artifacts.

        Args:
            rgb_values: Array of RGB values over time, shape (N, 3) where N is number of frames

        Returns:
            pos_signal: Extracted POS signal, shape (N,)
        """
        if rgb_values is None or len(rgb_values) < 2:
            return None

        rgb_values = np.array(rgb_values)

        # Debug: log RGB statistics
        if len(rgb_values) % 30 == 0:  # Log every 30 frames
            logger.debug(
                f"[POS] RGB input: shape={rgb_values.shape}, mean={np.mean(rgb_values, axis=0)}, std={np.std(rgb_values, axis=0)}"
            )

        # Normalize each channel (temporal normalization)
        C = np.zeros_like(rgb_values)
        for i in range(3):
            channel = rgb_values[:, i]
            mean = np.mean(channel)
            std = np.std(channel)
            if std > 0:
                C[:, i] = (channel - mean) / std
            else:
                C[:, i] = channel - mean

        if len(rgb_values) % 30 == 0:
            logger.debug(
                f"[POS] Normalized C: mean={np.mean(C, axis=0)}, std={np.std(C, axis=0)}"
            )

        # POS algorithm: Project onto plane orthogonal to skin tone
        # S1 = C[0] - C[1]  (R - G)
        # S2 = C[0] + C[1] - 2*C[2]  (R + G - 2B)

        S1 = C[:, 0] - C[:, 1]  # R - G
        S2 = C[:, 0] + C[:, 1] - 2 * C[:, 2]  # R + G - 2B

        # Calculate projection
        # h = S1 + (std(S1) / std(S2)) * S2
        std_s1 = np.std(S1)
        std_s2 = np.std(S2)

        if len(rgb_values) % 30 == 0:
            logger.debug(f"[POS] S1: mean={np.mean(S1):.6f}, std={std_s1:.6f}")
            logger.debug(f"[POS] S2: mean={np.mean(S2):.6f}, std={std_s2:.6f}")

        if std_s2 == 0:
            pos_signal = S1
        else:
            alpha = std_s1 / std_s2
            pos_signal = S1 + alpha * S2

        if len(rgb_values) % 30 == 0:
            logger.debug(
                f"[POS] Output signal: mean={np.mean(pos_signal):.6f}, std={np.std(pos_signal):.6f}, last_value={pos_signal[-1]:.6f}"
            )

        return pos_signal

    def extract_signal_from_roi(self, roi, skin_mask=None):
        """
        Extract single frame RGB values from ROI

        Args:
            roi: Input ROI
            skin_mask: Optional skin mask

        Returns:
            rgb: Mean RGB values
        """
        return self.spatial_average_rgb(roi, skin_mask)

    def calculate_roi_quality(self, roi, skin_mask=None):
        """
        Calculate quality metric for a single ROI

        Args:
            roi: Input ROI
            skin_mask: Optional skin mask

        Returns:
            quality: Quality score (0-1)
        """
        if roi is None or roi.size == 0:
            return 0.0

        # Calculate brightness variance as quality indicator
        # Good ROI should have reasonable variance (not too dark, not saturated)
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        except:
            # Fallback if conversion fails
            gray = roi if len(roi.shape) == 2 else roi[:, :, 0]

        mean_brightness = np.mean(gray)

        # Penalize very dark or very bright ROIs (but not too harshly)
        brightness_quality = max(0.0, 1.0 - abs(mean_brightness - 127.5) / 127.5)

        # Calculate variance quality
        variance = np.var(gray)
        variance_quality = min(variance / 1000.0, 1.0)  # Normalize

        # Combine metrics with less harsh penalty
        quality = 0.5 * brightness_quality + 0.5 * variance_quality

        # Add minimum quality threshold to avoid complete rejection
        # If we have an ROI, give it at least 0.3 base quality
        quality = max(quality, 0.3)

        return np.clip(quality, 0.0, 1.0)

    def fuse_multi_roi_signals(self, rois_data, rgb_history):
        """
        Fuse signals from multiple ROIs with weighted averaging

        Args:
            rois_data: Dictionary of current frame ROI data
            rgb_history: Dictionary of RGB time series per ROI

        Returns:
            fused_signal: Weighted fusion of POS signals
            roi_qualities: Quality scores per ROI
            valid: True if fusion successful
        """
        signals = []
        qualities = []
        weights = []

        logger.debug(f"[FUSION] Starting fusion with {len(self.roi_names)} ROIs")

        for i, roi_name in enumerate(self.roi_names):
            if roi_name not in rois_data or roi_name not in rgb_history:
                logger.debug(
                    f"[FUSION] {roi_name}: missing from rois_data or rgb_history"
                )
                continue

            roi_data = rois_data[roi_name]
            rgb_series = rgb_history[roi_name]

            logger.debug(f"[FUSION] {roi_name}: rgb_series length = {len(rgb_series)}")

            if len(rgb_series) < 2:
                logger.debug(f"[FUSION] {roi_name}: insufficient data (< 2 frames)")
                continue

            # Extract POS signal for this ROI
            pos_signal = self.extract_pos_signal_from_rgb(rgb_series)

            if pos_signal is None:
                logger.warning(
                    f"[FUSION] {roi_name}: extract_pos_signal_from_rgb returned None"
                )
                continue

            logger.debug(
                f"[FUSION] {roi_name}: pos_signal shape = {np.array(pos_signal).shape}"
            )

            # Calculate ROI quality
            try:
                quality = self.calculate_roi_quality(
                    roi_data.get("roi"), roi_data.get("skin_mask")
                )
            except Exception as e:
                logger.error(f"[FUSION] {roi_name}: quality calculation failed: {e}")
                continue

            logger.debug(f"[FUSION] {roi_name}: quality = {quality:.3f}")

            signal_value = pos_signal[-1]  # Get latest signal value
            signals.append(signal_value)
            qualities.append(quality)
            weights.append(self.roi_weights[i] * quality)  # Weight by quality

            logger.debug(
                f"[FUSION] {roi_name}: signal_value = {signal_value:.6f}, weight = {self.roi_weights[i] * quality:.3f}"
            )

        logger.debug(f"[FUSION] Collected {len(signals)} valid signals")

        if len(signals) == 0:
            logger.warning("[FUSION] No valid signals collected, returning False")
            return None, {}, False

        # Normalize weights
        total_weight = sum(weights)
        if total_weight == 0:
            return None, {}, False

        weights = [w / total_weight for w in weights]

        # Weighted fusion
        fused_signal = sum(s * w for s, w in zip(signals, weights))

        logger.debug(
            f"[FUSION] signals={[f'{s:.6f}' for s in signals]}, weights={[f'{w:.3f}' for w in weights]}, fused={fused_signal:.6f}"
        )

        # Create quality dictionary
        roi_qualities = {
            name: q for name, q in zip(self.roi_names[: len(qualities)], qualities)
        }

        return fused_signal, roi_qualities, True

    def extract_rgb_from_rois(self, rois_data):
        """
        Extract RGB values from all ROIs

        Args:
            rois_data: Dictionary of ROI data from face detector

        Returns:
            rgb_dict: Dictionary mapping ROI name to RGB values
        """
        rgb_dict = {}

        for roi_name in self.roi_names:
            if roi_name not in rois_data:
                logger.debug(f"ROI {roi_name} not in rois_data")
                continue

            roi_data = rois_data[roi_name]

            # Try skin-segmented ROI first
            roi = roi_data.get("roi")  # Use original ROI, not skin_roi!
            skin_mask = roi_data.get("skin_mask")

            # Fallback to full ROI if skin ROI is None or empty
            if roi is None or (isinstance(roi, np.ndarray) and roi.size == 0):
                logger.debug(f"ROI {roi_name} is None or empty, skipping")
                continue

            if roi is None or (isinstance(roi, np.ndarray) and roi.size == 0):
                logger.debug(f"ROI {roi_name} is None or empty, skipping")
                continue

            rgb = self.spatial_average_rgb(roi, skin_mask)

            if rgb is not None and len(rgb) == 3:
                rgb_dict[roi_name] = rgb
            else:
                logger.debug(f"Failed to extract RGB for {roi_name}")

        return rgb_dict


# Import cv2 for color conversion (needed in this module)
import cv2
