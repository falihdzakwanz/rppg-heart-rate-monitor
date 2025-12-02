"""
Face Detector Module
Handles face detection, landmark extraction, and ROI definition using MediaPipe
"""

import cv2
import numpy as np
import mediapipe as mp
import logging
import config

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    Detects faces and extracts ROI regions using MediaPipe Face Mesh
    """

    def __init__(self):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Define ROI landmark indices (MediaPipe 468 landmarks)
        # Forehead region
        self.forehead_indices = [
            10,
            338,
            297,
            332,
            284,
            251,
            389,
            356,
            454,
            323,
            361,
            288,
            397,
            365,
            379,
            378,
            400,
            377,
            152,
            148,
            176,
            149,
            150,
            136,
            172,
            58,
            132,
            93,
            234,
            127,
            162,
            21,
            54,
            103,
            67,
            109,
        ]

        # Left cheek region
        self.left_cheek_indices = [
            205,
            50,
            118,
            119,
            120,
            121,
            122,
            123,
            124,
            125,
            126,
            127,
            162,
            21,
            54,
            103,
            67,
            109,
            234,
        ]

        # Right cheek region
        self.right_cheek_indices = [
            425,
            280,
            347,
            348,
            349,
            350,
            351,
            352,
            353,
            354,
            355,
            356,
            389,
            251,
            284,
            332,
            297,
            338,
            454,
        ]

        # No face detection tracking
        self.no_face_counter = 0
        self.face_detected = False

        logger.info("FaceDetector initialized with MediaPipe Face Mesh")

    def detect_face(self, frame):
        """
        Detect face in frame and extract landmarks

        Args:
            frame: Input BGR frame

        Returns:
            landmarks: List of (x, y) coordinates for all 468 landmarks or None
            face_detected: True if face was detected
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = self.face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            # Get first face
            face_landmarks = results.multi_face_landmarks[0]

            # Convert normalized landmarks to pixel coordinates
            h, w = frame.shape[:2]
            landmarks = []

            for landmark in face_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                landmarks.append((x, y))

            self.face_detected = True
            self.no_face_counter = 0

            return landmarks, True
        else:
            self.face_detected = False
            self.no_face_counter += 1
            return None, False

    def extract_roi_polygon(self, frame, landmarks, indices):
        """
        Extract ROI using polygon defined by landmark indices

        Args:
            frame: Input frame
            landmarks: List of (x, y) landmark coordinates
            indices: List of landmark indices to use for polygon

        Returns:
            roi: Extracted ROI region
            mask: Binary mask for the ROI
            bbox: Bounding box (x, y, w, h)
        """
        if landmarks is None or len(landmarks) == 0:
            return None, None, None

        # Get polygon points
        points = np.array([landmarks[i] for i in indices if i < len(landmarks)])

        if len(points) < 3:
            return None, None, None

        # Get bounding box
        x, y, w, h = cv2.boundingRect(points)

        # Create mask
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, points, 255)

        logger.debug(
            f"[EXTRACT_ROI_POLY] Created mask: shape={mask.shape}, filled_pixels={np.sum(mask > 0)}, bbox=({x},{y},{w},{h})"
        )

        # Extract ROI
        roi = cv2.bitwise_and(frame, frame, mask=mask)

        logger.debug(
            f"[EXTRACT_ROI_POLY] After bitwise_and: roi mean={np.mean(roi):.2f}, frame mean={np.mean(frame):.2f}"
        )

        roi = roi[y : y + h, x : x + w]
        mask_crop = mask[y : y + h, x : x + w]

        # Debug: Check if ROI is black
        roi_mean = np.mean(roi)
        logger.debug(
            f"[EXTRACT_ROI_POLY] After crop: roi shape={roi.shape}, mean={roi_mean:.2f}, mask_crop mean={np.mean(mask_crop):.2f}"
        )

        if roi_mean < 1.0:
            logger.error(
                f"[EXTRACT_ROI_POLY] ❌ ROI IS BLACK! mean={roi_mean}, indices={indices[:5] if len(indices)>5 else indices}"
            )
            # Sample some pixel values
            logger.error(
                f"[EXTRACT_ROI_POLY] Sample pixels: {roi[0:3, 0:3, 0].flatten()}"
            )

        return roi, mask_crop, (x, y, w, h)

    def extract_roi_rectangle(self, frame, landmarks, indices, expand_factor=1.2):
        """
        Extract rectangular ROI around landmark points

        Args:
            frame: Input frame
            landmarks: List of (x, y) landmark coordinates
            indices: List of landmark indices to use
            expand_factor: Factor to expand bounding box

        Returns:
            roi: Extracted ROI region
            bbox: Bounding box (x, y, w, h)
        """
        if landmarks is None or len(landmarks) == 0:
            return None, None

        # Get points
        points = np.array([landmarks[i] for i in indices if i < len(landmarks)])

        if len(points) < 2:
            return None, None

        # Get bounding box
        x, y, w, h = cv2.boundingRect(points)

        # Expand bounding box
        center_x = x + w // 2
        center_y = y + h // 2
        w = int(w * expand_factor)
        h = int(h * expand_factor)
        x = max(0, center_x - w // 2)
        y = max(0, center_y - h // 2)

        # Ensure within frame bounds
        x = max(0, min(x, frame.shape[1] - w))
        y = max(0, min(y, frame.shape[0] - h))

        # Extract ROI
        roi = frame[y : y + h, x : x + w]

        # Debug: Check if ROI is black
        roi_mean = np.mean(roi)
        logger.debug(
            f"[EXTRACT_ROI_RECT] Extracted ROI: shape={roi.shape}, mean={roi_mean:.2f}, bbox=({x},{y},{w},{h}), frame_mean={np.mean(frame):.2f}"
        )

        if roi_mean < 1.0:
            logger.error(f"[EXTRACT_ROI_RECT] ❌ ROI IS BLACK! mean={roi_mean:.4f}")
            logger.error(
                f"[EXTRACT_ROI_RECT] Frame shape={frame.shape}, dtype={frame.dtype}"
            )
            logger.error(
                f"[EXTRACT_ROI_RECT] Sample frame pixels: {frame[y:y+3, x:x+3, 0].flatten()}"
            )
            logger.error(
                f"[EXTRACT_ROI_RECT] Sample ROI pixels: {roi[0:3, 0:3, 0].flatten()}"
            )

        return roi, (x, y, w, h)

    def apply_skin_segmentation(self, roi):
        """
        Apply skin segmentation in YCbCr color space

        Args:
            roi: Input ROI in BGR format

        Returns:
            skin_mask: Binary mask of skin pixels
            skin_roi: ROI with only skin pixels
        """
        if roi is None or roi.size == 0:
            return None, None

        # Convert to YCrCb
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)

        # Define skin color range in YCrCb
        # Range: Y=[0-255], Cr=[133-173], Cb=[77-127]
        lower = np.array([0, config.SKIN_CR_MIN, config.SKIN_CB_MIN], dtype=np.uint8)
        upper = np.array([255, config.SKIN_CR_MAX, config.SKIN_CB_MAX], dtype=np.uint8)

        # Create mask
        skin_mask = cv2.inRange(ycrcb, lower, upper)

        # Debug: Check mask statistics
        skin_pixels_before = np.sum(skin_mask > 0)
        logger.debug(
            f"[SKIN_SEG] ROI shape={roi.shape}, YCrCb mean={np.mean(ycrcb, axis=(0,1))}, range=[{lower}, {upper}], skin_pixels_before_morph={skin_pixels_before}"
        )

        # Apply morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)

        skin_pixels_after = np.sum(skin_mask > 0)
        logger.debug(f"[SKIN_SEG] skin_pixels_after_morph={skin_pixels_after}")

        # Apply mask to ROI
        skin_roi = cv2.bitwise_and(roi, roi, mask=skin_mask)

        return skin_mask, skin_roi

    def extract_all_rois(self, frame, landmarks):
        """
        Extract all defined ROIs with skin segmentation

        Args:
            frame: Input BGR frame
            landmarks: Face landmarks

        Returns:
            rois: Dictionary of ROI data
        """
        rois = {}

        if landmarks is None:
            return rois

        # Extract forehead ROI
        forehead_roi, forehead_bbox = self.extract_roi_rectangle(
            frame, landmarks, self.forehead_indices, expand_factor=1.1
        )

        if forehead_roi is not None:
            skin_mask, skin_roi = self.apply_skin_segmentation(forehead_roi)
            rois["forehead"] = {
                "roi": forehead_roi,
                "skin_roi": skin_roi,
                "skin_mask": skin_mask,
                "bbox": forehead_bbox,
            }

        # Extract left cheek ROI
        left_cheek_roi, left_bbox = self.extract_roi_rectangle(
            frame, landmarks, self.left_cheek_indices, expand_factor=1.1
        )

        if left_cheek_roi is not None:
            skin_mask, skin_roi = self.apply_skin_segmentation(left_cheek_roi)
            rois["left_cheek"] = {
                "roi": left_cheek_roi,
                "skin_roi": skin_roi,
                "skin_mask": skin_mask,
                "bbox": left_bbox,
            }

        # Extract right cheek ROI
        right_cheek_roi, right_bbox = self.extract_roi_rectangle(
            frame, landmarks, self.right_cheek_indices, expand_factor=1.1
        )

        if right_cheek_roi is not None:
            skin_mask, skin_roi = self.apply_skin_segmentation(right_cheek_roi)
            rois["right_cheek"] = {
                "roi": right_cheek_roi,
                "skin_roi": skin_roi,
                "skin_mask": skin_mask,
                "bbox": right_bbox,
            }

        return rois

    def should_clear_buffers(self, fps, timeout=None):
        """
        Check if buffers should be cleared due to no face detection

        Args:
            fps: Current FPS
            timeout: Timeout in seconds

        Returns:
            should_clear: True if buffers should be cleared
        """
        if timeout is None:
            timeout = config.NO_FACE_TIMEOUT

        timeout_frames = int(fps * timeout)
        should_clear = self.no_face_counter >= timeout_frames

        if should_clear:
            logger.warning(
                f"No face detected for {timeout}s, buffers should be cleared"
            )

        return should_clear

    def get_face_bounding_box(self, landmarks):
        """
        Get overall face bounding box

        Args:
            landmarks: Face landmarks

        Returns:
            bbox: Bounding box (x, y, w, h) or None
        """
        if landmarks is None or len(landmarks) == 0:
            return None

        points = np.array(landmarks)
        x, y, w, h = cv2.boundingRect(points)

        return (x, y, w, h)

    def draw_roi_overlay(self, frame, rois, color=(0, 255, 0), thickness=2):
        """
        Draw ROI bounding boxes on frame

        Args:
            frame: Frame to draw on
            rois: Dictionary of ROI data
            color: Box color (BGR)
            thickness: Line thickness

        Returns:
            frame: Frame with overlays
        """
        overlay = frame.copy()

        colors = {
            "forehead": (255, 0, 0),  # Blue
            "left_cheek": (0, 255, 0),  # Green
            "right_cheek": (0, 0, 255),  # Red
        }

        for roi_name, roi_data in rois.items():
            if "bbox" in roi_data:
                x, y, w, h = roi_data["bbox"]
                color = colors.get(roi_name, (0, 255, 0))
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, thickness)

                # Add label
                cv2.putText(
                    overlay,
                    roi_name,
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )

        return overlay

    def get_status(self):
        """
        Get current face detection status

        Returns:
            status: Dictionary with detection info
        """
        return {
            "face_detected": self.face_detected,
            "no_face_counter": self.no_face_counter,
            "no_face_duration": self.no_face_counter,  # In frames
        }

    def release(self):
        """Release MediaPipe resources"""
        if self.face_mesh:
            self.face_mesh.close()
            logger.info("FaceDetector released")
