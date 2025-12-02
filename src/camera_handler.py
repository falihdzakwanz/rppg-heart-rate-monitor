"""
Camera Handler Module
Handles camera initialization with adaptive FPS detection and auto-reconnection
"""

import cv2
import time
import logging
import config

logger = logging.getLogger(__name__)


def test_camera_fps(cap, target_fps, test_frames=30):
    """
    Test actual camera performance for a target FPS

    Args:
        cap: OpenCV VideoCapture object
        target_fps: Target FPS to test
        test_frames: Number of frames to test

    Returns:
        measured_fps: Actual measured FPS
        success: True if performance is acceptable
    """
    logger.debug(f"Testing camera performance for {target_fps} FPS...")

    cap.set(cv2.CAP_PROP_FPS, target_fps)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    # Warm up camera
    for _ in range(5):
        cap.read()

    # Measure actual performance
    start_time = time.time()
    success_count = 0

    for _ in range(test_frames):
        ret, frame = cap.read()
        if ret:
            success_count += 1

    elapsed = time.time() - start_time

    if success_count < test_frames * 0.8:
        logger.warning(
            f"Camera dropped frames during test: {success_count}/{test_frames}"
        )
        return 0, False

    measured_fps = test_frames / elapsed
    threshold = target_fps * config.FPS_VALIDATION_THRESHOLD

    success = measured_fps >= threshold

    logger.debug(
        f"Target: {target_fps} FPS, Actual: {actual_fps} FPS, Measured: {measured_fps:.1f} FPS, Pass: {success}"
    )

    return measured_fps, success


def initialize_camera(camera_id=0, target_fps_list=None, resolution=None):
    """
    Initialize camera with adaptive FPS detection

    Args:
        camera_id: Camera device ID
        target_fps_list: List of FPS values to try in order
        resolution: Tuple (width, height) or None for default

    Returns:
        cap: VideoCapture object or None if failed
        fps: Detected FPS
        actual_resolution: Tuple (width, height)
    """
    if target_fps_list is None:
        target_fps_list = config.TARGET_FPS

    logger.info(f"Initializing camera {camera_id}...")

    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        logger.error(f"Failed to open camera {camera_id}")
        return None, 0, (0, 0)

    # Set resolution if specified
    if resolution is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        logger.info(f"Requested resolution: {resolution[0]}x{resolution[1]}")

    # Get actual resolution
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_resolution = (actual_width, actual_height)

    logger.info(f"Actual resolution: {actual_width}x{actual_height}")

    # Try each target FPS in cascade
    for target_fps in target_fps_list:
        measured_fps, success = test_camera_fps(cap, target_fps)

        if success:
            logger.info(
                f"✓ Camera initialized successfully at {target_fps} FPS (measured: {measured_fps:.1f} FPS)"
            )
            return cap, target_fps, actual_resolution

    # If all tests fail, use whatever the camera reports
    fallback_fps = cap.get(cv2.CAP_PROP_FPS)
    logger.warning(f"All FPS tests failed. Using camera default: {fallback_fps} FPS")

    if fallback_fps < 10:
        logger.error("Camera FPS too low, cannot proceed")
        cap.release()
        return None, 0, (0, 0)

    return cap, fallback_fps, actual_resolution


def camera_reconnect_loop(camera_id, max_retries=None, wait_times=None):
    """
    Attempt to reconnect to camera with exponential backoff

    Args:
        camera_id: Camera device ID
        max_retries: Maximum number of reconnection attempts
        wait_times: List of wait times between retries (seconds)

    Returns:
        cap: VideoCapture object or None if failed
        success: True if reconnected successfully
    """
    if max_retries is None:
        max_retries = config.MAX_RECONNECT_RETRIES
    if wait_times is None:
        wait_times = config.RECONNECT_WAIT_TIMES

    logger.warning("Attempting camera reconnection...")

    for retry_count in range(max_retries):
        try:
            # Wait before retry
            wait_time = wait_times[min(retry_count, len(wait_times) - 1)]
            logger.info(
                f"Retry {retry_count + 1}/{max_retries} in {wait_time} seconds..."
            )
            time.sleep(wait_time)

            # Try to reconnect
            cap = cv2.VideoCapture(camera_id)

            if cap.isOpened():
                # Test if camera is actually working
                ret, frame = cap.read()
                if ret and frame is not None:
                    logger.info(
                        f"✓ Camera reconnected successfully after {retry_count + 1} attempts"
                    )
                    return cap, True
                else:
                    cap.release()

        except Exception as e:
            logger.error(f"Reconnect attempt {retry_count + 1} failed: {e}")

    logger.critical(f"Camera reconnection failed after {max_retries} retries")
    return None, False


def reinitialize_camera_with_fps(camera_id, fps, resolution):
    """
    Reinitialize camera after reconnection with same settings

    Args:
        camera_id: Camera device ID
        fps: Target FPS
        resolution: Target resolution tuple

    Returns:
        cap: VideoCapture object or None
        success: True if successful
    """
    cap, success = camera_reconnect_loop(camera_id)

    if not success:
        return None, False

    # Apply settings
    cap.set(cv2.CAP_PROP_FPS, fps)

    if resolution is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])

    logger.info(f"Camera reinitialized with {fps} FPS and resolution {resolution}")

    return cap, True


class CameraManager:
    """
    Manages camera lifecycle with automatic reconnection
    """

    def __init__(self, camera_id=0, target_fps_list=None, resolution=None):
        self.camera_id = camera_id
        self.target_fps_list = target_fps_list or config.TARGET_FPS
        self.resolution = resolution or config.RESOLUTION

        self.cap = None
        self.fps = 0
        self.actual_resolution = (0, 0)
        self.is_connected = False

    def initialize(self):
        """Initialize camera"""
        self.cap, self.fps, self.actual_resolution = initialize_camera(
            self.camera_id, self.target_fps_list, self.resolution
        )

        self.is_connected = self.cap is not None and self.cap.isOpened()
        return self.is_connected

    def read_frame(self):
        """
        Read frame with automatic reconnection on failure

        Returns:
            ret: True if frame read successfully
            frame: Frame data or None
        """
        if not self.is_connected or self.cap is None:
            return False, None

        ret, frame = self.cap.read()

        if not ret:
            logger.warning("Camera read failed, attempting reconnection...")
            self.is_connected = False

            # Try to reconnect
            new_cap, success = reinitialize_camera_with_fps(
                self.camera_id, self.fps, self.resolution
            )

            if success:
                self.release()  # Release old capture
                self.cap = new_cap
                self.is_connected = True

                # Try reading again
                ret, frame = self.cap.read()
                return ret, frame
            else:
                return False, None

        return ret, frame

    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.is_connected = False
            logger.info("Camera released")

    def get_fps(self):
        """Get current FPS"""
        return self.fps

    def get_resolution(self):
        """Get current resolution"""
        return self.actual_resolution
