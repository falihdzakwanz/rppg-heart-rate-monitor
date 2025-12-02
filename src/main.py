"""
Main rPPG System
Real-time heart rate detection using remote photoplethysmography
"""

import cv2
import numpy as np
import threading
import queue
import time
import logging
import sys

# Import modules
import config
from utils import setup_logging, SignalDataLogger, format_time
from camera_handler import CameraManager
from face_detector import FaceDetector
from lighting_handler import LightingHandler
from pos_extractor import POSExtractor
from motion_detector import MotionDetector
from signal_processor import SignalProcessor
from visualizer import Visualizer

# Setup logging
log_file = setup_logging(
    log_level_str=config.LOG_LEVEL,
    log_dir=config.LOG_DIR,
    max_bytes=config.MAX_LOG_SIZE,
    backup_count=config.LOG_BACKUP_COUNT,
)

logger = logging.getLogger(__name__)


class rPPGSystem:
    """
    Main system class orchestrating all components
    """

    def __init__(self):
        logger.info("Initializing rPPG System...")

        # Initialize camera
        self.camera = CameraManager(
            camera_id=config.CAMERA_ID,
            target_fps_list=config.TARGET_FPS,
            resolution=config.RESOLUTION,
        )

        if not self.camera.initialize():
            logger.critical("Failed to initialize camera")
            raise RuntimeError("Camera initialization failed")

        self.fps = self.camera.get_fps()
        self.resolution = self.camera.get_resolution()

        logger.info(
            f"Camera initialized: {self.fps} FPS, {self.resolution[0]}x{self.resolution[1]}"
        )

        # Initialize components
        self.face_detector = FaceDetector()
        self.lighting_handler = LightingHandler()
        self.pos_extractor = POSExtractor()
        self.motion_detector = MotionDetector()
        self.signal_processor = SignalProcessor(self.fps)
        self.visualizer = Visualizer(self.fps)

        # Signal data logger (optional)
        self.signal_logger = SignalDataLogger(
            log_dir=config.LOG_DIR, enabled=config.SAVE_SIGNAL_DATA
        )

        # Threading components
        self.frame_queue = queue.Queue(maxsize=config.MAX_QUEUE_SIZE)
        self.result_queue = queue.Queue(maxsize=10)
        self.control_queue = queue.Queue()

        self.capture_thread = None
        self.process_thread = None
        self.running = False

        # Performance tracking
        self.capture_fps_actual = 0
        self.processing_fps_actual = 0
        self.frame_times = []
        self.process_times = []

        # RGB history for POS
        self.rgb_history = {roi_name: [] for roi_name in config.ROI_REGIONS}
        self.max_rgb_history = int(self.fps * config.WINDOW_SLOW_DURATION)

        logger.info("rPPG System initialized successfully")

    def capture_loop(self):
        """
        Video capture thread - reads frames and applies preprocessing
        """
        logger.info("Capture thread started")
        frame_count = 0
        last_fps_check = time.time()

        while self.running:
            try:
                # Check for control signals
                try:
                    signal = self.control_queue.get_nowait()
                    if signal == "stop":
                        break
                except queue.Empty:
                    pass

                # Read frame
                ret, frame = self.camera.read_frame()

                if not ret or frame is None:
                    logger.warning("Failed to read frame")
                    continue

                timestamp = time.time()
                frame_count += 1

                # Preprocess lighting
                enhanced_frame, lighting_ok, brightness = (
                    self.lighting_handler.preprocess_frame(frame, self.fps)
                )

                # Package frame data
                frame_data = {
                    "frame": enhanced_frame,
                    "original_frame": frame,
                    "timestamp": timestamp,
                    "frame_num": frame_count,
                    "lighting_ok": lighting_ok,
                    "brightness": brightness,
                }

                # Put in queue (non-blocking, drop if full)
                try:
                    self.frame_queue.put(frame_data, block=False)
                except queue.Full:
                    logger.debug("Frame queue full, dropping frame")

                # Calculate FPS
                if frame_count % 30 == 0:
                    current_time = time.time()
                    elapsed = current_time - last_fps_check
                    self.capture_fps_actual = 30 / elapsed
                    last_fps_check = current_time

                    logger.debug(f"Capture FPS: {self.capture_fps_actual:.1f}")

            except Exception as e:
                logger.error(f"Capture loop error: {e}", exc_info=True)
                continue

        logger.info("Capture thread stopped")

    def processing_loop(self):
        """
        Signal processing thread - processes frames and estimates BPM
        """
        logger.info("Processing thread started")
        process_count = 0
        last_fps_check = time.time()

        # State
        last_valid_rois = None
        face_bbox = None

        while self.running:
            try:
                # Check for control signals
                try:
                    signal = self.control_queue.get_nowait()
                    if signal == "stop":
                        break
                except queue.Empty:
                    pass

                # Get frame from queue
                try:
                    frame_data = self.frame_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                process_start = time.time()

                frame = frame_data["frame"]
                original_frame = frame_data["original_frame"]
                lighting_ok = frame_data["lighting_ok"]

                # Detect face and extract ROIs
                landmarks, face_detected = self.face_detector.detect_face(frame)

                # Check if need to clear buffers (no face for too long)
                if self.face_detector.should_clear_buffers(self.fps):
                    self.signal_processor.clear_buffers()
                    self.motion_detector.reset()
                    for roi_name in self.rgb_history:
                        self.rgb_history[roi_name].clear()
                    logger.info("Buffers cleared due to no face")

                rois = None
                if face_detected:
                    # Extract ROIs
                    rois = self.face_detector.extract_all_rois(frame, landmarks)
                    last_valid_rois = rois
                    face_bbox = self.face_detector.get_face_bounding_box(landmarks)

                # Motion detection (use face bbox for focused detection)
                motion_detected, motion_mag, motion_type = (
                    self.motion_detector.detect_motion(
                        frame, roi_bbox=face_bbox, signal_value=None
                    )
                )

                # Extract RGB values from ROIs if face detected
                if face_detected and rois:
                    rgb_dict = self.pos_extractor.extract_rgb_from_rois(rois)

                    # Debug: Log ROI extraction
                    if process_count % 30 == 0:
                        logger.debug(
                            f"ROIs extracted: {len(rois)}, RGB values: {len(rgb_dict)}"
                        )

                    # Update RGB history
                    for roi_name, rgb_value in rgb_dict.items():
                        if roi_name in self.rgb_history:
                            self.rgb_history[roi_name].append(rgb_value)

                            # Limit history size
                            if len(self.rgb_history[roi_name]) > self.max_rgb_history:
                                self.rgb_history[roi_name].pop(0)

                            # Debug: Log RGB values periodically
                            if process_count % 60 == 0:
                                logger.debug(
                                    f"[RGB_HISTORY] {roi_name}: appended {rgb_value}, history_len={len(self.rgb_history[roi_name])}, sample={self.rgb_history[roi_name][-1]}"
                                )

                    # Debug: Log history size
                    if process_count % 30 == 0:
                        history_sizes = {k: len(v) for k, v in self.rgb_history.items()}
                        logger.debug(f"RGB history sizes: {history_sizes}")

                    # Extract POS signal if we have enough history
                    if len(self.rgb_history[config.ROI_REGIONS[0]]) >= 2:
                        fused_signal, roi_qualities, valid = (
                            self.pos_extractor.fuse_multi_roi_signals(
                                rois, self.rgb_history
                            )
                        )

                        # Debug: Log fusion result
                        if process_count % 30 == 0:
                            logger.info(
                                f"POS fusion: valid={valid}, signal={fused_signal}, qualities={roi_qualities}"
                            )

                        if valid and fused_signal is not None:
                            # Update signal processor
                            self.signal_processor.update_buffer(fused_signal)

                            # Update motion detector with signal
                            self.motion_detector.calculate_signal_variance(fused_signal)

                            # Log for debugging
                            if process_count % 30 == 0:
                                logger.info(
                                    f"✓ Signal added to buffer: {fused_signal:.4f}, Buffer size: {len(self.signal_processor.buffer_fast)}"
                                )
                        else:
                            if process_count % 30 == 0:
                                logger.warning(
                                    f"POS signal fusion failed: valid={valid}, signal={fused_signal}"
                                )
                    else:
                        if process_count % 30 == 0:
                            logger.info(
                                f"Not enough RGB history yet: {len(self.rgb_history.get(config.ROI_REGIONS[0], []))} frames"
                            )
                else:
                    if process_count % 30 == 0:
                        logger.warning(
                            f"Face detected: {face_detected}, ROIs available: {rois is not None and len(rois) > 0}"
                        )

                # Update BPM estimates (always try, even if paused)
                should_pause = (
                    self.motion_detector.should_pause_processing(self.fps)
                    or not lighting_ok
                )

                # Get buffer size for checking
                buffer_size = len(self.signal_processor.buffer_fast)

                if (
                    not should_pause and buffer_size >= self.fps * 5
                ):  # Need at least 5 seconds
                    results = self.signal_processor.update_estimates()

                    # Log BPM updates
                    if results.get("updated"):
                        logger.info(
                            f"BPM Updated - Fast: {results.get('bpm_fast')}, Slow: {results.get('bpm_slow')}, Active: {results.get('bpm_active')}"
                        )
                elif buffer_size < self.fps * 5:
                    # Not enough data yet
                    results = {
                        "bpm_fast": None,
                        "bpm_slow": None,
                        "bpm_active": None,
                        "sqi_fast": 0.0,
                        "sqi_slow": 0.0,
                        "status": f"Collecting data... {buffer_size}/{int(self.fps * 5)} frames",
                    }
                else:
                    # Handle motion - hold BPM
                    display_bpm, holding = self.signal_processor.handle_motion(True)
                    results = {"bpm_active": display_bpm, "holding": holding}

                # Get signals for visualization
                raw_signal, _ = self.signal_processor.get_raw_signals()
                filtered_signal, _ = self.signal_processor.get_processed_signals()

                # Get FFT spectrum
                freqs, magnitude, peak_freq = self.signal_processor.get_fft_spectrum(
                    "fast"
                )

                # Package results
                result_data = {
                    "frame": original_frame,
                    "rois": rois if face_detected else last_valid_rois,
                    "face_detected": face_detected,
                    "motion_detected": motion_detected,
                    "motion_magnitude": motion_mag,
                    "lighting_stable": lighting_ok,
                    "raw_signal": raw_signal,
                    "filtered_signal": filtered_signal,
                    "fft_freqs": freqs,
                    "fft_magnitude": magnitude,
                    "fft_peak": peak_freq,
                    "bpm_fast": results.get("bpm_fast"),
                    "bpm_slow": results.get("bpm_slow"),
                    "bpm_active": results.get("bpm_active"),
                    "sqi_fast": results.get("sqi_fast", 0.0),
                    "sqi_slow": results.get("sqi_slow", 0.0),
                    "timestamp": frame_data["timestamp"],
                }

                # Put in result queue
                try:
                    self.result_queue.put(result_data, block=False)
                except queue.Full:
                    pass

                # Log signal data if enabled
                if config.SAVE_SIGNAL_DATA and filtered_signal is not None:
                    self.signal_logger.log_data(
                        timestamp=frame_data["timestamp"],
                        raw_signal=raw_signal[-1] if len(raw_signal) > 0 else 0,
                        filtered_signal=(
                            filtered_signal[-1] if len(filtered_signal) > 0 else 0
                        ),
                        bpm_fast=result_data["bpm_fast"],
                        bpm_slow=result_data["bpm_slow"],
                        bpm_active=result_data["bpm_active"],
                        sqi=result_data["sqi_fast"],
                        snr=results.get("snr_fast", 0.0),
                        motion_flag=motion_detected,
                        lighting_status="stable" if lighting_ok else "changing",
                    )

                # Calculate processing FPS
                process_count += 1
                process_time = time.time() - process_start

                if process_count % 30 == 0:
                    current_time = time.time()
                    elapsed = current_time - last_fps_check
                    self.processing_fps_actual = 30 / elapsed
                    last_fps_check = current_time

                    logger.debug(
                        f"Processing FPS: {self.processing_fps_actual:.1f}, Latency: {process_time*1000:.1f}ms"
                    )

            except Exception as e:
                logger.error(f"Processing loop error: {e}", exc_info=True)
                continue

        logger.info("Processing thread stopped")

    def visualization_loop(self):
        """
        Main thread - handles visualization updates
        """
        logger.info("Starting visualization loop")

        last_result = None
        last_status_print = time.time()

        try:
            while self.running:
                # Get latest result
                try:
                    result = self.result_queue.get(timeout=0.1)
                    last_result = result
                except queue.Empty:
                    result = last_result

                if result is None:
                    continue

                # Print status to console every 2 seconds
                current_time = time.time()
                if current_time - last_status_print > 2.0:
                    buffer_size = len(self.signal_processor.buffer_fast)
                    bpm = result.get("bpm_active")
                    face = result.get("face_detected", False)
                    status_msg = result.get("status", "")

                    # Check RGB history
                    rgb_hist_size = len(self.rgb_history.get(config.ROI_REGIONS[0], []))

                    print(
                        f"[STATUS] Face: {'YES' if face else 'NO'} | RGB: {rgb_hist_size} | Buffer: {buffer_size} | BPM: {bpm if bpm else '--'} | {status_msg}"
                    )
                    last_status_print = current_time

                # Prepare status info
                status_info = {
                    "bpm_active": result.get("bpm_active"),
                    "sqi": max(result.get("sqi_fast", 0), result.get("sqi_slow", 0)),
                    "motion_detected": result.get("motion_detected", False),
                    "lighting_stable": result.get("lighting_stable", True),
                    "fps_capture": self.capture_fps_actual,
                    "fps_processing": self.processing_fps_actual,
                    "use_slow": result.get("bpm_slow") is not None
                    and result.get("sqi_slow", 0) > config.SQI_THRESHOLD_HIGH,
                    "face_detected": result.get("face_detected", False),
                    "camera_status": (
                        "Connected" if self.camera.is_connected else "Reconnecting..."
                    ),
                }

                # Update visualization
                self.visualizer.update(
                    frame=result.get("frame"),
                    rois=result.get("rois"),
                    signal_data=(
                        result.get("raw_signal"),
                        result.get("filtered_signal"),
                    ),
                    fft_data=(
                        result.get("fft_freqs"),
                        result.get("fft_magnitude"),
                        result.get("fft_peak"),
                    ),
                    bpm_data=(
                        result.get("bpm_fast"),
                        result.get("bpm_slow"),
                        result.get("bpm_active"),
                    ),
                    status_info=status_info,
                )

                # Check for keyboard input (ESC to quit)
                if cv2.waitKey(1) & 0xFF == 27:
                    logger.info("ESC pressed, stopping system")
                    self.running = False
                    break

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
            self.running = False
        except Exception as e:
            logger.error(f"Visualization error: {e}", exc_info=True)
            self.running = False

    def start(self):
        """Start the system"""
        logger.info("Starting rPPG System...")
        logger.info(f"Log file: {log_file}")
        logger.info(f"Configuration: {self.fps} FPS, {self.resolution}")

        print("\n" + "=" * 60)
        print("  REAL-TIME rPPG HEART RATE MONITOR")
        print("=" * 60)
        print(f"\nCamera: {self.fps} FPS @ {self.resolution[0]}x{self.resolution[1]}")
        print(f"Log file: {log_file}")
        print("\nINSTRUCTIONS:")
        print("1. Position your face in front of the camera")
        print("2. Ensure good lighting (not too dark/bright)")
        print("3. Sit still and wait 10-30 seconds for BPM")
        print("4. Press ESC to stop")
        print("\nStarting...")
        print("=" * 60 + "\n")

        self.running = True

        # Start threads
        self.capture_thread = threading.Thread(
            target=self.capture_loop, name="CaptureThread"
        )
        self.process_thread = threading.Thread(
            target=self.processing_loop, name="ProcessingThread"
        )

        self.capture_thread.start()
        self.process_thread.start()

        # Run visualization in main thread
        self.visualization_loop()

        # Stop threads
        self.stop()

    def stop(self):
        """Stop the system"""
        logger.info("Stopping rPPG System...")

        self.running = False

        # Send stop signal to threads
        self.control_queue.put("stop")
        self.control_queue.put("stop")

        # Wait for threads to finish
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)

        if self.process_thread and self.process_thread.is_alive():
            self.process_thread.join(timeout=2.0)

        # Cleanup
        self.camera.release()
        self.face_detector.release()
        self.visualizer.close()
        self.signal_logger.close()

        logger.info("rPPG System stopped")
        logger.info("=" * 80)


def main():
    """Main entry point"""
    try:
        print("=" * 80)
        print("Real-time rPPG Heart Rate Monitor")
        print("Institut Teknologi Sumatera")
        print("=" * 80)
        print(f"\nLog file: {log_file}")
        print("\nInitializing system...")

        system = rPPGSystem()
        system.start()

    except Exception as e:
        logger.critical(f"System initialization failed: {e}", exc_info=True)
        print(f"\nERROR: {e}")
        print("Check log file for details")
        sys.exit(1)

    print("\nSystem shutdown complete")


if __name__ == "__main__":
    main()
