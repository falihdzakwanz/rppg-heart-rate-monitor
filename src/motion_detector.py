"""
Motion Detector Module
Implements hybrid motion detection using optical flow and signal variance
"""

import cv2
import numpy as np
import logging
import config

logger = logging.getLogger(__name__)


class MotionDetector:
    """
    Detects motion using optical flow and signal variance analysis
    """
    def __init__(self, flow_threshold=None, variance_threshold=None, grace_period=None):
        self.flow_threshold = flow_threshold or config.OPTICAL_FLOW_THRESHOLD
        self.variance_threshold = variance_threshold or config.SIGNAL_VARIANCE_THRESHOLD
        self.grace_period = grace_period or config.MOTION_GRACE_PERIOD
        
        # State tracking
        self.prev_gray = None
        self.motion_detected = False
        self.grace_counter = 0
        self.motion_magnitude = 0.0
        
        # Signal variance tracking
        self.signal_history = []
        self.max_signal_history = 60  # Last 60 samples for variance check
        
        logger.info(f"MotionDetector initialized: flow_threshold={self.flow_threshold}, variance_threshold={self.variance_threshold}")
    
    def calculate_optical_flow(self, frame, roi_bbox=None):
        """
        Calculate optical flow magnitude in frame or ROI
        
        Args:
            frame: Current BGR frame
            roi_bbox: Optional bounding box (x, y, w, h) to restrict flow calculation
            
        Returns:
            flow_magnitude: Average optical flow magnitude
            flow_detected: True if flow exceeds threshold
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Extract ROI if specified
        if roi_bbox is not None:
            x, y, w, h = roi_bbox
            gray = gray[y:y+h, x:x+w]
        
        # Need previous frame for flow calculation
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0, False
        
        # Ensure same size
        if self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return 0.0, False
        
        # Calculate dense optical flow using Farneback method
        try:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray,
                gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
            
            # Calculate magnitude
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_magnitude = np.mean(mag)
            
            # Check threshold
            flow_detected = flow_magnitude > self.flow_threshold
            
            # Update previous frame
            self.prev_gray = gray
            
            return flow_magnitude, flow_detected
            
        except Exception as e:
            logger.error(f"Optical flow calculation error: {e}")
            self.prev_gray = gray
            return 0.0, False
    
    def calculate_signal_variance(self, signal_value):
        """
        Calculate signal variance to detect sudden changes
        
        Args:
            signal_value: Current signal value
            
        Returns:
            variance_ratio: Variance relative to mean
            variance_detected: True if variance exceeds threshold
        """
        # Add to history
        self.signal_history.append(signal_value)
        
        if len(self.signal_history) > self.max_signal_history:
            self.signal_history.pop(0)
        
        # Need sufficient history
        if len(self.signal_history) < 10:
            return 0.0, False
        
        # Calculate metrics
        signal_array = np.array(self.signal_history)
        mean_amplitude = np.mean(np.abs(signal_array))
        std_dev = np.std(signal_array)
        
        if mean_amplitude == 0:
            return 0.0, False
        
        variance_ratio = std_dev / mean_amplitude
        
        # Check threshold
        variance_detected = variance_ratio > self.variance_threshold
        
        return variance_ratio, variance_detected
    
    def detect_motion(self, frame, roi_bbox=None, signal_value=None):
        """
        Hybrid motion detection combining optical flow and signal variance
        
        Args:
            frame: Current BGR frame
            roi_bbox: Optional ROI bounding box for focused detection
            signal_value: Optional current signal value for variance check
            
        Returns:
            motion_detected: True if motion detected
            motion_magnitude: Magnitude of detected motion
            motion_type: Type of motion detected ('optical_flow', 'signal_variance', 'both', 'none')
        """
        # Optical flow detection
        flow_mag, flow_detected = self.calculate_optical_flow(frame, roi_bbox)
        
        # Signal variance detection (if signal provided)
        variance_detected = False
        variance_ratio = 0.0
        
        if signal_value is not None:
            variance_ratio, variance_detected = self.calculate_signal_variance(signal_value)
        
        # Determine motion type
        if flow_detected and variance_detected:
            motion_type = 'both'
            motion_detected = True
            motion_magnitude = max(flow_mag, variance_ratio * 10)  # Scale variance to comparable magnitude
        elif flow_detected:
            motion_type = 'optical_flow'
            motion_detected = True
            motion_magnitude = flow_mag
        elif variance_detected:
            motion_type = 'signal_variance'
            motion_detected = True
            motion_magnitude = variance_ratio * 10
        else:
            motion_type = 'none'
            motion_detected = False
            motion_magnitude = max(flow_mag, variance_ratio * 10)
        
        # Update state
        self.motion_detected = motion_detected
        self.motion_magnitude = motion_magnitude
        
        if motion_detected:
            self.grace_counter = 0
            logger.debug(f"Motion detected: type={motion_type}, magnitude={motion_magnitude:.2f}")
        else:
            self.grace_counter += 1
        
        return motion_detected, motion_magnitude, motion_type
    
    def is_in_grace_period(self, fps):
        """
        Check if still in grace period after motion stopped
        
        Args:
            fps: Current frame rate
            
        Returns:
            in_grace: True if in grace period
            remaining_frames: Frames remaining in grace period
        """
        grace_frames = int(fps * self.grace_period)
        in_grace = self.grace_counter < grace_frames
        remaining_frames = max(0, grace_frames - self.grace_counter)
        
        return in_grace, remaining_frames
    
    def should_pause_processing(self, fps):
        """
        Determine if signal processing should be paused due to motion
        
        Args:
            fps: Current frame rate
            
        Returns:
            should_pause: True if processing should pause
        """
        # Pause if motion detected or still in grace period
        in_grace, _ = self.is_in_grace_period(fps)
        should_pause = self.motion_detected or in_grace
        
        return should_pause
    
    def get_status(self, fps):
        """
        Get current motion detection status
        
        Args:
            fps: Current FPS
            
        Returns:
            status: Dictionary with motion information
        """
        in_grace, remaining = self.is_in_grace_period(fps)
        
        status = {
            'motion_detected': self.motion_detected,
            'motion_magnitude': self.motion_magnitude,
            'in_grace_period': in_grace,
            'grace_remaining_frames': remaining,
            'should_pause': self.should_pause_processing(fps)
        }
        
        return status
    
    def reset(self):
        """Reset motion detector state"""
        self.prev_gray = None
        self.motion_detected = False
        self.grace_counter = 0
        self.motion_magnitude = 0.0
        self.signal_history.clear()
        logger.debug("MotionDetector reset")
