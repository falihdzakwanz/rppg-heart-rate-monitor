"""
Configuration file for Real-time rPPG System
All parameters can be tuned for different environments and hardware
"""

# ============================================================================
# CAMERA SETTINGS
# ============================================================================
CAMERA_ID = 0
TARGET_FPS = [60, 30, 20, 15]  # Priority order for FPS cascade
RESOLUTION = (1280, 720)  # (width, height), set to None for camera default
FPS_VALIDATION_THRESHOLD = 0.8  # Accept FPS if actual >= target * threshold

# ============================================================================
# SIGNAL PROCESSING
# ============================================================================
WINDOW_FAST_DURATION = 10  # seconds - fast window for responsive estimation
WINDOW_SLOW_DURATION = 30  # seconds - slow window for accurate estimation
UPDATE_INTERVAL_FAST = 1.0  # seconds - how often to update fast estimate
UPDATE_INTERVAL_SLOW = 5.0  # seconds - how often to update slow estimate

# ============================================================================
# FILTERING
# ============================================================================
BANDPASS_LOW = 0.67  # Hz (corresponds to 40 BPM)
BANDPASS_HIGH = 4.0  # Hz (corresponds to 240 BPM)
FILTER_ORDER = 4  # Butterworth filter order
BPM_MIN = 40  # Minimum physiologically valid BPM
BPM_MAX = 240  # Maximum physiologically valid BPM

# ============================================================================
# MOTION DETECTION
# ============================================================================
OPTICAL_FLOW_THRESHOLD = 2.0  # pixels - threshold for optical flow magnitude
SIGNAL_VARIANCE_THRESHOLD = 0.15  # relative to mean amplitude
MOTION_GRACE_PERIOD = 3.0  # seconds - wait time before resuming after motion
MOTION_HOLD_DURATION = 10.0  # seconds - max time to hold BPM during motion
NO_FACE_TIMEOUT = 5.0  # seconds - clear buffers if no face detected this long

# ============================================================================
# LIGHTING
# ============================================================================
CLAHE_CLIP_LIMIT = 2.0  # Contrast limiting for adaptive histogram equalization
CLAHE_TILE_SIZE = (8, 8)  # Grid size for CLAHE
BRIGHTNESS_CHANGE_THRESHOLD = 20  # 0-255 scale - sudden lighting change detection
LIGHTING_GRACE_PERIOD = 2.0  # seconds - discard signal after lighting change

# ============================================================================
# SIGNAL QUALITY
# ============================================================================
SQI_THRESHOLD_HIGH = 0.8  # Switch to slow window if SQI above this
SQI_THRESHOLD_LOW = (
    0.15  # Pause estimation if SQI below this (lowered for better detection)
)
SNR_THRESHOLD = (
    0.0  # dB - minimum SNR for valid BPM estimate (lowered for better detection)
)

# ============================================================================
# ROI SETTINGS
# ============================================================================
USE_MULTI_ROI = True  # Use multiple facial regions
ROI_REGIONS = ["forehead", "left_cheek", "right_cheek"]
ROI_WEIGHTS = [0.4, 0.3, 0.3]  # Weight per region for fusion

# Skin segmentation in YCbCr color space
SKIN_CB_MIN = 77
SKIN_CB_MAX = 127
SKIN_CR_MIN = 133
SKIN_CR_MAX = 173

# ============================================================================
# VISUALIZATION
# ============================================================================
PLOT_HISTORY_DURATION = 60  # seconds - BPM history to display
PLOT_SIGNAL_DURATION = 10  # seconds - signal waveform to display
UPDATE_RATE = 30  # Hz - visualization update rate
SHOW_DEBUG_INFO = True  # Show detailed debug information

# ============================================================================
# PERFORMANCE
# ============================================================================
MAX_QUEUE_SIZE = 5  # Maximum frames in processing queue
ENABLE_PROFILING = True  # Track FPS and latency metrics
AUTO_OPTIMIZE = True  # Suggest optimizations if performance issues
PERFORMANCE_CHECK_INTERVAL = 5.0  # seconds - how often to check performance

# Camera reconnection
MAX_RECONNECT_RETRIES = 5
RECONNECT_WAIT_TIMES = [1, 2, 5, 10, 30]  # seconds - exponential backoff

# ============================================================================
# LOGGING
# ============================================================================
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
SAVE_SIGNAL_DATA = False  # Save raw signal data to CSV for analysis
LOG_DIR = "logs"  # Directory for log files
MAX_LOG_SIZE = 5 * 1024 * 1024  # 5 MB
LOG_BACKUP_COUNT = 3  # Keep 3 backup log files

# ============================================================================
# CALIBRATION
# ============================================================================
AUTO_CALIBRATE = False  # Run automatic calibration phase at startup
CALIBRATION_DURATION = 10  # seconds - calibration measurement time
CALIBRATION_FILE = "user_calibration.json"  # Save calibration results
THRESHOLD_ADAPTATION_RANGE = 0.2  # ±20% threshold adjustment

# ============================================================================
# ADVANCED SIGNAL PROCESSING
# ============================================================================
USE_DETRENDING = True  # Apply detrending to remove baseline wander
DETRENDING_METHOD = "smoothness_priors"  # 'smoothness_priors' or 'polynomial'
POLYNOMIAL_ORDER = 3  # For polynomial detrending

# Temporal smoothing for BPM output
ENABLE_TEMPORAL_SMOOTHING = True
EMA_ALPHA = 0.3  # Exponential moving average smoothing factor (0-1)

# Cross-validation between FFT and peak detection
ENABLE_CROSS_VALIDATION = True
CROSS_VALIDATION_TOLERANCE = 5  # BPM - max difference between methods
