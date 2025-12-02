"""
Visualizer Module
Real-time visualization dashboard with multiple subplots
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from collections import deque
import logging
import config

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Creates and updates real-time visualization dashboard
    """

    def __init__(self, fps):
        self.fps = fps

        # BPM history tracking
        history_duration = config.PLOT_HISTORY_DURATION
        self.bpm_history_size = int(
            fps * history_duration / config.UPDATE_INTERVAL_FAST
        )

        self.bpm_fast_history = deque(maxlen=self.bpm_history_size)
        self.bpm_slow_history = deque(maxlen=self.bpm_history_size)
        self.bpm_timestamps = deque(maxlen=self.bpm_history_size)
        self.time_elapsed = 0

        # Setup matplotlib figure
        self.setup_figure()

        logger.info("Visualizer initialized")

    def setup_figure(self):
        """Setup matplotlib figure with subplots"""
        # Create figure with moderate size
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(13, 7.5))
        self.fig.canvas.manager.set_window_title("Real-time rPPG Heart Rate Monitor")

        # Set modern dark theme with custom colors
        self.fig.patch.set_facecolor("#0a0e27")  # Deep blue-black background

        # Adjust figure margins to prevent overlap
        self.fig.subplots_adjust(left=0.06, right=0.98, top=0.96, bottom=0.06)

        # Create grid layout (3 rows, 3 columns) with better spacing
        gs = GridSpec(3, 3, figure=self.fig, hspace=0.4, wspace=0.35)

        # Subplot 1: Video feed (top-left, large)
        self.ax_video = self.fig.add_subplot(gs[0:2, 0])
        self.ax_video.set_title(
            "Video Feed", fontsize=11, pad=10, color="#00d4ff", weight="bold"
        )
        self.ax_video.set_facecolor("#0f1419")
        self.ax_video.axis("off")

        # Subplot 2: Signal waveform (top-middle)
        self.ax_signal = self.fig.add_subplot(gs[0, 1:])
        self.ax_signal.set_title(
            "rPPG Signal (10s)", fontsize=11, pad=10, color="#00ff88", weight="bold"
        )
        self.ax_signal.set_facecolor("#0f1419")
        self.ax_signal.set_xlabel("Time (s)", fontsize=9, color="#88aaff")
        self.ax_signal.set_ylabel("Amplitude", fontsize=9, color="#88aaff")
        self.ax_signal.tick_params(labelsize=8, colors="#6688cc")
        self.ax_signal.grid(True, alpha=0.2, color="#334466", linestyle="--")
        self.ax_signal.spines["bottom"].set_color("#4466aa")
        self.ax_signal.spines["left"].set_color("#4466aa")
        self.ax_signal.spines["top"].set_visible(False)
        self.ax_signal.spines["right"].set_visible(False)

        # Subplot 3: FFT Spectrum (middle-middle)
        self.ax_fft = self.fig.add_subplot(gs[1, 1:])
        self.ax_fft.set_title(
            "Frequency Spectrum", fontsize=11, pad=10, color="#ffaa00", weight="bold"
        )
        self.ax_fft.set_facecolor("#0f1419")
        self.ax_fft.set_xlabel("Frequency (Hz)", fontsize=9, color="#88aaff")
        self.ax_fft.set_ylabel("Magnitude", fontsize=9, color="#88aaff")
        self.ax_fft.tick_params(labelsize=8, colors="#6688cc")
        self.ax_fft.grid(True, alpha=0.2, color="#334466", linestyle="--")
        self.ax_fft.spines["bottom"].set_color("#4466aa")
        self.ax_fft.spines["left"].set_color("#4466aa")
        self.ax_fft.spines["top"].set_visible(False)
        self.ax_fft.spines["right"].set_visible(False)

        # Subplot 4: BPM History (bottom, full width)
        self.ax_bpm = self.fig.add_subplot(gs[2, :])
        self.ax_bpm.set_title(
            "BPM History (60s)", fontsize=11, pad=10, color="#ff4488", weight="bold"
        )
        self.ax_bpm.set_facecolor("#0f1419")
        self.ax_bpm.set_xlabel("Time (s)", fontsize=9, color="#88aaff")
        self.ax_bpm.set_ylabel("BPM", fontsize=9, color="#88aaff")
        self.ax_bpm.set_ylim([40, 120])
        self.ax_bpm.tick_params(labelsize=8, colors="#6688cc")
        self.ax_bpm.grid(True, alpha=0.2, color="#334466", linestyle="--")
        self.ax_bpm.spines["bottom"].set_color("#4466aa")
        self.ax_bpm.spines["left"].set_color("#4466aa")
        self.ax_bpm.spines["top"].set_visible(False)
        self.ax_bpm.spines["right"].set_visible(False)

        # Initialize plot elements
        self.video_img = None
        self.signal_line_raw = None
        self.signal_line_filtered = None
        self.fft_line = None
        self.fft_peak_marker = None
        self.bpm_line_fast = None
        self.bpm_line_slow = None

        plt.ion()  # Interactive mode
        plt.show(block=False)

    def update_video_feed(
        self,
        frame,
        rois=None,
        face_detected=True,
        motion_warning=False,
        camera_status="Connected",
    ):
        """
        Update video feed with overlays

        Args:
            frame: BGR frame from camera
            rois: Dictionary of ROI data
            face_detected: True if face is detected
            motion_warning: True if motion detected
            camera_status: Camera connection status string
        """
        if frame is None:
            return

        display_frame = frame.copy()

        # Add status overlays
        h, w = display_frame.shape[:2]

        # No face detected warning
        if not face_detected:
            cv2.rectangle(display_frame, (10, 10), (w - 10, 80), (0, 0, 255), -1)
            cv2.putText(
                display_frame,
                "NO FACE DETECTED",
                (w // 2 - 150, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                2,
            )

        # Motion warning banner
        if motion_warning:
            cv2.rectangle(
                display_frame, (10, h - 60), (w - 10, h - 10), (0, 165, 255), -1
            )
            cv2.putText(
                display_frame,
                "MOTION DETECTED - HOLD",
                (w // 2 - 180, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

        # Camera status
        if camera_status != "Connected":
            cv2.rectangle(display_frame, (10, 90), (w - 10, 140), (0, 0, 200), -1)
            cv2.putText(
                display_frame,
                f"CAMERA: {camera_status}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        # Convert BGR to RGB for matplotlib
        display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

        # Update or create image
        if self.video_img is None:
            self.video_img = self.ax_video.imshow(display_frame_rgb)
        else:
            self.video_img.set_data(display_frame_rgb)

    def update_signal_plot(self, raw_signal, filtered_signal):
        """
        Update signal waveform plot

        Args:
            raw_signal: Raw signal array
            filtered_signal: Filtered signal array
        """
        self.ax_signal.clear()
        self.ax_signal.set_title(
            "rPPG Signal (10s)", fontsize=11, pad=10, color="#00ff88", weight="bold"
        )
        self.ax_signal.set_facecolor("#0f1419")
        self.ax_signal.set_xlabel("Time (s)", fontsize=9, color="#88aaff")
        self.ax_signal.set_ylabel("Amplitude", fontsize=9, color="#88aaff")
        self.ax_signal.tick_params(labelsize=8, colors="#6688cc")
        self.ax_signal.grid(True, alpha=0.2, color="#334466", linestyle="--")
        self.ax_signal.spines["bottom"].set_color("#4466aa")
        self.ax_signal.spines["left"].set_color("#4466aa")
        self.ax_signal.spines["top"].set_visible(False)
        self.ax_signal.spines["right"].set_visible(False)

        has_data = False

        if raw_signal is not None and len(raw_signal) > 10:
            # Create time array
            duration = min(config.PLOT_SIGNAL_DURATION, len(raw_signal) / self.fps)
            num_samples = min(len(raw_signal), int(self.fps * duration))
            time_array = np.linspace(0, duration, num_samples)

            # Plot last N seconds
            raw_plot = raw_signal[-num_samples:]

            # Normalize for display
            if np.std(raw_plot) > 0:
                raw_norm = (raw_plot - np.mean(raw_plot)) / (np.std(raw_plot) + 1e-6)
                self.ax_signal.plot(
                    time_array,
                    raw_norm,
                    color="#00d4ff",
                    alpha=0.6,
                    linewidth=1.5,
                    label="Raw",
                )
                has_data = True

        if filtered_signal is not None and len(filtered_signal) > 10:
            duration = min(config.PLOT_SIGNAL_DURATION, len(filtered_signal) / self.fps)
            num_samples = min(len(filtered_signal), int(self.fps * duration))
            time_array = np.linspace(0, duration, num_samples)

            filtered_plot = filtered_signal[-num_samples:]

            if np.std(filtered_plot) > 0:
                filtered_norm = (filtered_plot - np.mean(filtered_plot)) / (
                    np.std(filtered_plot) + 1e-6
                )
                self.ax_signal.plot(
                    time_array,
                    filtered_norm,
                    color="#00ff88",
                    linewidth=2,
                    label="Filtered",
                )
                has_data = True

        # Only show legend if there's data
        if has_data:
            self.ax_signal.legend(loc="upper right", fontsize=8, framealpha=0.7)
        else:
            # Show waiting message
            self.ax_signal.text(
                0.5,
                0.5,
                "Waiting for signal data...",
                ha="center",
                va="center",
                transform=self.ax_signal.transAxes,
                fontsize=11,
                color="#ffaa00",
                weight="bold",
            )

        self.ax_signal.set_xlim([0, config.PLOT_SIGNAL_DURATION])
        self.ax_signal.set_ylim([-3, 3])

    def update_fft_plot(self, freqs, magnitude, peak_freq=None):
        """
        Update FFT spectrum plot

        Args:
            freqs: Frequency array
            magnitude: Magnitude array
            peak_freq: Peak frequency in Hz
        """
        self.ax_fft.clear()
        self.ax_fft.set_title(
            "Frequency Spectrum", fontsize=11, pad=10, color="#ffaa00", weight="bold"
        )
        self.ax_fft.set_facecolor("#0f1419")
        self.ax_fft.set_xlabel("Frequency (Hz)", fontsize=9, color="#88aaff")
        self.ax_fft.set_ylabel("Magnitude", fontsize=9, color="#88aaff")
        self.ax_fft.tick_params(labelsize=8, colors="#6688cc")
        self.ax_fft.grid(True, alpha=0.2, color="#334466", linestyle="--")
        self.ax_fft.spines["bottom"].set_color("#4466aa")
        self.ax_fft.spines["left"].set_color("#4466aa")
        self.ax_fft.spines["top"].set_visible(False)
        self.ax_fft.spines["right"].set_visible(False)

        if freqs is not None and magnitude is not None:
            # Focus on physiological range
            valid_idx = np.where(
                (freqs >= config.BANDPASS_LOW) & (freqs <= config.BANDPASS_HIGH)
            )

            if len(valid_idx[0]) > 0:
                plot_freqs = freqs[valid_idx]
                plot_mag = magnitude[valid_idx]

                # Gradient fill under curve
                self.ax_fft.fill_between(
                    plot_freqs, plot_mag, alpha=0.3, color="#ffaa00"
                )
                self.ax_fft.plot(plot_freqs, plot_mag, color="#ffdd00", linewidth=2.5)

                # Mark peak frequency
                if peak_freq is not None:
                    peak_bpm = peak_freq * 60
                    peak_mag = np.max(plot_mag)
                    self.ax_fft.plot(
                        [peak_freq],
                        [peak_mag],
                        "o",
                        color="#ff4488",
                        markersize=12,
                        markeredgecolor="#ffffff",
                        markeredgewidth=2,
                    )
                    self.ax_fft.axvline(
                        x=peak_freq,
                        color="#ff4488",
                        linestyle="--",
                        alpha=0.7,
                        linewidth=2,
                    )

                    # Add text annotation (safe rendering)
                    try:
                        self.ax_fft.text(
                            peak_freq,
                            peak_mag,
                            f"  {peak_bpm:.1f} BPM",
                            color="#ff4488",
                            fontsize=10,
                            va="bottom",
                            weight="bold",
                            bbox=dict(
                                boxstyle="round,pad=0.5",
                                facecolor="#0f1419",
                                edgecolor="#ff4488",
                                alpha=0.8,
                            ),
                        )
                    except:
                        pass

                # Mark harmonic if visible
                if peak_freq is not None and peak_freq * 2 <= config.BANDPASS_HIGH:
                    self.ax_fft.axvline(
                        x=peak_freq * 2,
                        color="orange",
                        linestyle=":",
                        alpha=0.3,
                        label="2nd harmonic",
                    )
                    self.ax_fft.legend(loc="upper right", fontsize=8, framealpha=0.7)

        self.ax_fft.set_xlim([config.BANDPASS_LOW, config.BANDPASS_HIGH])

    def update_bpm_history(self, bpm_fast, bpm_slow, bpm_active):
        """
        Update BPM history plot

        Args:
            bpm_fast: Current fast window BPM
            bpm_slow: Current slow window BPM
            bpm_active: Currently active BPM
        """
        # Add to history
        self.time_elapsed += config.UPDATE_INTERVAL_FAST
        self.bpm_timestamps.append(self.time_elapsed)

        if bpm_fast is not None:
            self.bpm_fast_history.append(bpm_fast)
        else:
            self.bpm_fast_history.append(np.nan)

        if bpm_slow is not None:
            self.bpm_slow_history.append(bpm_slow)
        else:
            self.bpm_slow_history.append(np.nan)

        # Clear and redraw
        self.ax_bpm.clear()
        self.ax_bpm.set_title(
            "BPM History (60s)", fontsize=11, pad=10, color="#ff4488", weight="bold"
        )
        self.ax_bpm.set_facecolor("#0f1419")
        self.ax_bpm.set_xlabel("Time (s)", fontsize=9, color="#88aaff")
        self.ax_bpm.set_ylabel("BPM", fontsize=9, color="#88aaff")
        self.ax_bpm.tick_params(labelsize=8, colors="#6688cc")
        self.ax_bpm.grid(True, alpha=0.2, color="#334466", linestyle="--")
        self.ax_bpm.spines["bottom"].set_color("#4466aa")
        self.ax_bpm.spines["left"].set_color("#4466aa")
        self.ax_bpm.spines["top"].set_visible(False)
        self.ax_bpm.spines["right"].set_visible(False)

        if len(self.bpm_timestamps) > 0:
            times = np.array(list(self.bpm_timestamps))
            fast_vals = np.array(list(self.bpm_fast_history))
            slow_vals = np.array(list(self.bpm_slow_history))

            # Adjust time to show last 60 seconds
            time_offset = max(0, self.time_elapsed - config.PLOT_HISTORY_DURATION)
            times_plot = times - time_offset

            # Plot fast window with gradient shadow
            self.ax_bpm.plot(
                times_plot,
                fast_vals,
                color="#00d4ff",
                linewidth=2,
                alpha=0.8,
                label="⚡ Fast (10s)",
            )

            # Plot slow window with gradient shadow
            self.ax_bpm.plot(
                times_plot,
                slow_vals,
                color="#00ff88",
                linewidth=2,
                alpha=0.8,
                label="🎯 Slow (30s)",
            )

            # Highlight active BPM
            if bpm_active is not None:
                # Determine which line to highlight
                if bpm_slow is not None and abs(bpm_active - bpm_slow) < 1:
                    # Active is slow
                    self.ax_bpm.plot(
                        times_plot[-1:],
                        slow_vals[-1:],
                        "o",
                        color="#00ff88",
                        markersize=12,
                        markeredgecolor="#ffffff",
                        markeredgewidth=2,
                        label="✓ Active",
                    )
                elif bpm_fast is not None:
                    # Active is fast
                    self.ax_bpm.plot(
                        times_plot[-1:],
                        fast_vals[-1:],
                        "o",
                        color="#00d4ff",
                        markersize=12,
                        markeredgecolor="#ffffff",
                        markeredgewidth=2,
                        label="✓ Active",
                    )

        self.ax_bpm.legend(loc="upper left", fontsize=8, framealpha=0.7)
        self.ax_bpm.set_xlim([0, config.PLOT_HISTORY_DURATION])
        self.ax_bpm.set_ylim([config.BPM_MIN, config.BPM_MAX])

        # Add reference lines with labels
        self.ax_bpm.axhline(
            y=60, color="#4466aa", linestyle=":", alpha=0.5, linewidth=1
        )
        self.ax_bpm.axhline(
            y=100, color="#4466aa", linestyle=":", alpha=0.5, linewidth=1
        )
        self.ax_bpm.text(
            1, 62, "Normal Resting", fontsize=7, color="#6688cc", alpha=0.7
        )
        self.ax_bpm.text(1, 102, "Elevated", fontsize=7, color="#6688cc", alpha=0.7)

    def create_status_panel_image(self, status_info):
        """
        Create status panel as image overlay

        Args:
            status_info: Dictionary with status information

        Returns:
            status_img: Image with status information
        """
        # Create blank image for status
        img = np.zeros((400, 400, 3), dtype=np.uint8)

        # Background
        img[:] = (40, 40, 40)

        y_pos = 30
        line_height = 35

        # Title
        cv2.putText(
            img,
            "STATUS PANEL",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        y_pos += line_height + 10

        # BPM Display (large)
        bpm_display = status_info.get("bpm_active", "--")
        bpm_text = (
            f"{bpm_display:.0f}"
            if isinstance(bpm_display, (int, float)) and bpm_display is not None
            else "--"
        )

        cv2.putText(
            img,
            f"BPM: {bpm_text}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        y_pos += line_height + 20

        # SQI (Signal Quality Index)
        sqi = status_info.get("sqi", 0.0)
        sqi_color = (
            (0, 255, 0) if sqi > 0.7 else (0, 255, 255) if sqi > 0.4 else (0, 0, 255)
        )
        cv2.putText(
            img,
            f"SQI: {sqi:.2f}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            sqi_color,
            2,
        )

        # SQI bar
        bar_x, bar_y = 150, y_pos - 20
        bar_w, bar_h = 200, 20
        cv2.rectangle(
            img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 100, 100), -1
        )
        cv2.rectangle(
            img,
            (bar_x, bar_y),
            (bar_x + int(bar_w * sqi), bar_y + bar_h),
            sqi_color,
            -1,
        )
        y_pos += line_height

        # Motion indicator
        motion = status_info.get("motion_detected", False)
        motion_color = (0, 0, 255) if motion else (0, 255, 0)
        motion_text = "MOTION" if motion else "STABLE"
        cv2.putText(
            img,
            f"Motion: {motion_text}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            motion_color,
            2,
        )
        y_pos += line_height

        # Lighting status
        lighting = status_info.get("lighting_stable", True)
        light_color = (0, 255, 0) if lighting else (0, 165, 255)
        light_text = "STABLE" if lighting else "CHANGING"
        cv2.putText(
            img,
            f"Light: {light_text}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            light_color,
            2,
        )
        y_pos += line_height

        # FPS
        fps_capture = status_info.get("fps_capture", 0)
        fps_processing = status_info.get("fps_processing", 0)
        cv2.putText(
            img,
            f"FPS: {fps_capture:.1f} / {fps_processing:.1f}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        y_pos += line_height

        # Active window mode
        window_mode = (
            "SLOW (30s)" if status_info.get("use_slow", False) else "FAST (10s)"
        )
        cv2.putText(
            img,
            f"Window: {window_mode}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )
        y_pos += line_height + 10

        # Face detected
        face = status_info.get("face_detected", False)
        face_color = (0, 255, 0) if face else (0, 0, 255)
        face_text = "YES" if face else "NO"
        cv2.putText(
            img,
            f"Face: {face_text}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            face_color,
            2,
        )

        return img

    def update(self, frame, rois, signal_data, fft_data, bpm_data, status_info):
        """
        Update all visualization elements

        Args:
            frame: Current video frame
            rois: ROI data
            signal_data: Tuple (raw_signal, filtered_signal)
            fft_data: Tuple (freqs, magnitude, peak_freq)
            bpm_data: Tuple (bpm_fast, bpm_slow, bpm_active)
            status_info: Status information dictionary
        """
        # Update video feed
        self.update_video_feed(
            frame,
            rois,
            face_detected=status_info.get("face_detected", True),
            motion_warning=status_info.get("motion_detected", False),
            camera_status=status_info.get("camera_status", "Connected"),
        )

        # Update signal plot
        raw_signal, filtered_signal = signal_data
        self.update_signal_plot(raw_signal, filtered_signal)

        # Update FFT plot
        freqs, magnitude, peak_freq = fft_data
        self.update_fft_plot(freqs, magnitude, peak_freq)

        # Update BPM history
        bpm_fast, bpm_slow, bpm_active = bpm_data
        self.update_bpm_history(bpm_fast, bpm_slow, bpm_active)

        # Refresh display with error handling
        try:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.001)
        except Exception as e:
            logger.debug(f"Visualization update error (non-critical): {e}")

    def close(self):
        """Close visualization"""
        plt.close(self.fig)
        logger.info("Visualizer closed")
