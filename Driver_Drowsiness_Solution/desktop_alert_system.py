import pygame
import os
import time
import threading


class Alerter:
    """
    Alert system for driver drowsiness detection.
    
    Features:
    - Time-based drowsiness threshold (configurable, default 3 seconds)
    - Continuous alarm loop while in red-alert state
    - Speaker output via pygame (laptop speakers by default)
    - Thread-safe operation for use with Flask/SocketIO
    - Designed for future device extensibility (phone, external speaker, etc.)
    """

    def __init__(self, sound_path="alarm.wav", threshold_seconds=3.0):
        self.sound_path = sound_path
        self.threshold_seconds = threshold_seconds  # How long drowsy before alarm

        # Drowsiness timing state
        self._drowsy_start_time = None   # When current drowsy streak began
        self._is_alarm_active = False    # Whether alarm sound is currently playing
        self._lock = threading.Lock()    # Thread safety

        # Initialize pygame mixer for laptop speaker output
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self._mixer_ready = True
        except Exception as e:
            print(f"Warning: Failed to initialize pygame mixer: {e}")
            print("Audio alerts will be disabled.")
            self._mixer_ready = False
            self.sound = None
            return

        # Load or create alarm sound
        if not os.path.exists(self.sound_path):
            print(f"Alarm file '{self.sound_path}' not found. Generating default tone...")
            self._create_alarm_tone()

        try:
            self.sound = pygame.mixer.Sound(self.sound_path)
            self.sound.set_volume(1.0)  # Max volume for safety alerts
        except Exception as e:
            print(f"Warning: Failed to load sound file: {e}")
            self.sound = None

    @property
    def threshold(self):
        """Current alarm threshold in seconds."""
        return self.threshold_seconds

    @threshold.setter
    def threshold(self, value):
        """Set alarm threshold in seconds (minimum 1 second)."""
        self.threshold_seconds = max(1.0, float(value))

    def get_config(self):
        """Return current alert configuration."""
        return {
            "threshold_seconds": self.threshold_seconds,
            "is_alarm_active": self._is_alarm_active,
            "mixer_ready": self._mixer_ready,
            "sound_loaded": self.sound is not None,
        }

    def update(self, label):
        """
        Called every frame with the current prediction label.
        Manages drowsy timing and triggers/stops alarm accordingly.
        
        Returns dict with current alert state info.
        """
        with self._lock:
            now = time.time()

            if label == "drowsy":
                # Start timing if this is a new drowsy streak
                if self._drowsy_start_time is None:
                    self._drowsy_start_time = now

                elapsed = now - self._drowsy_start_time
                time_remaining = max(0.0, self.threshold_seconds - elapsed)

                if elapsed >= self.threshold_seconds:
                    # Threshold exceeded — RED ALERT!
                    self._start_alarm()
                    return {
                        "alert_level": "red",
                        "alarm_active": True,
                        "drowsy_duration": round(elapsed, 1),
                        "time_remaining": 0.0,
                        "threshold": self.threshold_seconds,
                    }
                else:
                    # Drowsy but not yet at threshold — WARNING
                    return {
                        "alert_level": "warning",
                        "alarm_active": False,
                        "drowsy_duration": round(elapsed, 1),
                        "time_remaining": round(time_remaining, 1),
                        "threshold": self.threshold_seconds,
                    }
            else:
                # Driver is awake — reset everything
                self._drowsy_start_time = None
                self._stop_alarm()
                return {
                    "alert_level": "safe",
                    "alarm_active": False,
                    "drowsy_duration": 0.0,
                    "time_remaining": self.threshold_seconds,
                    "threshold": self.threshold_seconds,
                }

    def _start_alarm(self):
        """Start playing alarm sound on loop (laptop speaker)."""
        if not self._mixer_ready or not self.sound:
            return
        if not self._is_alarm_active:
            self.sound.play(loops=-1)  # Loop indefinitely
            self._is_alarm_active = True

    def _stop_alarm(self):
        """Stop alarm sound."""
        if not self._mixer_ready or not self.sound:
            return
        if self._is_alarm_active:
            self.sound.stop()
            self._is_alarm_active = False

    def force_stop(self):
        """Force stop the alarm (e.g. when user clicks dismiss)."""
        with self._lock:
            self._drowsy_start_time = None
            self._stop_alarm()

    def set_volume(self, volume):
        """Set alarm volume (0.0 to 1.0)."""
        if self.sound:
            self.sound.set_volume(max(0.0, min(1.0, float(volume))))

    def cleanup(self):
        """Clean up resources on shutdown."""
        self.force_stop()
        if self._mixer_ready:
            try:
                pygame.mixer.quit()
            except:
                pass

    def _create_alarm_tone(self):
        """Generate a piercing alarm tone WAV file."""
        import wave
        import struct
        import math

        sample_rate = 44100
        duration = 2.0  # 2 second loop

        try:
            obj = wave.open(self.sound_path, 'w')
            obj.setnchannels(1)
            obj.setsampwidth(2)
            obj.setframerate(sample_rate)

            for i in range(int(duration * sample_rate)):
                t = float(i) / sample_rate
                # Dual-tone siren effect (alternating frequencies)
                freq = 880.0 if (t % 0.5) < 0.25 else 660.0
                # Add urgency with amplitude modulation
                envelope = 0.8 + 0.2 * math.sin(2 * math.pi * 4 * t)
                value = int(32767 * envelope * math.sin(2 * math.pi * freq * t))
                value = max(-32767, min(32767, value))
                data = struct.pack('<h', value)
                obj.writeframesraw(data)

            obj.close()
            print(f"Generated alarm tone: {self.sound_path}")
        except Exception as e:
            print(f"Could not create alarm sound: {e}")
