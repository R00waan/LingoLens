"""Reads an IP camera stream in a background thread and keeps only the newest frame."""
import threading
import time

import cv2


class CameraStream:
    def __init__(self):
        self._cap = None
        self._frame = None
        self._running = False
        self._thread = None
        self._lock = threading.Lock()

    def start(self, source):
        """source: 'http://PHONE_IP:8080/video' or '0' for the laptop webcam."""
        self.stop()
        source = source.strip()
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self):
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self._lock:
                self._frame = frame

    def read(self):
        """Newest frame (BGR) or None."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1)
        if self._cap is not None:
            self._cap.release()
        self._cap, self._thread, self._frame = None, None, None