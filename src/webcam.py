"""Smart Bytes Club real-time object detection desktop application.

Install dependencies with:
    python -m pip install opencv-python ultralytics pillow

Run from the project directory with:
    python src\\webcam.py

Place the club logo at the project root as ``smartBytesLogo.png``. The YOLOv8n
weights are loaded from the project root and downloaded there automatically
the first time the application runs if they are not already present.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "yolov8n.pt"
LOGO_PATH = PROJECT_DIR / "smartBytesLogo.png"


class DetectionWorker(threading.Thread):
    """Own the camera and run YOLO inference outside Tk's UI thread."""

    def __init__(self, detection_enabled: threading.Event) -> None:
        super().__init__(name="webcam-detection", daemon=True)
        self.stop_event = threading.Event()
        self.detection_enabled = detection_enabled
        self.messages: queue.Queue[tuple[str, str]] = queue.Queue()
        self._frame_lock = threading.Lock()
        self._latest_frame: tuple[np.ndarray, float, int] | None = None

    def stop(self) -> None:
        self.stop_event.set()

    def latest_frame(self) -> tuple[np.ndarray, float, int] | None:
        with self._frame_lock:
            return self._latest_frame

    def run(self) -> None:
        camera: cv2.VideoCapture | None = None
        try:
            self.messages.put(("status", "Loading YOLOv8n model..."))
            model = YOLO(str(MODEL_PATH))
            if self.stop_event.is_set():
                return

            self.messages.put(("status", "Opening webcam..."))
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                raise RuntimeError(
                    "Could not open the default webcam. Check that it is "
                    "connected and not in use by another application."
                )

            self.messages.put(("status", "Webcam is running."))
            frame_count = 0
            objects_detected = 0
            fps = 0.0
            fps_started_at = time.perf_counter()

            while not self.stop_event.is_set():
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")

                if self.detection_enabled.is_set():
                    results = model.predict(frame, verbose=False)
                    frame = results[0].plot()
                    objects_detected = len(results[0].boxes)
                else:
                    objects_detected = 0

                frame_count += 1
                elapsed = time.perf_counter() - fps_started_at
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_started_at = time.perf_counter()

                with self._frame_lock:
                    self._latest_frame = (frame, fps, objects_detected)
        except Exception as exc:
            self.messages.put(("error", f"{type(exc).__name__}: {exc}"))
        finally:
            if camera is not None:
                camera.release()


class ObjectDetectionApp:
    """Tkinter UI for starting and controlling the detection worker."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Smart Bytes Club - YOLOv8 Object Detection")
        self.root.geometry("1000x720")
        self.root.minsize(640, 480)
        self.root.configure(bg="#10131a")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.worker: DetectionWorker | None = None
        self.detection_enabled = threading.Event()
        self.detection_enabled.set()
        self.closing = False
        self._photo: ImageTk.PhotoImage | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Action.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(14, 9),
            background="#5637a5",
            foreground="#ffffff",
        )
        style.map("Action.TButton", background=[("active", "#6b4bc0")])

        header = tk.Frame(self.root, bg="#191d27", padx=18, pady=12)
        header.pack(fill=tk.X)

        if LOGO_PATH.is_file():
            try:
                with Image.open(LOGO_PATH) as logo:
                    logo.thumbnail((74, 74))
                    self._logo = ImageTk.PhotoImage(logo.copy())
                tk.Label(header, image=self._logo, bg="#191d27").pack(
                    side=tk.LEFT, padx=(0, 14)
                )
            except OSError as exc:
                tk.Label(
                    header,
                    text=f"Logo unavailable: {exc}",
                    fg="#ffcf70",
                    bg="#191d27",
                ).pack(side=tk.LEFT, padx=(0, 14))

        title_block = tk.Frame(header, bg="#191d27")
        title_block.pack(side=tk.LEFT, fill=tk.Y, expand=True)
        tk.Label(
            title_block,
            text="Smart Bytes Club",
            font=("Segoe UI", 19, "bold"),
            fg="#ffffff",
            bg="#191d27",
        ).pack(anchor=tk.W, pady=(7, 0))
        tk.Label(
            title_block,
            text="YOLOv8 real-time object detection",
            font=("Segoe UI", 10),
            fg="#b7bac5",
            bg="#191d27",
        ).pack(anchor=tk.W)

        controls = tk.Frame(self.root, bg="#10131a", padx=16, pady=12)
        controls.pack(fill=tk.X)
        self.start_button = ttk.Button(
            controls,
            text="Start webcam",
            style="Action.TButton",
            command=self.start,
        )
        self.start_button.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_button = ttk.Button(
            controls,
            text="Stop webcam",
            style="Action.TButton",
            command=self.stop,
            state=tk.DISABLED,
        )
        self.stop_button.pack(side=tk.LEFT, padx=8)
        self.detection_button = ttk.Button(
            controls,
            text="Detection: ON",
            style="Action.TButton",
            command=self.toggle_detection,
            state=tk.DISABLED,
        )
        self.detection_button.pack(side=tk.LEFT, padx=8)
        ttk.Button(
            controls,
            text="Quit",
            style="Action.TButton",
            command=self.close,
        ).pack(side=tk.RIGHT)

        self.video_label = tk.Label(
            self.root,
            text="Press Start webcam to begin",
            font=("Segoe UI", 14),
            fg="#b7bac5",
            bg="#080a0f",
        )
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 12))

        self.status_var = tk.StringVar(value="Ready")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            anchor=tk.W,
            font=("Segoe UI", 9),
            fg="#d1d4dd",
            bg="#191d27",
            padx=16,
            pady=8,
        ).pack(fill=tk.X, side=tk.BOTTOM)

    def start(self) -> None:
        if self.worker is not None or self.closing:
            return

        self.detection_enabled.set()
        self.detection_button.configure(text="Detection: ON", state=tk.NORMAL)
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.status_var.set("Starting webcam...")

        self.worker = DetectionWorker(self.detection_enabled)
        self.worker.start()
        self.root.after(30, self._poll_worker)

    def stop(self) -> None:
        if self.worker is None:
            return

        self.worker.stop()
        self.stop_button.configure(state=tk.DISABLED)
        self.detection_button.configure(state=tk.DISABLED)
        self.status_var.set("Stopping webcam...")

    def toggle_detection(self) -> None:
        if self.detection_enabled.is_set():
            self.detection_enabled.clear()
            self.detection_button.configure(text="Detection: OFF")
        else:
            self.detection_enabled.set()
            self.detection_button.configure(text="Detection: ON")

    def _poll_worker(self) -> None:
        worker = self.worker
        if worker is None:
            return

        while True:
            try:
                kind, text = worker.messages.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.status_var.set(text)
            elif kind == "error":
                self.status_var.set("Webcam stopped because of an error.")
                if not self.closing:
                    messagebox.showerror("Object detection error", text, parent=self.root)

        latest = worker.latest_frame()
        if latest is not None and not self.closing:
            frame, fps, object_count = latest
            self._show_frame(frame)
            if not worker.stop_event.is_set():
                detection_state = (
                    "Detection ON"
                    if self.detection_enabled.is_set()
                    else "Detection OFF"
                )
                self.status_var.set(
                    f"Streaming | {fps:.1f} FPS | Objects: {object_count} "
                    f"| {detection_state}"
                )

        if not worker.is_alive():
            worker.join()
            self.worker = None
            if self.closing:
                self.root.destroy()
                return
            self.start_button.configure(state=tk.NORMAL)
            self.stop_button.configure(state=tk.DISABLED)
            self.detection_button.configure(state=tk.DISABLED)
            if self.status_var.get() == "Stopping webcam...":
                self.status_var.set("Webcam stopped.")
            return

        self.root.after(30, self._poll_worker)

    def _show_frame(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        available_width = max(self.video_label.winfo_width(), 1)
        available_height = max(self.video_label.winfo_height(), 1)
        scale = min(available_width / width, available_height / height)
        display_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        resized = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
        image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        self._photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=self._photo, text="")

    def close(self) -> None:
        if self.closing:
            return
        self.closing = True
        if self.worker is None:
            self.root.destroy()
            return

        self.status_var.set("Closing safely; releasing webcam...")
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.DISABLED)
        self.detection_button.configure(state=tk.DISABLED)
        self.worker.stop()


def main() -> None:
    root = tk.Tk()
    ObjectDetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
