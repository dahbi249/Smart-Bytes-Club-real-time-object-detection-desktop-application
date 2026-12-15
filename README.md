# Smart Bytes Club — Real-Time Object Detection Desktop App

A real-time webcam object detection desktop application built for **Smart Bytes Club** using Python, **Tkinter**, **OpenCV**, **Pillow**, and **Ultralytics YOLOv8n**.

---

## Features
- Real-time webcam detection with bounding boxes and class labels (`YOLOv8n`)
- Background inference thread (`DetectionWorker`) to keep the Tkinter UI responsive
- Controls to **Start webcam**, **Stop webcam**, toggle **Detection: ON / OFF**, and **Quit** cleanly
- Live status bar displaying stream state, FPS, detected object count, and detection toggle state
- Smart Bytes Club branding in the header via `smartBytesLogo.png`

---

## Project Structure
```text
Smart-Bytes-Club-real-time-object-detection-desktop-application/
├── src/
│   └── webcam.py          # Tkinter desktop app and YOLO detection worker
├── .gitignore
├── requirements.txt       # Project dependencies
├── smartBytesLogo.png     # Club logo displayed in the app header
└── yolov8n.pt             # YOLOv8n model weights (auto-downloaded if missing)
```
Quick Start
1. Clone the Repository
```text
git clone [https://github.com/dahbi249/Smart-Bytes-Club-real-time-object-detection-desktop-application.git](https://github.com/dahbi249/Smart-Bytes-Club-real-time-object-detection-desktop-application.git)
cd Smart-Bytes-Club-real-time-object-detection-desktop-application
```
2. Install Dependencies
From the project root directory, run:

```text
pip install -r requirements.txt
```
3. Run the Application
Run from the project root directory (so PROJECT_DIR resolves to the repo root where yolov8n.pt and smartBytesLogo.png live):

```text
python src/webcam.py
```
Changing the Camera Index
If the default camera (0) does not open or selects the wrong camera on your laptop, open src/webcam.py and update cv2.VideoCapture(0) inside DetectionWorker.run():

Python
camera = cv2.VideoCapture(1)  # Try 0, 1, 2, ... until the right camera opens
Troubleshooting
Webcam fails to open: Close other apps using the camera (such as browser calls or Camera apps), check OS camera privacy permissions, or try changing cv2.VideoCapture(0) to 1 or 2 in src/webcam.py.

Logo does not appear: Make sure smartBytesLogo.png is placed in the project root folder (next to requirements.txt and yolov8n.pt).

Running from the wrong folder: Always run python src/webcam.py from the project root rather than inside src/, because PROJECT_DIR is resolved relative to src/webcam.py.

Dependency install issues: Ensure a compatible Python version is installed; if exact pinned versions fail on your machine, you can also install the core packages directly (pip install opencv-python ultralytics pillow).
