# Hand & Eye Gesture Tracking

This Python script tracks hand or eye gestures from a webcam feed using the latest **MediaPipe Tasks API** (`HandLandmarker` & `FaceLandmarker`), **OpenCV**, and **PyAutoGUI** to control the mouse cursor and clicks.

## Features

- **Two Tracking Modes** (switchable live at any time):
  - **Hand Gesture Mode** (`--mode hand`, default):
    - **Move Cursor:** Point with your index finger.
    - **Left Click:** Pinch thumb and index finger together.
    - **Right Click:** Pinch thumb and middle finger together.
  - **Eye Gesture Mode** (`--mode eye`):
    - **Move Cursor:** Combined head + iris gaze tracking (auto-calibrates on start; press `C` while looking at the center of your screen to re-center).
    - **Left Click:** Wink your left eye, OR hold a deliberate blink with both eyes (~0.22s).
    - **Right Click:** Wink your right eye.
- **Auto-downloaded Models:** Automatically downloads `hand_landmarker.task` and `face_landmarker.task` into `models/` on first run.
- **Live HUD & Hotkeys:**
  - `M` — Toggle between Hand Gesture and Eye Gesture modes
  - `C` — Re-center Eye Gesture calibration (in Eye mode)
  - `1` — Switch to Hand Gesture mode
  - `2` — Switch to Eye Gesture mode
  - `Q` — Quit

## Prerequisites

- Python 3.9–3.14
- `mediapipe >= 1.3.0`
- `opencv-python >= 5.1.0.95`
- `pyautogui >= 0.9.54`
- `numpy >= 2.0.0`

## Getting Started

1. Install the required dependencies:
   ```sh
   pip install -r requirements.txt
   ```
   *(Or use the `.venv` environment: `.venv\Scripts\python.exe main.py`)*

2. Run the script in Hand Gesture mode (default):
   ```sh
   python main.py
   ```
   Or start directly in Eye Gesture mode:
   ```sh
   python main.py --mode eye
   ```

## Standalone `.exe` (Plug & Play)

A standalone Windows executable is built at `dist/GestureMouse.exe` with Python, OpenCV, MediaPipe, PyAutoGUI, and both `.task` models bundled inside—copy `GestureMouse.exe` to any Windows 10/11 (x64) PC with a webcam and double-click to run (no Python or internet required).

To rebuild `dist/GestureMouse.exe` after editing `main.py`:
```sh
.venv\Scripts\pyinstaller.exe --noconfirm --clean --onefile --windowed --name GestureMouse --add-data "models;models" --collect-all mediapipe main.py
```

## How to Stop

Focus the OpenCV preview window (`Gesture Tracking (Hand & Eye)`) and press **`Q`**.
