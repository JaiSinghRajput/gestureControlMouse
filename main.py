import argparse
import ctypes
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

def get_models_dir() -> Path:
    """Return bundled models directory when frozen, or local models/ directory."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "models"
        if bundled.exists():
            return bundled
        return Path.home() / ".gesture_mouse" / "models"
    return Path(__file__).resolve().parent / "models"


MODELS_DIR = get_models_dir()
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

# FaceMesh landmark indices for eye corners, lids, iris centers, and nose tip
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS_CENTER = 468

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS_CENTER = 473

NOSE_TIP = 1

# Remove PyAutoGUI's default 0.1s pause per call for smooth real-time cursor movement
pyautogui.PAUSE = 0


def ensure_model(model_path: Path, url: str) -> str:
    """Download a MediaPipe .task model bundle if it is not already cached locally."""
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {model_path.name}...")
        urllib.request.urlretrieve(url, model_path)
        print(f"Saved {model_path.name} to {model_path}")
    return str(model_path)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def map_range(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    """Linearly map a value from [in_min, in_max] to [out_min, out_max], clamped to bounds."""
    if in_max == in_min:
        return out_min
    ratio = clamp((value - in_min) / (in_max - in_min), 0.0, 1.0)
    return out_min + ratio * (out_max - out_min)


def create_hand_landmarker(model_path: str) -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_face_landmarker(model_path: str) -> vision.FaceLandmarker:
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.6,
        min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        output_face_blendshapes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


class GestureMouseController:
    """Controls the system cursor using either Hand Gesture or Eye Gesture mode."""

    def __init__(self, initial_mode: str = "hand") -> None:
        self.mode = initial_mode
        self.screen_width, self.screen_height = pyautogui.size()

        # Smoothing state
        self.alpha = 0.60
        self.smooth_x = self.screen_width / 2
        self.smooth_y = self.screen_height / 2

        # Click / wink state
        self.left_clicked = False
        self.right_clicked = False
        self.both_blink_start: float | None = None
        self.both_blink_clicked = False
        self.last_click_time = 0.0
        self.click_cooldown = 0.35

        # Thresholds
        self.pinch_threshold = 0.045  # Normalized Euclidean distance
        self.wink_threshold = 0.42    # Blendshape score [0..1]
        self.wink_diff_threshold = 0.15
        self.long_blink_seconds = 0.22

        # Eye mode calibration (auto-initialized on first detected face, or via [C])
        self.eye_neutral: tuple[float, float, float, float] | None = None
        self.blink_debug = ""

        self.status_text = "Ready"

    def reset_eye_calibration(self) -> None:
        self.eye_neutral = None
        self.status_text = "Eye center calibrated"

    def move_cursor(self, target_x: float, target_y: float) -> None:
        self.smooth_x = self.alpha * self.smooth_x + (1.0 - self.alpha) * target_x
        self.smooth_y = self.alpha * self.smooth_y + (1.0 - self.alpha) * target_y
        safe_x = int(clamp(self.smooth_x, 1, self.screen_width - 2))
        safe_y = int(clamp(self.smooth_y, 1, self.screen_height - 2))
        pyautogui.moveTo(safe_x, safe_y, duration=0)

    def process_hand(
        self,
        frame_bgr,
        mp_image: mp.Image,
        timestamp_ms: int,
        hand_landmarker: vision.HandLandmarker,
    ) -> None:
        result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
        self.status_text = "No hand detected"

        if not result.hand_landmarks:
            self.left_clicked = False
            self.right_clicked = False
            return

        landmarks = result.hand_landmarks[0]
        vision.drawing_utils.draw_landmarks(
            frame_bgr,
            landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            vision.drawing_styles.get_default_hand_landmarks_style(),
            vision.drawing_styles.get_default_hand_connections_style(),
        )

        thumb_tip = landmarks[HandLandmark.THUMB_TIP]
        index_tip = landmarks[HandLandmark.INDEX_FINGER_TIP]
        middle_tip = landmarks[HandLandmark.MIDDLE_FINGER_TIP]

        # Map a comfortable central camera box [0.15..0.85] to full screen
        target_x = map_range(index_tip.x, 0.15, 0.85, 0, self.screen_width)
        target_y = map_range(index_tip.y, 0.15, 0.85, 0, self.screen_height)
        self.move_cursor(target_x, target_y)
        self.status_text = "Tracking hand"

        now = time.monotonic()
        pinch_left_dist = ((index_tip.x - thumb_tip.x) ** 2 + (index_tip.y - thumb_tip.y) ** 2) ** 0.5
        pinch_right_dist = ((middle_tip.x - thumb_tip.x) ** 2 + (middle_tip.y - thumb_tip.y) ** 2) ** 0.5

        if pinch_left_dist < self.pinch_threshold:
            if not self.left_clicked and (now - self.last_click_time) > self.click_cooldown:
                pyautogui.click()
                self.left_clicked = True
                self.last_click_time = now
            self.status_text = "Left Click (Index + Thumb Pinch)"
        else:
            self.left_clicked = False

        if pinch_right_dist < self.pinch_threshold:
            if not self.right_clicked and (now - self.last_click_time) > self.click_cooldown:
                pyautogui.rightClick()
                self.right_clicked = True
                self.last_click_time = now
            self.status_text = "Right Click (Middle + Thumb Pinch)"
        else:
            self.right_clicked = False

    def process_eye(
        self,
        frame_bgr,
        mp_image: mp.Image,
        timestamp_ms: int,
        face_landmarker: vision.FaceLandmarker,
    ) -> None:
        result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
        self.status_text = "No face detected"

        if not result.face_landmarks:
            self.left_clicked = False
            self.right_clicked = False
            return

        landmarks = result.face_landmarks[0]

        # Draw eye contours and irises
        for connections, style in (
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE, None),
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE, None),
            (
                vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
                vision.drawing_styles.get_default_face_mesh_iris_connections_style(),
            ),
            (
                vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
                vision.drawing_styles.get_default_face_mesh_iris_connections_style(),
            ),
        ):
            vision.drawing_utils.draw_landmarks(
                image=frame_bgr,
                landmark_list=landmarks,
                connections=connections,
                landmark_drawing_spec=None,
                connection_drawing_spec=style
                or vision.drawing_utils.DrawingSpec(color=(0, 255, 255), thickness=1),
            )

        # Compute iris offset relative to fixed eye corners (unaffected by eyelid movement)
        left_eye_w = max(abs(landmarks[LEFT_EYE_INNER].x - landmarks[LEFT_EYE_OUTER].x), 1e-4)
        right_eye_w = max(abs(landmarks[RIGHT_EYE_OUTER].x - landmarks[RIGHT_EYE_INNER].x), 1e-4)

        left_mid_x = (landmarks[LEFT_EYE_INNER].x + landmarks[LEFT_EYE_OUTER].x) * 0.5
        left_mid_y = (landmarks[LEFT_EYE_INNER].y + landmarks[LEFT_EYE_OUTER].y) * 0.5
        right_mid_x = (landmarks[RIGHT_EYE_INNER].x + landmarks[RIGHT_EYE_OUTER].x) * 0.5
        right_mid_y = (landmarks[RIGHT_EYE_INNER].y + landmarks[RIGHT_EYE_OUTER].y) * 0.5

        raw_iris_dx = (
            (landmarks[LEFT_IRIS_CENTER].x - left_mid_x) / left_eye_w
            + (landmarks[RIGHT_IRIS_CENTER].x - right_mid_x) / right_eye_w
        ) * 0.5
        raw_iris_dy = (
            (landmarks[LEFT_IRIS_CENTER].y - left_mid_y) / left_eye_w
            + (landmarks[RIGHT_IRIS_CENTER].y - right_mid_y) / right_eye_w
        ) * 0.5

        nose_x = landmarks[NOSE_TIP].x
        nose_y = landmarks[NOSE_TIP].y

        if self.eye_neutral is None:
            self.eye_neutral = (nose_x, nose_y, raw_iris_dx, raw_iris_dy)

        n_nose_x, n_nose_y, n_iris_dx, n_iris_dy = self.eye_neutral
        head_dx = nose_x - n_nose_x
        head_dy = nose_y - n_nose_y
        iris_dx = raw_iris_dx - n_iris_dx
        iris_dy = raw_iris_dy - n_iris_dy

        # Combine head pose + iris offset so natural movement covers 100% of the screen
        combined_x = head_dx * 1.0 + iris_dx * 0.45
        combined_y = head_dy * 1.15 + iris_dy * 0.55

        # Extract blink scores (frame is mirrored, so user's left eye is eyeBlinkRight)
        left_blink = 0.0
        right_blink = 0.0
        if result.face_blendshapes:
            scores = {b.category_name: b.score for b in result.face_blendshapes[0]}
            left_blink = scores.get("eyeBlinkRight", 0.0)
            right_blink = scores.get("eyeBlinkLeft", 0.0)
        else:
            # Fallback to normalized eyelid opening if blendshapes are unavailable
            left_ear = abs(landmarks[LEFT_EYE_BOTTOM].y - landmarks[LEFT_EYE_TOP].y) / left_eye_w
            right_ear = abs(landmarks[RIGHT_EYE_BOTTOM].y - landmarks[RIGHT_EYE_TOP].y) / right_eye_w
            left_blink = clamp(1.0 - (left_ear / 0.28), 0.0, 1.0)
            right_blink = clamp(1.0 - (right_ear / 0.28), 0.0, 1.0)

        self.blink_debug = f"L:{left_blink:.2f} R:{right_blink:.2f}"

        # Freeze cursor during blinks/winks so eyelid motion doesn't pull cursor off target
        if left_blink < 0.32 and right_blink < 0.32:
            target_x = map_range(combined_x, -0.075, 0.075, 0, self.screen_width)
            target_y = map_range(combined_y, -0.055, 0.055, 0, self.screen_height)
            self.move_cursor(target_x, target_y)
            self.status_text = f"Tracking eye ({self.blink_debug})"

        now = time.monotonic()
        is_left_wink = left_blink > self.wink_threshold and (left_blink - right_blink) > self.wink_diff_threshold
        is_right_wink = right_blink > self.wink_threshold and (right_blink - left_blink) > self.wink_diff_threshold
        is_both_blink = left_blink > 0.45 and right_blink > 0.45

        if is_left_wink:
            if not self.left_clicked and (now - self.last_click_time) > self.click_cooldown:
                pyautogui.click()
                self.left_clicked = True
                self.last_click_time = now
            self.status_text = f"Left Click (Left Wink | {self.blink_debug})"
        else:
            self.left_clicked = False

        if is_right_wink:
            if not self.right_clicked and (now - self.last_click_time) > self.click_cooldown:
                pyautogui.rightClick()
                self.right_clicked = True
                self.last_click_time = now
            self.status_text = f"Right Click (Right Wink | {self.blink_debug})"
        else:
            self.right_clicked = False

        # Deliberate both-eyes blink (>= 0.22s) also triggers Left Click
        if is_both_blink:
            if self.both_blink_start is None:
                self.both_blink_start = now
            elif not self.both_blink_clicked and (now - self.both_blink_start) >= self.long_blink_seconds:
                if (now - self.last_click_time) > self.click_cooldown:
                    pyautogui.click()
                    self.both_blink_clicked = True
                    self.last_click_time = now
                self.status_text = f"Left Click (Long Blink | {self.blink_debug})"
        else:
            self.both_blink_start = None
            self.both_blink_clicked = False


def draw_hud(frame_bgr, mode: str, status_text: str) -> None:
    mode_label = "MODE: HAND GESTURE" if mode == "hand" else "MODE: EYE GESTURE"
    accent = (0, 255, 128) if mode == "hand" else (255, 200, 0)
    hints = (
        "[M] Switch Mode | [1] Hand | [2] Eye | [Q] Quit"
        if mode == "hand"
        else "[M] Switch | [C] Center Eye | [1] Hand | [2] Eye | [Q] Quit"
    )

    cv2.rectangle(frame_bgr, (10, 10), (540, 92), (20, 20, 20), -1)
    cv2.putText(frame_bgr, mode_label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, accent, 2)
    cv2.putText(frame_bgr, f"Status: {status_text}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(
        frame_bgr,
        hints,
        (20, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (190, 190, 190),
        1,
    )


def run_tracking(initial_mode: str = "hand", camera_index: int = 0) -> None:
    hand_model_path = ensure_model(HAND_MODEL_PATH, HAND_MODEL_URL)
    face_model_path = ensure_model(FACE_MODEL_PATH, FACE_MODEL_URL)

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    controller = GestureMouseController(initial_mode=initial_mode)
    start_time = time.monotonic()
    last_timestamp_ms = -1

    print(f"Gesture tracking started in '{controller.mode}' mode. Press 'M' to switch modes or 'Q' to quit.")

    with (
        create_hand_landmarker(hand_model_path) as hand_landmarker,
        create_face_landmarker(face_model_path) as face_landmarker,
    ):
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            # MediaPipe VIDEO mode requires strictly monotonically increasing timestamps
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            if controller.mode == "hand":
                controller.process_hand(frame, mp_image, timestamp_ms, hand_landmarker)
            else:
                controller.process_eye(frame, mp_image, timestamp_ms, face_landmarker)

            draw_hud(frame, controller.mode, controller.status_text)
            cv2.imshow("Gesture Tracking (Hand & Eye)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                controller.mode = "eye" if controller.mode == "hand" else "hand"
                if controller.mode == "eye":
                    controller.reset_eye_calibration()
            elif key == ord("1"):
                controller.mode = "hand"
            elif key == ord("2"):
                controller.mode = "eye"
                controller.reset_eye_calibration()
            elif key == ord("c") and controller.mode == "eye":
                controller.reset_eye_calibration()

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand and Eye Gesture Mouse Controller")
    parser.add_argument(
        "--mode",
        choices=("hand", "eye"),
        default="hand",
        help="Initial tracking mode: 'hand' or 'eye' (default: hand)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    return parser.parse_args()


def show_error_dialog(title: str, message: str) -> None:
    """Show a native Windows error dialog when running as a windowed executable."""
    print(f"{title}: {message}", file=sys.stderr)
    if sys.platform == "win32":
        ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)


def main() -> None:
    args = parse_args()
    try:
        run_tracking(initial_mode=args.mode, camera_index=args.camera)
    except Exception as exc:
        show_error_dialog("GestureMouse Error", str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
