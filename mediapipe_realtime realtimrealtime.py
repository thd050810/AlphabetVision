import cv2
import mediapipe as mp
import urllib.request
import os

# ── 1. Tải model file nếu chưa có ──────────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Đang tải model hand_landmarker.task ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Tải xong!")

# ── 2. Import đúng từ mediapipe.tasks ──────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from mediapipe.framework.formats import landmark_pb2

mp_drawing = mp.solutions.drawing_utils
mp_hands_style = mp.solutions.drawing_styles

# ── 3. Khởi tạo HandLandmarker ─────────────────────────────────────────────
options = HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE,   # dùng IMAGE mode cho vòng lặp đồng bộ
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# ── 4. Hàm vẽ landmark lên frame ───────────────────────────────────────────
def draw_landmarks(frame, detection_result):
    if not detection_result.hand_landmarks:
        return frame

    annotated = frame.copy()
    for hand_landmarks in detection_result.hand_landmarks:
        # Chuyển sang proto để dùng được mp_drawing
        proto = landmark_pb2.NormalizedLandmarkList()
        proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
            for lm in hand_landmarks
        ])
        mp_drawing.draw_landmarks(
            annotated,
            proto,
            mp.solutions.hands.HAND_CONNECTIONS,
            mp_hands_style.get_default_hand_landmarks_style(),
            mp_hands_style.get_default_hand_connections_style(),
        )
    return annotated

# ── 5. Vòng lặp webcam ─────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Nhấn 'q' để thoát.")

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror

            # Chuyển BGR → RGB → mp.Image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Detect
            result = landmarker.detect(mp_image)

            # Vẽ landmark
            frame = draw_landmarks(frame, result)

            # Hiển thị số tay detect được
            num_hands = len(result.hand_landmarks) if result.hand_landmarks else 0
            cv2.putText(frame, f"Hands: {num_hands}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Hand Landmark Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
