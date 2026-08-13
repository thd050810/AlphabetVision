import cv2
import os

ASL_CLASSES = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # 24 class, bỏ J và Z
SAVE_W, SAVE_H = 640, 480  # kích thước ảnh lưu


def list_cameras(max_test=5):
    available = []
    for i in range(max_test):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
        cap.release()
    return available


def select_camera():
    print("Đang dò camera...")
    cameras = list_cameras()

    if not cameras:
        print("Không tìm thấy camera nào!")
        return None

    print(f"\nTìm thấy {len(cameras)} camera:")
    for idx in cameras:
        print(f"  [{idx}] Camera {idx}")

    if len(cameras) == 1:
        print(f"Dùng Camera {cameras[0]} (mặc định)")
        return cameras[0]

    while True:
        try:
            choice = int(input(f"\nChọn camera (0–{max(cameras)}): "))
            if choice in cameras:
                return choice
            print(f"  Không hợp lệ, chọn trong {cameras}")
        except ValueError:
            print("  Nhập số nguyên.")


def collect_data(save_dir="dataset"):
    os.makedirs(save_dir, exist_ok=True)

    # Tạo sẵn 24 folder
    img_counts = {}
    for cls in ASL_CLASSES:
        folder = os.path.join(save_dir, cls)
        os.makedirs(folder, exist_ok=True)
        img_counts[cls] = len(os.listdir(folder))

    cam_idx = select_camera()
    if cam_idx is None:
        return

    print("=" * 50)
    print(f"Thu thập data ASL — 24 class | Camera {cam_idx}")
    print("Bấm chữ cái để lưu | '1' thống kê | '0' thoát")
    print("=" * 50)

    cap = cv2.VideoCapture(cam_idx)
    current_class = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = w // 4, h // 4, 3 * w // 4, 3 * h // 4
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if current_class:
            cv2.putText(frame, f"{current_class}: {img_counts[current_class]} anh",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Collect Data", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('0'):
            break
        elif key == ord('1'):
            print("\n--- Thống kê ---")
            for c in ASL_CLASSES:
                print(f"  {c}: {img_counts[c]} ảnh")
        else:
            pressed = chr(key).upper() if 32 <= key <= 126 else None
            if pressed in ASL_CLASSES:
                current_class = pressed
                roi = frame[y1:y2, x1:x2]
                roi = cv2.resize(roi, (SAVE_W, SAVE_H)) 
                path = os.path.join(save_dir, current_class,
                                    f"{current_class}_{img_counts[current_class]:05d}.jpg")
                cv2.imwrite(path, roi)
                img_counts[current_class] += 1
                print(f"Saved: {path}")

    cap.release()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    collect_data()