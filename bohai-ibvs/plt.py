if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)

import cv2
import time
from camera_config import open_camera, validate_frame, PREVIEW_WIDTH, PREVIEW_HEIGHT

# ==========================
# 打开USB相机
# ==========================
camera_id = 0          # 如果有多个相机，可以尝试1、2...
cap = open_camera(camera_id)
# 窗口大小只影响显示，原始采集及标记坐标始终为 3840×2160。
cv2.namedWindow("USB Camera", cv2.WINDOW_NORMAL)
cv2.resizeWindow("USB Camera", PREVIEW_WIDTH, PREVIEW_HEIGHT)

if not cap.isOpened():
    print("无法打开USB相机")
    exit()

# ==========================
# FPS计算
# ==========================
prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        print("读取图像失败")
        break
    try:
        validate_frame(frame)
    except RuntimeError as error:
        print(error)
        break

    # 获取图像尺寸
    height, width = frame.shape[:2]

    # 图像中心
    center_x = width // 2
    center_y = height // 2

    # ==========================
    # 绘制中心点
    # ==========================
    cv2.circle(
        frame,
        (center_x, center_y),
        6,
        (0, 255, 0),
        -1
    )

    # ==========================
    # 绘制十字线
    # ==========================
    cross_size = 20

    cv2.line(
        frame,
        (center_x - cross_size, center_y),
        (center_x + cross_size, center_y),
        (0, 0, 255),
        2
    )

    cv2.line(
        frame,
        (center_x, center_y - cross_size),
        (center_x, center_y + cross_size),
        (0, 0, 255),
        2
    )

    # ==========================
    # 显示中心坐标
    # ==========================
    text = f"Center: ({center_x}, {center_y})"

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    # ==========================
    # FPS
    # ==========================
    now = time.time()
    fps = 1 / (now - prev_time)
    prev_time = now

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # ==========================
    # 显示窗口
    # ==========================
    cv2.imshow("USB Camera", frame)

    # ESC退出
    key = cv2.waitKey(1)

    if key == 27:
        break

# ==========================
# 释放资源
# ==========================
cap.release()
cv2.destroyAllWindows()
