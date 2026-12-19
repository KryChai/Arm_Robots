"""仅供虚拟场景：本文件不提供真机位姿。
所有长度为 mm，角度为 deg，像素为 px；不填写真机默认示教值。
"""

IMAGE_WIDTH = 800  # 合成图像宽，单位 px
IMAGE_HEIGHT = 600  # 合成图像高，单位 px
INTRINSICS = [800, 0, 400, 0, 800, 300, 0, 0, 1]  # 合成相机内参，按行展开 9 项
PICK_INITIAL_JACOBIAN = [[-2.0, 0.0], [0.0, 2.0]]  # 合成取件场景的初始图像雅可比，单位 px/mm
TCP_FROM_CAMERA = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]  # 合成相机到 TCP 的 4×4 变换
PICK_OBSERVE_POSE = [100, 0, 500, 0, 0, 0]  # 虚拟取料观察位 XYZ+轴角
BASE_OBSERVE_POSE = [0, 0, 600, 0, 0, 0]  # 虚拟底座观察位 XYZ+轴角
RETREAT_POSE = [300, -300, 650, 0, 0, 0]  # 虚拟退出位 XYZ+轴角
PICK_PLANE_Z_MM = 0.0  # 合成取料平面 Z
PLACE_PLANE_Z_MM = 0.0  # 合成底座平面和放置接触 Z
PICK_CENTER_OFFSET_XY_MM = [20.0, -12.0]  # 工件圆心相对取料观察位的 XY 偏置
BASE_CENTER_OFFSET_XY_MM = [-8.0, 6.0]  # 底座圆心相对底座观察位的 XY 偏置
PICK_PATTERN_ANGLE_DEG = 20.0  # 合成工件孔阵初始方向
BASE_PATTERN_ANGLE_DEG = 5.0  # 合成底座孔阵初始方向
INITIAL_ROBOT_POSE = [0, 0, 650, 0, 0, 0]  # 虚拟机器人未建立检查点时的初始位姿
MOTION_DELAY_S = 0.0  # 虚拟机器人运动延迟秒数
PATH_SPEED = 20.0  # 合成示教路径速度
PATH_ACC = 50.0  # 合成示教路径加速度
