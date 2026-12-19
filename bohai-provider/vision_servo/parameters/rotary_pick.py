"""回转工件工作流独立参数。位移为 mm，轴角分量为 deg。"""

PICK_MODEL = "usb_hole11_on_table_circle_fit"  # 台面回转工件 11 mm 孔的整圆拟合接口
EXPECTED_HOLES = 8  # 回转工件圆环上的螺孔总数
PICK_OBSERVE_POSE = [1006.0, 476.0, 405.0, 127.05, 127.05, 1.09]  # 真机拍照观察位，姿态与磁吸接触一致
PICK_PATH = [{"pose": PICK_OBSERVE_POSE, "speed": 20.0, "acc": 50.0}]  # 取料路径
PICK_CONTACT_Z_MM = 119.60  # 磁吸接触时的绝对 TCP Z
PICK_LIFT_Z_MM = 263.74  # 磁吸后回升的绝对 TCP Z
PLACE_DESCENT_WAYPOINT_XYZ = []  # TODO(现场示教): 填入基坐标绝对 TCP [X, Y, Z]，单位 mm。空列表使用视觉伺服对齐完成位占位。

INITIAL_JACOBIAN = [[5.232, 0.129], [0.129, -5.232]]  # 图像雅可比初值，需在回转工件工位验证
JACOBIAN_CONDITION_MAX = 1e6  # 初始雅可比的条件数上限
RING_RESIDUAL_MAX_PX = 3.0  # 圆环径向残差上限
ANGULAR_SPACING_TOL_DEG = 8.0  # 相邻孔位的角间距误差上限
MIN_HOLE_SEPARATION_PX = 3.0  # 最小孔间距
MIN_RING_RADIUS_PX = 5.0  # 最小有效圆环半径
STABILITY_THRESH_PX = 0.5  # 稳定帧圆心相对均值的最大散布
POSITION_THRESH_PX = 1.0  # 圆心对中误差上限
STABLE_FRAMES = 3  # 连续达标观测次数
MAX_ITERATIONS = 200  # 伺服迭代上限
DETECTION_RETRIES = 3  # 每次观测允许的额外重试次数
MAX_STEP_MM = 10.0  # 远端（误差 > 5px）单次 XY 修正上限
NEAR_ERROR_PX = 5.0  # 圆心误差进入 5px 内改用近端步长
NEAR_STEP_MM = 1.0  # 近端（误差 ≤ 5px）单次 XY 修正上限
MAX_TRAVEL_MM = 50.0  # 相对观察位的最大 XY 位移
SETTLE_S = 0.1  # 真机运动后等待时长
CONFIDENCE = 0.8  # 后端识别和本地筛选的置信度阈值
GAIN_ERROR_SCALE = 15.0  # 增益上下限不同时的过渡尺度
GAIN_MIN = 0.7  # 伺服增益下限
GAIN_MAX = 0.7  # 伺服增益上限
DAMPING = 0.01  # 阻尼最小二乘的对角正则项
ANGLE_THRESH_DEG = 0.2  # 公共伺服参数的角度阈值
MAX_STEP_DEG = 1.0  # 公共伺服参数的单次角度修正上限
MAX_ROTATION_DEG = 45.0  # 相对观察位的姿态保护上限
