"""第二阶段六点：两组径向孔方向构成冗余 4×3 UV 伺服。
所有长度为 mm，角度为 deg，像素为 px；不填写真机默认示教值。
"""

BASE_MODEL = 'hole7_mid_on_base_circle_fit'  # 盖板放置目标的 7 mm 孔与整圆拟合接口
TRANSFER_PATH = [
    {"pose": [933.25, 480.81, 536.46, 127.09, 127.09, 0.30], "speed": 10.0, "acc": 20.0},
]  # 真机持件搬运到观察位的路径；末点即六点伺服开始位，轴角沿用第一阶段工具姿态
PLACE_CONTACT_Z_MM = 129.06  # 真机放置接触时 TCP 的基坐标绝对 Z；释放前下降到该高度
RETREAT_PATH = [
    {"pose": [933.25, 480.81, 536.46, 127.09, 127.09, 0.30], "speed": 10.0, "acc": 20.0},
]  # 释放抬升后回到底座观察位；当前不额外横移
EXPECTED_TCP_OFFSET = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 底座观察时相机对应的实际 TCP 偏移（实测当前为全零）
PROBE_XY_MM = 1.0  # 初始化图像雅可比的 XY 探测幅值；实际不超过 MAX_STEP_MM
PROBE_YAW_DEG = 0.5  # 初始化图像雅可比的 yaw 探测幅值；实际不超过 MAX_STEP_DEG
PROBE_RETURN_SPEED = 10.0  # 探测后退回基准位的关节速度
PROBE_RETURN_ACC = 20.0  # 探测后退回基准位的关节加速度
JACOBIAN_CONDITION_MAX = 1000000.0  # 归一化实测雅可比允许的最大条件数
GAIN_ERROR_SCALE = 15.0  # 归一化误差自适应增益的过渡尺度
ASSOCIATION_SPACING_FRACTION = 0.5  # 跨帧孔位最大跳变占相邻孔距的比例，达到该值即停止
PLANAR_RESIDUAL_TOL_DEG = 1.5  # 相对旋转与纯 yaw 矩阵的 Frobenius 残差阈值参数；代码转弧度比较，不等同真实倾角
MIN_UPDATE_ACTION_NORM2 = 1e-10  # Broyden 更新使用的归一化动作平方范数下限
POSITION_THRESH_PX = 4.0  # 圆心距离收敛阈值；≈0.7 mm，兼顾检测重复性与放置精度
ANGLE_THRESH_DEG = 0.4  # 对应孔方向误差收敛阈值；与位置阈值同步放宽
STABLE_FRAMES = 3  # 连续达标观测次数
MAX_ITERATIONS = 200  # 闭环最大迭代次数
DETECTION_RETRIES = 3  # 一次圆环观测允许的额外重试次数
GAIN_MIN = 0.2  # 自适应增益下限；过小会使近端单步低于机械臂分辨率
GAIN_MAX = 0.5  # 自适应增益上限
DAMPING = 0.01  # 阻尼最小二乘对角正则项系数
MAX_STEP_MM = 5.0  # 单次 XY 修正长度上限
MAX_STEP_DEG = 2.0  # 单次 yaw 修正上限；第一阶段不转动
MIN_STEP_MM = 0.2  # 误差仍超阈值时的最小 XY 修正量，避免增益收缩后原地空转
MIN_STEP_DEG = 0.05  # 误差仍超阈值时的最小 yaw 修正量
MAX_TRAVEL_MM = 120.0  # 相对起始观察位的累计 XY 位移上限；底座观察点与工件中心的实测偏差约 75mm
MAX_ROTATION_DEG = 45.0  # 相对起始观察姿态的累计旋转上限
SETTLE_S = 0.5  # 真机每次运动后的稳定等待秒数；4K USB 相机需等待画面稳定
CONFIDENCE = 0.6  # 过滤检测孔的置信度阈值
SAVE_PLOT = True  # 虚拟模式保存六点收敛 PNG；不显示图形窗口
LIVE_VIEW = True  # 真机伺服迭代时显示实时相机画面与目标/参考点（关闭则只保存图片）
