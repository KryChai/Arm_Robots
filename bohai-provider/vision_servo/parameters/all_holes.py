"""第二阶段全部孔：圆心与 N 组径向方向构成 (N+2)×3 UV 伺服。
所有长度为 mm，角度为 deg，像素为 px；现场点位/高度与调参均与六点一致。
"""

BASE_MODEL = 'hole7_mid_on_base_circle_fit'  # 底座圆孔与拟合圆接口，与六点/取件使用同一真机检测键
TRANSFER_PATH = [
    {"pose": [933.25, 480.81, 536.46, 127.09, 127.09, 0.30], "speed": 10.0, "acc": 20.0},
]  # 真机持件搬运到观察位的路径；末点即全孔伺服开始位，轴角沿用第一阶段工具姿态
PLACE_CONTACT_Z_MM = 129.06  # 真机放置接触时 TCP 的基坐标绝对 Z；释放前下降到该高度
RETREAT_PATH = [
    {"pose": [933.25, 480.81, 536.46, 127.09, 127.09, 0.30], "speed": 10.0, "acc": 20.0},
]  # 释放抬升后回到底座观察位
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
POSITION_THRESH_PX = 5.0  # 圆心距离收敛阈值；全孔 12 组角特征噪声略高，较六点放宽
ANGLE_THRESH_DEG = 0.5  # 对应孔方向误差收敛阈值；全孔较六点放宽
STABLE_FRAMES = 3  # 连续达标观测次数
MAX_ITERATIONS = 200  # 闭环最大迭代次数
DETECTION_RETRIES = 3  # 一次圆环观测允许的额外重试次数
GAIN_MIN = 0.2  # 自适应增益下限
GAIN_MAX = 0.5  # 自适应增益上限
DAMPING = 0.01  # 阻尼最小二乘对角正则项系数
MAX_STEP_MM = 5.0  # 单次 XY 修正长度上限
MAX_STEP_DEG = 2.0  # 单次 yaw 修正上限
MAX_TRAVEL_MM = 120.0  # 相对起始观察位的累计 XY 位移上限
MAX_ROTATION_DEG = 45.0  # 相对起始观察姿态的累计旋转上限
SETTLE_S = 0.5  # 真机每次运动后的稳定等待秒数
CONFIDENCE = 0.5  # 过滤检测孔的置信度阈值
SAVE_PLOT = True  # 虚拟模式保存全部孔收敛 PNG；不显示图形窗口
