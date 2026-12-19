"""公共工件、设备、IO 与共用运动参数。
所有长度为 mm，角度为 deg，像素为 px；不填写真机默认示教值。
"""

import os

DEFAULT_MODE = 'virtual'  # 默认运行模式：real 真机、virtual 仿真；CLI 可覆盖
DEFAULT_POINTS = 6  # 统一入口默认第二阶段点数：4 或 6
DEFAULT_SESSION_FILENAME = 'session.json'  # 默认会话文件名；位于 WORKSPACE_DIR 下，每次新工件应更换
WORKSPACE_DIR = 'workspace'  # 相对本应用目录的运行产物目录，也可填绝对路径
PIECE_NAME = '回转工件'  # 当前工件名称；各阶段必须一致
EXPECTED_HOLES = 12  # 检测服务应返回的实际孔数，不从模型名推断
RADIUS_MM = 50.0  # 合成场景孔圈半径；免标定真机取件不使用此值
RING_TOLERANCE_MM = 1.0  # 合成场景几何容差；真机取件使用 phase1 像素残差阈值
MAGNET_DO = 0  # 磁吸数字输出口索引
MAGNET_ON_VALUE = True  # 磁吸开启电平，关闭时取反
LOADED_PAYLOAD = -1  # 持件负载索引；-1 表示不切换
EMPTY_PAYLOAD = -1  # 空载负载索引；-1 表示不切换
ROBOT_IP = os.getenv("LOADER_ROBOT_IP", "")  # 机械臂控制器 IP
ROBOT_PORT = 2323  # 控制器端口
ROBOT_PASSWORD = ""  # 快照中留空，连接时只读取 LOADER_ROBOT_PASSWORD
ROBOT_HANDLE = 1  # SDK 机器人句柄索引
ROBOT_SDK_DIR = 'cgxiSDK'  # 机械臂 SDK 目录，相对 vision_servo 或使用绝对路径
USE_ACTIVE_TCP = True  # 使用控制器实际工具 TCP，真机必须为 True
ROBOT_DEFAULT_SPEED = 50.0  # 硬件层默认关节速度；实际流程使用下方各段速度
ROBOT_DEFAULT_ACC = 100.0  # 硬件层默认关节加速度
DETECTION_URL = 'http://127.0.0.1:8001'  # 外部视觉识别服务根地址
DETECTION_TIMEOUT_S = 15.0  # 识别 HTTP 请求超时秒数
DETECTION_HTTP_RETRIES = 1  # 识别客户端 HTTP 重试次数
DETECTION_DEFAULT_CONF = 0.5  # 检测客户端默认置信度；阶段控制以各阶段 CONFIDENCE 为准
CAMERA_INDEX = 0  # USB/UVC 相机在所选采集后端中的设备序号
CAMERA_BACKEND = 'dshow'  # auto 自动选择，Windows 可选 dshow/msmf，Linux 可选 v4l2
CAMERA_FOURCC = 'MJPG'  # 请求的四字符视频格式，空字符串使用后端默认格式
CAMERA_DISCARD_FRAMES = 12  # 每次拍照先跳过的帧数，用于减少使用缓冲帧（4K USB 相机缓冲较深）
CAMERA_BEST_OF_FRAMES = 5  # 丢弃缓冲帧后再连读几帧，按清晰度择优；4K 流会间歇给出模糊帧
CAMERA_FOCUS = 422  # 手动焦距（0~1023，-1 不设置）；UVC 每次重连后会复位，打开时重新下发
IMAGE_WIDTH = 3840  # USB 相机请求的图像宽度，默认 4K UHD，取放两阶段使用同一分辨率
IMAGE_HEIGHT = 2160  # USB 相机请求的图像高度，默认 4K UHD
POSE_XYZ_TOL_MM = 0.5  # 运动到位检查的三维位置距离容差
POSE_ANGLE_TOL_DEG = 0.2  # 运动到位检查的旋转矩阵夹角容差
SERVO_SPEED = 40.0  # 第一阶段 XY 修正及第二阶段 XY/yaw 修正的关节运动速度
SERVO_ACC = 50.0  # 第一阶段 XY 修正及第二阶段 XY/yaw 修正的关节运动加速度
Z_SPEED = 10.0  # 下降到接触高度前最后一小段的速度参数
Z_ACC = 20.0  # 下降到接触高度前最后一小段的加速度参数
Z_FAST_SPEED = 120.0  # 真机升降主体段的速度参数
Z_FAST_ACC = 120.0  # 真机升降主体段的加速度参数
Z_APPROACH_MM = 20.0  # 距目标 Z 的最后一段改为低速接近的距离，单位 mm
Z_LINE_SEGMENT_MM = 40.0  # 笛卡尔直线下降的单段最大高度，单位 mm
PATH_SETTLE_S = 1.0  # 真机完成示教路径后的等待秒数；4K USB 相机需更长稳定时间
SAVE_DEBUG_IMAGES = True  # 保存各模块最新标注 PNG，不创建窗口

SAVE_KEYFRAMES_ONLY = True  # 仅存步骤首帧、探测、收敛、复核及失败帧；False 恢复逐帧保存
