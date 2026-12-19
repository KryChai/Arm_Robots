"""--test 测试位置预设：保存的当前盖板工件现场位置参数。
所有长度为 mm，角度为 deg；六分量 pose 为固定轴角。
AUTO_LEVEL 为可选的自动调平配置：None 表示不启用；可设为自动调平 JSON 路径。
"""

AUTO_LEVEL = None

PICK_PATH = [
    {"pose": [651.52, 126.05, 536.46, 127.08, 127.08, 0.14], "speed": 20.0, "acc": 50.0},
]
PICK_CONTACT_Z_MM = 101.56

TRANSFER_PATH = [
    {"pose": [933.25, 480.81, 536.46, 127.09, 127.09, 0.30], "speed": 10.0, "acc": 20.0},
]
PLACE_CONTACT_Z_MM = 129.06
RETREAT_PATH = [
    {"pose": [933.25, 480.81, 536.46, 127.09, 127.09, 0.30], "speed": 10.0, "acc": 20.0},
]
