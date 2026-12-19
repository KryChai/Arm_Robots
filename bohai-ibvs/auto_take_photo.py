if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)

import cgxiapi
from ctypes import *
import time
import basestruct
import os
import cv2
import numpy as np
import sys
from camera_config import CAM_WIDTH, CAM_HEIGHT, open_camera, validate_frame

# ======================== USB相机全局变量 ========================
cap = None
last_saved_path = ""
# 相机分辨率与视觉伺服统一使用 camera_config.py 的 4K 配置。
# 图片保存目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PHOTO_DIR = os.path.join(BASE_DIR, "photo")
if not os.path.exists(PHOTO_DIR):
    os.makedirs(PHOTO_DIR)

# ======================== USB相机初始化函数 ========================
def init_camera(cam_index=0):
    global cap
    try:
        cap = open_camera(cam_index, CAM_WIDTH, CAM_HEIGHT)
    except RuntimeError as error:
        cap = None
        print(error)
        return False
    print(f"[USB相机] 初始化成功，分辨率 {CAM_WIDTH} × {CAM_HEIGHT}")
    return True

# ======================== USB相机拍照函数（替换原工业相机触发） ========================
def capture_one_image():
    global last_saved_path, cap
    last_saved_path = ""
    if cap is None or not cap.isOpened():
        print("相机未打开，无法拍照")
        return None

    # 丢弃缓存旧帧，读取最新画面
    for _ in range(3):
        ret, frame = cap.read()
    if not ret:
        print("读取相机画面失败")
        return None
    validate_frame(frame, CAM_WIDTH, CAM_HEIGHT)

    # 时间戳命名保存图片
    strTime = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    filename = f"grid_{strTime}.jpg"
    save_path = os.path.join(PHOTO_DIR, filename)
    cv2.imwrite(save_path, frame)
    last_saved_path = os.path.abspath(save_path)
    print(f"📸 拍照完成: {last_saved_path}")
    return last_saved_path

# ======================== 机械臂控制（完全保留原逻辑无改动） ========================
def format_pose(pose):
    return f"[{pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}, {pose[3]:.2f}, {pose[4]:.2f}, {pose[5]:.2f}]"

def format_joints(joints):
    return f"[{', '.join([f'{j:.2f}' for j in joints])}]"

class RobotGridController:
    def __init__(self, ip=None, port=2323, password=None, speed=10, acc=250):
        self.robotHandle = 1
        ip = ip or os.environ["IBVS_ROBOT_IP"]
        password = password or os.environ["IBVS_ROBOT_PASSWORD"]
        re1 = cgxiapi.cr_create_robot(self.robotHandle, ip, port, password)
        if re1[0].value != 0:
            raise Exception(f"机械臂连接失败，返回值: {re1[0].value}")
        self.robotHandle = re1[1]
        self.speed = speed
        self.acc = acc
        print(f"[连接] 机械臂连接成功，句柄: {self.robotHandle}")

    def get_current_flange_pose(self):
        tcp_pose = [0.0] * 6
        cgxiapi.cr_get_tcpActualPose(self.robotHandle, tcp_pose)
        tcpMsg = basestruct.TCPMsg()
        cgxiapi.cr_get_currentTCPmsg(self.robotHandle, byref(tcpMsg))
        flange_pose = [0.0] * 6
        cgxiapi.cr_TcpToFlangePose(tcp_pose, list(tcpMsg.tcpOffset), flange_pose)
        return flange_pose

    def get_current_joints(self):
        joints = [0.0] * 6
        cgxiapi.cr_get_jointActualPos(self.robotHandle, joints)
        return joints

    def inverse_kinematics(self, target_flange_pose, reference_joints=None):
        if reference_joints is None:
            reference_joints = self.get_current_joints()
        target_joints = [0.0] * 6
        result = cgxiapi.cr_kineInverse(self.robotHandle, target_flange_pose, reference_joints, target_joints)
        if result.value != 0:
            raise Exception(f"逆解失败: {result.value}")
        return target_joints

    def move_joint_blocking(self, target_joints):
        pointControlPara = basestruct.PointControlPara()
        pointControlPara.jointpos = tuple(target_joints)
        pointControlPara.pose = (0, 0, 0, 0, 0, 0)
        pointControlPara.tcpOffset = (0, 0, 0, 0, 0, 0)
        pointControlPara.tcpID = -1
        pointControlPara.speed = (self.speed,)*6
        pointControlPara.acc = (self.acc,)*6
        pointControlPara.coordinatePose = (0, 0, 0, 0, 0, 0)
        pointControlPara.jerk = (0, 0, 0, 0, 0, 0)
        pointControlPara.coordinateType = basestruct.CoordinateType.jointCoordinate
        pointControlPara.pointTransType = basestruct.PointTransType.pointTransStop
        pointControlPara.poseTranType = basestruct.PoseTranType.poseTranMoveToTargetPose
        pointControlPara.motiontriggerMode = basestruct.MotiontriggerMode.MovetriggerbyOnlyRpc
        result = cgxiapi.cr_moveJ(self.robotHandle, pointControlPara)
        if result.value != 0:
            raise Exception(f"运动失败: {result.value}")

        # 等待运动到位防抖
        time.sleep(0.5)
        prev = self.get_current_joints()
        stable_count = 0
        for _ in range(100):
            time.sleep(0.05)
            curr = self.get_current_joints()
            diff = sum(abs(a-b) for a,b in zip(prev,curr))
            if diff < 0.01:
                stable_count +=1
                if stable_count >=6:
                    break
            else:
                stable_count =0
            prev = curr

    def generate_grid_points(self, start_pose, end_pose, step_x, step_y):
        points = []
        x_start, y_start = start_pose[0], start_pose[1]
        x_end, y_end = end_pose[0], end_pose[1]
        z, rx, ry, rz = start_pose[2], start_pose[3], start_pose[4], start_pose[5]
        x_dir = 1 if x_end > x_start else -1
        y_dir = 1 if y_end > y_start else -1
        current_x = x_start
        row = 0
        while True:
            if row % 2 == 0:
                ys = np.arange(y_start, y_end + 1e-3, step_y * y_dir)
            else:
                ys = np.arange(y_end, y_start -1e-3, -step_y * y_dir)
            for y in ys:
                points.append([current_x, float(y), z, rx, ry, rz])
            if (x_dir ==1 and current_x >= x_end) or (x_dir ==-1 and current_x <=x_end):
                break
            current_x += step_x * x_dir
            row +=1
        return points

    def move_grid(self, start_pose, end_pose, step_x, step_y):
        print("\n===== 开始网格扫描 + 自动拍照数据集采集 =====")
        grid_points = self.generate_grid_points(start_pose, end_pose, step_x, step_y)
        print(f"总点数: {len(grid_points)}")
        current_joints = self.get_current_joints()

        for i, pt in enumerate(grid_points):
            print(f"\n----- 第 {i+1}/{len(grid_points)} 点 -----")
            print(f"目标法兰: {format_pose(pt)}")
            try:
                jt = self.inverse_kinematics(pt, current_joints)
                self.move_joint_blocking(jt)
                current_joints = jt
                print("✅ 到达目标 → 拍照")
                capture_one_image()
                time.sleep(0.2)
            except Exception as e:
                print(f"❌ 跳过: {e}")
                continue
        print("\n🎉 全部完成！")

    def close(self):
        cgxiapi.cr_destroy_robot(self.robotHandle)

# ======================== 主程序 ========================
def main():
    global cap
    print("机械臂网格扫描 + USB相机自动拍照数据集采集")

    # 初始化USB相机
    if not init_camera(cam_index=0):
        print("相机初始化失败，程序退出")
        return

    robot = None
    try:
        robot = RobotGridController(speed=10, acc=250)
        cf = robot.get_current_flange_pose()
        print(f"当前法兰: {format_pose(cf)}")

        # 扫描范围参数自行修改
        end_x, end_y = 346.10, -664.07
        start_x, start_y = 572.38, -881.29
        step_x = 30
        step_y = 30

        start_pose = [start_x, start_y, cf[2], cf[3], cf[4], cf[5]]
        end_pose = [end_x, end_y, cf[2], cf[3], cf[4], cf[5]]

        robot.move_grid(start_pose, end_pose, step_x, step_y)

    except Exception as e:
        print(f"程序运行错误: {e}")
    finally:
        # 释放机械臂
        if robot is not None:
            robot.close()
        # 释放USB相机资源
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("\n机械臂、USB相机资源全部释放完毕")

if __name__ == "__main__":
    main()
