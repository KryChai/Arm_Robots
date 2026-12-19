# -- coding: utf-8 --
if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)

import numpy as np
import argparse
import requests
import time
import sys
import platform
import os
import ctypes
import cv2
from camera_config import CAM_WIDTH, CAM_HEIGHT, open_camera, validate_frame
from yolo_service_api import (
    DEFAULT_DETECTION_URL, YoloProtocolError, YoloRequestError, parse_hole_center,
    post_image_file, read_yolo_response, usb_hole_endpoint,
)

# ======================== 自动创建 photo 文件夹 ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PHOTO_DIR = os.path.join(BASE_DIR, "photo")
if not os.path.exists(PHOTO_DIR):
    os.makedirs(PHOTO_DIR)

# ======================== USB摄像头全局变量 ========================
cap = None
last_saved_path = ""

# ======================== 机械臂控制类（原逻辑完整保留） ========================
import cgxiapi
from ctypes import *
import basestruct

def format_pose(pose, label=""):
    header = f"{label}" if label else ""
    lines = [
        f"{header}  X  = {pose[0]:10.4f} mm",
        f"{header}  Y  = {pose[1]:10.4f} mm",
        f"{header}  Z  = {pose[2]:10.4f} mm",
        f"{header}  RX = {pose[3]:10.4f} deg",
        f"{header}  RY = {pose[4]:10.4f} deg",
        f"{header}  RZ = {pose[5]:10.4f} deg",
    ]
    return "\n".join(lines)

def format_joints(joints, label=""):
    header = f"{label}" if label else ""
    lines = []
    for i, j in enumerate(joints):
        lines.append(f"{header}  J{i+1} = {j:10.4f} deg")
    return "\n".join(lines)

def print_separator(title):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print()

class RobotController:
    def __init__(self, ip=None, port=2323, password=None):
        self.robotHandle = 1
        ip = ip or os.environ["IBVS_ROBOT_IP"]
        password = password or os.environ["IBVS_ROBOT_PASSWORD"]
        re1 = cgxiapi.cr_create_robot(self.robotHandle, ip, port, password)
        if re1[0].value != 0:
            raise Exception(f"机械臂连接失败，返回值: {re1[0].value}")
        self.robotHandle = re1[1].value
        self.is_connected = True
        print(f"[连接] 机械臂连接成功，句柄: {self.robotHandle}")

    def get_tcp_offset(self):
        tcpMsg = basestruct.TCPMsg()
        py_tcpMsg_pointer_ = byref(tcpMsg)
        cgxiapi.cr_get_currentTCPmsg(self.robotHandle, py_tcpMsg_pointer_)
        offset = list(tcpMsg.tcpOffset)
        return offset

    def get_current_joints(self):
        jointpose = [0.0] * 6
        cgxiapi.cr_get_jointActualPos(self.robotHandle, jointpose)
        return jointpose

    def get_current_tcp_pose(self):
        pose = [0.0] * 6
        cgxiapi.cr_get_tcpActualPose(self.robotHandle, pose)
        return pose

    def tcp_pose_to_flange_pose(self, tcp_pose, tcp_offset):
        flange_pose = [0.0] * 6
        cgxiapi.cr_TcpToFlangePose(tcp_pose, tcp_offset, flange_pose)
        return flange_pose

    def forward_kinematics_by_joints(self, jointpose):
        flange_pose = [0.0] * 6
        result = cgxiapi.cr_kineForward(self.robotHandle, jointpose, flange_pose)
        if result.value != 0:
            raise Exception(f"正运动学求解失败，返回值: {result.value}")
        return flange_pose

    def inverse_kinematics_by_flange_pose(self, target_flange_pose, reference_joints=None):
        if reference_joints is None:
            reference_joints = self.get_current_joints()

        target_jointpose = [0.0] * 6
        result = cgxiapi.cr_kineInverse(
            self.robotHandle,
            target_flange_pose,
            reference_joints,
            target_jointpose
        )
        if result.value != 0:
            raise Exception(f"逆运动学求解失败，返回值: {result.value} (可能目标点位不可达)")
        return target_jointpose

    def fault_reset(self):
        result = cgxiapi.cr_FaultReset(self.robotHandle)
        if result.value == 0:
            print("[成功] 故障复位成功")
        else:
            print(f"[错误] 故障复位失败，错误码: {result.value}")

    def power_on(self):
        result = cgxiapi.cr_poweron(self.robotHandle)
        if result.value == 0:
            print("[成功] 上电成功")
        else:
            print(f"[错误] 上电失败，错误码: {result.value}")

    def enable(self):
        result = cgxiapi.cr_enable(self.robotHandle)
        if result.value == 0:
            print("[成功] 使能成功")
        else:
            print(f"[错误] 使能失败，错误码: {result.value}")

    def move_to_joint(self, joint_angles, speed=30, acc=30):
        pointControlPara = basestruct.PointControlPara()
        pointControlPara.jointpos = tuple(joint_angles)
        pointControlPara.pose = (0, 0, 0, 0, 0, 0)
        pointControlPara.tcpOffset = (0, 0, 0, 0, 0, 0)
        pointControlPara.tcpID = -1
        pointControlPara.speed = (speed, speed, speed, speed, speed, speed)
        pointControlPara.acc = (acc, acc, acc, acc, acc, acc)
        pointControlPara.coordinatePose = (0, 0, 0, 0, 0, 0)
        pointControlPara.jerk = (0, 0, 0, 0, 0, 0)
        pointControlPara.coordinateType = basestruct.CoordinateType.jointCoordinate
        pointControlPara.pointTransType = basestruct.PointTransType.pointTransStop
        pointControlPara.pointTransRadius = 0
        pointControlPara.poseTranType = basestruct.PoseTranType.poseTranMoveToTargetPose
        pointControlPara.motiontriggerMode = basestruct.MotiontriggerMode.MovetriggerbyOnlyRpc
        res = cgxiapi.cr_move_joint(self.robotHandle, pointControlPara, 1)
        if res.value == basestruct.CRresult.sucess:
            print(f"[运动] 关节运动执行成功")
        else:
            print("[错误] 关节运动启动失败")

    def power_off(self):
        result = cgxiapi.cr_poweroff(self.robotHandle)
        if result.value == 0:
            print("[成功] 断电成功")

    def close(self):
        cgxiapi.cr_destroy_robot(self.robotHandle)
        print("\n[连接] 机械臂连接已断开")

# ======================== USB摄像头初始化函数 ========================
def init_camera(cam_index=0, width=CAM_WIDTH, height=CAM_HEIGHT):
    global cap
    if (width, height) != (CAM_WIDTH, CAM_HEIGHT):
        raise ValueError("视觉伺服必须使用配置的 3840×2160 原图")
    try:
        cap = open_camera(cam_index, width, height)
    except RuntimeError as error:
        cap = None
        print(error)
        return False
    print(f"[USB相机] 初始化成功，分辨率 {width} × {height}")
    return True

# ======================== 拍照函数（替换原工业相机触发逻辑） ========================
def capture_one_image():
    global last_saved_path, cap
    last_saved_path = ""
    if cap is None or not cap.isOpened():
        print("相机未打开")
        return None

    # 丢弃旧帧，取最新画面
    for _ in range(3):
        ret, frame = cap.read()
    if not ret:
        print("读取画面失败")
        return None
    validate_frame(frame, CAM_WIDTH, CAM_HEIGHT)

    strTime = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    filename = f"IMG_{strTime}.jpg"
    save_path = os.path.join(PHOTO_DIR, filename)
    cv2.imwrite(save_path, frame)
    last_saved_path = os.path.abspath(save_path)
    print(f"✅ 图片已保存: {last_saved_path}")
    return last_saved_path

# ======================== 视觉伺服配置 ========================
# 新接口地址 + 置信度参数
YOLO_API_URL = DEFAULT_DETECTION_URL
CONF_THRESH = 0.5
# 对应 3840×2160 原图中心；J 仍需用新相机重新标定。
cx = CAM_WIDTH / 2 # u
cy = CAM_HEIGHT / 2 # v

J = np.array([
    [ -1,  0.000],
    [ 0.000, 1]
])
'''
J = np.array([
    [ 0.143,  0.000],
    [ 0.000, -0.143]
])'''
J_inv = np.linalg.inv(J)


def detect_hole(image_path, url=YOLO_API_URL):
    try:
        response = post_image_file(url, image_path, params={"conf": CONF_THRESH}, timeout=3)
        payload = read_yolo_response(response, url)
    except (OSError, requests.RequestException, YoloRequestError) as error:
        print(f"YOLO后端连接/上传图片失败: {error}")
        return None
    if payload.get("code") != 200:
        print("检测接口返回异常:", payload)
        return None
    data = payload.get("data")
    if not isinstance(data, dict) or "max_conf_hole" not in data:
        raise YoloProtocolError("YOLO响应缺少 data.max_conf_hole")
    hole = data["max_conf_hole"]
    return None if hole is None else parse_hole_center(hole)


# ======================== 主程序 ========================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="单孔视觉伺服")
    parser.add_argument("--yolo-api-url", default=YOLO_API_URL,
                        help="yolo_service 的 7 型或 11 型 detect 完整 URL")
    args = parser.parse_args()
    try:
        detection_url = usb_hole_endpoint(args.yolo_api_url, "detect")
    except ValueError as error:
        parser.error(str(error))

    # 初始化USB相机，cam_index=0为第一个USB摄像头，多相机可改为1、2
    if not init_camera(cam_index=0):
        sys.exit()

    robot = None
    try:
        robot = RobotController()
        robot.fault_reset()
        time.sleep(0.5)
        robot.power_on()
        time.sleep(1)
        robot.enable()
        time.sleep(1)

        tcp_offset = robot.get_tcp_offset()

    except Exception as e:
        print("机械臂初始化失败：", e)
        # 释放相机
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        sys.exit()

    try:
        while True:
            img_path = capture_one_image()
            if not img_path:
                print("拍照失败，重试...")
                continue

            hole = detect_hole(img_path, detection_url)
            if hole is None:
                print("未检测到置信度合格的孔洞")
                continue

            u, v, conf = hole
            print(f"🎯 检测到目标: u={u:.1f}, v={v:.1f}, conf={conf:.3f}")

            e = np.array([[u - cx], [v - cy]])
            if np.linalg.norm(e) < 2:
                print("✅ 已对准中心！")
                break

            delta = -0.05 * J_inv @ e
            dx = float(delta[0][0])
            dy = float(delta[1][0])
            print(f"计算位移: dx={dx:.2f}, dy={dy:.2f}")

            # 核心：TCP偏移转换+逆解+关节运动
            current_tcp = robot.get_current_tcp_pose()
            target_tcp = [
                current_tcp[0] + dx,
                current_tcp[1] + dy,
                current_tcp[2],
                current_tcp[3],
                current_tcp[4],
                current_tcp[5]
            ]

            target_flange = robot.tcp_pose_to_flange_pose(target_tcp, tcp_offset)
            current_joints = robot.get_current_joints()
            target_joints = robot.inverse_kinematics_by_flange_pose(target_flange, current_joints)

            robot.move_to_joint(target_joints, speed=20, acc=20)
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n手动停止程序")
    except Exception as err:
        print("程序运行异常：", err)
    finally:
        # 释放所有资源
        if robot is not None:
            robot.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("相机、机械臂资源已全部释放")
