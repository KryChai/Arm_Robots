#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@file electric_screwdriver.py
@brief 电批（电动螺丝刀）控制 Python 实现
@details 实现电批的连接、控制、参数设置和状态读取功能，通过 TCP/IP 协议与电批通信
         使用 Modbus TCP 协议进行通信
"""

import socket
import struct
import time
from enum import IntEnum
from typing import Optional, Tuple


# ============== 常量定义 ==============
DEV_NUM = 1  # 设备号


class FunctionCode(IntEnum):
    """电批功能代码"""
    READ_CMD = 3    # 读命令
    WRITE_CMD = 6   # 写命令


class ControlAddress(IntEnum):
    """电批控制地址定义"""
    # 控制命令地址
    CMD_CTRL_MODE = 61506           # 切换控制方式
    CMD_ACTION_CTRL = 61500         # 电批动作控制
    CMD_RESET = 0x1003              # 复位电批
    CMD_CLEAR_ALARM = 0x1004        # 清除报警

    # 参数设置地址
    PARAM_TARGET_TORQUE = 0x2001    # 目标扭矩
    PARAM_TARGET_ANGLE = 0x2002     # 目标角度
    PARAM_TIGHTENING_SPEED = 0x2003 # 拧紧速度
    PARAM_TIGHTENING_TIME = 0x2004  # 拧紧时间

    # 状态读取地址
    STATUS_CURRENT_TORQUE = 60650   # 当前扭矩
    STATUS_CURRENT_TURNS = 60653    # 当前圈数
    STATUS_CURRENT_ANGLE = 0x3002   # 当前角度
    STATUS_OPERATION_STATE = 0x3003 # 操作状态
    STATUS_ALARM_CODE = 0x3004      # 报警代码
    STATUS_BATCH_COUNT = 0x3005     # 批次计数
    STATUS_TIGHTENING_RESULT = 0x3006  # 拧紧结果


class ControlMode(IntEnum):
    """控制方式"""
    IO_CTRL = 0x3AAA      # IO 控制
    COMM_CTRL = 0x3BBB    # 通信方式控制


class OperationState(IntEnum):
    """操作状态"""
    STATE_IDLE = 0         # 空闲
    STATE_TIGHTENING = 1   # 拧紧中
    STATE_COMPLETED = 2    # 完成
    STATE_ALARM = 3        # 报警
    STATE_READY = 4        # 就绪


class TighteningResult(IntEnum):
    """拧紧结果"""
    RESULT_OK = 0              # OK
    RESULT_NG_TORQUE_LOW = 1   # NG-扭矩过低
    RESULT_NG_TORQUE_HIGH = 2  # NG-扭矩过高
    RESULT_NG_ANGLE_LOW = 3    # NG-角度过小
    RESULT_NG_ANGLE_HIGH = 4   # NG-角度过大
    RESULT_NG_TIMEOUT = 5      # NG-超时


class ActionCtrlCMD(IntEnum):
    """电批动作控制指令"""
    TIGHTENING_ON = 0x2AAA    # 开始拧紧
    TIGHTENING_OFF = 0x2BBB   # 停止拧紧
    LOOSENING_ON = 0x2CCC     # 开始拧松
    LOOSENING_OFF = 0x2DDD    # 停止拧松


def calc_crc16(data: bytes) -> int:
    """
    @brief 计算 CRC16 校验码
    @details 使用 Modbus 标准的 CRC16 计算方法
    @param data 数据字节
    @return CRC16 校验码
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc >>= 1
                crc ^= 0xA001
            else:
                crc >>= 1
    return crc


class ElectricScrewdriver:
    """
    @brief 电动螺丝刀控制类
    @details 封装电动螺丝刀的 TCP 通信和控制逻辑
    """

    def __init__(self):
        """
        @brief 构造函数
        @details 初始化电动螺丝刀控制类
        """
        self.m_tcpSocket: Optional[socket.socket] = None
        self.m_ip: str = ""
        self.m_port: int = 502  # 默认 Modbus 端口
        self.m_connected: bool = False

        # 状态缓存
        self.m_currentTorque: float = 0.0
        self.m_currentAngle: float = 0.0
        self.m_operationState: OperationState = OperationState.STATE_IDLE
        self.m_alarmCode: int = 0
        self.m_batchCount: int = 0
        self.m_tighteningResult: TighteningResult = TighteningResult.RESULT_OK

        # 接收缓冲区
        self.m_receiveBuffer: bytearray = bytearray()

    def connectToScrewdriver(self, ip: str, port: int = 502) -> bool:
        """
        @brief 连接电批
        @details 通过 TCP/IP 连接到电批设备
        @param ip 电批设备 IP 地址
        @param port 端口号，默认为 502（Modbus RTU over TCP）
        @return True 表示连接成功，False 表示连接失败
        """
        try:
            # 如果已经连接，先断开
            if self.m_connected and self.m_tcpSocket:
                self.disconnectFromScrewdriver()

            self.m_ip = ip
            self.m_port = port

            print(f"Connecting to electric screwdriver at {ip}:{port}")

            # 创建 TCP socket
            self.m_tcpSocket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.m_tcpSocket.settimeout(3.0)  # 3 秒超时

            # 连接到电批
            self.m_tcpSocket.connect((ip, port))
            self.m_connected = True

            print(f"Connected to electric screwdriver at {ip}:{port}")
            return True

        except socket.error as e:
            print(f"Electric screwdriver connection error: {e}")
            self.m_connected = False
            return False

    def disconnectFromScrewdriver(self):
        """
        @brief 断开电批连接
        @details 断开 TCP 连接
        """
        if self.m_tcpSocket:
            try:
                self.m_tcpSocket.close()
                self.m_tcpSocket = None
                self.m_connected = False
                print("Disconnected from electric screwdriver")
            except Exception as e:
                print(f"Error during disconnect: {e}")

    def isConnected(self) -> bool:
        """
        @brief 检查电批是否已连接
        @return True 表示已连接，False 表示未连接
        """
        return self.m_connected

    def setCtrlMode(self) -> bool:
        """
        @brief 设置控制模式
        @details 将电批切换到通信控制模式（COMM_CTRL），使其可接受外部命令
        @return True 表示设置成功，False 表示失败
        """
        return self.sendCommand(DEV_NUM, FunctionCode.WRITE_CMD,
                               ControlAddress.CMD_CTRL_MODE, ControlMode.COMM_CTRL)

    def startTightening(self) -> bool:
        """
        @brief 开始拧紧
        @details 发送开始拧紧命令，电批开始正转（拧紧螺丝）
        @return True 表示命令发送成功，False 表示失败
        """
        return self.sendCommand(DEV_NUM, FunctionCode.WRITE_CMD,
                               ControlAddress.CMD_ACTION_CTRL, ActionCtrlCMD.TIGHTENING_ON)

    def stopTightening(self) -> bool:
        """
        @brief 停止拧紧
        @details 发送停止拧紧命令，电批停止正转
        @return True 表示命令发送成功，False 表示失败
        """
        return self.sendCommand(DEV_NUM, FunctionCode.WRITE_CMD,
                               ControlAddress.CMD_ACTION_CTRL, ActionCtrlCMD.TIGHTENING_OFF)

    def startLoosening(self) -> bool:
        """
        @brief 开始拧松
        @details 发送开始拧松命令，电批开始反转（拧松螺丝）
        @return True 表示命令发送成功，False 表示失败
        """
        return self.sendCommand(DEV_NUM, FunctionCode.WRITE_CMD,
                               ControlAddress.CMD_ACTION_CTRL, ActionCtrlCMD.LOOSENING_ON)

    def stopLoosening(self) -> bool:
        """
        @brief 停止拧松
        @details 发送停止拧松命令，电批停止反转
        @return True 表示命令发送成功，False 表示失败
        """
        return self.sendCommand(DEV_NUM, FunctionCode.WRITE_CMD,
                               ControlAddress.CMD_ACTION_CTRL, ActionCtrlCMD.LOOSENING_OFF)

    def reset(self) -> bool:
        """
        @brief 复位电批
        @details 发送复位命令，重置电批到初始状态
        @return True 表示命令发送成功，False 表示失败
        """
        return self.sendCommandSimple(ControlAddress.CMD_RESET, 1)

    def clearAlarm(self) -> bool:
        """
        @brief 清除报警
        @details 发送清除报警命令，复位电批的报警状态
        @return True 表示命令发送成功，False 表示失败
        """
        return self.sendCommandSimple(ControlAddress.CMD_CLEAR_ALARM, 1)

    def setTargetTorque(self, torque: float) -> bool:
        """
        @brief 设置目标扭矩
        @details 设置拧紧的目标扭矩值
        @param torque 目标扭矩值（N·m）
        @return True 表示设置成功，False 表示失败
        """
        return self.sendCommandSimple(ControlAddress.PARAM_TARGET_TORQUE, int(torque * 100))

    def setTargetAngle(self, angle: float) -> bool:
        """
        @brief 设置目标角度
        @details 设置拧紧的目标角度值
        @param angle 目标角度值（度）
        @return True 表示设置成功，False 表示失败
        """
        return self.sendCommandSimple(ControlAddress.PARAM_TARGET_ANGLE, int(angle * 100))

    def setTighteningSpeed(self, speed: float) -> bool:
        """
        @brief 设置拧紧速度
        @details 设置拧紧过程的转速
        @param speed 拧紧速度（RPM）
        @return True 表示设置成功，False 表示失败
        """
        return self.sendCommandSimple(ControlAddress.PARAM_TIGHTENING_SPEED, int(speed))

    def setTighteningTime(self, time_ms: int) -> bool:
        """
        @brief 设置拧紧时间
        @details 设置拧紧超时时间
        @param time_ms 拧紧时间（毫秒）
        @return True 表示设置成功，False 表示失败
        """
        return self.sendCommandSimple(ControlAddress.PARAM_TIGHTENING_TIME, time_ms)

    def getCurrentTorque(self) -> Tuple[bool, float]:
        """
        @brief 获取当前扭矩
        @details 从电批读取当前测量的扭矩值
        @return (成功标志，扭矩值)
        """
        response = bytearray()
        success = self.readStatus(DEV_NUM, FunctionCode.READ_CMD,
                                 ControlAddress.STATUS_CURRENT_TORQUE, 1, response)

        if not success:
            return (False, 0.0)
        else:
            # 将接收到的字节转换为浮点数
            torque = self.bytesToFloat(response)
            return (True, torque)

    def getCurrentTurns(self) -> Tuple[bool, float]:
        """
        @brief 获取当前圈数
        @details 从电批读取已转动的圈数
        @return (成功标志，圈数值)
        """
        response = bytearray()
        success = self.readStatus(DEV_NUM, FunctionCode.READ_CMD,
                                 ControlAddress.STATUS_CURRENT_TURNS, 1, response)

        if not success:
            return (False, 0.0)
        else:
            # 圈数需要乘以 0.01 进行转换
            turns = self.bytesToFloat(response) * 0.01
            return (True, turns)

    def getCurrentAngle(self) -> float:
        """
        @brief 获取当前角度
        @details 从电批读取当前转动角度
        @return 当前角度值（度）
        """
        value = 0.0
        self.readStatusFloat(ControlAddress.STATUS_CURRENT_ANGLE, value)
        return value

    def getOperationState(self) -> OperationState:
        """
        @brief 获取操作状态
        @details 从电批读取当前操作状态
        @return 操作状态枚举值
        """
        value = 0
        success = self.readStatusInt(ControlAddress.STATUS_OPERATION_STATE, value)
        if success:
            return OperationState(value)
        return OperationState.STATE_IDLE

    def getAlarmCode(self) -> int:
        """
        @brief 获取报警代码
        @details 从电批读取当前报警代码
        @return 报警代码（0 表示无报警）
        """
        value = 0
        self.readStatusInt(ControlAddress.STATUS_ALARM_CODE, value)
        return value

    def getBatchCount(self) -> int:
        """
        @brief 获取批次计数
        @details 从电批读取已完成拧紧的批次数量
        @return 批次计数
        """
        value = 0
        self.readStatusInt(ControlAddress.STATUS_BATCH_COUNT, value)
        return value

    def getTighteningResult(self) -> TighteningResult:
        """
        @brief 获取拧紧结果
        @details 从电批读取最后一次拧紧的结果（OK 或 NG 及具体原因）
        @return 拧紧结果枚举值
        """
        value = 0
        self.readStatusInt(ControlAddress.STATUS_TIGHTENING_RESULT, value)
        return TighteningResult(value)

    def performTightening(self, torque: float, angle: float, speed: float = 0, time_ms: int = 0) -> bool:
        """
        @brief 执行拧紧
        @details 设置拧紧参数并启动拧紧过程
        @param torque 目标扭矩（N·m）
        @param angle 目标角度（度）
        @param speed 拧紧速度（RPM，可选）
        @param time_ms 拧紧超时时间（毫秒，可选）
        @return True 表示启动成功，False 表示失败
        """
        if not self.isConnected():
            print("Not connected to electric screwdriver")
            return False

        # 设置目标扭矩
        if not self.setTargetTorque(torque):
            return False

        # 设置目标角度
        if not self.setTargetAngle(angle):
            return False

        # 设置拧紧速度（可选参数）
        if speed > 0 and not self.setTighteningSpeed(speed):
            return False

        # 设置拧紧超时时间（可选参数）
        if time_ms > 0 and not self.setTighteningTime(time_ms):
            return False

        # 开始拧紧
        return self.startTightening()

    def sendCommand(self, dev: int, func: int, address: int, value: int) -> bool:
        """
        @brief 发送命令（完整格式）
        @details 构造并发送包含设备号、功能码、地址、值的完整命令包
        @param dev 设备号
        @param func 功能码
        @param address 寄存器地址
        @param value 要写入的值
        @return True 表示发送成功，False 表示失败
        """
        if not self.isConnected():
            print("Not connected to electric screwdriver")
            return False

        try:
            # 构造命令数据包：[设备号 (1 字节)][功能码 (1 字节)][地址 (2 字节)][值 (2 字节)][crc16(2 字节)]
            data = bytearray()
            data.append(dev)  # 设备号
            data.append(func)  # 功能码
            data.extend(struct.pack('>H', address))  # 地址（大端序）
            data.extend(struct.pack('>H', value))  # 值（大端序）

            # 计算 CRC16
            crc16 = calc_crc16(data)
            crc16_l = crc16 & 0xFF  # CRC 低字节
            crc16_h = (crc16 >> 8) & 0xFF  # CRC 高字节

            data.append(crc16_l)
            data.append(crc16_h)

            print(f"Sending command - Dev: {dev}, func: {func}, "
                  f"Address: {hex(address).upper()}, Value: {hex(value).upper()}, "
                  f"CRC: {hex(crc16).upper()}")

            # 发送数据
            if self.m_tcpSocket:
                bytesWritten = self.m_tcpSocket.send(bytes(data))

                # 等待发送完成
                self.m_tcpSocket.settimeout(1.0)
                return bytesWritten == len(data)
            else:
                return False

        except socket.error as e:
            print(f"Error sending command: {e}")
            return False

    def sendCommandSimple(self, address: int, value: int) -> bool:
        """
        @brief 发送命令（简化格式）
        @details 构造并发送包含地址和值的简化命令包
        @param address 寄存器地址
        @param value 要写入的值
        @return True 表示发送成功，False 表示失败
        """
        if not self.isConnected():
            print("Not connected to electric screwdriver")
            return False

        try:
            # 构造命令数据包：[地址 (2 字节)][值 (2 字节)]
            data = bytearray()
            data.extend(struct.pack('>H', address))  # 地址（大端序）
            data.extend(struct.pack('>H', value))  # 值（大端序）

            print(f"Sending command - Address: {hex(address).upper()}, Value: {value}")

            # 发送数据
            if self.m_tcpSocket:
                bytesWritten = self.m_tcpSocket.send(bytes(data))

                # 等待发送完成
                self.m_tcpSocket.settimeout(1.0)
                return bytesWritten == len(data)
            else:
                return False

        except socket.error as e:
            print(f"Error sending command: {e}")
            return False

    def readStatus(self, dev: int, func: int, address: int, number: int, response: bytearray) -> bool:
        """
        @brief 读取状态（完整格式）
        @details 发送带设备号和功能码的读取请求
        @param dev 设备号
        @param func 功能码
        @param address 状态寄存器地址
        @param number 读取数量
        @param response 输出参数，返回原始响应数据
        @return True 表示读取成功，False 表示失败
        """
        if not self.isConnected():
            print("Not connected to electric screwdriver")
            return False

        try:
            # 发送读取请求：[设备号 (1 字节)][功能码 (1 字节)][地址 (2 字节)][读取数量 (2 字节)]
            request = bytearray()
            request.append(dev)
            request.append(func)
            request.extend(struct.pack('>H', address))
            request.extend(struct.pack('>H', number))

            # 发送数据
            if self.m_tcpSocket:
                self.m_tcpSocket.send(bytes(request))

                # 等待响应，最多等待 1 秒
                self.m_tcpSocket.settimeout(1.0)
                received = self.m_tcpSocket.recv(1024)

                if received:
                    response.extend(received)
                    return True

            return False

        except socket.timeout:
            print("Read status timeout")
            return False
        except socket.error as e:
            print(f"Error reading status: {e}")
            return False

    def readStatusFloat(self, address: int, value: float) -> bool:
        """
        @brief 读取状态（浮点值）
        @details 发送读取请求并接收浮点类型的状态数据
        @param address 状态寄存器地址
        @param value 输出参数，返回读取到的浮点值
        @return True 表示读取成功，False 表示失败
        """
        if not self.isConnected():
            print("Not connected to electric screwdriver")
            return False

        try:
            # 发送读取请求：[地址 (2 字节)][读取命令 (1 字节)]
            request = bytearray()
            request.extend(struct.pack('>H', address))
            request.append(0x01)  # 读取命令

            # 发送数据
            if self.m_tcpSocket:
                self.m_tcpSocket.send(bytes(request))

                # 等待响应，最多等待 1 秒
                self.m_tcpSocket.settimeout(1.0)
                response = self.m_tcpSocket.recv(1024)

                if len(response) >= 4:
                    value = self.bytesToFloat(response)
                    return True

            return False

        except socket.timeout:
            print("Read status timeout")
            return False
        except socket.error as e:
            print(f"Error reading status: {e}")
            return False

    def readStatusInt(self, address: int, value: int) -> bool:
        """
        @brief 读取状态（整数值）
        @details 发送读取请求并接收整数类型的状态数据
        @param address 状态寄存器地址
        @param value 输出参数，返回读取到的整数值
        @return True 表示读取成功，False 表示失败
        """
        if not self.isConnected():
            print("Not connected to electric screwdriver")
            return False

        try:
            # 发送读取请求：[地址 (2 字节)][读取命令 (1 字节)]
            request = bytearray()
            request.extend(struct.pack('>H', address))
            request.append(0x01)  # 读取命令

            # 发送数据
            if self.m_tcpSocket:
                self.m_tcpSocket.send(bytes(request))

                # 等待响应，最多等待 1 秒
                self.m_tcpSocket.settimeout(1.0)
                response = self.m_tcpSocket.recv(1024)

                if len(response) >= 4:
                    value = self.bytesToInt(response)
                    return True

            return False

        except socket.timeout:
            print("Read status timeout")
            return False
        except socket.error as e:
            print(f"Error reading status: {e}")
            return False

    def floatToBytes(self, value: float) -> bytes:
        """
        @brief 浮点数转字节数组
        @details 将 float 转换为大端序的字节数组
        @param value 浮点数值
        @return 转换后的字节数组
        """
        return struct.pack('>f', value)

    def bytesToFloat(self, data) -> float:
        """
        @brief 字节数组转浮点数
        @details 将大端序的字节数组转换为 float
        @param data 字节数组或 bytearray
        @return 转换后的浮点数值
        """
        if len(data) >= 4:
            return struct.unpack('>f', bytes(data[:4]))[0]
        return 0.0

    def intToBytes(self, value: int) -> bytes:
        """
        @brief 整数转字节数组
        @details 将 int 转换为大端序的字节数组
        @param value 整数值
        @return 转换后的字节数组
        """
        return struct.pack('>i', value)

    def bytesToInt(self, data) -> int:
        """
        @brief 字节数组转整数
        @details 将大端序的字节数组转换为 int
        @param data 字节数组或 bytearray
        @return 转换后的整数值
        """
        if len(data) >= 4:
            return struct.unpack('>i', bytes(data[:4]))[0]
        return 0
