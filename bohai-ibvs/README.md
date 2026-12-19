# 锁付臂 · 从选孔到电批回撤

[主任务](robot_esd_pick_assembly_task.py)协调机械臂、相机、电动螺丝刀和视觉控制器。两个工件入口共用同一套流程，使用不同的示教路径和检测类型。

| 工件 | 入口 | 配置与接口 |
| --- | --- | --- |
| 回转工件 | [rotary_assembly/workflow.py](rotary_assembly/workflow.py) | [点位](rotary_assembly/waypoints.py)，默认 `usb_hole11_detect` |
| 盖板 | [cover_assembly/workflow.py](cover_assembly/workflow.py) | [点位](cover_assembly/waypoints.py)，限定 `usb_hole7_detect` |

## 控制流程

1. 机械臂沿示教路径取螺丝并到达观察区域。[跟踪客户端](IBVS_align_offset.py)根据图像距离从可见孔中选取本轮未完成的目标，保持目标编号并记录已完成集合。
2. [粗调](photo_coarse_control.py)根据像素误差生成修正，近距离用 [圆心精调](circle_center_servo.py)检查圆拟合质量、稳定性和残差。目标丢失时需要重新关联，不能随意改用其他孔。
3. 主任务检查当前对准位置与已完成位置的距离，应用相机到批头的偏移，配合 [电批](electric_screwdriver.py)完成下降、推进、拧紧和回撤。完成后记录目标编号、位置和进度。
4. [assembly_learning](assembly_learning/) 提供可选搜焦、调平与 XY 学习，默认关闭调平并使用固定 XY 模型。`--observation-only` 仍可能移动机械臂。

## 环境和入口

在本目录用独立 Python 3.12 环境安装 `requirements-dev.txt`。离线检查运行 `python -m pytest -q tests`，测试替身只服务于 pytest，不能用于连接设备。

真机需向设备厂商取得匹配的 `cgxiapi`、`basestruct.py` 与依赖动态库。Windows 版按 SDK 说明把扩展与配套库安装到当前解释器可导入的位置，本目录可作为搜索起点。Linux 版主任务检查本目录下的 `cgxiSDK/cgxiapi.so`，需要匹配的 ABI 与动态库路径。设置 `IBVS_ROBOT_IP`、`IBVS_ROBOT_PASSWORD`、`IBVS_ESD_IP`，再核对端口、相机编号、TCP、工具偏移、接触高度、速度、供料状态和工件路径。

| 参数 | 含义 |
| --- | --- |
| `--hole-count` | 本轮孔数，默认 4，允许 1 至 12。按实际工件指定 |
| `--yolo-api-url` | 完整检测 URL，包括 `/api/usb_hole7_detect` 或 `/api/usb_hole11_detect` |
| `--alignment-mode` | 默认 `coarse-fine`，`coarse-only` 只做粗调 |
| `--level-mode` | `off`、`measure`、`active`。启用前确认标定配置 |
| `--xy-learning` | `fixed`、`shadow`、`online` |

两个工作流都属于设备入口，直接运行会尝试开始任务。核验工位时先查看 `python rotary_assembly/workflow.py --help` 或 `python cover_assembly/workflow.py --help`。这两个命令也要求 SDK 可导入。离线环境不要调用工作流。历史对准完成事件不能证明扭矩合格。
