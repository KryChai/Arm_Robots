# 上料臂 · 取件与放置

在 [vision_servo](vision_servo/) 下运行。默认 `virtual`，只有显式选择真机模式前才应准备现场连接。完整安装见[仓库首页](../README.md)。

## 从孔环到放置

1. [取件阶段](vision_servo/phase1_pick_uv.py)识别台面工件，调整 XY，保存孔位参考，下降吸取并抬升。
2. [流程控制器](vision_servo/workflow.py)按会话记录已完成步骤、参考数据与工件状态。工件交接、变更点数或修改示教值后应建立新会话。
3. [共享伺服控制器](vision_servo/uv_ring_servo.py)管理孔位关联、雅可比探测、误差反馈和下降前复核。四点、六点、全部孔控制分别使用不同的参考孔选择规则。

| 配置 | 说明 |
| --- | --- |
| [公共与仿真](vision_servo/docs/公共与仿真参数说明.md) | 相机、磁吸 IO、控制器、速度及合成场景 |
| [取件](vision_servo/docs/第一阶段取件使用说明.md) | 台面观测位、对中与接触高度 |
| [四点](vision_servo/docs/四点伺服算法使用说明.md) / [六点](vision_servo/docs/六点伺服算法使用说明.md) / [全部孔](vision_servo/docs/全部孔伺服算法使用说明.md) | 对齐阈值、探测、路径及复核 |
| [回转工件](vision_servo/parameters/rotary_pick.py) | 独立的 11 mm 孔配置，含需现场补齐的下降途经点 |
| [自动调平示例](vision_servo/auto_cam_level.example.json) | 未标定模板。启用前需实测内参、工具偏移、孔环半径等 |

## 分步检查

```powershell
.\.venv\Scripts\python.exe run_step.py --mode virtual --points 4 --list-steps
.\.venv\Scripts\python.exe run_step.py --mode virtual --points 4 --session workspace/step-4.json --next
.\.venv\Scripts\python.exe run_step.py --mode virtual --points 4 --session workspace/step-4.json --status
```

`--next` 推进一个步骤，`--module pick` 与 `--module place` 分别执行取件和放置模块。`workspace/` 下保存会话、参数快照和运行报告。中断后应对照实际持件与位姿状态判断能否恢复。

## 现场配置

- 将合法取得的 SDK（`cgxiapi`、`basestruct.py` 与平台动态库）放入 `vision_servo/cgxiSDK/`，或修改 `parameters/common.py` 中的 `ROBOT_SDK_DIR`。按厂商说明配置动态库搜索路径。
- 设置 `LOADER_ROBOT_IP` 和 `LOADER_ROBOT_PASSWORD`。密码只在真机连接时读取。服务地址由 `DETECTION_URL` 指定。核对相机序号、工具、负载、磁吸输出与断电状态。
- 常规入口的取件模型为台面 7 mm 孔，放置模型为中层孔。回转工件使用 [rotary_magnet_pick.py](vision_servo/rotary_magnet_pick.py) 和 [rotary_phase2_four_point.py](vision_servo/rotary_phase2_four_point.py) 或 [rotary_phase2_six_point.py](vision_servo/rotary_phase2_six_point.py)。按模型、孔数和示教路径核对工件，不能只看显示名称。
- `run_step.py --mode real --points 4 --check` 只检查配置。`--test` 与 `--provider` 用于选择点位预设，均不表示仿真。未经现场验证不要启动真机运动。六点模式的遮挡及步长限制见[验证记录](../docs/validation.md)。
