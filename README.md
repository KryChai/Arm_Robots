# Arm Robots · 单目视觉引导的 AGV 装配

在 AGV 装配工位上，两套机械臂程序共用一套视觉服务。**上料臂**根据孔环的中心和方向调整工件，完成磁吸取件与对孔放置。**锁付臂**逐孔选择目标，用图像反馈对准螺孔，再将相机对准位置转换为电批工作位置。

[上料与仿真](bohai-provider/README.md) · [锁付流程](bohai-ibvs/README.md) · [检测服务](yolo_service/README.md) · [实验数据](experiments/README.md) · [发布与测试记录](docs/validation.md)

> 当前版本用于研究和离线复现。四点、六点、全部孔的完整可见虚拟场景均已跑通。六点控制仍有 [10 项回归测试失败](docs/validation.md)，包含部分遮挡和最小步长配置检查。未进行本次发布版的真机验收。

## 系统架构

```mermaid
flowchart TB
    subgraph load["上料 · bohai-provider"]
        A["台面取件图像"] --> B["拟合孔环 · XY 对中"]
        B --> C["保存工件 UV 参考 · 磁吸搬运"]
        C --> D["底座观测 · XY 与偏航角修正"]
        D --> E["复核 · 下降放置 · 退出"]
    end
    subgraph vision["共享视觉 · yolo_service"]
        V["FastAPI · 单个八类 YOLO 模型"]
        V --> G["孔环几何拟合 · 椭圆精定位"]
        V --> H["孔位跟踪 · 圆心精定位"]
    end
    subgraph fasten["锁付 · bohai-ibvs"]
        F["取螺丝 · 到观察位"] --> I["选择未完成孔 · 锁定编号"]
        I --> J["粗对准 · 圆心精调"]
        J --> K["工具偏移 · 下压锁付 · 回撤"]
        K -->|还有目标| I
    end
    A -. 图像 .-> V
    G -. 孔位与拟合圆 .-> B
    G -. 底座特征 .-> D
    F -. 图像 .-> V
    H -. 目标关联 .-> I
    H -. 圆心反馈 .-> J
    E -. 工位交接确认 .-> F
```

两套客户端分别采集单目图像，以 HTTP 请求视觉服务，各自在本地控制机械臂。图中交接表示工艺顺序，需由现场人员或外部控制器确认工件已放稳、上料臂已退出。仓库未实现 AGV 导航、双臂互锁或整线调度。

| 子项目 | 主要入口 | 核心内容 |
| --- | --- | --- |
| [上料](bohai-provider/vision_servo/) | [run_full_pipeline.py](bohai-provider/vision_servo/run_full_pipeline.py) | 取件、磁吸、搬运、基于 UV 的分步对齐及会话恢复 |
| [锁付](bohai-ibvs/) | [回转工件](bohai-ibvs/rotary_assembly/workflow.py) / [盖板](bohai-ibvs/cover_assembly/workflow.py) | 跟踪选孔、图像视觉伺服（IBVS）、电批动作与重复孔检查 |
| [检测](yolo_service/) | [app/main.py](yolo_service/app/main.py) | 统一推理、孔与螺栓分类、几何精定位、跨帧跟踪 |

### 图像误差怎样变成运动

上料时，程序将工件孔环保存在图像坐标系中。到达底座后，控制器比较底座与参考孔环的中心和角度，通过小幅探测估计图像雅可比矩阵，用阻尼最小二乘计算受限的 XY 和偏航角修正。每步运动后重新观测，连续满足条件并复核后才进入放置。

锁付时，程序从可见且本轮未完成的孔中选择距离目标像素最近的孔，持续关联编号。默认先使用检测结果粗调，再根据外圈拟合圆心精调。对准后还需要相机与批头的工具偏移、示教高度和设备反馈。像素误差不能直接当作毫米误差或拧紧扭矩。

## 先跑一次离线装配仿真

以下命令在 Windows PowerShell、CPython 3.12 下使用。虚拟上料无需权重、厂商 SDK 或真机。三个模块分别安装依赖，避免不同 OpenCV、NumPy 和推理环境相互影响。

```powershell
git clone https://github.com/KryChai/Arm_Robots.git
cd Arm_Robots
py -3.12 tools/check_routes.py
cd bohai-provider/vision_servo
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe run_full_pipeline.py --mode virtual --points 4 --session workspace/demo-4.json --no-save-plot --no-telemetry
```

终端应显示 `complete` 并给出 `report.json` 的位置。再次运行请使用新会话文件名。换成 `--points 6` 或 `--points all` 可比较其他控制器。[离线测试命令与已知问题](docs/validation.md)涵盖三个子项目。

## 工位部署顺序

1. **准备设备**。需要匹配的机械臂控制器及 cgxiapi SDK、单目 USB 相机、上料磁吸机构及数字输出、锁付电批及其通信接口。先核对相机分辨率、焦距、工件孔型、工具中心点、坐标系及工位示教路径。
2. **配置检测服务**。按[服务说明](yolo_service/README.md)放置可信的八类权重，启动后检查 `GET /health` 和样图响应。两端默认连接 `127.0.0.1:8001`，跨主机部署时需同步修改服务监听及客户端地址。
3. **分开配置两台机械臂**。[环境变量示例](.env.example)仅列出变量名和默认值，程序直接读取进程环境。厂商库、密码、原始设备配置和权重均不随仓库分发。示例点位与运动参数来自特定工位，迁移时必须重新示教与验证。
4. **先上料，再锁付**。先检查[上料参数及分步流程](bohai-provider/README.md)，完成放置并确认工位可交接后，再按[锁付说明](bohai-ibvs/README.md)核对工件与孔数。两端没有共享的安全控制器，禁止仅凭检测服务在线就启动设备。

## 实验记录

![四组检测训练的验证集 mAP 曲线与四组真机雅可比实验的末帧误差](experiments/results.png)

| 数据来源 | 摘要 | 适用范围 |
| --- | --- | --- |
| 四组 YOLOv8n 训练日志 | 各组末轮验证 mAP50–95 为 0.91573 至 0.93080 | 输入尺寸和训练轮数不同 |
| 12 月 16 日上料日志 | 四点目录 20 条末次复核均通过，六点目录 44 条中有 32 条六点复核通过 | 目录中含缺失和混合记录 |
| 11 月 11 日锁付对准日志 | 6 条中 5 条记录对准完成，完成组末次精调误差中位数 0.762 px | 只涵盖视觉对准 |
| 雅可比在线学习 | 24 条真机记录，含 4 条失败，其中 1 条末次误差缺失 | 保留原始组名冲突 |

[查看数据摘录、筛选口径和图表复现命令](experiments/README.md)。这些历史实验分属不同批次，无法从中计算整机装配成功率。
