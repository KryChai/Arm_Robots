# 单目检测与几何定位服务

[FastAPI 应用](app/main.py)在启动阶段加载统一模型，各业务共用一个模型实例和推理锁。关联状态保存在服务进程内，同一工件的跟踪请求应发送给同一进程。

## 准备模型与启动

在本目录使用 CPython 3.12。根据平台安装相互兼容的 PyTorch / torchvision，再安装依赖。将经授权且来源可信的八类 YOLO 检测权重保存为 `models/detectAll.pt`，也可设置 `UNIFIED_MODEL_PATH` 为绝对路径。相对路径以 `models/` 为基准。

[模型加载器](app/services/model_manager.py)按类别名校验，要求 `task=detect` 且包含以下八个不重复类别。通用 COCO 权重无法直接代替。

```text
hole7  bolt7  hole11  bolt11  hole7_on_mid  hole7_on_table  hole11_on_table  basehole
```

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:BUSINESS_LOG_ENABLED = "0"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --workers 1
```

在另一终端运行 `Invoke-RestMethod http://127.0.0.1:8001/health`。打开 `http://127.0.0.1:8001/docs` 查看实际字段。图像接口接收 `multipart/form-data` 的 `file` 字段，例如在具备测试图时执行 `curl.exe -F "file=@sample.jpg" "http://127.0.0.1:8001/api/usb_hole7_detect?conf=0.5"`。

## 客户端接口

以下 POST 地址统一带 `/api/` 前缀。表中 `N` 替换为 `7` 或 `11`。

| 路径 | 用途 |
| --- | --- |
| `usb_holeN_on_table_circle_fit` | 台面工件的孔位和孔环拟合 |
| `hole7_mid_on_base_circle_fit`、`usb_base_hole_circle_fit` | 放置目标的孔环特征 |
| `usb_holeN_detect`、`usb_holeN_nearest_hole` | 单帧检测与近孔查询 |
| `usb_holeN_track`、`usb_holeN_track/reset` | 跨帧孔位关联，按 `session_id` 区分及重置任务 |
| `usb_holeN_circle_refine` | 孔外圈圆心精定位 |
| `usb_hole_ellipse_refine` | 统一椭圆精定位 |

[配置](app/core/config.py)中推理尺寸为 1280，默认置信度为 0.5，调用方可按接口设置阈值。日志默认位于 `logs/`，可通过 `LOG_DIR` 指定位置。业务日志可能带有现场信息，请限制可读范围。服务仅应部署在受控网络中。

离线协议测试使用 `python -m pytest -q tests`，无需加载现场权重。模型训练的指标和抽取方法见[实验说明](../experiments/README.md)。
