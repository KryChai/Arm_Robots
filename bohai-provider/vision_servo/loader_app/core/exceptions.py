"""应用异常体系。

所有可预期的业务失败都应抛出 AppError 的子类，便于执行引擎统一捕获并
在界面上给出可读提示；未继承 AppError 的异常一律视为缺陷。
"""


class AppError(Exception):
    """应用内所有可预期错误的基类。"""


class ConfigError(AppError):
    """配置缺失或取值非法。"""


class HardwareError(AppError):
    """硬件设备层错误。"""


class CameraError(HardwareError):
    """相机打开、采集或关闭失败。"""


class RobotError(HardwareError):
    """机械臂连接、状态切换或运动指令失败。"""


class ServiceError(AppError):
    """检测服务调用失败（网络异常、非 200 响应、响应结构不符合约定）。"""


class WorkflowError(AppError):
    """工作流结构非法或执行失败。"""


class NodeExecutionError(WorkflowError):
    """单个节点执行失败。

    携带节点标识，便于界面高亮出错节点。
    """

    def __init__(self, node_id: str, node_name: str, message: str) -> None:
        super().__init__(f"节点[{node_name}] 执行失败: {message}")
        self.node_id = node_id
        self.node_name = node_name
        self.message = message
