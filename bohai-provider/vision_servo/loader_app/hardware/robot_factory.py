from loader_app.core.types import RunMode, RobotRole
from loader_app.core.exceptions import ConfigError
from loader_app.hardware.virtual_robot import VirtualRobot
def create_robot(settings,role=RobotRole.LOADER):
    if RobotRole(role) is not RobotRole.LOADER: raise ConfigError('独立取放仅使用上料臂')
    if settings.mode is RunMode.VIRTUAL: return VirtualRobot(settings.virtual_robot)
    from loader_app.hardware.real_robot import RealRobot
    return RealRobot(settings.robot)
