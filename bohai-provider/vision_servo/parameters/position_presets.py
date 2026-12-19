"""现场位置参数预设注册：test 为已保存的盖板工件位置，provider 为实际工位上料参数。"""
from parameters import preset_provider, preset_test

PRESETS = {"test": preset_test, "provider": preset_provider}


def get_position_preset(name):
    if name not in PRESETS:
        raise ValueError(f"未知位置预设：{name}")
    return PRESETS[name]
