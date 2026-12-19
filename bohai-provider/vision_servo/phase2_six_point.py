"""第二阶段 6 模式：共用六点式 UV 探测、DLS、在线更新和稳定复核。"""
from __future__ import annotations
if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)
import numpy as np
from parameters import common as COMMON
from parameters import six_point as PARAMS
from parameters.build import default_paths
from uv_ring_servo import (UVRingServoSession, UVRing, _wrap_array, _fit_circle_uv,
                           _uv_ring_from_result, _uv_ring_from_reference, phase2_main)

class UVSixPointSession(UVRingServoSession):
    POINTS = 6
    KEY = "uv_six_point"
    TUNING = PARAMS

    def _reference_hole_indices(self):
        return np.array([0, self.piece.expected_holes // 2], dtype=int)

def main(argv=None, *, configuration_paths=default_paths, default_piece=COMMON.PIECE_NAME):
    return phase2_main(UVSixPointSession, argv, configuration_paths=configuration_paths,
                       default_piece=default_piece)

if __name__ == "__main__":
    raise SystemExit(main())
