"""第二阶段 all 模式：共用六点式 UV 探测、DLS、在线更新和稳定复核。"""
from __future__ import annotations
if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)
import numpy as np
from parameters import common as COMMON
from parameters import all_holes as PARAMS
from parameters.build import default_paths
from uv_ring_servo import (UVRingServoSession, UVRing, _wrap_array, _fit_circle_uv,
                           _uv_ring_from_result, _uv_ring_from_reference, phase2_main)

class UVAllHolesSession(UVRingServoSession):
    POINTS = 'all'
    KEY = "uv_all_holes"
    TUNING = PARAMS

    def _reference_hole_indices(self):
        return np.arange(self.piece.expected_holes, dtype=int)

def main(argv=None, *, configuration_paths=default_paths, default_piece=COMMON.PIECE_NAME):
    return phase2_main(UVAllHolesSession, argv, configuration_paths=configuration_paths,
                       default_piece=default_piece)

if __name__ == "__main__":
    raise SystemExit(main())
