"""Read-only cross-repo integration with real routes/fitting, mocked YOLO only.

Run in an environment with client deps plus scipy, fastapi, httpx and
python-multipart. No server socket, model weights, camera or robot is used.
"""
import argparse
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

sys.dont_write_bytecode = True  # Never create caches in the referenced repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from circle_center_servo import CircleRefinementClient, CircleServoSettings, run_fine_alignment


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def cpu(self): return self
    def numpy(self): return self.value
    def item(self): return self.value.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo-root", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.yolo_root.resolve()))
    # Stub only the weights/inference dependency. The route and geometry are real.
    ultralytics = types.ModuleType("ultralytics")
    ultralytics.YOLO = object
    with patch.dict(sys.modules, {"ultralytics": ultralytics}):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.api.routers import circle_refinement
        from app.api.deps import get_model_manager
        from app.core import config

        app = FastAPI()
        app.include_router(circle_refinement.router)
        origin = np.array([100., 200., 150., 90., -88., 90.])
        pose = origin.copy()
        matrix = np.array([[-20., 2.], [1., 18.]])
        state = {"detection": None, "calls": [], "moves": [], "class_id": 0}
        unified = getattr(config, "UNIFIED_MODEL", None)
        names = dict(enumerate(config.UNIFIED_CLASS_NAMES)) if unified else {}

        class Manager:
            async def predict_single_async(self, model, image, conf):
                state["calls"].append(model)
                box = state["detection"]
                if box is None:
                    return types.SimpleNamespace(boxes=[])
                return types.SimpleNamespace(names=names, boxes=[types.SimpleNamespace(
                    cls=Tensor(state["class_id"]), conf=Tensor(.95), xyxy=Tensor([box]))])

        app.dependency_overrides[get_model_manager] = lambda: Manager()
        yy, xx = np.mgrid[:300*4, :360*4].astype(float)/4-.375
        radius = 90.4

        with TestClient(app) as api, tempfile.TemporaryDirectory() as directory:
            # Bridge requests transport into ASGI; multipart decode/response schema run.
            def post(url, **kwargs):
                kwargs.pop("timeout")
                return api.post(url, **kwargs)

            for model in (7, 11):
                pose[:] = origin
                state["moves"].clear()
                state["calls"].clear()
                if unified:
                    state["class_id"] = config.UNIFIED_CLASS_NAMES.index(f"hole{model}")
                client = CircleRefinementClient(f"http://testserver/api/usb_hole{model}_circle_refine",
                                                (360, 300), settings=CircleServoSettings(gain=.4))
                count = 0

                def measure(hint):
                    nonlocal count
                    count += 1
                    shift = matrix @ (pose[:2]-origin[:2])
                    center = np.array([177.35, 142.65])+shift
                    detection = np.array([180., 150.])+shift
                    state["detection"] = [*(detection-radius-2), *(detection+radius+2)]
                    distance = np.hypot(xx-center[0], yy-center[1])
                    gray = np.where(distance <= radius, 70., 195.)
                    gray[(distance < radius*.78) & (distance > radius*.65)] = 220
                    frame = cv2.resize(gray, (360, 300), interpolation=cv2.INTER_AREA).astype(np.uint8)
                    image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    path = Path(directory)/f"model{model}_{count}.png"
                    assert cv2.imwrite(str(path), image)
                    return client.measure(path, hint)

                def move(target):
                    target = np.asarray(target)
                    assert np.linalg.norm(target[:2]-pose[:2]) <= .150001
                    np.testing.assert_array_equal(target[2:], origin[2:])
                    state["moves"].append(target.tolist())
                    pose[:] = target

                with patch("circle_center_servo.requests.post", side_effect=post):
                    result = run_fine_alignment((180., 150.), measure=measure, get_pose=lambda: pose.copy(),
                        move=move, jacobian=matrix, target_uv=(180., 150.), settings=client.settings)
                actual_error = np.linalg.norm(np.array([177.35, 142.65])
                                              + matrix @ (np.array(result[:2])-origin[:2])-[180., 150.])
                assert actual_error < 1., actual_error
                expected_model = unified.key if unified else f"usb_hole{model}"
                assert state["calls"] == [expected_model]*count
                print(f"usb_hole{model}: {count} real API fits, {len(state['moves'])} simulated motions, "
                      f"analytic image-centre error {actual_error:.3f} px")
            # Empty detections go through actual service schema and are rejected.
            from circle_center_servo import CircleMeasurementError
            state["detection"] = None
            with patch("circle_center_servo.requests.post", side_effect=post):
                try:
                    client.measure(Path(directory)/f"model11_{count}.png", (180., 150.))
                except CircleMeasurementError:
                    print("Empty detection: rejected without motion")
                else:
                    raise AssertionError("empty detection must be rejected")
        print("Cross-repository circle-centre integration passed (SIMULATED robot/YOLO).")


if __name__ == "__main__":
    main()
