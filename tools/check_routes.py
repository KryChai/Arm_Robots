"""Check client route names against FastAPI decorators without importing either robot."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def calls(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == name:
            yield node


def kw(call, name):
    return next(ast.literal_eval(k.value) for k in call.keywords if k.arg == name)


def main():
    found = set()
    for path in (ROOT / "yolo_service/app/api/routers").glob("*.py"):
        for router in calls(path, "APIRouter"):
            prefix = kw(router, "prefix")
            for route in calls(path, "router.post"):
                found.add(prefix + ast.literal_eval(route.args[0]))
    registry = ROOT / "bohai-provider/vision_servo/loader_app/services/model_registry.py"
    loader = {kw(model, "endpoint") for model in calls(registry, "ModelSpec")}
    if not loader or not found:
        raise SystemExit("Unable to read loader or service routes")
    expected = loader | {"/api/usb_hole_ellipse_refine"}
    for size in (7, 11):
        for action in ("detect", "nearest_hole", "track", "track/reset", "circle_refine"):
            expected.add(f"/api/usb_hole{size}_{action}")
    missing = expected - found
    if missing:
        raise SystemExit(f"Missing POST routes: {sorted(missing)}")
    print(f"Found all {len(expected)} required POST paths. Payloads and hardware are not tested.")


if __name__ == "__main__":
    main()
