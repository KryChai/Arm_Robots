"""Windows USB manual focus probe, hardware test and interactive preview.

Uses IAMCameraControl only to discover limits; OpenCV owns capture and writes.
No robot SDK is imported. Test mode restores the original focus and mode.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import time
import uuid
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_config import CAM_WIDTH, CAM_HEIGHT, CAM_FPS, open_camera

import cv2
import numpy as np


def focus_limits(index):
    """Read DirectShow focus capabilities without extra Python packages."""
    class GUID(C.Structure):
        _fields_ = [("data", C.c_ubyte * 16)]

    def guid(value):
        return GUID.from_buffer_copy(uuid.UUID(value).bytes_le)

    ptr = C.c_void_p
    lng = C.c_long
    lp = C.POINTER(lng)

    def call(obj, slot, argtypes, *args):
        table = C.cast(obj, C.POINTER(C.POINTER(ptr))).contents
        return C.WINFUNCTYPE(lng, ptr, *argtypes)(table[slot])(obj, *args)

    def check(hr):
        if hr < 0:
            raise RuntimeError(f"DirectShow HRESULT 0x{hr & 0xffffffff:08X}")

    ole = C.OleDLL("ole32")
    ole.CoInitializeEx.argtypes = [ptr, C.c_ulong]
    ole.CoInitializeEx.restype = lng
    ole.CoCreateInstance.argtypes = [C.POINTER(GUID), ptr, C.c_ulong,
                                   C.POINTER(GUID), C.POINTER(ptr)]
    ole.CoCreateInstance.restype = lng
    hr = ole.CoInitializeEx(None, 2)
    check(hr)
    objects = []
    try:
        enum = ptr()
        check(ole.CoCreateInstance(
            C.byref(guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")), None, 1,
            C.byref(guid("29840822-5B84-11D0-BD3B-00A0C911CE86")), C.byref(enum)))
        objects.append(enum)
        monikers = ptr()
        hr = call(enum, 3, [C.POINTER(GUID), C.POINTER(ptr), C.c_ulong],
                  C.byref(guid("860BB310-5D01-11D0-BD3B-00A0C911CE86")),
                  C.byref(monikers), 0)
        check(hr)
        if hr != 0:
            raise RuntimeError("No DirectShow cameras")
        objects.append(monikers)
        selected = None
        for _ in range(index + 1):
            moniker = ptr()
            fetched = C.c_ulong()
            hr = call(monikers, 3, [C.c_ulong, C.POINTER(ptr), C.POINTER(C.c_ulong)],
                      1, C.byref(moniker), C.byref(fetched))
            check(hr)
            if fetched.value != 1:
                raise RuntimeError(f"No camera at index {index}")
            objects.append(moniker)
            selected = moniker
        camera = ptr()
        check(call(selected, 8, [ptr, ptr, C.POINTER(GUID), C.POINTER(ptr)],
                   None, None, C.byref(guid("56A86895-0AD4-11CE-B03A-0020AF0BA770")),
                   C.byref(camera)))
        objects.append(camera)
        control = ptr()
        check(call(camera, 0, [C.POINTER(GUID), C.POINTER(ptr)],
                   C.byref(guid("C6E13370-30AC-11D0-A18C-00A0C9118956")),
                   C.byref(control)))
        objects.append(control)
        values = [lng() for _ in range(5)]
        check(call(control, 3, [lng, lp, lp, lp, lp, lp],
                   6, *(C.byref(v) for v in values)))
        result = dict(zip(("min", "max", "step", "default", "caps"),
                          (v.value for v in values)))
        current, flags = lng(), lng()
        check(call(control, 5, [lng, lp, lp], 6, C.byref(current), C.byref(flags)))
        result.update(current=current.value, flags=flags.value)
        return result
    finally:
        for obj in reversed(objects):
            call(obj, 2, [])
        ole.CoUninitialize()


def sample(cap, settle=1.2):
    deadline = time.monotonic() + settle
    scores, latest = [], None
    # Keep draining the camera while the lens moves, then measure fresh frames.
    frames = 0
    while time.monotonic() < deadline or len(scores) < 5:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera frame read failed")
        latest = frame
        frames += 1
        if time.monotonic() >= deadline and frames >= 10:
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame[h//4:3*h//4, w//4:3*w//4], cv2.COLOR_BGR2GRAY)
            scores.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    return latest, float(np.median(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--width", type=int, default=CAM_WIDTH)
    parser.add_argument("--height", type=int, default=CAM_HEIGHT)
    parser.add_argument("--fps", type=float, default=CAM_FPS)
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("camera must be nonnegative")
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        parser.error("width, height and fps must be positive")
    limits = focus_limits(args.camera)
    print("FOCUS_LIMITS", json.dumps(limits), flush=True)
    if args.probe:
        return
    if not limits["caps"] & 2:
        raise RuntimeError("Driver does not advertise manual focus")
    step = limits["step"]
    if step <= 0 or limits["max"] <= limits["min"]:
        raise RuntimeError("Invalid focus limits from driver")
    cap = open_camera(args.camera, args.width, args.height, args.fps)
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera; close other camera applications")
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        stream = dict(width=cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                      height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                      negotiated_fps=cap.get(cv2.CAP_PROP_FPS),
                      fourcc="".join(chr((fourcc >> (8*i)) & 255) for i in range(4)))
        print("STREAM", json.dumps(stream), flush=True)
        sample(cap, 2.5)
        if not cap.set(cv2.CAP_PROP_AUTOFOCUS, 0):
            raise RuntimeError("Driver rejected disabling autofocus")
        if args.test:
            output = args.output or Path("runs") / time.strftime("manual_focus_%Y%m%d_%H%M%S")
            output.mkdir(parents=True, exist_ok=True)
            report = dict(limits=limits, stream=stream, opencv=cv2.__version__, backend=cap.getBackendName(),
                          samples=[], note="Sharpness is scene dependent, not lens feedback.")
            try:
                ticks = (limits["max"] - limits["min"]) // step
                for tick in sorted({round(ticks * fraction / 4) for fraction in range(5)}):
                    value = limits["min"] + tick * step
                    ack = bool(cap.set(cv2.CAP_PROP_FOCUS, value))
                    frame, score = sample(cap)
                    filename = f"focus_{value}.jpg"
                    if not cv2.imwrite(str(output / filename), frame):
                        raise RuntimeError("Could not save frame")
                    entry = dict(requested=value, ack=ack,
                                 readback=cap.get(cv2.CAP_PROP_FOCUS),
                                 autofocus_raw=cap.get(cv2.CAP_PROP_AUTOFOCUS),
                                 sharpness_center=score, image=filename,
                                 mean_brightness=float(frame.mean()),
                                 std_brightness=float(frame.std()),
                                 width=frame.shape[1], height=frame.shape[0])
                    report["samples"].append(entry)
                    print(json.dumps(entry), flush=True)
                    if score <= 0 or entry["std_brightness"] <= 0:
                        raise RuntimeError("Blank image: cannot verify optical focus at this video mode")
            finally:
                report["restore_focus_ack"] = bool(cap.set(cv2.CAP_PROP_FOCUS, limits["current"]))
                report["restore_mode_ack"] = bool(cap.set(cv2.CAP_PROP_AUTOFOCUS,
                                                         1 if limits["flags"] & 1 else 0))
                report["restore_focus_readback"] = cap.get(cv2.CAP_PROP_FOCUS)
                report["restore_mode_raw"] = cap.get(cv2.CAP_PROP_AUTOFOCUS)
                (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print("REPORT", str((output / "report.json").resolve()), flush=True)
        else:
            window = "Manual focus - slider | A: autofocus | M: manual | Q: exit"
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1280, 800)
            ticks = (limits["max"] - limits["min"]) // step
            initial = max(0, min(ticks, round((limits["current"] - limits["min"]) / step)))
            cv2.createTrackbar("Focus step", window, initial, ticks, lambda _: None)
            previous = None
            manual = True
            print("Slider = min + step * position. A: auto; M: manual. Exit keeps selected focus.", flush=True)
            while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
                value = limits["min"] + step * cv2.getTrackbarPos("Focus step", window)
                if value != previous:
                    manual = True
                    auto_ack = cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                    ack = cap.set(cv2.CAP_PROP_FOCUS, value)
                    print(f"Focus={value} disable_AF={auto_ack} set={ack} read={cap.get(cv2.CAP_PROP_FOCUS)}", flush=True)
                    previous = value
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera frame read failed")
                label = f"{frame.shape[1]}x{frame.shape[0]} {'MANUAL' if manual else 'AUTO'} focus={cap.get(cv2.CAP_PROP_FOCUS):g} range={limits['min']}..{limits['max']} step={step}"
                cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'), 27):
                    break
                if key == ord('a'):
                    ack = cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
                    manual = not ack
                    print(f"Enable AF: {ack}", flush=True)
                elif key == ord('m'):
                    previous = None
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
