"""Run-scoped image policy and typed experiment events for the control thread."""

from contextlib import contextmanager
from contextvars import ContextVar
from collections import Counter
from pathlib import Path
import hashlib
import json
import subprocess
import time
from uuid import uuid4


_current = ContextVar("experiment_recording", default=None)


class ExperimentRecording:
    def __init__(self, telemetry, image_mode, save_plots):
        self.telemetry = telemetry
        self.directory = telemetry.directory.resolve() if telemetry is not None else None
        self.image_mode = image_mode
        self.save_plots = save_plots
        self.latest = None
        self.counts = Counter()

    def save_bytes(self, path, content):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            return True
        except OSError as error:
            self.record("capture_save_failed", capture_id=path.stem, reason=str(error))
            print(f"[实验] 图像保存失败，继续使用内存帧: {error}")
            return False

    def store_frame(self, frame, proposed_path, *, encoded=None, role=None, read_ms=None):
        import cv2

        proposed_path = Path(proposed_path)
        path = (self.directory / "images" / proposed_path.name
                if self.directory is not None else proposed_path.resolve())
        started = time.perf_counter()
        if encoded is None:
            ok, encoded = cv2.imencode(path.suffix, frame)
            if not ok:
                raise OSError(f"无法编码图像 {path.name}")
        content = bytes(encoded)
        capture_id = path.stem
        persisted = self.image_mode != "none" and self.save_bytes(path, content)
        self.latest = (path, frame, content, persisted)
        self.record("capture", capture_id=capture_id, role=role, artifact=self.reference(path),
                    width=int(frame.shape[1]), height=int(frame.shape[0]),
                    read_ms=read_ms,
                    encode_and_save_ms=(time.perf_counter() - started) * 1000,
                    sha256=hashlib.sha256(content).hexdigest())
        return str(path)

    def store_roi(self, parent_path, content, bounds):
        if parent_path is None:
            return None
        parent = Path(parent_path)
        coordinates = "_".join(map(str, bounds))
        output = parent.with_name(f"{parent.stem}_roi_{coordinates}.jpg")
        persisted = self.image_mode != "none" and self.save_bytes(output, content)
        artifact = self.reference(output) if persisted else None
        self.record("image_roi", capture_id=parent.stem, artifact=artifact,
                    roi_bounds=bounds, bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
        return artifact

    def matching_frame(self, path):
        if self.latest is not None and Path(path) == self.latest[0]:
            return self.latest
        return None

    def reference(self, path):
        path = Path(path)
        match = self.matching_frame(path)
        if match is not None and not match[3]:
            return None
        if self.directory is not None and path.is_relative_to(self.directory):
            return path.relative_to(self.directory).as_posix()
        return str(path)

    def record(self, event, **details):
        self.counts[event] += 1
        if self.telemetry is not None:
            self.telemetry.record_experiment(event, **details)

    def finish(self):
        if self.directory is None:
            return
        try:
            files = []
            for path in sorted((self.directory / "images").glob("*")):
                if path.is_file():
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    files.append(dict(path=path.relative_to(self.directory).as_posix(),
                                      bytes=path.stat().st_size, sha256=digest))
            manifest = dict(schema_version=1, image_mode=self.image_mode,
                            event_counts=dict(self.counts), files=files)
            (self.directory / "artifacts.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            self.record("artifact_manifest", artifact="artifacts.json", files=len(files),
                        event_counts=dict(self.counts))
        except OSError as error:
            self.record("artifact_manifest_failed", reason=str(error))


@contextmanager
def recording_scope(telemetry, image_mode, save_plots=True):
    context = ExperimentRecording(telemetry, image_mode, save_plots)
    token = _current.set(context)
    try:
        yield context
    finally:
        try:
            context.finish()
        finally:
            _current.reset(token)


def current_recording():
    return _current.get()


def archive_observation(frame, role, **details):
    """Archive intentionally sampled frames, including focus and buffer samples."""
    context = current_recording()
    if context is None:
        return
    import cv2
    try:
        path = context.store_frame(frame, Path("photo") / unique_image_name(role, ".png"), role=role)
        if details:
            context.record("image_observation", **capture_details(path), **details)
    except (OSError, ValueError, cv2.error) as error:
        context.record("capture_failed", role=role, reason=str(error))


@contextmanager
def timed_operation(operation, **details):
    context = current_recording()
    operation_id = uuid4().hex
    started = time.perf_counter()
    if context is not None:
        context.record("operation_start", operation=operation, operation_id=operation_id, **details)
    error = None
    try:
        yield
    except BaseException as caught:
        error = caught
        raise
    finally:
        if context is not None:
            context.record("operation_end", operation=operation, operation_id=operation_id,
                           duration_ms=(time.perf_counter() - started) * 1000,
                           error_type=type(error).__name__ if error is not None else None,
                           error=str(error) if error is not None else None, **details)


def capture_details(path):
    context = current_recording()
    if path is None:
        return dict(capture_id=None, image_path=None)
    return dict(capture_id=Path(path).stem, image_path=context.reference(path) if context else str(path))


def record_measurement(path, iteration, feature, *, accepted):
    context = current_recording()
    if context is not None:
        context.record("vision_sample", **capture_details(path), stage_iteration=iteration,
                       feature=feature, accepted=accepted)


def write_image(path, frame):
    """OpenCV imwrite can fail on non-ASCII Windows paths."""
    import cv2

    path = Path(path)
    ok, data = cv2.imencode(path.suffix, frame)
    if not ok:
        raise OSError(f"无法编码图像 {path.name}")
    path.write_bytes(data.tobytes())


def record_request(route, path, started, *, payload=None, error=None, http_status=None,
                   archive_response=True, **details):
    context = current_recording()
    if context is None or context.telemetry is None:
        return
    from urllib.parse import urlsplit

    context.record("vision_request", route=urlsplit(route).path, **capture_details(path),
                   request_and_parse_ms=(time.perf_counter() - started) * 1000,
                   response=payload if archive_response else None,
                   response_code=payload.get("code") if isinstance(payload, dict) else None,
                   error_type=type(error).__name__ if error is not None else None,
                   error=str(error) if error is not None else None,
                   http_status=http_status, **details)


def unique_image_name(prefix, suffix):
    return f"{prefix}_{uuid4().hex}{suffix}"


def client_revision(root):
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                           stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                        stderr=subprocess.DEVNULL, text=True, timeout=3)
        diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=root,
                                       stderr=subprocess.DEVNULL, timeout=3)
        return {"commit": revision, "tracked_changes": bool(dirty.strip()),
                "diff_sha256": hashlib.sha256(diff).hexdigest()}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "tracked_changes": None}
