"""检测框标注和六点伺服的静态图、孔位对比报告。"""
import csv
from pathlib import Path
import cv2
import numpy as np
from loader_app.core.exceptions import ServiceError


def draw_detection_boxes(image, detections):
    """Draw backend pixel boxes on a copy, if any are visible in this frame."""
    height, width = image.shape[:2]
    limit = (width - 1, height - 1, width - 1, height - 1)
    annotated = None
    count = 0
    color = (0, 185, 255)
    for detection in detections:
        box = getattr(detection, "bbox_xyxy", None)
        if box is None:
            continue
        x1, y1, x2, y2 = np.rint(np.clip(box, 0, limit)).astype(int).tolist()
        if x2 <= x1 or y2 <= y1:
            continue
        if annotated is None:
            if image.ndim == 2:
                annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                annotated = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            else:
                annotated = image.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        if np.isfinite(detection.confidence):
            text = f"{detection.confidence:.2f}"
            position = (x1, min(height - 1, max(16, y1 - 5)))
            cv2.putText(annotated, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(annotated, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 1, cv2.LINE_AA)
        count += 1
    return annotated, count


def compare_uv_holes(cover, observed, ordered_holes, *, reference_indices=None):
    """Use the servo correspondence and scale only about the cover center."""
    scale = observed.radius / cover.radius
    indices = np.arange(len(cover.holes)) if reference_indices is None else np.asarray(reference_indices)
    ordered_holes = np.asarray(ordered_holes, dtype=float)
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or len(set(indices.tolist())) != len(indices) or np.any(indices < 0)
            or np.any(indices >= len(cover.holes)) or len(indices) == 0
            or ordered_holes.shape != (len(indices), 2)):
        raise ServiceError("逐孔报告缺少有效的一对一参考编号")
    theoretical = cover.center + scale * (cover.holes[indices] - cover.center)
    delta = ordered_holes - theoretical
    distances = np.linalg.norm(delta, axis=1)
    holes = [dict(hole=int(index), theoretical_u_px=float(t[0]), theoretical_v_px=float(t[1]),
                  observed_u_px=float(o[0]), observed_v_px=float(o[1]),
                  delta_u_px=float(d[0]), delta_v_px=float(d[1]), error_px=float(distance))
             for index, t, o, d, distance in zip(indices + 1, theoretical, ordered_holes, delta, distances)]
    return dict(coordinate_frame="image_uv", coordinate_unit="pixel", scale=float(scale),
                cover_center_uv=cover.center.tolist(), cover_holes_uv=cover.holes.tolist(),
                observed_center_uv=observed.center.tolist(),
                cover_radius_px=float(cover.radius), observed_radius_px=float(observed.radius),
                reference_hole_indices=indices.tolist(), visible_holes=len(indices), expected_holes=len(cover.holes),
                center_error_px=float(np.linalg.norm(observed.center - cover.center)),
                mean_error_px=float(np.mean(distances)), rms_error_px=float(np.sqrt(np.mean(distances**2))),
                max_error_px=float(np.max(distances)), holes=holes)


def draw_servo_references(image, points, radius, font):
    """Highlight the controller's UV points, grouped as workpiece and base."""
    workpiece, base = np.split(np.rint(points).astype(int), 2)
    accent = (255, 80, 255)
    outline = (20, 20, 20)
    cv2.line(image, tuple(workpiece[0]), tuple(base[0]), accent, 2, cv2.LINE_AA)
    for group in (workpiece, base):
        center = tuple(group[0])
        for hole in group[1:]:
            cv2.line(image, center, tuple(hole), accent, 2, cv2.LINE_AA)

    size = 2 * radius + 10
    height, width = image.shape[:2]
    for group in (workpiece, base):
        for x, y in group:
            cv2.drawMarker(image, (x, y), outline, cv2.MARKER_DIAMOND, size, 4, cv2.LINE_AA)
            cv2.drawMarker(image, (x, y), accent, cv2.MARKER_DIAMOND, size, 2, cv2.LINE_AA)
    for index, pair in enumerate(zip(workpiece, base)):
        label = f"R{index}"
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, 2)
        dxy = np.abs(pair[0] - pair[1])
        close = (dxy <= (text_width + 4, text_height + baseline)).all()
        anchors = (min(pair, key=lambda point: point[0]),) if close else pair
        for x, y in anchors:
            x = min(max(0, x - size // 2 - text_width - 4), max(0, width - text_width - 2))
            y = min(max(text_height, y + text_height // 2), height - baseline - 1)
            cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font, outline, 4, cv2.LINE_AA)
            cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font, accent, 2, cv2.LINE_AA)


def save_uv_hole_comparison(directory, image, report, *, prefix="uv_six_point", servo_points=None):
    """Overlay both patterns on the final capture and export subpixel values."""
    annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    height, width = annotated.shape[:2]
    scale = max(1.0, width / 3840.0)
    hole_radius = max(6, round(8 * scale))
    cross = max(10, round(14 * scale))
    font = max(0.45, round(0.5 * scale, 2))
    green, red, orange = (40, 235, 40), (25, 25, 240), (0, 165, 255)
    if servo_points is not None:
        draw_servo_references(annotated, servo_points, hole_radius, font)
    for row in report["holes"]:
        theoretical = (round(row["theoretical_u_px"]), round(row["theoretical_v_px"]))
        observed = (round(row["observed_u_px"]), round(row["observed_v_px"]))
        cv2.circle(annotated, theoretical, max(4, round(6 * scale)), red, 2, cv2.LINE_AA)
        cv2.circle(annotated, observed, hole_radius, green, 2, cv2.LINE_AA)
        cv2.drawMarker(annotated, observed, green, cv2.MARKER_CROSS, cross, 1, cv2.LINE_AA)
        label = f'H{row["hole"]:02d}'
        xy = (min(observed[0] + hole_radius + 2, width - 60), max(hole_radius + 4, observed[1] - hole_radius - 2))
        cv2.putText(annotated, label, xy, cv2.FONT_HERSHEY_SIMPLEX, font, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.putText(annotated, label, xy, cv2.FONT_HERSHEY_SIMPLEX, font, green, 1, cv2.LINE_AA)

    center = tuple(round(float(v)) for v in report["observed_center_uv"])
    cv2.drawMarker(annotated, center, orange, cv2.MARKER_TILTED_CROSS,
                   max(16, round(20 * scale)), 2, cv2.LINE_AA)
    # 已保存的盖板参考：沿用第一阶段 UV 标注编号，P1 圆心、P2.. 各孔位。
    yellow = (0, 255, 255)
    cover_holes = report.get("cover_holes_uv") or []
    if cover_holes:
        cover_center = tuple(round(float(v)) for v in report["cover_center_uv"])
        cv2.drawMarker(annotated, cover_center, yellow, cv2.MARKER_TILTED_CROSS,
                       max(16, round(20 * scale)), 2, cv2.LINE_AA)
        cv2.putText(annotated, "P1", (cover_center[0] + 6, max(18, cover_center[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.putText(annotated, "P1", (cover_center[0] + 6, max(18, cover_center[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, yellow, 1, cv2.LINE_AA)
        for index, hole in enumerate(cover_holes, 1):
            xy = (round(float(hole[0])), round(float(hole[1])))
            cv2.circle(annotated, xy, hole_radius, yellow, 2, cv2.LINE_AA)
            text = f"P{index + 1}"
            anchor = (min(xy[0] + hole_radius + 2, width - 60),
                      max(hole_radius + 4, xy[1] - hole_radius - 2))
            cv2.putText(annotated, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, (15, 15, 15), 3, cv2.LINE_AA)
            cv2.putText(annotated, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, yellow, 1, cv2.LINE_AA)

    # 与第一阶段 UV 标注图相同的信息面板：标题、统计行和逐孔坐标。
    angles = list(report["servo_angle_errors_deg"])
    angle_text = ", ".join(f"{v:+.3f}" for v in angles[:2])
    if len(angles) > 2:
        angle_text += f" ... max={max(map(abs, angles)):.3f} ({len(angles)} holes)"
    controller = report.get("controller", "6")
    lines = [
        (f"{controller}-point servo | final UV hole alignment", (255, 255, 255)),
        (f'Scale {report["scale"]:.5f} | Center {report["center_error_px"]:.3f} px | '
         f'Servo angles {angle_text} deg', (235, 235, 235)),
        (f'Per-hole error px  Mean {report["mean_error_px"]:.3f}  '
         f'RMS {report["rms_error_px"]:.3f}  Max {report["max_error_px"]:.3f}', (235, 235, 235)),
        ('yellow: saved cover reference P1..  red: scaled theoretical  green: observed target H01..',
         (200, 200, 200)),
        ("Magenta R0: servo centers | R1/R2: paired servo holes", (255, 80, 255)),
        (f"Target center C: ({report['observed_center_uv'][0]:.1f}, "
         f"{report['observed_center_uv'][1]:.1f})", orange),
        (f"Cover center P1: ({report['cover_center_uv'][0]:.1f}, "
         f"{report['cover_center_uv'][1]:.1f})", yellow),
    ]
    line_h = max(17, round(19 * scale))
    panel_x, panel_y = 12, 12
    panel_width = min(max(300, int(width * 0.32)), width - 24, 560)
    panel_height = min(26 + (len(lines) + len(report["holes"])) * line_h, height - 24)
    shade = annotated.copy()
    cv2.rectangle(shade, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height),
                  (0, 0, 0), cv2.FILLED)
    annotated = cv2.addWeighted(shade, 0.72, annotated, 0.28, 0)
    for index, (line, color) in enumerate(lines):
        y = panel_y + 20 + index * line_h
        if y > panel_y + panel_height - 4:
            break
        cv2.putText(annotated, line, (panel_x + 8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.4, font - 0.05), color, 1, cv2.LINE_AA)
    for index, row in enumerate(report["holes"]):
        y = panel_y + 20 + (len(lines) + index) * line_h
        if y > panel_y + panel_height - 4:
            break
        cv2.putText(annotated, f'H{row["hole"]:02d}: ({row["observed_u_px"]:.1f}, {row["observed_v_px"]:.1f})',
                    (panel_x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, font - 0.05), green, 1, cv2.LINE_AA)

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    png_path = directory / f"{prefix}_hole_overlay.png"
    csv_path = directory / f"{prefix}_hole_errors.csv"
    ok, encoded = cv2.imencode(".png", annotated)
    if not ok:
        raise ServiceError("六点逐孔叠加图编码失败")
    png_path.write_bytes(encoded.tobytes())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["holes"][0]))
        writer.writeheader()
        writer.writerows(report["holes"])
    return dict(overlay_png=str(png_path), errors_csv=str(csv_path))


class UVSixPointReport:
    COLORS = ((30,30,220),(0,145,255),(0,190,255),(210,90,20),(45,160,55),(190,80,170))

    def __init__(self, output_path: Path):
        self.cv2 = cv2
        self.output_path = Path(output_path)
        self.center_history = []
        self.angle_history = []
        self.image_saved = False

    def _text(self, canvas, value, xy, scale=0.55, color=(45, 48, 52), thickness=1):
        self.cv2.putText(
            canvas, str(value), tuple(map(int, xy)), self.cv2.FONT_HERSHEY_SIMPLEX,
            scale, color, thickness, self.cv2.LINE_AA,
        )

    def _dashed_line(self, canvas, start, end, color, thickness=2, dash=10, gap=7):
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length < 1:
            return
        direction = vector / length
        offset = 0.0
        while offset < length:
            stop = min(offset + dash, length)
            a = tuple(np.rint(start + direction * offset).astype(int))
            b = tuple(np.rint(start + direction * stop).astype(int))
            self.cv2.line(canvas, a, b, color, thickness, self.cv2.LINE_AA)
            offset += dash + gap

    def _history_plot(self, canvas, bounds, values, threshold, title, unit, color):
        cv2 = self.cv2
        x, y, width, height = bounds
        self._text(canvas, f"{title} ({unit})", (x, y + 16), 0.48, thickness=1)
        left, top = x + 38, y + 30
        right, bottom = x + width - 8, y + height - 22
        vmax = max(max(values, default=0.0), threshold * 1.2, 1e-3)
        vmax *= 1.08
        for fraction in (0.0, 0.5, 1.0):
            gy = int(bottom - (bottom - top) * fraction)
            cv2.line(canvas, (left, gy), (right, gy), (224, 228, 232), 1, cv2.LINE_AA)
        cv2.line(canvas, (left, top), (left, bottom), (80, 84, 88), 1, cv2.LINE_AA)
        cv2.line(canvas, (left, bottom), (right, bottom), (80, 84, 88), 1, cv2.LINE_AA)
        threshold_y = int(bottom - (bottom - top) * min(threshold / vmax, 1.0))
        self._dashed_line(canvas, (left, threshold_y), (right, threshold_y), (35, 45, 205), 1, 7, 5)
        self._text(canvas, f"limit {threshold:g}", (right - 95, max(top + 14, threshold_y - 4)), 0.38, (35, 45, 205))
        if len(values) == 1:
            xs = [left]
        else:
            xs = np.linspace(left, right, len(values)).astype(int).tolist()
        ys = [int(bottom - (bottom - top) * min(max(v, 0.0) / vmax, 1.0)) for v in values]
        pts = np.column_stack((xs, ys)).astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)
        for point in pts:
            cv2.circle(canvas, tuple(point), 2, color, -1, cv2.LINE_AA)
        if len(pts):
            cv2.circle(canvas, tuple(pts[-1]), 4, color, -1, cv2.LINE_AA)

    def render(self, frame, points, error, iteration, policy, pose) -> np.ndarray:
        cv2 = self.cv2
        points = np.asarray(points, dtype=float)
        if points.shape != (6, 2) or not np.isfinite(points).all():
            raise ServiceError("六点仿真可视化收到无效 UV 点")
        center_error = float(np.linalg.norm(error[:2]))
        angle_errors = np.abs(np.degrees(np.asarray(error[2:], dtype=float)))
        self.center_history.append(center_error)
        self.angle_history.append(float(np.max(angle_errors)))

        canvas = np.full((900, 1250, 3), (249, 249, 249), dtype=np.uint8)
        self._text(canvas, "UV Six-Point Servo - Virtual Simulation", (60, 42), 0.82, thickness=2)
        self._text(canvas, f"Iteration {iteration + 1}   |   image_uv / pixel", (60, 72), 0.52, (95, 100, 106))

        frame_w, frame_h = frame.width, frame.height
        scale = min(800.0 / frame_w, 600.0 / frame_h)
        plot_w, plot_h = int(round(frame_w * scale)), int(round(frame_h * scale))
        left, top = 70, 100
        right, bottom = left + plot_w, top + plot_h
        cv2.rectangle(canvas, (left, top), (right, bottom), (255, 255, 255), -1)

        grid_color = (226, 230, 234)
        for u in range(0, frame_w + 1, max(1, frame_w // 8)):
            x = left + int(round(u * scale))
            cv2.line(canvas, (x, top), (x, bottom), grid_color, 1, cv2.LINE_AA)
            self._text(canvas, u, (x - 12, bottom + 20), 0.38, (105, 110, 116))
        for v in range(0, frame_h + 1, max(1, frame_h // 6)):
            y = top + int(round(v * scale))
            cv2.line(canvas, (left, y), (right, y), grid_color, 1, cv2.LINE_AA)
            self._text(canvas, v, (left - 38, y + 5), 0.38, (105, 110, 116))
        cv2.rectangle(canvas, (left, top), (right, bottom), (90, 95, 100), 1, cv2.LINE_AA)
        self._text(canvas, "U (px)", (left + plot_w // 2 - 24, bottom + 42), 0.46)
        self._text(canvas, "V (px)", (left - 58, top - 12), 0.46)

        xy = np.column_stack((left + points[:, 0] * scale, top + points[:, 1] * scale)).astype(int)
        # 两个圆环及其对应径向向量，方便观察平移、方向和尺度差。
        source_radius = float(np.mean(np.linalg.norm(points[1:3] - points[0], axis=1))) * scale
        base_radius = float(np.mean(np.linalg.norm(points[4:6] - points[3], axis=1))) * scale
        cv2.circle(canvas, tuple(xy[0]), max(2, int(round(source_radius))), (205, 205, 235), 1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(xy[3]), max(2, int(round(base_radius))), (220, 230, 210), 1, cv2.LINE_AA)
        self._dashed_line(canvas, xy[0], xy[3], (105, 105, 105), 1, 8, 6)
        for a, b in ((0, 1), (0, 2), (3, 4), (3, 5)):
            cv2.line(canvas, tuple(xy[a]), tuple(xy[b]), self.COLORS[b], 2, cv2.LINE_AA)
        label_offsets = ((-35,-14),(-35,-16),(12,24),(12,-14),(-35,25),(12,-14))
        for index, point in enumerate(xy):
            cv2.circle(canvas, tuple(point), 9 if index in (0, 3) else 7, self.COLORS[index], -1, cv2.LINE_AA)
            cv2.circle(canvas, tuple(point), 9 if index in (0, 3) else 7, (255, 255, 255), 1, cv2.LINE_AA)
            label_x = min(max(int(point[0]) + label_offsets[index][0], left + 3), right - 35)
            label_y = min(max(int(point[1]) + label_offsets[index][1], top + 16), bottom - 3)
            self._text(canvas, f"P{index + 1}", (label_x, label_y), 0.50, self.COLORS[index], 2)

        info_x = right + 35
        self._text(canvas, "Alignment metrics", (info_x, top + 8), 0.62, thickness=2)
        self._text(canvas, f"Center error: {center_error:.3f} px", (info_x, top + 48), 0.50)
        self._text(canvas, f"Delta U: {error[0]:+.3f} px", (info_x, top + 78), 0.46)
        self._text(canvas, f"Delta V: {error[1]:+.3f} px", (info_x, top + 105), 0.46)
        self._text(canvas, f"Hole pair 1: {np.degrees(error[2]):+.3f} deg", (info_x, top + 145), 0.45, self.COLORS[4])
        self._text(canvas, f"Hole pair 2: {np.degrees(error[3]):+.3f} deg", (info_x, top + 173), 0.45, self.COLORS[5])
        self._text(canvas, f"Limits: {policy.position_px:g} px / {policy.angle_deg:g} deg", (info_x, top + 213), 0.43, (90, 95, 100))
        self._text(canvas, f"TCP XY: ({pose.x:.2f}, {pose.y:.2f}) mm", (info_x, top + 253), 0.43)
        self._text(canvas, "TCP orientation: axis-angle", (info_x, top + 281), 0.40, (90, 95, 100))
        self._text(canvas, f"rx={pose.rx:.3f}  ry={pose.ry:.3f}  rz={pose.rz:.3f} deg", (info_x, top + 306), 0.38)
        legend = (
            ("P1 workpiece center", 0), ("P2 workpiece hole 1", 1),
            ("P3 workpiece hole 2", 2), ("P4 base center", 3),
            ("P5 base hole 1", 4), ("P6 base hole 2", 5),
        )
        for line, (label, index) in enumerate(legend):
            y = top + 360 + line * 28
            cv2.circle(canvas, (info_x + 6, y - 5), 5, self.COLORS[index], -1, cv2.LINE_AA)
            self._text(canvas, label, (info_x + 20, y), 0.39)

        chart_y = bottom + 65
        chart_h = max(120, 840 - chart_y)
        chart_w = (1150 - 30) // 2
        self._history_plot(canvas, (60, chart_y, chart_w, chart_h), self.center_history,
                           policy.position_px, "Center error", "px", (190, 105, 30))
        self._history_plot(canvas, (650, chart_y, chart_w, chart_h), self.angle_history,
                           policy.angle_deg, "Maximum paired-hole angle error", "deg", (55, 135, 55))
        return canvas

    def update(self, frame, points, error, iteration, policy, pose):
        canvas = self.render(frame, points, error, iteration, policy, pose)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", canvas)
        if not ok:
            raise ServiceError("六点仿真报告 PNG 编码失败")
        self.output_path.write_bytes(encoded.tobytes())
        self.image_saved = True
        return canvas


class UVRingReport:
    COLORS = ((30,30,220),(0,145,255),(0,190,255),(210,90,20),(45,160,55),(190,80,170))

    def __init__(self, output_path: Path):
        self.cv2 = cv2
        self.output_path = Path(output_path)
        self.center_history = []
        self.angle_history = []
        self.image_saved = False

    def _text(self, canvas, value, xy, scale=0.55, color=(45, 48, 52), thickness=1):
        self.cv2.putText(
            canvas, str(value), tuple(map(int, xy)), self.cv2.FONT_HERSHEY_SIMPLEX,
            scale, color, thickness, self.cv2.LINE_AA,
        )

    def _dashed_line(self, canvas, start, end, color, thickness=2, dash=10, gap=7):
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length < 1:
            return
        direction = vector / length
        offset = 0.0
        while offset < length:
            stop = min(offset + dash, length)
            a = tuple(np.rint(start + direction * offset).astype(int))
            b = tuple(np.rint(start + direction * stop).astype(int))
            self.cv2.line(canvas, a, b, color, thickness, self.cv2.LINE_AA)
            offset += dash + gap

    def _history_plot(self, canvas, bounds, values, threshold, title, unit, color):
        cv2 = self.cv2
        x, y, width, height = bounds
        self._text(canvas, f"{title} ({unit})", (x, y + 16), 0.48, thickness=1)
        left, top = x + 38, y + 30
        right, bottom = x + width - 8, y + height - 22
        vmax = max(max(values, default=0.0), threshold * 1.2, 1e-3)
        vmax *= 1.08
        for fraction in (0.0, 0.5, 1.0):
            gy = int(bottom - (bottom - top) * fraction)
            cv2.line(canvas, (left, gy), (right, gy), (224, 228, 232), 1, cv2.LINE_AA)
        cv2.line(canvas, (left, top), (left, bottom), (80, 84, 88), 1, cv2.LINE_AA)
        cv2.line(canvas, (left, bottom), (right, bottom), (80, 84, 88), 1, cv2.LINE_AA)
        threshold_y = int(bottom - (bottom - top) * min(threshold / vmax, 1.0))
        self._dashed_line(canvas, (left, threshold_y), (right, threshold_y), (35, 45, 205), 1, 7, 5)
        self._text(canvas, f"limit {threshold:g}", (right - 95, max(top + 14, threshold_y - 4)), 0.38, (35, 45, 205))
        if len(values) == 1:
            xs = [left]
        else:
            xs = np.linspace(left, right, len(values)).astype(int).tolist()
        ys = [int(bottom - (bottom - top) * min(max(v, 0.0) / vmax, 1.0)) for v in values]
        pts = np.column_stack((xs, ys)).astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)
        for point in pts:
            cv2.circle(canvas, tuple(point), 2, color, -1, cv2.LINE_AA)
        if len(pts):
            cv2.circle(canvas, tuple(pts[-1]), 4, color, -1, cv2.LINE_AA)

    def render(self, frame, points, error, iteration, policy, pose) -> np.ndarray:
        cv2 = self.cv2
        points = np.asarray(points, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 4
                or len(points) % 2 or not np.isfinite(points).all()):
            raise ServiceError("六点仿真可视化收到无效 UV 点")
        count = len(points) // 2 - 1
        middle = count + 1
        center_error = float(np.linalg.norm(error[:2]))
        angle_errors = np.abs(np.degrees(np.asarray(error[2:], dtype=float)))
        self.center_history.append(center_error)
        self.angle_history.append(float(np.max(angle_errors)))

        canvas = np.full((900, 1250, 3), (249, 249, 249), dtype=np.uint8)
        self._text(canvas, f"UV Servo ({len(points)} feature points) - Virtual Simulation", (60, 42), 0.82, thickness=2)
        self._text(canvas, f"Iteration {iteration + 1}   |   image_uv / pixel", (60, 72), 0.52, (95, 100, 106))

        frame_w, frame_h = frame.width, frame.height
        scale = min(800.0 / frame_w, 600.0 / frame_h)
        plot_w, plot_h = int(round(frame_w * scale)), int(round(frame_h * scale))
        left, top = 70, 100
        right, bottom = left + plot_w, top + plot_h
        cv2.rectangle(canvas, (left, top), (right, bottom), (255, 255, 255), -1)

        grid_color = (226, 230, 234)
        for u in range(0, frame_w + 1, max(1, frame_w // 8)):
            x = left + int(round(u * scale))
            cv2.line(canvas, (x, top), (x, bottom), grid_color, 1, cv2.LINE_AA)
            self._text(canvas, u, (x - 12, bottom + 20), 0.38, (105, 110, 116))
        for v in range(0, frame_h + 1, max(1, frame_h // 6)):
            y = top + int(round(v * scale))
            cv2.line(canvas, (left, y), (right, y), grid_color, 1, cv2.LINE_AA)
            self._text(canvas, v, (left - 38, y + 5), 0.38, (105, 110, 116))
        cv2.rectangle(canvas, (left, top), (right, bottom), (90, 95, 100), 1, cv2.LINE_AA)
        self._text(canvas, "U (px)", (left + plot_w // 2 - 24, bottom + 42), 0.46)
        self._text(canvas, "V (px)", (left - 58, top - 12), 0.46)

        xy = np.column_stack((left + points[:, 0] * scale, top + points[:, 1] * scale)).astype(int)
        # 两个圆环及其对应径向向量，方便观察平移、方向和尺度差。
        source_radius = float(np.mean(np.linalg.norm(points[1:middle] - points[0], axis=1))) * scale
        base_radius = float(np.mean(np.linalg.norm(points[middle+1:] - points[middle], axis=1))) * scale
        cv2.circle(canvas, tuple(xy[0]), max(2, int(round(source_radius))), (205, 205, 235), 1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(xy[middle]), max(2, int(round(base_radius))), (220, 230, 210), 1, cv2.LINE_AA)
        self._dashed_line(canvas, xy[0], xy[middle], (105, 105, 105), 1, 8, 6)
        for a, b in [(0, i) for i in range(1, middle)] + [(middle, i) for i in range(middle+1, len(points))]:
            cv2.line(canvas, tuple(xy[a]), tuple(xy[b]), (self.COLORS[b % len(self.COLORS)] if count <= 2 else (205, 205, 225) if a == 0 else (190, 215, 190)), 1, cv2.LINE_AA)
        label_offsets = ((-35,-14),(-35,-16),(12,24),(12,-14),(-35,25),(12,-14))
        for index, point in enumerate(xy):
            color = self.COLORS[index % len(self.COLORS)] if count <= 2 else (
                (45, 45, 210) if index < middle else (30, 165, 55))
            cv2.circle(canvas, tuple(point), 9 if index in (0, middle) else 7, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, tuple(point), 9 if index in (0, middle) else 7, (255, 255, 255), 1, cv2.LINE_AA)
            if count > 2 and index < middle:
                continue  # Show one label per correspondence, rather than overlapping 2N labels.
            if count > 2 and index > middle:
                direction = points[index] - points[middle]
                direction /= max(float(np.linalg.norm(direction)), 1.)
                offset = direction * 22 + [-10, 5]
                text = f"H{index-middle:02d}"
            else:
                offset = label_offsets[index % len(label_offsets)]
                text = "Centers" if count > 2 else f"P{index + 1}"
            label_x = min(max(int(point[0] + offset[0]), left + 3), right - 55)
            label_y = min(max(int(point[1] + offset[1]), top + 16), bottom - 3)
            self._text(canvas, text, (label_x, label_y), 0.44, color, 1)

        info_x = right + 35
        self._text(canvas, "Alignment metrics", (info_x, top + 8), 0.62, thickness=2)
        self._text(canvas, f"Center error: {center_error:.3f} px", (info_x, top + 48), 0.50)
        self._text(canvas, f"Delta U: {error[0]:+.3f} px", (info_x, top + 78), 0.46)
        self._text(canvas, f"Delta V: {error[1]:+.3f} px", (info_x, top + 105), 0.46)
        self._text(canvas, f"Hole pair 1: {np.degrees(error[2]):+.3f} deg", (info_x, top + 145), 0.45, self.COLORS[4])
        self._text(canvas, f"Max |angle|: {max(angle_errors):.3f} deg ({count} pairs)", (info_x, top + 173), 0.45, self.COLORS[5])
        self._text(canvas, f"Limits: {policy.position_px:g} px / {policy.angle_deg:g} deg", (info_x, top + 213), 0.43, (90, 95, 100))
        self._text(canvas, f"TCP XY: ({pose.x:.2f}, {pose.y:.2f}) mm", (info_x, top + 253), 0.43)
        self._text(canvas, "TCP orientation: axis-angle", (info_x, top + 281), 0.40, (90, 95, 100))
        self._text(canvas, f"rx={pose.rx:.3f}  ry={pose.ry:.3f}  rz={pose.rz:.3f} deg", (info_x, top + 306), 0.38)
        for line, text in enumerate(("Source center + radial holes", "Target center + matched holes",
                                     f"Controlled DOF: X / Y / yaw", f"Angular observations: {count}")):
            self._text(canvas, text, (info_x, top + 360 + line * 28), 0.39)

        chart_y = bottom + 65
        chart_h = max(120, 840 - chart_y)
        chart_w = (1150 - 30) // 2
        self._history_plot(canvas, (60, chart_y, chart_w, chart_h), self.center_history,
                           policy.position_px, "Center error", "px", (190, 105, 30))
        self._history_plot(canvas, (650, chart_y, chart_w, chart_h), self.angle_history,
                           policy.angle_deg, "Maximum paired-hole angle error", "deg", (55, 135, 55))
        return canvas

    def update(self, frame, points, error, iteration, policy, pose, *, save=True):
        if not save:
            self.center_history.append(float(np.linalg.norm(error[:2])))
            self.angle_history.append(float(np.max(np.abs(np.degrees(error[2:])))))
            return None
        canvas = self.render(frame, points, error, iteration, policy, pose)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", canvas)
        if not ok:
            raise ServiceError("六点仿真报告 PNG 编码失败")
        self.output_path.write_bytes(encoded.tobytes())
        self.image_saved = True
        return canvas


UVSixPointReport = UVRingReport  # Backward-compatible renderer name.
