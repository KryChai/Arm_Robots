"""精确圆拟合（polar_dp_soft_l1_circle_v1）分阶段可视化脚本 —— 论文插图生成用。

算法完整取自 app/services/circle_refinement_core.py 与 app/services/circle_refinement.py
（dev@2e1d0e3），本脚本自带副本并在各阶段保存中间图像，独立运行、不依赖服务代码；
除自动检测（--model）需要 ultralytics 外，仅需 numpy / scipy / opencv。

用法：
    python scripts/circle_refine_stages.py 图片.jpg --bbox x1 y1 x2 y2
    python scripts/circle_refine_stages.py 图片.jpg --model unified --class-name hole11 [--index 0]

输出（默认 paper_outputs/<图片名>/）：01~12 阶段图 + metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ALGORITHM = "polar_dp_soft_l1_circle_v1"
SOURCE_COMMIT = "2e1d0e3"
SIGMA = 1.4
EXPANSION = .10

# ---------------------------------------------------------------------------
# 算法部分：与 app/services/circle_refinement_core.py 保持一致
# ---------------------------------------------------------------------------


def expanded_box(box, shape, expand):
    """expand 表示宽高总增量：.10 即宽高 *1.10，每侧外扩 5%。"""
    x1, y1, x2, y2 = box
    dx, dy = (x2-x1)*expand/2, (y2-y1)*expand/2
    h, w = shape[:2]
    return [max(0, int(np.floor(x1-dx))), max(0, int(np.floor(y1-dy))),
            min(w, int(np.ceil(x2+dx))), min(h, int(np.ceil(y2+dy)))]


def remap(im, x, y):
    return cv2.remap(im, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def make_gradients(roi, sigma):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
    return gray, gx, gy


def radial_points(gx, gy, circle, band, angles=720):
    """One radially aligned edge per ray; parabolic subpixel peak interpolation."""
    theta = np.arange(angles)*2*np.pi/angles
    co, si = np.cos(theta)[:, None], np.sin(theta)[:, None]
    offsets = np.arange(-band, band+0.25, .5)
    rr = circle[2]+offsets[None, :]
    xx = circle[0]+co*rr
    yy = circle[1]+si*rr
    vx, vy = remap(gx, xx, yy), remap(gy, xx, yy)
    # Squared alignment suppresses machining marks tangent to the desired rim.
    radial = np.abs(vx*co+vy*si)
    mag = np.hypot(vx, vy)
    strength = radial*radial/(mag+1e-5)
    valid = (xx >= 3) & (yy >= 3) & (xx < gx.shape[1]-3) & (yy < gx.shape[0]-3)
    strength[~valid] = 0
    # A soft proximity prior limits jumps between adjacent concentric boundaries.
    score = strength*np.exp(-.5*(offsets/(band*.65))**2)[None, :]
    peak = np.argmax(score, axis=1)
    ii = np.arange(angles)
    # Interpolate the unpenalized gradient, so the prior does not shift the edge.
    lo, hi = np.maximum(peak-1, 0), np.minimum(peak+1, len(offsets)-1)
    a, b, c = strength[ii, lo], strength[ii, peak], strength[ii, hi]
    denom = a-2*b+c
    delta = np.clip(.5*(a-c)/np.where(np.abs(denom)>1e-6, denom, -1e-6), -1, 1)
    radii = circle[2]+offsets[peak]+.5*delta
    points = np.column_stack((circle[0]+np.cos(theta)*radii,
                              circle[1]+np.sin(theta)*radii))
    good = (peak > 0) & (peak < len(offsets)-1) & (b > 1.0)
    return points, b, good, theta


def geometric_fit(points, initial, f_scale=1.5):
    def residual(p):
        return np.hypot(points[:, 0]-p[0], points[:, 1]-p[1])-p[2]
    result = least_squares(residual, initial, loss='soft_l1', f_scale=f_scale,
                           max_nfev=100, xtol=1e-9, ftol=1e-9, gtol=1e-9)
    if not result.success or not np.isfinite(result.x).all() or result.x[2] <= 0:
        raise ValueError('circle_fit_not_converged')
    return result.x


def trace_outer_rim(gx, gy, center, d, polarity=0, outer_bias=0):
    """Polar dynamic programming: require a continuous outer contour.

    与生产版的差别仅在返回值：同时带回 DP 路径点与有效性掩码用于可视化。
    Three revolutions remove the arbitrary seam/start radius. The last full
    revolution supplies the path. Missing image samples have neutral reward;
    they never supply points for the fit.
    """
    n = 720
    theta = np.arange(n)*2*np.pi/n
    co, si = np.cos(theta)[:, None], np.sin(theta)[:, None]
    radii = np.arange(d*.405, d*.565, .5)
    xx, yy = center[0]+co*radii, center[1]+si*radii
    vx, vy = remap(gx, xx, yy), remap(gy, xx, yy)
    projection = vx*co+vy*si
    radial = np.maximum(projection*polarity, 0) if polarity else np.abs(projection)
    strength = radial*radial/(np.hypot(vx, vy)+1e-5)
    valid = (xx >= 3) & (yy >= 3) & (xx < gx.shape[1]-3) & (yy < gx.shape[0]-3)
    # Log response keeps a specular highlight from dominating an entire arc.
    reward = np.log1p(strength)/np.log(8.)
    reward -= .45*((radii[None, :]/d-.49)/.08)**2
    reward += outer_bias*(radii[None, :]/d-.49)
    reward[~valid] = 0
    m = len(radii)
    prev = np.zeros(m)
    back = np.zeros((n*3, m), np.int16)
    # Half a pixel per angular step is sufficient for bbox-centre errors and
    # weak ellipticity while discouraging switches between concentric rims.
    transitions = np.arange(-3, 4)
    idx = np.arange(m)
    source_raw = idx[None, :]+transitions[:, None]
    source = np.clip(source_raw, 0, m-1)
    forbidden = (source_raw < 0) | (source_raw >= m)
    penalties = .16*transitions[:, None]**2
    for t in range(n*3):
        choices = prev[source]-penalties
        choices[forbidden] = -1e6
        which = np.argmax(choices, axis=0)
        back[t] = idx+transitions[which]
        prev = choices[which, idx]+reward[t%n]
        prev -= np.max(prev)
    path = np.zeros(n*3, int)
    state = int(np.argmax(prev))
    for t in range(n*3-1, -1, -1):
        path[t] = state
        state = int(back[t, state])
    peaks = path[-n:]
    ii = np.arange(n)
    lo, hi = np.maximum(peaks-1, 0), np.minimum(peaks+1, m-1)
    a, b, c = strength[ii, lo], strength[ii, peaks], strength[ii, hi]
    denom = a-2*b+c
    delta = np.clip(.5*(a-c)/np.where(np.abs(denom)>1e-6, denom, -1e-6), -1, 1)
    rr = radii[peaks]+.5*delta
    points = np.column_stack((center[0]+np.cos(theta)*rr, center[1]+np.sin(theta)*rr))
    good = valid[ii, peaks] & (b > 1.) & (peaks > 0) & (peaks < m-1)
    circle = None
    if good.sum() >= 80:
        try:
            circle = geometric_fit(points[good], np.r_[center, d*.49])
        except (ValueError, np.linalg.LinAlgError):
            circle = None
    return {'circle': circle, 'points': points, 'good': good}


def refine(gx, gy, initial, d, iterations=12, want_history=False):
    """与生产版 refine 相同；want_history=True 时额外记录迭代轨迹与终段数据。"""
    circle = np.array(initial, dtype=float)
    history = []
    for it in range(iterations):
        band = max(4.0, d*(.035 if it == 0 else .022))
        pts, strength, valid, theta = radial_points(gx, gy, circle, band)
        if valid.any():
            valid &= strength >= max(1.0, np.percentile(strength[valid], 20)*.45)
        if valid.sum() < 40:
            return (None, history) if want_history else None
        updated = geometric_fit(pts[valid], circle)
        if abs(updated[2]-d*.49) > .13*d or np.linalg.norm(updated[:2]-initial[:2]) > .20*d:
            return (None, history) if want_history else None
        change = np.linalg.norm(updated-circle)
        circle = updated
        history.append({'circle': circle.copy()})
        if change < .015:
            break
    pts, strength, valid, theta = radial_points(gx, gy, circle, max(4.0, d*.02))
    residual = np.hypot(pts[:, 0]-circle[0], pts[:, 1]-circle[1])-circle[2]
    # The narrow final band rejects competing inner rims and large burrs.
    median = np.median(residual[valid]) if valid.any() else 0
    mad = 1.4826*np.median(np.abs(residual[valid]-median)) if valid.any() else 99
    threshold = min(max(1.6, 2.7*mad), max(3., .018*d))
    inliers = valid & (np.abs(residual) < threshold)
    if inliers.sum() < 40:
        return (None, history) if want_history else None
    circle = geometric_fit(pts[inliers], circle, f_scale=1.)
    residual = np.hypot(pts[:, 0]-circle[0], pts[:, 1]-circle[1])-circle[2]
    inliers &= np.abs(residual) < threshold
    if inliers.sum() < 40:
        return (None, history) if want_history else None
    rmse = float(np.sqrt(np.mean(residual[inliers]**2)))
    sectors = np.floor((theta[inliers]%(2*np.pi))/(2*np.pi)*72).astype(int)
    coverage = len(np.unique(sectors))/72.
    edge_strength = float(np.median(strength[inliers]))
    fit = {'circle': circle, 'points': pts, 'inliers': inliers, 'rmse': rmse,
           'coverage': coverage, 'edge_strength': edge_strength,
           'inlier_fraction': float(inliers.mean()), 'threshold': threshold}
    if want_history:
        fit['history'] = history
        fit['final_band'] = {'points': pts, 'strength': strength,
                             'valid': valid, 'theta': theta}
        return fit, history
    return fit


# ---------------------------------------------------------------------------
# 绘图辅助
# ---------------------------------------------------------------------------

GREEN = (0, 220, 0)
YELLOW = (0, 220, 220)
CYAN = (220, 220, 0)
RED = (0, 0, 230)
WHITE = (255, 255, 255)
DIM_RED = (0, 0, 120)


def circle_outline(circle, n=181):
    angles = np.linspace(0, 2*np.pi, n)
    pts = np.c_[circle[0]+circle[2]*np.cos(angles),
                circle[1]+circle[2]*np.sin(angles)]
    return np.round(pts).astype(np.int32)


def draw_circle(img, circle, color, thickness=1, n=181):
    cv2.polylines(img, [circle_outline(circle, n)], False, color, thickness,
                  cv2.LINE_AA)


def draw_points(img, pts, color, radius=1):
    for x, y in pts.astype(np.float32):
        cv2.circle(img, (int(round(x)), int(round(y))), radius, color, -1)


def draw_points_by_strength(img, pts, strength, mask):
    """有效点按边缘强度着 JET 色带，无效点画暗红。"""
    s = np.asarray(strength, dtype=float)
    if mask.any():
        lo, hi = np.percentile(s[mask], [2, 98])
        lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)
        for i in np.flatnonzero(mask):
            t = int(np.clip((s[i]-lo)/max(hi-lo, 1e-9), 0, 1)*255)
            x, y = pts[i]
            cv2.circle(img, (int(round(x)), int(round(y))), 1,
                       tuple(int(v) for v in lut[t, 0]), -1)
    draw_points(img, pts[~mask], DIM_RED, 1)


def put_label(img, text, org=(8, 22), scale=0.55, color=WHITE):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                1, cv2.LINE_AA)


def gradient_heatmap(gx, gy):
    mag = np.hypot(gx, gy)
    norm = np.clip(mag/np.percentile(mag, 99.5)*255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description="精确圆拟合分阶段可视化（论文插图）")
    parser.add_argument("image", help="输入图片路径")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bbox", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="手动指定检测框（原图像素坐标）")
    source.add_argument("--model", help="unified 或八类别 .pt 权重路径，"
                                        "自动检测后取第 --index 个框")
    parser.add_argument("--class-name", choices=("hole7", "hole11"), default="hole11",
                        help="自动检测时选取的孔类别（默认 hole11）")
    parser.add_argument("--index", type=int, default=0,
                        help="使用自动检测结果中的第几个框（按置信度降序，默认 0）")
    parser.add_argument("--conf", type=float, default=0.5, help="自动检测置信度阈值")
    parser.add_argument("--out", default=None, help="输出目录（默认 paper_outputs/<图片名>/）")
    return parser.parse_args()


def detect_box(image_path, model_name, conf, index, class_name="hole11"):
    """统一模型按类别筛选后，返回置信度降序第 index 个框。"""
    from ultralytics import YOLO  # 延迟导入，保证手动 bbox 模式零重依赖
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.core.config import UNIFIED_MODEL
    from app.services.detection import parse_holes

    if model_name in ("unified", "usb_hole7", "usb_hole11"):
        candidates = [UNIFIED_MODEL.path]
        if model_name.startswith("usb_"):
            class_name = model_name.removeprefix("usb_")
    else:
        candidates = [Path(model_name), UNIFIED_MODEL.path.parent / model_name]
    weights = next((p for p in candidates if p.is_file()), None)
    if weights is None:
        sys.exit(f"[错误] 找不到权重文件，尝试过：{[str(c) for c in candidates]}")
    result = YOLO(str(weights)).predict(
        source=str(image_path), conf=conf, imgsz=UNIFIED_MODEL.image_size, verbose=False)[0]
    holes, _ = parse_holes(result, conf, class_name=class_name)
    holes.sort(key=lambda hole: hole["conf"], reverse=True)
    if not 0 <= index < len(holes):
        sys.exit(f"[错误] {class_name} 检出 {len(holes)} 个框，--index={index} 无效")
    hole = holes[index]
    return [hole[k] for k in ("x1", "y1", "x2", "y2")], hole["conf"]


def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        sys.exit(f"[错误] 图片不存在：{image_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        sys.exit(f"[错误] 图片无法解码：{image_path}")

    if args.bbox:
        box = np.asarray(args.bbox, dtype=float)
        det_conf = None
    else:
        box_list, det_conf = detect_box(image_path, args.model, args.conf, args.index, args.class_name)
        box = np.asarray(box_list, dtype=float)
    if box.shape != (4,) or min(box[2:]-box[:2]) < 16:
        sys.exit("[错误] 检测框无效或太小（边长需 >= 16 px）")

    out_dir = Path(args.out) if args.out else \
        Path(__file__).resolve().parent.parent / "paper_outputs" / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = []

    def save(name, img):
        path = out_dir / f"{name}.png"
        cv2.imwrite(str(path), img)
        stages.append(path.name)
        print(f"  [已保存] {path.relative_to(out_dir.parent.parent)}")

    h, w = image.shape[:2]
    print(f"输入图片 {w}x{h}，检测框 {[round(v, 1) for v in box]}"
          + (f"，置信度 {det_conf:.3f}" if det_conf else ""))

    # ---- 阶段 01：原图 + 检测框 -------------------------------------------
    vis = image.copy()
    cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), GREEN, 2)
    put_label(vis, "input + detection box")
    save("01_input_with_bbox", vis)

    # ---- 阶段 02：ROI 扩框 ------------------------------------------------
    x0, y0, xend, yend = expanded_box(box, image.shape, EXPANSION)
    roi = image[y0:yend, x0:xend]
    box_local = box - np.array([x0, y0, x0, y0])
    clipped = bool(box[0] < 1 or box[1] < 1 or box[2] > w-1 or box[3] > h-1)
    vis = roi.copy()
    cv2.rectangle(vis, (int(box_local[0]), int(box_local[1])),
                  (int(box_local[2]), int(box_local[3])), YELLOW, 1)
    put_label(vis, f"ROI x{1+EXPANSION:.2f} (expanded), clipped={clipped}")
    save("02_roi_expanded", vis)
    print(f"ROI [{x0},{y0} ~ {xend},{yend}]（{xend-x0}x{yend-y0}），边界裁剪={clipped}")

    # ---- 预处理：灰度 / 平滑 / 梯度 ---------------------------------------
    gray, gx, gy = make_gradients(roi, SIGMA)
    save("03_gray_roi", gray.astype(np.uint8))
    smooth = cv2.GaussianBlur(gray, (0, 0), SIGMA)
    save("04_gaussian_smoothed", smooth.astype(np.uint8))
    heat = gradient_heatmap(gx, gy)
    put_label(heat, "Sobel gradient magnitude (JET)")
    save("05_sobel_magnitude", heat)

    # ---- 框中心与尺度 ------------------------------------------------------
    x1, y1, x2, y2 = box_local
    bw, bh = x2-x1, y2-y1
    d = max(bw, bh)
    center = np.array([(x1+x2)/2, (y1+y2)/2])
    if clipped and bw < .85*bh:
        center[0] = x2-d/2 if x1 < 1 else x1+d/2
    if clipped and bh < .85*bw:
        center[1] = y2-d/2 if y1 < 1 else y1+d/2

    # ---- 阶段 06：极坐标 DP 外圈 ------------------------------------------
    dp = trace_outer_rim(gx, gy, center, d, outer_bias=4)
    vis = cv2.cvtColor(smooth.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    draw_points(vis, dp['points'][~dp['good']], DIM_RED, 1)
    draw_points(vis, dp['points'][dp['good']], RED, 1)
    if dp['circle'] is not None:
        draw_circle(vis, dp['circle'], RED, 1)
        put_label(vis, "polar DP outer rim (red)")
    else:
        put_label(vis, "polar DP outer rim (fit failed, path shown)")
    save("06_dp_outer_rim", vis)
    print(f"DP 外圈有效点 {int(dp['good'].sum())}/720，"
          f"DP 初值圆：{np.round(dp['circle'], 2).tolist() if dp['circle'] is not None else '失败'}")

    # ---- 阶段 07：多初值候选 ----------------------------------------------
    seeds = [('scale', np.r_[center, d*r]) for r in (.465, .49, .515)]
    if dp['circle'] is not None:
        seeds.append(('dp', dp['circle']))
    hc = cv2.HoughCircles(np.uint8(np.clip(cv2.GaussianBlur(gray, (0, 0), 1.5), 0, 255)),
                          cv2.HOUGH_GRADIENT, dp=1, minDist=max(8, d*.06),
                          param1=70, param2=20, minRadius=int(d*.425), maxRadius=int(d*.555))
    if hc is not None:
        for c in hc[0]:
            if np.linalg.norm(c[:2]-center) < .18*d:
                seeds.append(('hough', c.astype(float)))
    vis = roi.copy()
    for kind, seed in seeds:
        if kind == 'scale':
            draw_circle(vis, seed, (200, 120, 0), 1)
        elif kind == 'dp':
            draw_circle(vis, seed, RED, 1)
        else:
            draw_circle(vis, seed, (0, 140, 255), 1)
    cv2.drawMarker(vis, (int(round(center[0])), int(round(center[1]))), WHITE,
                   cv2.MARKER_CROSS, 8, 1)
    put_label(vis, "seeds: scale(blue) / DP(red) / Hough(orange)")
    save("07_initial_seeds", vis)
    print(f"初值共 {len(seeds)} 个：" +
          ", ".join(f"{k}({', '.join(f'{v:.1f}' for v in s)})" for k, s in seeds))

    # ---- 各初值 Soft-L1 精拟合 --------------------------------------------
    fits = []
    for kind, seed in seeds:
        try:
            fit, history = refine(gx, gy, seed, d, want_history=True)
        except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError):
            continue
        if fit is None:
            continue
        c = fit['circle']
        if np.linalg.norm(c[:2]-center) > .20*d or not .415*d < c[2] < .57*d:
            continue
        fit['kind'] = kind
        fit['score'] = (fit['coverage'] + .25*fit['inlier_fraction']
                        + .08*np.log1p(fit['edge_strength']) - .16*fit['rmse']
                        - .7*abs(c[2]/d-.49) - .3*np.linalg.norm(c[:2]-center)/d)
        fits.append(fit)
    if not fits:
        save_metrics(out_dir, stages, box, image.shape, seeds, [], None, None, None,
                     det_conf, clipped, error="no_supported_circle")
        sys.exit("[错误] 所有初值精拟合均失败，已保存前序阶段图与 metrics.json")
    for f in fits:
        neighbors = sum(np.linalg.norm(f['circle']-g['circle']) < max(1.75, .01*d)
                        for g in fits)
        f['selection_score'] = f['score']+.055*np.log1p(neighbors)
    best = max(fits, key=lambda f: f['selection_score'])
    print(f"候选 {len(fits)} 个有效，胜出来源={best['kind']}，"
          f"选择得分={best['selection_score']:.3f}")

    # ---- 阶段 08：径向亚像素边缘点（胜出初值的终段窄环带采样）-------------
    band = best['final_band']
    vis = cv2.cvtColor(smooth.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    draw_points_by_strength(vis, band['points'], band['strength'], band['valid'])
    put_label(vis, "radial subpixel edges (strength-colored, JET)")
    save("08_radial_edge_points", vis)

    # ---- 阶段 09：Soft-L1 迭代收敛轨迹 ------------------------------------
    vis = cv2.cvtColor(smooth.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i, entry in enumerate(best['history']):
        t = i/max(len(best['history'])-1, 1)
        color = (int(255*t), int(120+80*t), int(255-255*t))  # 蓝 -> 红
        draw_circle(vis, entry['circle'], color, 1)
    for kind, seed in seeds:
        if kind == best['kind'] and np.allclose(seed, best['history'][0]['circle'], atol=3):
            draw_circle(vis, seed, WHITE, 1)
    put_label(vis, f"Soft-L1 iterations ({len(best['history'])} steps, blue->red)")
    save("09_softl1_iterations", vis)

    # ---- 阶段 10：窄环带 MAD 内点 / 离群点 ---------------------------------
    vis = cv2.cvtColor(smooth.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    pts, inliers = best['points'], best['inliers']
    draw_points(vis, pts[inliers], GREEN, 1)
    draw_points(vis, pts[~inliers], RED, 1)
    band_r = best['threshold']
    draw_circle(vis, best['circle']+np.array([0, 0, band_r]), DIM_RED, 1)
    draw_circle(vis, best['circle']-np.array([0, 0, band_r]), DIM_RED, 1)
    put_label(vis, f"MAD inliers (green) vs outliers (red), thr={band_r:.2f}px")
    save("10_inlier_rejection", vis)

    # ---- 阶段 11：ROI 上的最终拟合 ----------------------------------------
    vis = roi.copy()
    draw_points(vis, pts[inliers], GREEN, 1)
    draw_circle(vis, best['circle'], CYAN, 2)
    cx, cy = best['circle'][:2]
    cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), CYAN, cv2.MARKER_CROSS, 12, 2)
    put_label(vis, f"final fit  center=({cx:.2f},{cy:.2f})  r={best['circle'][2]:.2f}px")
    save("11_final_fit_on_roi", vis)

    # ---- 阶段 12：原图上的最终结果 ----------------------------------------
    circle_img = best['circle']+np.array([x0, y0, 0])
    vis = image.copy()
    cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), GREEN, 2)
    draw_circle(vis, circle_img, CYAN, 2)
    cv2.drawMarker(vis, (int(round(circle_img[0])), int(round(circle_img[1]))),
                   CYAN, cv2.MARKER_CROSS, 16, 2)
    put_label(vis, f"fitted circle  center=({circle_img[0]:.2f},{circle_img[1]:.2f})"
                   f"  r={circle_img[2]:.2f}px", scale=0.8)
    save("12_final_on_original", vis)

    # ---- 1.5σ 平滑敏感性复检（仅数值，不单独出图）-------------------------
    _, gx2, gy2 = make_gradients(roi, SIGMA*1.5)
    try:
        other = refine(gx2, gy2, best['circle'], d)
    except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError):
        other = None
    scale_shift = (float(np.linalg.norm(other['circle'][:2]-best['circle'][:2]))
                   if other is not None else None)

    # ---- 椭圆投影诊断（数值）----------------------------------------------
    pts_img = best['points'][best['inliers']].astype(np.float32)
    ellipse_ratio = ellipse_shift = None
    if len(pts_img) >= 5:
        ec, axes, angle = cv2.fitEllipse(pts_img.reshape(-1, 1, 2))
        ellipse_ratio = float(min(axes)/max(axes))
        ellipse_shift = float(np.linalg.norm(np.array(ec)-best['circle'][:2]))

    save_metrics(out_dir, stages, box, image.shape, seeds, fits, best,
                 scale_shift, (ellipse_ratio, ellipse_shift), det_conf, clipped)
    print("\n===== 拟合结果 =====")
    print(f"  圆心(原图)：({circle_img[0]:.3f}, {circle_img[1]:.3f}) px")
    print(f"  半径：{circle_img[2]:.3f} px   rmse：{best['rmse']:.3f} px")
    print(f"  覆盖率：{best['coverage']:.3f}   内点率：{best['inlier_fraction']:.3f}"
          f"   内点阈值：{best['threshold']:.2f} px")
    print(f"  1.5σ 圆心位移：{scale_shift if scale_shift is None else round(scale_shift, 3)} px"
          f"   椭圆轴比：{ellipse_ratio if ellipse_ratio is None else round(ellipse_ratio, 3)}")
    print(f"  阶段图与 metrics.json 已输出至 {out_dir}")


def save_metrics(out_dir, stages, box, image_shape, seeds, fits, best,
                 scale_shift, ellipse, det_conf, clipped, error=None):
    ellipse_ratio, ellipse_shift = ellipse if ellipse else (None, None)
    metrics = {
        "algorithm": ALGORITHM,
        "source": {"core": "app/services/circle_refinement_core.py",
                   "service": "app/services/circle_refinement.py",
                   "commit": SOURCE_COMMIT},
        "image_size": {"width": image_shape[1], "height": image_shape[0]},
        "detection_conf": det_conf,
        "bbox": dict(zip(("x1", "y1", "x2", "y2"), map(float, box))),
        "bbox_expansion_fraction": EXPANSION,
        "sigma_px": SIGMA,
        "image_boundary_clipped": clipped,
        "seeds": [{"kind": kind, "circle": seed.tolist()} for kind, seed in seeds],
        "candidates": [{"kind": f.get("kind"), "circle": f["circle"].tolist(),
                        "score": float(f["score"]),
                        "selection_score": float(f["selection_score"]),
                        "rmse": float(f["rmse"]), "coverage": float(f["coverage"]),
                        "inlier_fraction": float(f["inlier_fraction"])}
                       for f in fits],
        "error": error,
        "stages": stages,
    }
    if best is not None:
        metrics["best"] = {
            "seed_kind": best.get("kind"),
            "iterations": len(best.get("history", [])),
            "circle": {"center_x": float(best["circle"][0]),
                       "center_y": float(best["circle"][1]),
                       "radius": float(best["circle"][2])},
            "rmse_px": float(best["rmse"]),
            "relative_rmse_radius": float(best["rmse"]/best["circle"][2]),
            "angular_coverage": float(best["coverage"]),
            "inlier_fraction": float(best["inlier_fraction"]),
            "edge_strength": float(best["edge_strength"]),
            "inlier_threshold_px": float(best["threshold"]),
            "scale_center_shift_px": scale_shift,
            "ellipse_axis_ratio": ellipse_ratio,
            "ellipse_center_shift_px": ellipse_shift,
        }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
