"""1단계 '눈' 결과(out/survey.json) 평가와 고장 지도 그림.

평가: 실제 균열·포트홀(정답)과 주행 중 인식 결과를 도로 좌표에서 맞대 본다.
- 찾은 균열: 실링 대상·사람 보수 등급의 균열 가운데, 점의 절반 이상이 인식 결과 30 mm 안에 든 것
- 찾은 포트홀: 포트홀 인식 또는 '사람 보수' 균열이 포트홀 둘레 안에 든 것
- 헛검출: 정답(균열·포트홀)에서 50 mm 넘게 떨어진 인식(맨홀 테두리로 걸러낸 것은 제외)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
BOLD, REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
INK, SUB, MUTED, ACC, RED = (24, 28, 36), (90, 96, 108), (130, 136, 146), (214, 120, 20), (200, 40, 40)
SEAL = (0, 180, 230)  # 로봇 실링 대상: 시뮬레이션 화면의 하늘색과 같게


def font(size, bold=False):
    try:
        return ImageFont.truetype(BOLD if bold else REG, size, index=1)
    except OSError:  # Noto CJK 글꼴이 없는 PC: 기본 글꼴(한글은 깨질 수 있음)
        return ImageFont.load_default()


def resample(pts, step=0.005):
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, d[-1], step)
    return np.column_stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])])


def evaluate(js):
    strokes = [s for s in js["strokes"] if s["cls"] != "skip"]
    det_pts = np.vstack([np.asarray(s["xy"]) for s in strokes]) if strokes else np.zeros((0, 2))
    det_cls = np.concatenate([[s["cls"]] * len(s["xy"]) for s in strokes]) if strokes else np.array([])
    dtree = cKDTree(det_pts) if len(det_pts) else None
    cracks = [g for g in js["gt"] if g["kind"] == "crack"]
    holes = [g for g in js["gt"] if g["kind"] == "pothole"]
    items = []
    for g in cracks:
        if g["cls"] == "skip":
            continue
        p = resample(g["pts"])
        d, idx = dtree.query(p) if dtree is not None else (np.full(len(p), np.inf), None)
        near = d <= 0.03
        frac = float(near.mean())
        cls_found = None
        if near.any():
            vals, cnt = np.unique(det_cls[idx[near]], return_counts=True)
            cls_found = str(vals[np.argmax(cnt)])
        items.append({"kind": "crack", "patch": g["patch"], "cls": g["cls"], "len_mm": g["len_mm"], "w_mm": g["w_med"],
                      "found_frac": frac, "found": frac >= 0.5, "cls_found": cls_found})
    for g in holes:
        c, r = np.asarray(g["c"]), g["r"]
        hit = any(np.hypot(*(np.asarray(h["c"]) - c)) <= r + 0.10 for h in js["potholes"])
        hit |= any(s["cls"] == "human" and np.min(np.hypot(*(np.asarray(s["xy"]) - c).T)) <= r + 0.05 for s in strokes)
        items.append({"kind": "pothole", "patch": g["patch"], "found": bool(hit)})
    # 헛검출: 정답 균열·포트홀에서 먼 인식
    gt_pts = np.vstack([resample(g["pts"]) for g in cracks]) if cracks else np.zeros((0, 2))
    gtree = cKDTree(gt_pts) if len(gt_pts) else None
    fp_strokes = []
    for s in strokes:
        xy = np.asarray(s["xy"])
        dg = gtree.query(xy)[0] if gtree is not None else np.full(len(xy), np.inf)
        in_hole = any(np.hypot(*(xy - np.asarray(h["c"])).T).min() <= h["r"] + 0.05 for h in holes)
        if np.median(dg) > 0.05 and not in_hole:
            fp_strokes.append(xy.mean(0))
    fp_holes = [h["c"] for h in js["potholes"] if not any(np.hypot(*(np.asarray(h["c"]) - np.asarray(g["c"]))) <= g["r"] + 0.15 for g in holes)]
    fp_items = _cluster(fp_strokes + [np.asarray(c) for c in fp_holes], 0.3)
    cr = [i for i in items if i["kind"] == "crack"]
    L = np.array([i["len_mm"] for i in cr])
    F = np.array([i["found_frac"] for i in cr])
    summary = {
        "frames": js["frames"], "step_m": js["step_m"], "speed_kmh": js["speed_kmh"],
        "driven_m": float(js["frames"] * js["step_m"]),
        "cracks_target": len(cr), "cracks_found": int(sum(i["found"] for i in cr)),
        "crack_length_found_ratio": float((L * F).sum() / L.sum()) if len(L) else None,
        "class_match": int(sum(i["cls_found"] == i["cls"] for i in cr if i["found"])),
        "potholes": len([i for i in items if i["kind"] == "pothole"]),
        "potholes_found": int(sum(i["found"] for i in items if i["kind"] == "pothole")),
        "false_items": len(fp_items),
        "manhole_arcs_skipped": sum(1 for s in js["strokes"] if s["cls"] == "skip" and s["len_mm"] > 300),
        "empty_patches": [k for k, kd in enumerate(js["patch_kind"]) if kd == "empty"],
        "false_in_empty_or_manhole": sum(1 for p in fp_items if any(abs(p[0] - xc) <= 1.0 and ("empty" in kd or "manhole" in kd)
                                                                   for xc, kd in zip(js["patch_x"], js["patch_kind"]))),
    }
    return summary, items, fp_items


def _cluster(points, r):
    pts = [np.asarray(p) for p in points]
    groups = []
    for p in pts:
        for g in groups:
            if np.hypot(*(g[0] - p)) <= r:
                g.append(p)
                break
        else:
            groups.append([p])
    return [np.mean(g, axis=0) for g in groups]


def draw_map(js, width, rows=2, lane_h_px=None):
    """주행 구간을 rows줄로 나눈 고장 지도(위 = 도로 중앙선 쪽)."""
    x0, x1 = js["patch_x"][0] - 2.0, js["patch_x"][-1] + 2.0
    seg = (x1 - x0) / rows
    s = width / seg
    lane_y, half = js["lane_y"], 1.6
    lh = int(2 * half * s) if lane_h_px is None else lane_h_px
    gap = 70
    img = Image.new("RGB", (width, rows * (lh + gap)), "white")
    d = ImageDraw.Draw(img)
    strokes = [st for st in js["strokes"] if st["cls"] != "skip"]
    for rI in range(rows):
        ax0 = x0 + rI * seg
        oy = rI * (lh + gap) + 40
        X = lambda x: (x - ax0) * s  # noqa: E731
        Y = lambda y: oy + (lane_y + half - y) * s  # noqa: E731
        d.rectangle([0, oy, width, oy + lh], fill=(236, 237, 239))
        d.line([0, oy + 3, width, oy + 3], fill=(240, 190, 40), width=6)       # 중앙선 쪽
        d.line([0, oy + lh - 3, width, oy + lh - 3], fill=(255, 255, 255), width=6)
        for k, xc in enumerate(js["patch_x"]):
            if ax0 - 1 <= xc <= ax0 + seg + 1:
                d.rectangle([X(xc - 1.0), Y(lane_y + 1.5), X(xc + 1.0), Y(lane_y - 1.5)], outline=(205, 208, 212), width=2)
        for g in js["gt"]:
            if g["kind"] == "crack":
                pts = [(X(px), Y(py)) for px, py in g["pts"][::4]]
                d.line(pts, fill=(150, 154, 160), width=2)
            elif g["kind"] == "manhole":
                cx, cy, rr = X(g["c"][0]), Y(g["c"][1]), g["r"] * s
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(150, 154, 160), width=2)
        for st in strokes:
            pts = [(X(px), Y(py)) for px, py in st["xy"][::3]]
            if len(pts) > 1:
                d.line(pts, fill=SEAL if st["cls"] == "seal" else RED, width=5)
        for h in js["potholes"]:
            cx, cy, rr = X(h["c"][0]), Y(h["c"][1]), max(h["d_mm"] / 2000 * s, 8)
            d.ellipse([cx - rr - 6, cy - rr - 6, cx + rr + 6, cy + rr + 6], outline=RED, width=5)
        d.text((8, oy - 38), f"{ax0:+.0f} m", fill=MUTED, font=font(24))
        d.text((width - 8, oy - 38), f"{ax0 + seg:+.0f} m", fill=MUTED, font=font(24), anchor="ra")
    return img


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out" / "survey.json"
    js = json.loads(src.read_text())
    summary, items, fp = evaluate(js)
    (src.parent / "survey_summary.json").write_text(json.dumps({"summary": summary, "items": items}, ensure_ascii=False, indent=1))
    for k, v in summary.items():
        print(f"{k}: {v}")
    for it in items:
        print(it)
    draw_map(js, 2200).save(src.parent / "survey_map.png")
    print("saved", src.parent / "survey_map.png")
