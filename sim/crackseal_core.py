"""균열 실링 시뮬레이션의 Isaac 없는 부분: 텍스처, 균열 생성, 인식, 경로, 평가.

좌표: 미터. 패치 좌표는 실링 작업 구역(도로 위에 깐 고해상도 텍스처 사각형)의 중심이 원점,
x는 도로 길이 방향, y는 도로 폭 방향이다.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

# ---------------- 아스팔트 텍스처 ----------------
ASPHALT_RGB = np.array([1.0, 0.985, 0.955], np.float32)  # 오래된 아스팔트의 약간 따뜻한 회색


def _smooth(shape, sigma_px, rng):
    """단위 분산 평활 잡음. 시그마가 크면 작게 만들어 흐린 뒤 키운다(큰 커널 블러는 느리다)."""
    f = max(1.0, sigma_px / 4.0)
    small = (max(int(shape[0] / f), 8), max(int(shape[1] / f), 8))
    n = rng.standard_normal(small).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), max(sigma_px / f, 0.3))
    if f > 1.0:
        n = cv2.resize(n, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return n / (n.std() + 1e-6)


def asphalt(h_px, w_px, mm_per_px, rng, stains=0):
    """오래된 아스팔트 회색 텍스처(밝기 0~255 float32, 1채널). 골재 점, 얼룩 포함."""
    g = np.full((h_px, w_px), 96.0, np.float32)
    g += 6.0 * _smooth((h_px, w_px), 150.0 / mm_per_px, rng)
    g += 4.0 * _smooth((h_px, w_px), 18.0 / mm_per_px, rng)
    area_mm2 = h_px * w_px * mm_per_px ** 2
    n_dots = int(0.03 * area_mm2)
    xs = rng.uniform(0, w_px, n_dots)
    ys = rng.uniform(0, h_px, n_dots)
    rs = rng.uniform(0.4, 2.2, n_dots) / mm_per_px
    light = rng.random(n_dots) < 0.5
    vals = np.where(light, rng.uniform(112, 140, n_dots), rng.uniform(52, 74, n_dots))
    S = 8  # cv2 고정소수점(1/2^3 px)
    for x, y, r, v in zip(xs, ys, rs, vals):
        cv2.circle(g, (int(x * S), int(y * S)), max(int(r * S), 4), float(v), -1, cv2.LINE_AA, 3)
    g += 6.0 * rng.standard_normal((h_px, w_px)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.7)
    for _ in range(stains):  # 기름 얼룩: 넓고 옅은 어두운 자국(균열과 헷갈리지 않아야 하는 방해물)
        cx, cy = rng.uniform(0.15, 0.85) * w_px, rng.uniform(0.15, 0.85) * h_px
        r = rng.uniform(60, 160) / mm_per_px
        yy, xx = np.ogrid[:h_px, :w_px]
        blob = np.exp(-(((xx - cx) / r) ** 2 + ((yy - cy) / (r * rng.uniform(0.5, 1.0))) ** 2))
        g -= rng.uniform(14, 28) * blob.astype(np.float32)
    return g


def to_rgb(g):
    return np.clip(g[..., None] * ASPHALT_RGB, 0, 255).astype(np.uint8)


# ---------------- 균열 생성 ----------------
def _walk(rng, start, heading, length, region, step=0.003, wander=0.045, pull=0.02):
    xmin, xmax, ymin, ymax = region
    pts, th, th0 = [np.array(start, float)], heading, heading
    while len(pts) * step < length:
        th += rng.normal(0, wander) + pull * (th0 - th)
        if rng.random() < 0.004:  # 가끔 꺾임
            th += rng.normal(0, 0.5)
        p = pts[-1] + step * np.array([np.cos(th), np.sin(th)])
        if not (xmin <= p[0] <= xmax and ymin <= p[1] <= ymax):
            break
        pts.append(p)
    return np.array(pts)


def _width_profile(rng, n, w0, step=0.003):
    s = np.arange(n) * step
    L = max(s[-1], 1e-6)
    sig = 25
    noise = gaussian_filter1d(rng.standard_normal(n), sig) * np.sqrt(2 * np.sqrt(np.pi) * sig)  # 기댓값 기준 단위 분산
    w = w0 * (1.0 + 0.28 * np.clip(noise, -2, 2))
    taper = np.clip(np.minimum(s, L - s) / 0.04, 0, 1) ** 0.5
    return np.maximum(w * np.maximum(taper, 0.25), 0.8)


def _pick_w0(rng):
    r = rng.random()
    if r < 0.15:
        return rng.uniform(1.4, 2.4)   # 머리카락 균열
    if r < 0.87:
        return rng.uniform(4.0, 14.0)  # 보통 균열
    return rng.uniform(21.0, 28.0)     # 넓게 벌어진 균열(포트홀 직전)


def gen_cracks(rng, region):
    """작업 구역 안의 균열 묶음. [{pts: (N,2) m, w: (N,) mm}]"""
    xmin, xmax, ymin, ymax = region
    cracks = []
    kind = rng.choice(["transverse", "longitudinal", "diagonal"], p=[0.45, 0.25, 0.30])
    if kind == "transverse":   # 도로를 가로지르는 균열: 폭 방향(y)으로 길다
        start, head = (rng.uniform(xmin + 0.08, xmax - 0.08), ymin + 0.02), np.pi / 2 + rng.normal(0, 0.15)
    elif kind == "longitudinal":
        start, head = (xmin + 0.02, rng.uniform(ymin + 0.15, ymax - 0.15)), rng.normal(0, 0.15)
    else:
        start, head = (xmin + 0.02, rng.uniform(ymin + 0.1, 0.0)), rng.uniform(0.5, 1.1)
    if rng.random() < 0.5:     # 방향 뒤집기
        start = (xmin + xmax - start[0], ymin + ymax - start[1])
        head += np.pi
    main = _walk(rng, start, head, rng.uniform(0.5, 1.4), region)
    if len(main) > 20:
        w0 = _pick_w0(rng)
        cracks.append({"pts": main, "w": _width_profile(rng, len(main), w0)})
        for _ in range(rng.integers(0, 3)):  # 가지
            i = rng.integers(int(0.2 * len(main)), int(0.8 * len(main)))
            d = main[min(i + 3, len(main) - 1)] - main[max(i - 3, 0)]
            th = np.arctan2(d[1], d[0]) + rng.choice([-1, 1]) * rng.uniform(0.5, 1.2)
            br = _walk(rng, main[i], th, rng.uniform(0.08, 0.35), region)
            if len(br) > 15:
                wb = max(cracks[0]["w"][i] * rng.uniform(0.4, 0.7), 1.0)
                cracks.append({"pts": br, "w": _width_profile(rng, len(br), wb)})
    if rng.random() < 0.35:  # 따로 떨어진 두 번째 균열
        st = (rng.uniform(xmin + 0.05, xmax - 0.05), rng.uniform(ymin + 0.05, ymax - 0.05))
        sec = _walk(rng, st, rng.uniform(0, 2 * np.pi), rng.uniform(0.15, 0.5), region)
        if len(sec) > 20:
            cracks.append({"pts": sec, "w": _width_profile(rng, len(sec), _pick_w0(rng))})
    return cracks


def paint_cracks(g, cracks, origin, mm_per_px, rng):
    """균열을 텍스처에 그린다. origin = (패치 x0, 패치 y1): 이미지 왼쪽 위 모서리의 패치 좌표.
    이미지 열 = (x - x0)/해상도, 행 = (y1 - y)/해상도 (USD 텍스처 t=1이 이미지 맨 위)."""
    x0, y1 = origin
    res = mm_per_px / 1000.0
    halo = np.zeros_like(g)
    core = np.zeros_like(g)
    S = 16
    for c in cracks:
        p, w = c["pts"], c["w"]
        d = np.gradient(p, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
        jag = gaussian_filter1d(rng.standard_normal(len(p)), 1.5) * 0.25 * w / 1000.0
        q = p + nrm * jag[:, None]
        cols, rows = (q[:, 0] - x0) / res, (y1 - q[:, 1]) / res
        for u, v, wi in zip(cols, rows, w):
            r = 0.5 * wi / mm_per_px
            cv2.circle(halo, (int(u * S), int(v * S)), int((1.9 * r + 1.5 / mm_per_px) * S), 1.0, -1, cv2.LINE_AA, 4)
            cv2.circle(core, (int(u * S), int(v * S)), max(int(r * S), 6), 1.0, -1, cv2.LINE_AA, 4)
    halo = cv2.GaussianBlur(halo, (0, 0), 1.2)
    core = cv2.GaussianBlur(np.clip(core, 0, 1), (0, 0), 0.5)
    g = g - 16.0 * halo
    dark = 30.0 + 6.0 * rng.standard_normal(g.shape).astype(np.float32)
    return g * (1 - core) + dark * core


# ---------------- 방해물(균열이 아닌데 균열처럼 보일 수 있는 것) ----------------
def paint_distractors(g, rng, origin, mm_per_px, region, kinds=None):
    """이미 실링한 띠, 맨홀 뚜껑, 차선을 텍스처에 그린다(균열보다 먼저). 반환: [{"kind", ...}] (패치 좌표)."""
    x0, y1 = origin
    res = mm_per_px / 1000.0
    S = 16
    xmin, xmax, ymin, ymax = region
    to_px = lambda x, y: (int((x - x0) / res * S), int((y1 - y) / res * S))  # noqa: E731
    if kinds is None:
        kinds = list(rng.choice(["sealed", "manhole", "lane"], size=int(rng.integers(1, 3)), replace=False))
    out = []
    for k in kinds:
        if k == "sealed":  # 예전에 실링한 띠(폭 40 mm, 매끈한 가장자리, 아주 어두움)
            big = (xmin - 0.2, xmax + 0.2, ymin - 0.2, ymax + 0.2)
            start = (rng.uniform(xmin, xmax), ymin - 0.15)
            pts = _walk(rng, start, np.pi / 2 + rng.normal(0, 0.3), 2.0, big, step=0.005, wander=0.02, pull=0.05)
            m = np.zeros_like(g)
            for x, y in pts:
                cv2.circle(m, to_px(x, y), int(0.020 / res * S), 1.0, -1, cv2.LINE_AA, 4)
            m = cv2.GaussianBlur(m, (0, 0), 0.8)
            g[:] = g * (1 - m) + (20.0 + 3.0 * rng.standard_normal(g.shape).astype(np.float32)) * m
            out.append({"kind": "sealed", "pts": pts})
        elif k == "manhole":  # 맨홀: 테 + 뚜껑 둘레의 가는 틈(둥근 균열처럼 보인다) + 뚜껑 무늬
            c = (rng.uniform(xmin - 0.1, xmax + 0.1), rng.uniform(ymin + 0.1, ymax - 0.1))
            r = 0.30
            cc = to_px(*c)
            cv2.circle(g, cc, int((r + 0.045) / res * S), 80.0, -1, cv2.LINE_AA, 4)   # 테
            cv2.circle(g, cc, int(r / res * S), 26.0, -1, cv2.LINE_AA, 4)             # 틈
            cv2.circle(g, cc, int((r - 0.005) / res * S), 112.0, -1, cv2.LINE_AA, 4)  # 뚜껑
            for rr in (0.08, 0.17, 0.25):  # 동심원 무늬(얕은 홈)
                cv2.circle(g, cc, int(rr / res * S), 96.0, int(0.004 / res), cv2.LINE_AA, 4)
            for _ in range(160):  # 미끄럼 방지 돌기
                a, rr = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)) * (r - 0.02)
                cv2.circle(g, to_px(c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)), int(0.006 / res * S), 135.0, -1, cv2.LINE_AA, 4)
            out.append({"kind": "manhole", "c": c, "r": r})
        else:  # 차선(도로 길이 방향 흰 띠, 폭 150 mm, 닳은 자국)
            yc = rng.choice([ymin + 0.02, ymax - 0.02])
            m = np.zeros_like(g)
            cv2.rectangle(m, to_px(xmin - 1.0, yc + 0.075), to_px(xmax + 1.0, yc - 0.075), 1.0, -1, cv2.LINE_AA, 4)
            wear = np.clip(0.9 + 0.08 * _smooth(g.shape, 3.0 / mm_per_px, rng) + 0.04 * rng.standard_normal(g.shape).astype(np.float32), 0.65, 1.0)
            g[:] = g * (1 - m) + (215.0 * wear + (1 - wear) * g) * m
            out.append({"kind": "lane", "y": float(yc), "w": 0.15})
    return out


def paint_pothole(g, rng, origin, mm_per_px, center, r):
    """포트홀: 가장자리가 불규칙한 어두운 구멍(바닥에 골재), 둘레는 부서진 자국."""
    x0, y1 = origin
    res = mm_per_px / 1000.0
    S = 16
    n = 48
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = r * (1 + 0.22 * gaussian_filter1d(rng.standard_normal(n), 2, mode="wrap") * 2.2)
    pts = [(int((center[0] + rr * np.cos(a) - x0) / res * S), int((y1 - center[1] - rr * np.sin(a)) / res * S)) for a, rr in zip(ang, rad)]
    m = np.zeros_like(g)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA, 4)
    rim = cv2.GaussianBlur(cv2.dilate(m, np.ones((int(0.02 / res) | 1,) * 2, np.uint8)), (0, 0), 3) - m
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    inside = 42.0 + 12.0 * _smooth(g.shape, 8.0 / mm_per_px, rng) + 8.0 * rng.standard_normal(g.shape).astype(np.float32)
    g[:] = g * (1 - m) + inside * m - 14.0 * np.clip(rim, 0, 1)
    return {"kind": "pothole", "c": tuple(center), "r": float(r)}


def detect_potholes(rgb, K, cam_to_world, ground_z=0.0, min_d_mm=120.0, max_d_mm=700.0, dark_t=34.0):
    """넓고 어두운 덩어리(포트홀) 찾기. 균열 인식(가는 골짜기)으로는 안 잡히는 크기를 따로 본다.
    길쭉한 것(실링 띠, 그림자 줄)은 뺀다. 반환: [{c: (x, y), d_mm}]"""
    gray = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2GRAY)
    mm_px = _mm_per_px(K, cam_to_world, ground_z, rgb.shape)
    k = int(2 * round(600.0 / mm_px / 2) + 1)
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, min(k // 4 | 1, 255)), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    dark = (bg.astype(np.float32) - gray.astype(np.float32)) > dark_t
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(dark, connectivity=8)
    out = []
    for i in range(1, n):
        w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        ys, xs = np.nonzero(lab == i)
        gxy = pixel_to_ground(np.column_stack([xs[::7], ys[::7]]).astype(float), K, cam_to_world, ground_z)
        ext = gxy.max(0) - gxy.min(0)
        d_mm = float(np.sqrt(max(ext[0] * ext[1], 0)) * 1000)
        fill = area / max(w * h, 1)
        if not (min_d_mm <= d_mm <= max_d_mm and max(ext) / max(min(ext), 1e-3) < 3.0 and fill > 0.35):
            continue
        # 사방이 더 밝아야 구멍이다: 그림자 경계(한쪽만 어두움)와 큰 그림자 속 조각을 거른다
        cy_, cx_ = ys.mean(), xs.mean()
        rad = 0.5 * np.hypot(w, h)
        inner = float(gray[ys, xs].mean())
        sect = []
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            rr = np.linspace(1.4 * rad, 2.0 * rad, 6)
            px = np.clip((cx_ + rr * np.cos(a)).astype(int), 0, gray.shape[1] - 1)
            py = np.clip((cy_ + rr * np.sin(a)).astype(int), 0, gray.shape[0] - 1)
            sect.append(float(np.median(gray[py, px])))
        if min(sect) - inner > 0.6 * dark_t:
            out.append({"c": tuple(gxy.mean(0)), "d_mm": d_mm})
    return out


def manhole_circle(xy, r_range=(0.25, 0.40), tol=0.0015, min_arc=1.0):
    """획이 맨홀 테두리(정원)의 일부면 (cx, cy, r), 아니면 None.
    맨홀 틈은 거의 완전한 원이라 맞춤 잔차가 1.5 mm 안이고, 반지름이 표준 맨홀(지름 500~800 mm) 크기이며,
    57도 넘게 휘어 있다. 매끈하게 휜 진짜 균열을 잘못 거르지 않도록 기준을 좁게 잡았다."""
    xy = np.asarray(xy, float)
    if len(xy) < 40:
        return None
    x, y = xy[:, 0], xy[:, 1]
    sol, *_ = np.linalg.lstsq(np.column_stack([x, y, np.ones_like(x)]), x ** 2 + y ** 2, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = float(np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 0)))
    resid = np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2))
    ang = np.unwrap(np.arctan2(y - cy, x - cx))
    if r_range[0] <= r <= r_range[1] and resid < tol and abs(ang[-1] - ang[0]) > min_arc:
        return (float(cx), float(cy), r)
    return None


def is_manhole_arc(xy, **kw):
    return manhole_circle(xy, **kw) is not None


def apply_keepout(det, margin=0.06, min_len=0.03):
    """맨홀 테두리로 판정된 획에서 원을 얻어, 다른 획의 그 둘레(반지름 + margin) 안 부분을 잘라 낸다(작업 금지 구역).
    det: [{xy, w_mm, len_mm, cls, ...}] → 새 목록. 맨홀 획은 cls="skip", structure="manhole"."""
    circles = []
    for d in det:
        c = manhole_circle(d["xy"])
        if c is not None:
            d["cls"], d["structure"] = "skip", "manhole"
            circles.append(c)
    if not circles:
        return det, circles
    out = []
    for d in det:
        if d.get("structure") == "manhole":
            out.append(d)
            continue
        xy = d["xy"]
        inside = np.zeros(len(xy), bool)
        for cx, cy, r in circles:
            inside |= np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) <= r + margin
        if not inside.any():
            out.append(d)
            continue
        runs, cur = [], []
        for p, ins in zip(xy, inside):
            if ins:
                if len(cur) > 1:
                    runs.append(np.array(cur))
                cur = []
            else:
                cur.append(p)
        if len(cur) > 1:
            runs.append(np.array(cur))
        for rr in runs:
            L = float(np.linalg.norm(np.diff(rr, axis=0), axis=1).sum())
            if L >= min_len:
                out.append({**d, "xy": rr, "len_mm": L * 1000, "cls": classify_crack(d["w_mm"], L * 1000)})
    return out, circles


# ---------------- 균열 등급(정책 규칙) ----------------
def classify_crack(width_mm: float, length_mm: float) -> str:
    """인식한 균열 한 줄기를 어떻게 처리할지 정한다: "seal"(로봇이 실링), "skip"(두고 본다), "human"(사람이 보수).

    이 기준은 기술이 아니라 정책 판단이라 함수 하나로 따로 뺐다. 바꿔 쓰려면 여기만 고치면 된다.
    - 너무 가는 균열(머리카락 균열)은 실링재가 들어가지 않고, 메워도 효과가 작다.
    - 너무 넓게 벌어진 균열은 실링으로 못 막고 패칭(사람 보수)이 필요하다.
    - 짧은 조각은 잡음일 수 있다.
    기본값: 폭 3~20 mm만 실링, 50 mm보다 짧으면 무시.
    """
    if length_mm < 50:
        return "skip"
    if width_mm < 3.0:
        return "skip"
    if width_mm > 20.0:
        return "human"
    return "seal"


# ---------------- 인식 ----------------
def _thin(mask):
    """Zhang-Suen 세선화(골격). mask: bool."""
    img = mask.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            m = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if m.any():
                img[m] = 0
                changed = True
        if not changed:
            return img.astype(bool)


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _longest_path(pix):
    """골격 화소 집합에서 가장 긴 경로(트리 지름, BFS 두 번)."""
    def bfs(s):
        prev, q, last = {s: None}, deque([s]), s
        while q:
            last = q.popleft()
            r, c = last
            for dr, dc in _NB:
                n = (r + dr, c + dc)
                if n in pix and n not in prev:
                    prev[n] = last
                    q.append(n)
        return last, prev
    a, _ = bfs(next(iter(pix)))
    b, prev = bfs(a)
    path, n = [], b
    while n is not None:
        path.append(n)
        n = prev[n]
    return path


def _strokes_from_skeleton(skel, min_len_px):
    """골격을 획(이어진 화소 열)으로 나눈다: 덩어리마다 가장 긴 줄기를 떼어 내고, 남은 가지에서 되풀이."""
    strokes, work = [], skel.astype(bool).copy()
    while True:
        n, lab = cv2.connectedComponents(work.astype(np.uint8), connectivity=8)
        found = False
        for k in range(1, n):
            rr, cc = np.nonzero(lab == k)
            if len(rr) < min_len_px:
                continue
            path = _longest_path(set(zip(rr.tolist(), cc.tolist())))
            if len(path) < min_len_px:
                continue
            p = np.array(path)
            strokes.append(p)
            found = True
            er = np.zeros(work.shape, np.uint8)
            er[p[:, 0], p[:, 1]] = 1  # 쓴 화소와 그 옆을 지운다(가지가 줄기에 다시 붙지 않게)
            work &= ~cv2.dilate(er, np.ones((5, 5), np.uint8)).astype(bool)
        if not found:
            return strokes


def pixel_to_ground(uv, K, cam_to_world, ground_z=0.0):
    """화소(u 오른쪽, v 아래) → 지면 위 점(x, y). USD 카메라: -Z를 보고 +Y가 화면 위."""
    uv = np.asarray(uv, float)
    d = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], -(uv[:, 1] - K[1, 2]) / K[1, 1], -np.ones(len(uv))], 1)
    R, t = cam_to_world[:3, :3], cam_to_world[:3, 3]
    dw = d @ R.T
    s = (ground_z - t[2]) / dw[:, 2]
    return t[:2] + dw[:, :2] * s[:, None]


def ground_to_pixel(xy, K, cam_to_world, ground_z=0.0):
    xy = np.asarray(xy, float)
    pw = np.column_stack([xy, np.full(len(xy), ground_z)])
    R, t = cam_to_world[:3, :3], cam_to_world[:3, 3]
    pc = (pw - t) @ R  # world → camera
    z = -pc[:, 2]
    return np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], -K[1, 1] * pc[:, 1] / z + K[1, 2]], 1)


def _line_kernel(length, theta, offset):
    """방향 theta, 길이 length(px)인 선분 평균 필터. offset만큼 선분에 수직으로 옮긴다."""
    half = length // 2
    size = 2 * (half + int(np.ceil(abs(offset))) + 2) + 1
    k = np.zeros((size, size), np.float32)
    c = size // 2
    dx, dy = np.cos(theta), np.sin(theta)
    ox, oy = c - dy * offset, c + dx * offset
    S = 16
    p1 = (int(round((ox - dx * half) * S)), int(round((oy - dy * half) * S)))
    p2 = (int(round((ox + dx * half) * S)), int(round((oy + dy * half) * S)))
    cv2.line(k, p1, p2, 1.0, 1, cv2.LINE_AA, 4)
    return k / k.sum()


def valley_response(gray, mm_px, line_mm=22.0, n_dir=12, max_w_mm=34.0):
    """골짜기 응답: 선분을 따라 본 가운데가 양옆 선분보다 얼마나 어두운가(상대 대비, 0~1).
    점(골재)은 선분 평균에서 묽어지고, 그림자 경계는 한쪽만 어두워서 응답이 작다."""
    L = max(int(round(line_mm / mm_px)) | 1, 9)
    scales = [d for d in (3, 7, 13, 21) if d <= max_w_mm / mm_px / 2 + 3]
    resp = np.zeros_like(gray)
    for th in np.linspace(0, np.pi, n_dir, endpoint=False):
        C = cv2.filter2D(gray, -1, _line_kernel(L, th, 0.0), borderType=cv2.BORDER_REFLECT)
        for d in scales:
            A = cv2.filter2D(gray, -1, _line_kernel(L, th, d), borderType=cv2.BORDER_REFLECT)
            B = cv2.filter2D(gray, -1, _line_kernel(L, th, -d), borderType=cv2.BORDER_REFLECT)
            side = np.minimum(A, B)
            np.maximum(resp, (side - C) / (side + 8.0), out=resp)
    return resp


def detect_cracks(rgb, K, cam_to_world, ground_z=0.0, debug=False, strong_t=0.50, weak_t=0.30):
    """카메라 영상 → 균열 획 목록 [{xy: (N,2) 지면 좌표 m, w_mm, len_mm}].

    방법(학습 없는 영상 처리): 방향별 골짜기 응답 → 이력 문턱 → 길쭉한 덩어리만 → 골격 → 획.
    실제 장비라면 학습한 분할 모델을 쓰겠지만, 여기서는 규칙 기반으로 인식 단계의 한계까지 그대로 드러낸다."""
    gray = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8)
    mm_px = _mm_per_px(K, cam_to_world, ground_z, rgb.shape)
    z = valley_response(gray, mm_px)
    strong, weak = z > strong_t, z > weak_t
    n, lab, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    has_strong = np.bincount(lab[strong], minlength=n) > 0
    min_span = 50.0 / mm_px
    for i in range(1, n):
        span = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        keep[i] = has_strong[i] and span >= min_span and stats[i, cv2.CC_STAT_AREA] >= 0.5 * span
    mask = keep[lab]
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    skel = _thin(mask)
    out = []
    min_px = int(30.0 / mm_px)
    for s in _strokes_from_skeleton(skel, min_px):
        uv = s[:, ::-1].astype(float)  # (행, 열) → (u, v)
        ws = _profile_width(gray, uv, mm_px)
        # 한 줄기 안에서도 폭이 바뀌면(보통 균열에 넓은 균열이 붙은 경우) 등급이 바뀌는 곳에서 끊는다
        lab = [classify_crack(w, 1e9) for w in ws]
        for a, b, _ in _merge_short_runs(lab, int(80.0 / mm_px)):
            if b - a < min_px:
                continue
            xy = pixel_to_ground(uv[a:b], K, cam_to_world, ground_z)
            xy = np.column_stack([gaussian_filter1d(xy[:, 0], 3, mode="nearest"), gaussian_filter1d(xy[:, 1], 3, mode="nearest")])
            xy = resample(xy, 0.005)
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() * 1000
            out.append({"xy": xy, "w_mm": float(np.median(ws[a:b])), "len_mm": float(seg)})
    if debug:
        return out, {"z": z, "mask": mask, "skel": skel, "mm_px": mm_px}
    return out


def _merge_short_runs(lab, min_run):
    """점마다의 등급을 구간으로 묶고, min_run보다 짧은 구간은 더 긴 이웃에 합친다(문턱 근처에서 잘게 끊기지 않게)."""
    runs = []
    for i, l in enumerate(lab):
        if runs and runs[-1][2] == l:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, l])
    while len(runs) > 1:
        k = min(range(len(runs)), key=lambda j: runs[j][1] - runs[j][0])
        if runs[k][1] - runs[k][0] >= min_run:
            break
        j = max((j for j in (k - 1, k + 1) if 0 <= j < len(runs)), key=lambda j: runs[j][1] - runs[j][0])
        runs[j][0], runs[j][1] = min(runs[j][0], runs[k][0]), max(runs[j][1], runs[k][1])
        del runs[k]
        merged = [runs[0]]
        for r in runs[1:]:
            if r[2] == merged[-1][2]:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        runs = merged
    return runs


BLUR_MM = 2.6  # 영상 흐림 폭. 평가에 쓰지 않는 합성 영상(시드 500~529)에서 고른 값(2.0~3.2에서 결과 차이 거의 없음): 관측² = 실제² + 흐림²


def _profile_width(gray, uv, mm_px, reach_mm=45.0):
    """균열에 수직인 밝기 단면에서 폭을 잰다(반값 폭: 양옆 밝기와 바닥의 중간보다 어두운 구간).
    골격 점마다의 폭(흐림 보정, 구간 중앙값으로 고름)을 돌려준다."""
    n = len(uv)
    if n < 7:
        return np.zeros(n)
    sm = np.column_stack([gaussian_filter1d(uv[:, 0], 3, mode="nearest"), gaussian_filter1d(uv[:, 1], 3, mode="nearest")])
    t = np.gradient(sm, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    R = int(reach_mm / mm_px)
    offs = np.arange(-R, R + 1, dtype=np.float32)
    idx, widths = [], []
    for i in range(3, n - 3, 4):
        pts = sm[i] + offs[:, None] * nrm[i]
        prof = cv2.remap(gray, pts[:, 0:1].astype(np.float32), pts[:, 1:2].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)[:, 0]
        edge = max(4, R // 5)
        bright = np.median(np.r_[prof[:edge], prof[-edge:]])
        c = R + int(np.argmin(prof[R - 6:R + 7])) - 6  # 골격 근처의 가장 어두운 곳
        half = 0.5 * (bright + prof[c])
        if bright - prof[c] < 8:
            continue
        lo = c
        while lo > 0 and prof[lo - 1] < half:
            lo -= 1
        hi = c
        while hi < len(prof) - 1 and prof[hi + 1] < half:
            hi += 1
        idx.append(i)
        widths.append((hi - lo + 1) * mm_px)
    if not widths:
        return np.zeros(n)
    w = np.sqrt(np.maximum(np.asarray(widths) ** 2 - BLUR_MM ** 2, 0.25))
    from scipy.ndimage import median_filter
    w = median_filter(w, size=min(9, len(w)), mode="nearest")  # 약 30 mm 구간 중앙값: 한두 점 튀는 값에 끊기지 않게
    return np.interp(np.arange(n), idx, w)


def _mm_per_px(K, cam_to_world, ground_z, shape):
    h, w = shape[:2]
    a = pixel_to_ground(np.array([[w / 2, h / 2], [w / 2 + 100, h / 2]]), K, cam_to_world, ground_z)
    return np.linalg.norm(a[1] - a[0]) * 1000 / 100


def resample(xy, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if d[-1] < step:
        return xy[[0, -1]]
    s = np.arange(0, d[-1], step)
    return np.column_stack([np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])])


# ---------------- 경로 ----------------
def plan(strokes, start_xy):
    """실링할 획을 가까운 순서로 잇는다(획 방향도 고른다). 반환: [(xy, 원래 번호)]"""
    todo = list(range(len(strokes)))
    pos, order = np.asarray(start_xy, float), []
    while todo:
        best = min(((np.linalg.norm(strokes[i][e] - pos), i, e) for i in todo for e in (0, -1)))
        _, i, e = best
        xy = strokes[i] if e == 0 else strokes[i][::-1]
        order.append((xy, i))
        pos = xy[-1]
        todo.remove(i)
    return order


# ---------------- 평가 ----------------
def evaluate(gt, executed, band_w_mm, human_paths=None, distractors=None):
    """gt: 실제 균열(패치 좌표). executed: 노즐 끝이 실제로 지난 경로들(같은 좌표, 실링 중인 구간만).

    정답 등급도 인식과 같은 규칙으로 구간별로 매긴다(실제 폭으로, 80 mm보다 짧은 구간은 이웃에 합침).
    - 덮임: 실링 대상 구간의 점 가운데 균열 폭 전체가 실링 띠 안에 들어온 비율
    - 중심 오차: 실링 대상 구간 중심선에서 노즐 경로까지 거리
    - 사람 보수 구간을 로봇이 덮은 길이, 두고 볼 구간을 덮은 길이
    - 헛실링: 어느 균열에서도 30 mm 넘게 떨어진 곳을 실링한 길이"""
    half = band_w_mm / 2000.0
    step_mm = 2.0
    res = {"gt": [], "false_seal_mm": 0.0, "sealed_len_mm": 0.0}
    ex = np.vstack(executed) if executed else np.zeros((0, 2))
    tree = cKDTree(ex) if len(ex) else None
    htree = cKDTree(np.vstack(human_paths)) if human_paths else None
    for c in gt:
        p = resample_w(c, step_mm / 1000)
        length = np.linalg.norm(np.diff(c["pts"], axis=0), axis=1).sum() * 1000
        cls = classify_crack(float(np.median(c["w"])), length)
        if cls == "skip" and classify_crack(float(np.median(c["w"])), 1e9) != "skip":
            lab = np.array(["skip"] * len(p))  # 짧아서 두고 보는 균열
        else:
            lab = np.empty(len(p), dtype=object)
            for a, b, l in _merge_short_runs([classify_crack(w, 1e9) for w in p[:, 2]], int(80 / step_mm)):
                lab[a:b] = l
        for dz in distractors or []:  # 이미 실링한 띠 아래 균열은 처리된 것, 맨홀 둘레는 작업 금지 구역으로 보고 대상에서 뺀다
            if dz["kind"] == "sealed":
                lab[cKDTree(dz["pts"]).query(p[:, :2])[0] <= 0.022] = "done"
            elif dz["kind"] == "manhole":
                lab[np.hypot(p[:, 0] - dz["c"][0], p[:, 1] - dz["c"][1]) <= dz["r"] + 0.06] = "done"
        d = tree.query(p[:, :2])[0] if tree is not None else np.full(len(p), np.inf)
        covered = d + p[:, 2] / 2000.0 <= half
        touched = d <= half
        s, h, k = lab == "seal", lab == "human", lab == "skip"
        dh = htree.query(p[:, :2])[0] if htree is not None else np.full(len(p), np.inf)
        to_human = s & ~covered & (dh <= 0.02)  # 실링 대상인데 인식이 "사람 보수"로 넘긴 구간(안전한 쪽 오판)
        res["gt"].append({"class": cls, "len_mm": float(length), "w_mm": float(np.median(c["w"])),
                          "covered": float(covered[s].mean()) if s.any() else float("nan"),
                          "seal_mm": float(s.sum() * step_mm), "seal_cov_mm": float((covered & s).sum() * step_mm),
                          "seal_to_human_mm": float(to_human.sum() * step_mm),
                          "human_mm": float(h.sum() * step_mm), "human_sealed_mm": float((touched & h).sum() * step_mm),
                          "skip_mm": float(k.sum() * step_mm), "skip_sealed_mm": float((touched & k).sum() * step_mm),
                          "err_mm": (d[s] * 1000).tolist()})
    res["false_by_kind_mm"] = {}
    if len(ex):
        gtree = cKDTree(np.vstack([c["pts"] for c in gt])) if gt else None
        for e in executed:  # 획마다(획 사이 이동은 실링이 아니다)
            if len(e) < 2:
                continue
            mid = 0.5 * (e[1:] + e[:-1])
            seg = np.linalg.norm(np.diff(e, axis=0), axis=1)
            dg = gtree.query(mid)[0] if gtree is not None else np.full(len(mid), np.inf)
            far = dg > 0.03
            res["false_seal_mm"] += float(seg[far].sum() * 1000)
            res["sealed_len_mm"] += float(seg.sum() * 1000)
            for dz in distractors or []:  # 균열에서 먼 실링이 어느 방해물 위였나
                if dz["kind"] == "sealed":
                    hit = cKDTree(dz["pts"]).query(mid)[0] <= 0.03
                elif dz["kind"] == "manhole":
                    hit = np.hypot(mid[:, 0] - dz["c"][0], mid[:, 1] - dz["c"][1]) <= dz["r"] + 0.05
                else:
                    hit = np.abs(mid[:, 1] - dz["y"]) <= dz["w"] / 2 + 0.02
                v = float(seg[far & hit].sum() * 1000)
                res["false_by_kind_mm"][dz["kind"]] = res["false_by_kind_mm"].get(dz["kind"], 0.0) + v
    return res


def resample_w(c, step=0.002):
    xy = c["pts"]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = np.arange(0, d[-1], step)
    return np.column_stack([np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1]), np.interp(s, d, c["w"])])


# ---------------- 실링 띠 메시 ----------------
def ribbon(xy, width_m, z0, crown_m=0.0018):
    """경로를 따라 놓인 실링재 띠(가운데가 볼록한 단면). 반환: 점 (N*5,3), 면 인덱스, 면 꼭짓점 수."""
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        return None
    d = np.gradient(xy, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    offs = np.array([-1.0, -0.55, 0.0, 0.55, 1.0]) * width_m / 2
    hz = np.array([0.15, 0.8, 1.0, 0.8, 0.15]) * crown_m
    pts = np.concatenate([np.column_stack([xy + n * o, np.full(len(xy), z0 + h)]) for o, h in zip(offs, hz)], 0)
    N = len(xy)
    faces, counts = [], []
    for j in range(4):
        for i in range(N - 1):
            a, b = j * N + i, (j + 1) * N + i
            faces += [a, a + 1, b + 1, b]
            counts.append(4)
    return pts, faces, counts
