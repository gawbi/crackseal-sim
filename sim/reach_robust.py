"""트럭이 정확히 서지 못해도 로봇 팔이 차로를 가로지르는 균열에 닿는가.

crack_sim.py --mode reach 가 만든 노면 격자(out/reach.json: 5 cm 칸마다 노즐이 닿는 자세가 있는지)를 써서,
계획한 두 번 정차(좌우 0.6 m씩)마다 앞뒤·좌우 위치 오차와 방향 오차를 무작위로 주고
차로 폭(3.5 m) 위 균열 점 가운데 팔이 닿는 비율을 센다. 하향 카메라가 균열을 다시 찾으므로
팔은 실제 균열 위치를 따라간다고 본다. 방향 오차는 비스듬한 균열과도 같은 효과다. Isaac Sim 없이 돈다.
실행: python sim/reach_robust.py → out/reach_robust.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
r = json.loads((OUT / "reach.json").read_text())
g, xs, ys = np.array(r["grid"], bool), np.array(r["xs"]), np.array(r["ys"])
lane = json.loads((OUT / "reach_lane.json").read_text())
best = next(row for row in lane["rows"] if row["shifts_m"] == [-0.6, 0.6])
BX, SHIFTS = best["at_x_m"], best["shifts_m"]
LANE_Y, HALF, STEP = -1.75, 1.75, 0.05
yl = np.arange(LANE_Y - HALF, LANE_Y + HALF + 1e-9, 0.01)  # 차로 폭 위 균열 점(1 cm 간격)


def reachable(px, py):
    i = np.rint((px - xs[0]) / STEP).astype(int)
    j = np.rint((py - ys[0]) / STEP).astype(int)
    ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(ys))
    out = np.zeros(px.shape, bool)
    out[ok] = g[i[ok], j[ok]]
    return out


def coverage(errs):
    """errs: 정차마다 (앞뒤 m, 좌우 m, 방향 rad). 균열은 세계 좌표 x=BX 위의 직선."""
    cov = np.zeros(len(yl), bool)
    for s, (ex, ey, th) in zip(SHIFTS, errs):
        # 계획한 트럭 좌표에서 균열 점 (BX, y - s), 실제 트럭은 (ex, ey)만큼 밀리고 th만큼 돎
        dx, dy = BX - ex, (yl - s) - ey
        c, sn = np.cos(th), np.sin(th)
        cov |= reachable(c * dx + sn * dy, -sn * dx + c * dy)
    return cov.mean()


rng = np.random.default_rng(7)
rows = []
for pos, deg in [(0.0, 0.0), (0.05, 1.0), (0.10, 2.0), (0.15, 3.0)]:
    vals = []
    for _ in range(4000):
        e = [(rng.uniform(-pos, pos), rng.uniform(-pos, pos), np.radians(rng.uniform(-deg, deg))) for _ in SHIFTS]
        vals.append(coverage(e))
    vals = np.array(vals)
    # 가장 나쁜 모서리: 두 정차 모두 같은 쪽으로 최대 오차
    worst = min(coverage([(sx * pos, sy * pos, np.radians(st * deg))] * 2)
                for sx in (-1, 1) for sy in (-1, 1) for st in (-1, 1))
    row = {"pos_err_m": pos, "heading_err_deg": deg, "mean": float(vals.mean()),
           "p05": float(np.percentile(vals, 5)), "full_share": float((vals >= 0.995).mean()), "worst_corner": float(worst)}
    rows.append(row)
    print(f"±{pos*100:.0f} cm ±{deg:.0f}°  평균 {row['mean']*100:.1f}%  하위5% {row['p05']*100:.1f}%  "
          f"전부 닿음 {row['full_share']*100:.0f}%  최악 모서리 {worst*100:.1f}%")
(OUT / "reach_robust.json").write_text(json.dumps(
    {"crack_x_m": BX, "shifts_m": SHIFTS, "trials": 4000, "rows": rows}, ensure_ascii=False, indent=1))
print("wrote", OUT / "reach_robust.json")
