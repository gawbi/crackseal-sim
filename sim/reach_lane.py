"""차로를 가로지르는 균열(차로 폭 3.5 m)에 로봇 팔이 얼마나 닿는가.

crack_sim.py --mode reach 가 만든 노면 격자(out/reach.json: 5 cm 칸마다 노즐이 닿는 자세가 있는지)를 써서,
트럭을 차로 안에서 옆으로 옮겨 여러 번 정차할 때 차로 폭 가운데 닿는 비율을 계산한다. Isaac Sim 없이 돈다.
실행: python sim/reach_lane.py → out/reach_lane.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
r = json.loads((OUT / "reach.json").read_text())
g, xs, ys = np.array(r["grid"], bool), np.array(r["xs"]), np.array(r["ys"])
LANE_Y, HALF = -1.75, 1.75
lane = (ys >= LANE_Y - HALF - 1e-9) & (ys <= LANE_Y + HALF + 1e-9)
yl = ys[lane]


def coverage(shifts):
    best, bx = 0.0, None
    for i, x in enumerate(xs):
        cov = np.zeros(len(yl), bool)
        for s in shifts:
            for ry in ys[g[i]] + s:
                cov |= np.abs(yl - ry) <= 0.025 + 1e-9
        if cov.mean() > best:
            best, bx = float(cov.mean()), float(x)
    return best, bx


rows = []
for name, sh in [("정차 1번", [0.0]), ("좌우 0.4 m씩 2번", [-0.4, 0.4]), ("좌우 0.6 m씩 2번", [-0.6, 0.6])]:
    f, x = coverage(sh)
    rows.append({"case": name, "shifts_m": sh, "lane_width_covered": f, "at_x_m": x})
    print(name, f"{f * 100:.0f}%", "x", x)
(OUT / "reach_lane.json").write_text(json.dumps({"lane_width_m": 2 * HALF, "rows": rows}, ensure_ascii=False, indent=1))
print("wrote", OUT / "reach_lane.json")
