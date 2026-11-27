"""앞유리 카메라 시점(crack_sim.py --mode fwdcam)에서 정답 균열이 화면에 몇 화소 굵기의 선으로 찍히는지 잰다.

균열 선에 수직인 밝기 단면을 따라 어두운 골의 반치폭(FWHM, 화소)과 대비(밝기 차)를 구한다.
실행: python sim/fwdcam_measure.py out_exp   → out_exp/fwdcam_lines.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out_exp"
if not D.is_absolute():
    D = HERE / D
r = json.loads((D / "fwdcam.json").read_text())
rows = []
for sh in r["shots"]:
    g = np.asarray(Image.open(D / f"fwd_p{sh['patch']}_raw.png").convert("L"), float)
    for uv, w in zip(sh["cracks_uv"], sh["cracks_w_med_mm"]):
        uv = np.array(uv)
        d = np.gradient(uv, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        n = np.stack([-d[:, 1], d[:, 0]], 1)
        offs = np.arange(-8, 8.01, 0.25)
        fw, con, tot = [], [], 0
        for p, nn in zip(uv[::3], n[::3]):
            tot += 1
            prof = map_coordinates(g, [p[1] + offs * nn[1], p[0] + offs * nn[0]], order=1)
            bg = np.median(np.r_[prof[:8], prof[-8:]])
            depth = bg - prof.min()
            if depth < 4:  # 배경과 구분되지 않음
                continue
            fw.append(float((prof < bg - depth / 2).sum() * 0.25))
            con.append(float(depth))
        rows.append({"patch": sh["patch"], "dist_m": sh["dist_m"], "true_w_mm": w,
                     "visible_ratio": len(fw) / max(tot, 1),
                     "line_fwhm_px": float(np.median(fw)) if fw else None,
                     "contrast": float(np.median(con)) if con else None})
        print(rows[-1])
(D / "fwdcam_lines.json").write_text(json.dumps({"rows": rows, "gsd": r["gsd"]}, ensure_ascii=False, indent=1))
print("wrote", D / "fwdcam_lines.json")
