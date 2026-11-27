"""1단계 '눈' 번짐 실험: 주행 중 셔터가 열려 있는 동안 차가 움직인 만큼 영상이 번지면 균열을 얼마나 찾고, 폭을 얼마나 맞히나.

crack_sim.py --mode survey --save_frames --out out_exp 가 저장한 장면(out_exp/frames/*.npz)에
노출 시간별로 진행 방향 번짐(직선 커널)을 입혀 같은 인식을 다시 돌린다. Isaac Sim 없이 돈다.

실행: python sim/survey_blur.py out_exp
결과: out_exp/blur_summary.json
한계: 번짐은 렌더링한 정지 영상에 계산으로 입힌 것(센서 잡음, 차량 진동, 롤링 셔터 없음).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crackseal_core as cc  # noqa: E402
from survey_map import evaluate, resample  # noqa: E402

D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out_exp"
if not D.is_absolute():
    D = HERE / D
base = json.loads((D / "survey.json").read_text())
LANE_Y, SPEED = base["lane_y"], base["speed_kmh"] / 3.6  # m/s
frames = sorted((D / "frames").glob("f*.npz"))
EXPOSURES = [0.0, 1 / 8000, 1 / 4000, 1 / 2000, 1 / 1000, 1 / 500]


def motion_kernel(vec_px):
    L = float(np.hypot(*vec_px))
    if L < 1.0:
        return None
    n = int(np.ceil(L)) | 1
    k = np.zeros((n + 2, n + 2), np.float32)
    c = (n + 1) / 2
    d = np.asarray(vec_px) / L
    for t in np.linspace(-L / 2, L / 2, max(2, int(L * 4))):
        x, y = c + d[0] * t, c + d[1] * t
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= y0 + dy < k.shape[0] and 0 <= x0 + dx < k.shape[1]:
                k[y0 + dy, x0 + dx] += w
    return k / k.sum()


def run(exposure):
    strokes, pots, blur_px = [], [], 0.0
    for fi, f in enumerate(frames):
        z = np.load(f)
        img, K, T = z["img"], z["K"], z["T"]
        if exposure > 0:
            h, w = img.shape[:2]
            g0 = cc.pixel_to_ground(np.array([[w / 2, h / 2]]), K, T, 0.0006)[0]
            uv = cc.ground_to_pixel(np.array([g0, g0 + [SPEED * exposure, 0.0]]), K, T, 0.0006)
            vec = uv[1] - uv[0]
            blur_px = float(np.hypot(*vec))
            k = motion_kernel(vec)
            if k is not None:
                img = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)
        det = cc.detect_cracks(img, K, T, ground_z=0.0006)
        for d in det:
            d["cls"] = cc.classify_crack(d["w_mm"], d["len_mm"])
        det, _ = cc.apply_keepout(det)
        det = [d for d in det if np.median(np.abs(d["xy"][:, 1] - LANE_Y)) <= 1.55]
        for d in det:
            strokes.append({"frame": fi, "xy": d["xy"].tolist(), "w_mm": d["w_mm"], "len_mm": d["len_mm"], "cls": d["cls"]})
        for pt in cc.detect_potholes(img, K, T, ground_z=0.0006):
            if abs(pt["c"][1] - LANE_Y) <= 1.55:
                pots.append({"frame": fi, "c": list(pt["c"]), "d_mm": pt["d_mm"]})
    js = {**base, "strokes": strokes, "potholes": pots}
    summary, items, _ = evaluate(js)
    # 폭 오차: 찾은 정답 균열마다, 30 mm 안에 든 인식 획들의 폭(길이 가중 중앙값)과 정답 폭(중앙값)을 비교
    werr, wrong_side = [], 0
    for g in [g for g in js["gt"] if g["kind"] == "crack" and g["cls"] != "skip"]:
        p = resample(g["pts"])
        tree = cKDTree(p)
        ws = [s["w_mm"] for s in strokes if np.median(tree.query(np.asarray(s["xy"]))[0]) <= 0.03]
        if ws:
            wd = float(np.median(ws))
            werr.append(abs(wd - g["w_med"]))
            wrong_side += int((wd < 3.0) != (g["w_med"] < 3.0))
    mm_px = cc._mm_per_px(K, T, 0.0006, img.shape)
    return {"exposure_s": exposure, "shutter": ("정지" if exposure == 0 else f"1/{round(1 / exposure)}"),
            "blur_mm": SPEED * exposure * 1000, "blur_px": blur_px, "mm_per_px": mm_px,
            "cracks_found": summary["cracks_found"], "cracks_target": summary["cracks_target"],
            "crack_length_found_ratio": summary["crack_length_found_ratio"],
            "class_match": summary["class_match"], "potholes_found": summary["potholes_found"],
            "potholes": summary["potholes"], "false_items": summary["false_items"],
            "width_err_median_mm": float(np.median(werr)) if werr else None,
            "width_3mm_wrong_side": wrong_side, "width_compared": len(werr)}


rows = []
for e in EXPOSURES:
    r = run(e)
    rows.append(r)
    print(f"{r['shutter']:>7}  번짐 {r['blur_mm']:5.1f} mm ({r['blur_px']:4.1f} px)  균열 {r['cracks_found']}/{r['cracks_target']} "
          f"길이 {r['crack_length_found_ratio']:.2f}  등급 일치 {r['class_match']}  포트홀 {r['potholes_found']}/{r['potholes']} "
          f"헛검출 {r['false_items']}  폭 오차 {r['width_err_median_mm']}  3mm 경계 반대 {r['width_3mm_wrong_side']}/{r['width_compared']}",
          flush=True)
(D / "blur_summary.json").write_text(json.dumps({"speed_kmh": base["speed_kmh"], "frames": len(frames), "rows": rows},
                                                ensure_ascii=False, indent=1))
print("wrote", D / "blur_summary.json")
