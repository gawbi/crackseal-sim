"""카메라와 로봇 팔 사이 위치 맞춤(보정)이 어긋나면 노즐이 균열을 얼마나 덮는가.

crack_sim.py 무작위 40회 결과(out/trials.json)의 점별 노즐 오차(err_mm, 균열 중심선에서 노즐 경로까지)에
일정한 보정 오차 c를 가장 나쁜 방향(같은 쪽)으로 더해, 균열 폭 전체가 노즐 경로 ±20 mm 안에 드는 길이 비율을 다시 센다.
경로가 없는 구간(역기구학 실패 등)은 빼고 세므로 c=0 값은 trials_summary.json의 덮은 비율과 조금 다르다. 비교는 c=0 대비로 본다.
실행: python3 sim/calib_offset.py → out/calib_offset.json
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
trials = json.loads((OUT / "trials.json").read_text())
HALF_BAND = 20.0  # 노즐 경로 ±20 mm 기준(trials_summary.json의 coverage와 같음)

rows = []
for c in [0, 5, 8, 10, 12, 15, 20]:
    tot = cov = 0.0
    for r in trials:
        for g in r["eval"]["gt"]:
            if g["class"] != "seal" or not g["err_mm"]:
                continue
            length = g["seal_mm"] or g["len_mm"]
            ok = sum(1 for e in g["err_mm"] if e + c + g["w_mm"] / 2 <= HALF_BAND)
            tot += length
            cov += length * ok / len(g["err_mm"])
    rows.append({"offset_mm": c, "coverage": cov / tot})
    print(f"보정 오차 {c:2d} mm → 덮은 비율 {cov / tot * 100:.1f}%")
(OUT / "calib_offset.json").write_text(json.dumps(
    {"band_mm": HALF_BAND, "trials": len(trials), "worst_direction": True, "rows": rows}, ensure_ascii=False, indent=1))
print("wrote", OUT / "calib_offset.json")
