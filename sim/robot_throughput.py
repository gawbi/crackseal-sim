"""로봇이 차로를 가로지르는 균열을 시간당 몇 m 메우나(가정값을 밝힌 계산).

정차 횟수는 가상 실험에서 나온 값을 쓴다: out/reach_lane.json(차로 3.5 m 가로 균열은 트럭을 좌우 0.6 m씩 옮겨 두 번 정차하면 전부 닿음).
나머지 시간은 가정값이며 실제 도로 시험에서 재야 한다.
실행: python sim/robot_throughput.py → out/robot_throughput.json
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
lane = json.loads((OUT / "reach_lane.json").read_text())
full = next(r for r in lane["rows"] if r["lane_width_covered"] >= 0.999)
STOPS = len(full["shifts_m"])                 # 가상 실험: 가로 균열 하나에 정차 2번
CRACK_M = lane["lane_width_m"]                # 차로 폭 3.5 m를 가로지르는 균열
A = {                                         # 가정값
    "spacing_m": 12.5,                        # 가로 균열 사이 평균 간격(5~20 m의 가운데)
    "drive_mps": 5 / 3.6,                     # 균열 사이 이동 시속 5 km
    "settle_s": 5.0,                          # 멈춰 자리 잡기
    "detect_s": 3.0,                          # 정차마다 하향 카메라 재확인
    "approach_s": 4.0,                        # 정차마다 노즐 내리고 올리기
    "shift_s": 8.0,                           # 같은 균열에서 옆으로 옮겨 다시 서기
    "clean_mps": 0.15,                        # 압축공기·열풍 청소 노즐 속도
}
rows = []
for v in (0.05, 0.10, 0.15):                  # 실링 노즐 속도(m/s)
    per_stop_len = CRACK_M / STOPS
    stop_s = A["detect_s"] + A["approach_s"] + per_stop_len / A["clean_mps"] + per_stop_len / v
    crack_s = A["spacing_m"] / A["drive_mps"] + A["settle_s"] + STOPS * stop_s + (STOPS - 1) * A["shift_s"]
    rows.append({"seal_mps": v, "sec_per_crack": crack_s, "crack_m_per_hour": CRACK_M / crack_s * 3600,
                 "lane_m_per_hour": A["spacing_m"] / crack_s * 3600})
    print(f"노즐 {v * 100:.0f} cm/s: 균열 하나 {crack_s:.0f}초, 시간당 균열 {rows[-1]['crack_m_per_hour']:.0f} m, 차로 {rows[-1]['lane_m_per_hour']:.0f} m")
(OUT / "robot_throughput.json").write_text(json.dumps({"stops_per_crack": STOPS, "crack_m": CRACK_M, "assumptions": A, "rows": rows},
                                                      ensure_ascii=False, indent=1))
print("wrote", OUT / "robot_throughput.json")
