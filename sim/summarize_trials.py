"""trials.json → 요약 수치(out/trials_summary.json)와 표 출력.

등급은 구간별(실제 폭 기준)로 매긴 정답과 비교한다(crackseal_core.evaluate)."""
import json
import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out" / "trials.json"
rows = json.loads(src.read_text())

tot = {k: 0.0 for k in ("seal_mm", "seal_cov_mm", "seal_to_human_mm", "human_mm", "human_sealed_mm", "skip_mm", "skip_sealed_mm")}
errs, seal_len, seal_time, false_mm, ik_fail, ik_total, per_crack = [], [], [], 0.0, 0, 0, []
for r in rows:
    for g in r["eval"]["gt"]:
        for k in tot:
            tot[k] += g[k]
        errs += [e for e in g["err_mm"] if np.isfinite(e)]
        if g["seal_mm"] >= 50:
            per_crack.append((r["seed"], r["sun"]["overcast"], g["seal_cov_mm"] / g["seal_mm"], g["w_mm"]))
    false_mm += r["eval"]["false_seal_mm"]
    ik_fail += r["ik_fail"]
    ik_total += r["ik_total"]
    if r["seal_path_m"] > 0:
        seal_len.append(r["seal_path_m"])
        seal_time.append(r["seal_time_s"])

errs = np.array(errs)
cov = np.array([c[2] for c in per_crack])
oc = np.array([c[1] for c in per_crack])
summary = {
    "trials": len(rows),
    "overcast_trials": int(sum(r["sun"]["overcast"] for r in rows)),
    "seal_target_m": tot["seal_mm"] / 1000,
    "coverage": tot["seal_cov_mm"] / tot["seal_mm"],
    "handed_to_human_ratio": tot["seal_to_human_mm"] / tot["seal_mm"],
    "missed_ratio": 1 - (tot["seal_cov_mm"] + tot["seal_to_human_mm"]) / tot["seal_mm"],
    "cracks_with_seal_part": len(per_crack),
    "fully_covered_ratio(>=95%)": float((cov >= 0.95).mean()),
    "coverage_sunny": float(cov[~oc].mean()), "coverage_overcast": float(cov[oc].mean()) if oc.any() else None,
    "center_err_median_mm": float(np.median(errs)),
    "center_err_p95_mm": float(np.percentile(errs, 95)),
    "false_seal_total_mm": false_mm,
    "ik_fail": ik_fail, "ik_points": ik_total,
    "human_target_m": tot["human_mm"] / 1000,
    "human_sealed_by_robot_ratio": tot["human_sealed_mm"] / tot["human_mm"] if tot["human_mm"] else None,
    "skip_target_m": tot["skip_mm"] / 1000,
    "skip_sealed_ratio": tot["skip_sealed_mm"] / tot["skip_mm"] if tot["skip_mm"] else None,
    "seal_path_per_stop_m_mean": float(np.mean(seal_len)),
    "seal_time_per_stop_s_mean": float(np.mean(seal_time)),
    "false_by_kind_mm": {k: sum(r["eval"].get("false_by_kind_mm", {}).get(k, 0.0) for r in rows) for k in ("sealed", "manhole", "lane")},
    "distractor_counts": {k: sum(k in r.get("distractors", []) for r in rows) for k in ("sealed", "manhole", "lane")},
    "manhole_arcs_flagged": sum(r.get("flagged_manhole", 0) for r in rows),
    "partial(<95%)": [(s, o, round(c, 3), round(w, 1)) for s, o, c, w in per_crack if c < 0.95],
}
(src.parent / src.name.replace(".json", "_summary.json").replace("trials_summary_summary", "trials_summary")).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
for k, v in summary.items():
    print(f"{k}: {v}")
