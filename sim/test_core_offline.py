"""Isaac 없이 인식 파이프라인 점검: 텍스처를 위에서 본 가짜 카메라로 다시 샘플링해 인식, 평가."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import crackseal_core as cc  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp")
OUT.mkdir(parents=True, exist_ok=True)
PATCH = (2.0, 2.0)        # 패치 크기(x, y) m. 카메라 시야(0.9 x 1.6 m)보다 크게
MM = 0.8                  # 텍스처 해상도 mm/px
REGION = (-0.28, 0.28, -0.58, 0.58)
W, H = 1920, 1080
CAM_Z = 2.2
FOCAL, HAP = 28.8, 20.955
K = np.array([[FOCAL / HAP * W, 0, W / 2], [0, FOCAL / (HAP * H / W) * H, H / 2], [0, 0, 1]])
# 카메라: 화면 오른쪽 = 패치 +y, 화면 위 = 패치 +x (z축 90도 회전), 아래를 본다
Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
T = np.eye(4)
T[:3, :3] = Rz
T[:3, 3] = [0, 0, CAM_Z]

rows = []
for seed in range(int(sys.argv[2]) if len(sys.argv) > 2 else 10):
    rng = np.random.default_rng(seed)
    hp, wp = int(PATCH[1] * 1000 / MM), int(PATCH[0] * 1000 / MM)
    g = cc.asphalt(hp, wp, MM, rng, stains=rng.integers(0, 2))
    gt = cc.gen_cracks(rng, REGION)
    g = cc.paint_cracks(g, gt, (-PATCH[0] / 2, PATCH[1] / 2), MM, rng)
    tex = cc.to_rgb(g)
    # 가짜 카메라: 화소마다 지면 점을 구해 텍스처에서 읽는다(조명 변화로 밝기 0.6~1.1배)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    xy = cc.pixel_to_ground(np.column_stack([uu.ravel(), vv.ravel()]), K, T)
    col = ((xy[:, 0] + PATCH[0] / 2) / (MM / 1000)).reshape(H, W).astype(np.float32)
    row = ((PATCH[1] / 2 - xy[:, 1]) / (MM / 1000)).reshape(H, W).astype(np.float32)
    img = cv2.remap(tex, col, row, cv2.INTER_LINEAR)
    shade = np.ones((H, W), np.float32) * rng.uniform(0.6, 1.1)
    if seed % 2:  # 절반은 화면 일부에 그림자
        shade[:, : W // 2] *= 0.45
        shade = cv2.GaussianBlur(shade, (0, 0), 6)
    img = np.clip(img * shade[..., None] + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
    det = cc.detect_cracks(img, K, T)
    seal = [d["xy"] for d in det if cc.classify_crack(d["w_mm"], d["len_mm"]) == "seal"]
    ev = cc.evaluate(gt, seal, band_w_mm=40)
    cov = [g_["covered"] for g_ in ev["gt"] if g_["class"] == "seal"]
    print(f"seed {seed}: gt {[(round(g_['w_mm'], 1), g_['class']) for g_ in ev['gt']]} "
          f"det {[(round(d['w_mm'], 1), round(d['len_mm'])) for d in det]} "
          f"cover {np.round(cov, 3).tolist()} false {ev['false_seal_mm']:.0f}mm")
    if seed < 3:
        vis = img.copy()
        for d in det:
            uv = cc.ground_to_pixel(d["xy"], K, T).astype(np.int32)
            c = {"seal": (0, 200, 255), "skip": (180, 180, 180), "human": (255, 60, 60)}[cc.classify_crack(d["w_mm"], d["len_mm"])]
            cv2.polylines(vis, [uv], False, c, 3, cv2.LINE_AA)
        for g_ in gt:
            uv = cc.ground_to_pixel(g_["pts"], K, T).astype(np.int32)
            cv2.polylines(vis, [uv], False, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"offline_{seed}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
