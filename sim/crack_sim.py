"""균열 실링 로봇 시뮬레이션(Isaac Sim 5.1).

작업 트럭 뒤에 단 UR10e가 하향 카메라 영상에서 균열을 찾아(crackseal_core.detect_cracks),
등급을 매기고(classify_crack), 노즐 끝으로 균열을 따라가며 실링한다.

실행(Isaac Sim 5.1에 딸린 python):
  OMNI_KIT_ACCEPT_EULA=YES python sim/crack_sim.py --mode preview
  --mode trials --trials 40   합성 균열 N개, 조명 무작위: 인식, 덮임, 오차, 도달 가능 비율 → out/trials.json
  --mode stills --seed 7      정지 사진(전경, 근접, 카메라 화면, 실링 후)
  --mode video  --seed 7      전경 영상 mp4

한계: 팔은 운동학 재생(실제 진동, 차량 흔들림, 실링재 흐름 없음),
균열은 합성 텍스처, 인식은 학습 없는 규칙 기반 영상 처리.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["preview", "trials", "stills", "video", "survey", "reach", "fwdcam"], default="preview")
ap.add_argument("--save_frames", action="store_true", help="survey: 매 장면 원본 영상과 카메라 자세를 out/frames에 저장(번짐 실험용)")
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--distractors", action="store_true", help="trials: 이미 실링한 띠, 맨홀, 차선을 섞는다(시드 3000번대)")
ap.add_argument("--seed", type=int, default=7, help="stills, video에 쓸 균열")
ap.add_argument("--cam", default="CamHero", help="video 카메라(CamHero, CamClose, CamSide)")
ap.add_argument("--out", default=str(HERE / "out"))
ap.add_argument("--sun", type=float, nargs=3, default=None, metavar=("ELEV", "AZIM", "INTENSITY"), help="preview 조명(세기 0 = 흐림)")
ap.add_argument("--dome", type=float, default=900.0)
ap.add_argument("--led", type=float, default=60000.0, help="하향 LED 세기(0 = 끔)")
args = ap.parse_args()
OUT = Path(args.out)
(OUT / "tex").mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 1920, "height": 1080})

import cv2  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.robot_motion.motion_generation import interface_config_loader  # noqa: E402
from isaacsim.robot_motion.motion_generation.lula import LulaKinematicsSolver  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import crackseal_core as cc  # noqa: E402

# ---------------- 치수(m) ----------------
LANE_Y = -1.75                      # 오른쪽 차로 중심(차는 +x로 달린다)
BASE = np.array([0.0, LANE_Y, 0.60])  # UR10e 받침: 트럭 뒤 프레임
WS_C = np.array([-0.65, LANE_Y])     # 작업 구역 중심(지면): 받침에서 0.65 m 뒤
PATCH = (2.0, 2.0)                  # 고해상도 균열 텍스처 사각형(카메라 시야 0.9 x 1.6 m보다 크게)
PATCH_MM = 0.8
REGION = (-0.28, 0.28, -0.58, 0.58)  # 균열을 만드는 구역(패치 좌표). 한 번 정차해 팔이 닿는 범위
CAM_H = 2.2                         # 하향 카메라 높이
NOZZLE_L = 0.28                     # tool0 → 노즐 끝
TIP_H = 0.012                       # 실링 중 노즐 끝 높이
BAND_W = 0.040                      # 실링 띠 폭(오버밴드)
TIP_SPEED = 0.08                    # 실링 중 노즐 속도(m/s). 가정값
W, H = 1920, 1080
LOCAL_ASSETS = Path.home() / "isaacsim_assets" / "Assets" / "Isaac" / metadata.version("isaacsim")[:3]


def asset(rel):
    local = LOCAL_ASSETS / rel.lstrip("/")
    return str(local) if local.exists() else get_assets_root_path() + rel


world = World(stage_units_in_meters=1.0)
stage = world.stage
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)


# ---------------- 재질, 기본 도형 ----------------
def material(name, rgb, rough=0.6, metal=0.0, emit=None):
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emit is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emit))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def texture_material(name, png, rough=0.85):
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    st = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/St")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(png))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m, tex


MAT = {k: material(k, *v) for k, v in {
    "cab": ((0.95, 0.62, 0.10), 0.35), "cab_white": ((0.90, 0.91, 0.92), 0.35), "glass": ((0.03, 0.05, 0.07), 0.08),
    "chassis": ((0.10, 0.10, 0.11), 0.6), "steel": ((0.45, 0.47, 0.50), 0.4, 0.6), "gate": ((0.70, 0.72, 0.74), 0.45),
    "rubber": ((0.03, 0.03, 0.03), 0.85), "hub": ((0.55, 0.56, 0.58), 0.35, 0.5), "tank": ((0.16, 0.17, 0.18), 0.5),
    "nozzle": ((0.20, 0.21, 0.22), 0.3, 0.6), "brass": ((0.75, 0.55, 0.25), 0.3, 0.8),
    "cone": ((1.0, 0.33, 0.02), 0.5), "cone_white": ((0.95, 0.95, 0.95), 0.3), "cone_base": ((0.04, 0.04, 0.04), 0.8),
    "yellow_line": ((0.95, 0.70, 0.08), 0.6), "white_line": ((0.92, 0.92, 0.90), 0.6),
    "curb": ((0.62, 0.62, 0.60), 0.8), "sealant": ((0.012, 0.012, 0.012), 0.85),
    "trunk": ((0.28, 0.20, 0.14), 0.9), "leaf": ((0.18, 0.36, 0.12), 0.8), "pole": ((0.40, 0.42, 0.44), 0.5, 0.4),
    "cam_body": ((0.08, 0.08, 0.09), 0.4),
}.items()}
MAT["beacon"] = material("beacon", (1.0, 0.55, 0.05), 0.3, emit=(6.0, 3.0, 0.2))
MAT["lamp"] = material("lamp", (1.0, 0.95, 0.85), 0.3, emit=(2.0, 1.9, 1.7))
for i, rgb in enumerate([(0.80, 0.75, 0.66), (0.62, 0.64, 0.66), (0.70, 0.52, 0.42), (0.86, 0.84, 0.80), (0.55, 0.58, 0.62)]):
    MAT[f"bldg{i}"] = material(f"bldg{i}", rgb, 0.8)


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim() if hasattr(prim, "GetPrim") else prim).Bind(mat if isinstance(mat, UsdShade.Material) else MAT[mat])


def box(path, center, size, mat, yaw=0.0):
    path = path.replace("-", "m")  # USD 이름에 '-'는 못 쓴다
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(c)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if yaw:
        x.AddRotateZOp().Set(float(np.degrees(yaw)))
    x.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    bind(c, mat)
    return c


def cylinder(path, center, radius, height, mat, axis="Z"):
    path = path.replace("-", "m")  # USD 이름에 '-'는 못 쓴다
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(radius))
    c.CreateHeightAttr(float(height))
    c.CreateAxisAttr(axis)
    UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    bind(c, mat)
    return c


def sphere(path, center, radius, mat):
    path = path.replace("-", "m")  # USD 이름에 '-'는 못 쓴다
    s = UsdGeom.Sphere.Define(stage, path)
    s.CreateRadiusAttr(float(radius))
    UsdGeom.Xformable(s).AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    bind(s, mat)
    return s


def mesh(path, pts, faces, counts, mat, st=None):
    path = path.replace("-", "m")  # USD 이름에 '-'는 못 쓴다
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(map(int, faces))))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(list(map(int, counts))))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    if st is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, s)) for s in st]))
    bind(m, mat)
    return m


def quad(path, x0, x1, y0, y1, z, mat, st):
    return mesh(path, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [0, 1, 2, 3], [4], mat, st)


def revolve(path, profile, mat, center, n=48):
    pts, faces, counts = [], [], []
    m = len(profile)
    for i in range(n):
        a = 2 * np.pi * i / n
        for r, z in profile:
            pts.append((center[0] + r * np.cos(a), center[1] + r * np.sin(a), center[2] + z))
    for i in range(n):
        j = (i + 1) % n
        for k in range(m - 1):
            faces += [i * m + k, j * m + k, j * m + k + 1, i * m + k + 1]
            counts.append(4)
    return mesh(path, pts, faces, counts, mat)


def tube_x(path, center, r, length, mat, n=48):
    """x축 방향 원통 메시(양 끝 막음). 기본 Cylinder는 RTX에서 각져 보인다."""
    cx, cy, cz = center
    pts, faces, counts = [], [], []
    for x in (cx - length / 2, cx + length / 2):
        for i in range(n):
            a = 2 * np.pi * i / n
            pts.append((x, cy + r * np.cos(a), cz + r * np.sin(a)))
    for i in range(n):
        j = (i + 1) % n
        faces += [i, j, n + j, n + i]
        counts.append(4)
    pts += [(cx - length / 2, cy, cz), (cx + length / 2, cy, cz)]
    for i in range(n):
        j = (i + 1) % n
        faces += [2 * n, j, i, 2 * n + 1, n + i, n + j]
        counts += [3, 3]
    return mesh(path, pts, faces, counts, mat)


def look_quat(pos, look, up=(0, 0, 1.0)):
    z = np.asarray(pos, float) - np.asarray(look, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0, 1.0, 0])
    x /= np.linalg.norm(x)
    q = Rotation.from_matrix(np.stack([x, np.cross(z, x), z], 1)).as_quat()
    return Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def usd_camera(path, pos, rot_quat, focal):
    c = UsdGeom.Camera.Define(stage, path)
    c.CreateFocalLengthAttr(float(focal))
    c.CreateHorizontalApertureAttr(20.955)
    c.CreateVerticalApertureAttr(20.955 * H / W)
    c.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
    xf = UsdGeom.Xformable(c)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp().Set(rot_quat)
    return c


# ---------------- 텍스처 ----------------
def make_textures():
    road_png = OUT / "tex" / "asphalt_tile.png"
    if not road_png.exists():
        rng = np.random.default_rng(1)
        g = cc.asphalt(4096, 4096, 1.0, rng, stains=0)
        Image.fromarray(cc.to_rgb(g)).save(road_png)
    paver_png = OUT / "tex" / "paver.png"
    if not paver_png.exists():  # 보도블록(200 x 100 mm), 2 m 타일
        rng = np.random.default_rng(2)
        img = np.full((1000, 1000, 3), 70, np.uint8)
        for r in range(0, 1000, 50):
            off = 50 if (r // 50) % 2 else 0
            for c in range(-100, 1000, 100):
                base = np.array([150, 138, 128]) + rng.integers(-14, 14)
                tint = rng.choice([0, 1, 2], p=[0.7, 0.2, 0.1])
                col = base + ([0, 0, 0], [12, -6, -10], [-8, -4, 2])[tint]
                cv2.rectangle(img, (c + off + 2, r + 2), (c + off + 97, r + 47), tuple(int(v) for v in col), -1)
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        Image.fromarray(img).save(paver_png)
    sign_png = OUT / "tex" / "sign.png"
    if not sign_png.exists():
        img = Image.new("RGB", (1600, 800), (18, 30, 62))
        d = ImageDraw.Draw(img)
        font = None
        for idx in range(10):
            try:
                f = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 150, index=idx)
                if "KR" in f.getname()[0]:
                    font = f
                    break
            except OSError:
                break
        font = font or ImageFont.load_default()
        d.text((800, 250), "균열 보수 작업중", fill=(255, 210, 40), font=font, anchor="mm")
        d.text((800, 520), "서행", fill=(255, 255, 255), font=font, anchor="mm")
        d.rectangle([20, 20, 1580, 780], outline=(255, 210, 40), width=16)
        img.save(sign_png)
    facade_pngs = []
    for i in range(3):
        p = OUT / "tex" / f"facade{i}.png"
        if not p.exists():
            rng = np.random.default_rng(10 + i)
            wall = [(205, 195, 175), (170, 172, 176), (180, 140, 115)][i]
            img = np.full((1200, 1200, 3), wall, np.uint8)
            img = np.clip(img.astype(np.int16) + rng.integers(-6, 6, img.shape), 0, 255).astype(np.uint8)
            for r in range(80, 1150, 150):
                for c in range(60, 1150, 140):
                    v = int(rng.integers(0, 30))
                    glass = (48 + v, 60 + v, 72 + v)  # 무채색에 가까운 푸른 회색 유리
                    cv2.rectangle(img, (c, r), (c + 90, r + 95), tuple(int(v) for v in glass), -1)
                    cv2.rectangle(img, (c, r), (c + 90, r + 95), (230, 230, 230), 4)
            # 1층 상가: 넓은 유리와 간판 띠
            cv2.rectangle(img, (0, 1050), (1200, 1200), (60, 70, 80), -1)
            cv2.rectangle(img, (0, 1000), (1200, 1050), [(70, 90, 120), (150, 60, 50), (60, 110, 80)][i], -1)
            Image.fromarray(img).save(p)
        facade_pngs.append(p)
    return road_png, paver_png, sign_png, facade_pngs


def make_patch_texture(seed, distractors=False):
    """작업 구역 텍스처와 실제 균열(패치 좌표). distractors면 방해물도 그리고 그 목록을 함께 돌려준다."""
    rng = np.random.default_rng(seed)
    hp, wp = int(PATCH[1] * 1000 / PATCH_MM), int(PATCH[0] * 1000 / PATCH_MM)
    g = cc.asphalt(hp, wp, PATCH_MM, rng, stains=int(rng.integers(0, 2)))
    org = (-PATCH[0] / 2, PATCH[1] / 2)
    kinds = list(rng.choice(["sealed", "manhole", "lane"], size=int(rng.integers(1, 3)), replace=False)) if distractors else []
    dz = cc.paint_distractors(g, rng, org, PATCH_MM, REGION, kinds=[k for k in kinds if k == "lane"])  # 차선은 균열 아래
    gt = cc.gen_cracks(rng, REGION)
    g = cc.paint_cracks(g, gt, org, PATCH_MM, rng)
    dz += cc.paint_distractors(g, rng, org, PATCH_MM, REGION, kinds=[k for k in kinds if k != "lane"])  # 맨홀·실링 띠는 균열 위를 덮는다
    p = OUT / "tex" / f"patch_{seed}.png"
    Image.fromarray(cc.to_rgb(g)).save(p)
    return (p, gt, dz) if distractors else (p, gt)


# ---------------- 장면 ----------------
ROAD_PNG, PAVER_PNG, SIGN_PNG, FACADE_PNGS = make_textures()
road_mat, _ = texture_material("asphalt", ROAD_PNG, 0.88)
paver_mat, _ = texture_material("paver", PAVER_PNG, 0.85)
sign_mat, _ = texture_material("sign", SIGN_PNG, 0.4)
facade_mats = [texture_material(f"facade{i}", p, 0.8)[0] for i, p in enumerate(FACADE_PNGS)]
patch_mat, patch_tex = texture_material("patch", OUT / "tex" / "asphalt_tile.png", 0.88)

T_ROAD = 4.096
quad("/World/Road", -40, 40, -3.5, 3.5, 0.0, road_mat,
     [(-40 / T_ROAD, -3.5 / T_ROAD), (40 / T_ROAD, -3.5 / T_ROAD), (40 / T_ROAD, 3.5 / T_ROAD), (-40 / T_ROAD, 3.5 / T_ROAD)])
px0, px1 = WS_C[0] - PATCH[0] / 2, WS_C[0] + PATCH[0] / 2
py0, py1 = WS_C[1] - PATCH[1] / 2, WS_C[1] + PATCH[1] / 2
quad("/World/WorkPatch", px0, px1, py0, py1, 0.0006, patch_mat, [(0, 0), (1, 0), (1, 1), (0, 1)])

# 차선: 가운데 황색 복선, 가장자리 백색 실선
for s in (-1, 1):
    box(f"/World/Lines/Center{s}", (0, s * 0.11, 0.001), (80, 0.12, 0.002), "yellow_line")
    box(f"/World/Lines/Edge{s}", (0, s * 3.32, 0.001), (80, 0.15, 0.002), "white_line")
    box(f"/World/Curb{s}", (0, s * 3.59, 0.075), (80, 0.18, 0.15), "curb")
    y0, y1 = sorted((s * 3.68, s * 6.8))
    quad(f"/World/Sidewalk{s}", -40, 40, y0, y1, 0.15, paver_mat,
         [(-20, y0 / 2), (20, y0 / 2), (20, y1 / 2), (-20, y1 / 2)])

# 건물(도로 쪽 정면에 창 텍스처)
rng_b = np.random.default_rng(5)
for s in (-1, 1):
    x = -38.0
    k = 0
    while x < 38:
        wdt, hgt, dep = rng_b.uniform(8, 14), rng_b.uniform(7, 19), 10.0
        yf = s * 7.0
        yb = s * (7.0 + dep)
        box(f"/World/Bldg/B{s}_{k}", (x + wdt / 2, (yf + yb) / 2, hgt / 2), (wdt - 0.3, dep, hgt), f"bldg{k % 5}")
        fy = yf - s * 0.02
        reps = (wdt / 6.0, hgt / 6.0)
        mesh(f"/World/Bldg/F{s}_{k}", [(x + 0.15, fy, 0.0), (x + wdt - 0.15, fy, 0.0), (x + wdt - 0.15, fy, hgt), (x + 0.15, fy, hgt)],
             [0, 1, 2, 3], [4], facade_mats[k % 3], [(0, 0), (reps[0], 0), (reps[0], reps[1]), (0, reps[1])])
        x += wdt
        k += 1

# 가로수, 가로등
for s in (-1, 1):
    for i, x in enumerate(np.arange(-34, 36, 9.0) + (4.5 if s > 0 else 0)):
        cylinder(f"/World/Trees/T{s}_{i}", (x, s * 4.6, 0.15 + 1.4), 0.13, 2.8, "trunk")
        for j, (dx, dy, dz, r) in enumerate([(0, 0, 3.6, 1.35), (0.6, 0.3, 3.2, 1.0), (-0.5, -0.2, 3.3, 1.05)]):
            sphere(f"/World/Trees/L{s}_{i}_{j}", (x + dx, s * 4.6 + dy, dz), r, "leaf")
    for i, x in enumerate(np.arange(-30, 36, 22.0)):
        cylinder(f"/World/Lights/P{s}_{i}", (x, s * 3.95, 4.15), 0.08, 8.0, "pole")
        box(f"/World/Lights/A{s}_{i}", (x, s * 3.25, 8.05), (0.12, 1.5, 0.1), "pole")
        box(f"/World/Lights/L{s}_{i}", (x, s * 2.6, 7.95), (0.55, 0.25, 0.12), "lamp")

# 작업 트럭(+x 방향), 뒤에 로봇 프레임
TY = LANE_Y
box("/World/Truck/Chassis", (2.45, TY, 0.55), (4.3, 0.9, 0.14), "chassis")
box("/World/Truck/Deck", (1.50, TY, 0.80), (2.5, 1.75, 0.08), "steel")
for s in (-1, 1):
    box(f"/World/Truck/Gate{s}", (1.50, TY + s * 0.86, 1.02), (2.5, 0.04, 0.38), "gate")
box("/World/Truck/GateFront", (2.73, TY, 1.15), (0.05, 1.75, 0.65), "gate")
for s in (-1, 1):
    box(f"/World/Truck/SignPost{s}", (2.72, TY + s * 0.8, 2.05), (0.05, 0.05, 0.6), "chassis")
box("/World/Truck/Cab", (3.70, TY, 1.42), (1.65, 1.78, 1.66), "cab")
box("/World/Truck/CabStripe", (3.70, TY, 1.00), (1.66, 1.79, 0.12), "cab_white")
box("/World/Truck/Windshield", (4.53, TY, 1.78), (0.04, 1.6, 0.75), "glass")
for s in (-1, 1):
    box(f"/World/Truck/SideWin{s}", (4.05, TY + s * 0.895, 1.80), (0.8, 0.02, 0.6), "glass")
cylinder("/World/Truck/Beacon", (3.60, TY, 2.30), 0.09, 0.14, "beacon")
box("/World/Truck/BeaconBar", (3.60, TY, 2.26), (0.25, 1.4, 0.06), "chassis")
for i, x in enumerate((1.05, 3.85)):
    for s in (-1, 1):
        cylinder(f"/World/Truck/Wheel{i}{s}", (x, TY + s * 0.78, 0.36), 0.36, 0.26, "rubber", axis="Y")
        cylinder(f"/World/Truck/Hub{i}{s}", (x, TY + s * 0.92, 0.36), 0.18, 0.02, "hub", axis="Y")
# 실링재 가열 탱크와 작업 표지판
tube_x("/World/Truck/Tank", (1.75, TY - 0.1, 1.30), 0.42, 1.25, "tank")
tube_x("/World/Truck/TankBand", (1.75, TY - 0.1, 1.30), 0.425, 0.12, "cab")
cylinder("/World/Truck/Chimney", (2.15, TY - 0.55, 1.85), 0.05, 0.4, "tank")
mesh("/World/Truck/Sign", [(2.70, TY + 0.85, 1.80), (2.70, TY - 0.85, 1.80), (2.70, TY - 0.85, 2.65), (2.70, TY + 0.85, 2.65)],
     [0, 1, 2, 3], [4], sign_mat, [(0, 0), (1, 0), (1, 1), (0, 1)])
# 로봇 프레임(트럭 뒤로 튀어나온 받침)
box("/World/Truck/RobotFrame", (-0.02, TY, 0.56), (0.62, 0.7, 0.08), "steel")
for s in (-1, 1):
    box(f"/World/Truck/FrameArm{s}", (0.22, TY + s * 0.3, 0.52), (0.5, 0.06, 0.06), "chassis")
cylinder("/World/Truck/Pedestal", (BASE[0], TY, 0.59), 0.11, 0.02, "steel")
# 하향 카메라 붐: 짐칸 모서리 기둥 → 뒤로 뻗은 보 → 작업 구역 위 카메라
POST = np.array([0.40, TY - 0.82])  # 보도 쪽 모서리: 뒤에서 표지판을 가리지 않게
cylinder("/World/Boom/Post", (POST[0], POST[1], 1.60), 0.045, 1.6, "steel")
box("/World/Boom/Beam", ((POST[0] + WS_C[0]) / 2, POST[1], 2.42), (POST[0] - WS_C[0] + 0.1, 0.07, 0.07), "steel")
box("/World/Boom/Cross", (WS_C[0], (POST[1] + TY) / 2, 2.42), (0.07, POST[1] - TY + 0.07, 0.07), "steel")
box("/World/Boom/CamBody", (WS_C[0], TY, 2.32), (0.12, 0.16, 0.12), "cam_body")
# 하향 LED 조명: 검사 장비처럼 자체 조명으로 흐린 날·그늘에서도 비슷한 밝기로 찍는다
for k, dx in enumerate((-0.35, 0.35)):
    box(f"/World/Boom/LedBar{k}", (WS_C[0] + dx, TY, 2.36), (0.10, 0.50, 0.04), "cam_body")
    led = UsdLux.RectLight.Define(stage, f"/World/Boom/Led{k}")
    led.CreateWidthAttr(0.08)
    led.CreateHeightAttr(0.45)
    led.CreateIntensityAttr(float(args.led))
    led.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))
    UsdGeom.Xformable(led).AddTranslateOp().Set(Gf.Vec3d(WS_C[0] + dx, TY, 2.335))  # RectLight는 -z(아래)로 비춘다

# 라바콘: 뒤에서 차로를 막아 오는 테이퍼, 트럭 옆 중앙선을 따라
CONES = [(-13.0 + i * 1.6, -3.1 + i * 0.36) for i in range(8)] + [(x, -0.45) for x in np.arange(-0.4, 6.0, 2.2)] + [(-2.1, -1.0), (-2.1, -2.5)]
for i, (cx, cy) in enumerate(CONES):
    box(f"/World/Cones/B{i}", (cx, cy, 0.015), (0.38, 0.38, 0.03), "cone_base")
    revolve(f"/World/Cones/C{i}", [(0.16, 0.03), (0.035, 0.72), (0.0, 0.73)], "cone", (cx, cy, 0.0))
    for j, (z0, z1) in enumerate([(0.42, 0.50), (0.58, 0.64)]):
        r0, r1 = 0.16 + (0.035 - 0.16) * (z0 - 0.03) / 0.69, 0.16 + (0.035 - 0.16) * (z1 - 0.03) / 0.69
        revolve(f"/World/Cones/W{i}_{j}", [(r0 + 0.002, z0), (r1 + 0.002, z1)], "cone_white", (cx, cy, 0.0))

# 이미 실링한 균열(앞서 정차해 작업한 자리): 트럭 뒤 도로에 검은 띠
for k, (x0, seed) in enumerate([(-4.2, 101), (-7.6, 102), (-10.4, 103)]):
    for j, c in enumerate(cc.gen_cracks(np.random.default_rng(seed), (-0.5, 0.5, -1.4, 1.4))):
        if np.median(c["w"]) < 3:
            continue
        rb = cc.ribbon(c["pts"] + np.array([x0, LANE_Y]), BAND_W, 0.0008)
        if rb:
            mesh(f"/World/Done/S{k}_{j}", rb[0], rb[1], rb[2], "sealant")

# 조명: 흐린 하늘 HDRI + 해
dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
dome.CreateIntensityAttr(900.0)
dome.CreateTextureFileAttr(asset("/NVIDIA/Assets/Skies/Cloudy/champagne_castle_1_4k.hdr"))
dome.CreateTextureFormatAttr("latlong")
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(2600.0)
sun.CreateAngleAttr(0.53)
sun.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.87))
sun_orient = UsdGeom.Xformable(sun).AddOrientOp()


def set_sun(elev_deg, azim_deg, intensity):
    e, a = np.radians(elev_deg), np.radians(azim_deg)
    z = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # 빛이 오는 쪽(라이트의 +z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    q = Rotation.from_matrix(np.stack([x, np.cross(z, x), z], 1)).as_quat()
    sun_orient.Set(Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
    sun.GetIntensityAttr().Set(float(intensity))


set_sun(48, 145, 2600)

# ---------------- 로봇 ----------------
add_reference_to_stage(asset("/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd"), "/World/UR10e")
ur = stage.GetPrimAtPath("/World/UR10e")
print("UR10e xformOpOrder", UsdGeom.Xformable(ur).GetXformOpOrderAttr().Get(), flush=True)
ur.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, BASE)))
BASE_Q = np.array([0.0, 0.0, 0.0, 1.0])  # wxyz: z축 180도(로봇 +x가 작업 구역 쪽 -x)
orient = ur.GetAttribute("xformOp:orient")
if orient and orient.IsValid():
    tn = str(orient.GetTypeName()).lower()
    orient.Set({"quatd": Gf.Quatd, "quath": Gf.Quath}.get(tn, Gf.Quatf)(0.0, 0.0, 0.0, 1.0))
else:
    UsdGeom.Xformable(ur).AddRotateZOp().Set(180.0)
root = next(p.GetPath().pathString for p in stage.Traverse()
            if p.GetPath().pathString.startswith("/World/UR10e") and p.HasAPI(UsdPhysics.ArticulationRootAPI))
LULA = interface_config_loader.load_supported_lula_kinematics_solver_config("UR10e")
ik = LulaKinematicsSolver(**LULA)
ik.set_robot_base_pose(BASE, BASE_Q)
JOINTS = ik.get_joint_names()
robot = world.scene.add(SingleArticulation(prim_path=root, name="ur10e"))


def tool_quat(yaw):
    """tool0 z가 아래를 보고(노즐이 바닥으로), x가 yaw 방향. wxyz."""
    q = (Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


def tip_of(q):
    pos, R = ik.compute_forward_kinematics("tool0", q)
    return np.asarray(pos) + np.asarray(R) @ np.array([0, 0, NOZZLE_L])


def solve(tip, q_warm):
    yaw = np.arctan2(tip[1] - BASE[1], tip[0] - BASE[0])
    tgt = np.asarray(tip, float) + np.array([0, 0, NOZZLE_L])  # tool0 z가 아래라 tool0은 노즐 끝 위
    q, ok = ik.compute_inverse_kinematics("tool0", tgt, tool_quat(yaw), warm_start=q_warm)
    if ok and np.linalg.norm(tip_of(q) - tip) > 0.003:
        ok = False
    return np.asarray(q), bool(ok)


# 접어 둔 자세: 노즐이 짐칸 위(카메라 시야 밖)
Q_SEED = np.array([0.0, -1.2, 1.6, -1.9, -1.57, 0.0])
Q_STOW, ok_stow = solve(np.array([0.55, LANE_Y + 0.15, 1.05]), Q_SEED)
Q_READY, ok_ready = solve(np.array([WS_C[0], WS_C[1], 0.25]), Q_SEED)
print("IK stow", ok_stow, "ready", ok_ready, flush=True)

# 노즐(tool0에 붙인 실링 노즐): 어댑터, 몸통, 원뿔 끝, 가열 호스 이음
w3 = next(p for p in stage.Traverse() if p.GetPath().pathString.startswith("/World/UR10e") and p.GetName() == "wrist_3_link")


def frame_T(name, q):
    pos, R = ik.compute_forward_kinematics(name, q)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.asarray(R), np.asarray(pos)
    return M


L = np.linalg.inv(frame_T("wrist_3_link", Q_READY)) @ frame_T("tool0", Q_READY)
tool = UsdGeom.Xform.Define(stage, w3.GetPath().AppendChild("SealNozzle"))
UsdGeom.Xformable(tool).AddTransformOp().Set(Gf.Matrix4d(L.T.tolist()))
tp = tool.GetPath().pathString
cylinder(tp + "/Adapter", (0, 0, 0.015), 0.045, 0.03, "steel")
cylinder(tp + "/Body", (0, 0, 0.11), 0.032, 0.16, "nozzle")
cylinder(tp + "/Heater", (0, 0, 0.12), 0.036, 0.05, "brass")
revolve(tp + "/Tip", [(0.024, 0.19), (0.006, NOZZLE_L - 0.004), (0.0, NOZZLE_L)], "nozzle", (0, 0, 0))
cylinder(tp + "/HoseJoint", (0.04, 0, 0.08), 0.014, 0.05, "rubber", axis="X")

# ---------------- 카메라 ----------------
R_insp = np.stack([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]], 1)  # 화면 오른쪽 = -y, 화면 위 = +x(트럭 쪽), 아래를 본다
qi = Rotation.from_matrix(R_insp).as_quat()
usd_camera("/World/CamInspect", (WS_C[0], WS_C[1], CAM_H), Gf.Quatf(float(qi[3]), float(qi[0]), float(qi[1]), float(qi[2])), 28.8)
usd_camera("/World/CamHero", (-6.4, 0.9, 2.8), look_quat((-6.4, 0.9, 2.8), (-0.2, -1.75, 0.75)), 20.0)
usd_camera("/World/CamClose", (-1.55, -0.70, 0.95), look_quat((-1.55, -0.70, 0.95), (-0.62, -1.80, 0.05)), 26.0)
usd_camera("/World/CamSide", (-1.0, 2.8, 1.9), look_quat((-1.0, 2.8, 1.9), (0.6, -1.75, 0.8)), 18.0)

# ---------------- 1단계 '눈': 관용차 주행 점검(survey 모드에서만) ----------------
SURVEY = args.mode in ("survey", "fwdcam")
SV_XS = np.arange(-26.0, 34.1, 7.5)          # 시험 구간 9곳의 중심 x
SV_KIND = ["crack", "crack", "crack+pothole", "empty", "crack", "manhole+crack", "pothole", "crack", "crack"]
CAR_CAM = (np.array([-3.1, 0.0, 2.3]), np.array([-3.4, 0.0, 0.0]))  # 차 뒤 붐 끝에서 거의 바로 아래를 본다(도로 조사 차량처럼)
sv_gt = []
if SURVEY:
    for pth in ("/World/Truck", "/World/UR10e", "/World/Boom", "/World/Cones", "/World/Done", "/World/WorkPatch"):
        for pr in Usd.PrimRange(stage.GetPrimAtPath(pth)):  # 상위가 형식 없는 묶음이라 하위 도형마다 숨긴다
            if pr.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(pr).MakeInvisible()
    MAT["car_white"] = material("car_white", (0.93, 0.94, 0.95), 0.3)
    sv_patch = (2.0, 3.0)
    for k, xcen in enumerate(SV_XS):
        rng_s = np.random.default_rng(5000 + k)
        hp, wp = int(sv_patch[1] * 1000 / PATCH_MM), int(sv_patch[0] * 1000 / PATCH_MM)
        g = cc.asphalt(hp, wp, PATCH_MM, rng_s, stains=int(rng_s.integers(0, 2)))
        org, reg = (-sv_patch[0] / 2, sv_patch[1] / 2), (-0.85, 0.85, -1.35, 1.35)
        kind, items, cracks = SV_KIND[k], [], []
        if "crack" in kind:
            cracks = cc.gen_cracks(rng_s, reg)
            g = cc.paint_cracks(g, cracks, org, PATCH_MM, rng_s)
        if "manhole" in kind:  # 맨홀은 균열 위를 덮는다(뚜껑 위로 균열이 지나가지 않게)
            items += cc.paint_distractors(g, rng_s, org, PATCH_MM, reg, kinds=["manhole"])
        if "pothole" in kind:
            items.append(cc.paint_pothole(g, rng_s, org, PATCH_MM, (rng_s.uniform(-0.5, 0.5), rng_s.uniform(-0.9, 0.9)), rng_s.uniform(0.12, 0.22)))
        pth = OUT / "tex" / f"survey_{k}.png"
        Image.fromarray(cc.to_rgb(g)).save(pth)
        quad(f"/World/Survey/P{k}", xcen - 1.0, xcen + 1.0, LANE_Y - 1.5, LANE_Y + 1.5, 0.0006,
             texture_material(f"survey{k}", pth, 0.88)[0], [(0, 0), (1, 0), (1, 1), (0, 1)])
        off = np.array([xcen, LANE_Y])
        sv_gt += [{"kind": "crack", "pts": c["pts"] + off, "w": c["w"], "patch": k} for c in cracks]
        sv_gt += [{"kind": it["kind"], "c": np.array(it["c"]) + off, "r": it["r"], "patch": k} for it in items]
    car = UsdGeom.Xform.Define(stage, "/World/Car")
    car_t = UsdGeom.Xformable(car).AddTranslateOp()
    car_t.Set(Gf.Vec3d(0.0, LANE_Y, 0.0))
    box("/World/Car/Body", (0, 0, 0.62), (4.4, 1.76, 0.62), "car_white")
    box("/World/Car/Cabin", (-0.25, 0, 1.18), (2.3, 1.62, 0.52), "car_white")
    box("/World/Car/WinF", (0.92, 0, 1.18), (0.04, 1.5, 0.42), "glass")
    box("/World/Car/WinR", (-1.42, 0, 1.18), (0.04, 1.5, 0.40), "glass")
    for sgn in (-1, 1):
        box(f"/World/Car/WinS{sgn}", (-0.25, sgn * 0.815, 1.2), (2.1, 0.02, 0.38), "glass")
        for xw in (1.35, -1.35):
            cylinder(f"/World/Car/Wheel{sgn}{int(xw > 0)}", (xw, sgn * 0.8, 0.33), 0.33, 0.24, "rubber", axis="Y")
    box("/World/Car/Rack", (-1.1, 0, 1.47), (1.9, 1.3, 0.04), "chassis")
    box("/World/Car/LightBar", (0.3, 0, 1.50), (0.25, 1.1, 0.06), "beacon")
    box("/World/Car/CamPost", (-1.9, 0, 1.92), (0.06, 0.06, 0.9), "steel")
    box("/World/Car/Boom", (-2.5, 0, 2.38), (1.3, 0.06, 0.06), "steel")
    box("/World/Car/CamBox", (-3.1, 0, 2.38), (0.16, 0.14, 0.10), "cam_body")
    cp, cl = CAR_CAM
    usd_camera("/World/CamCar", cp + np.array([0, LANE_Y, 0]), look_quat(cp, cl, up=(1.0, 0, 0)), 14.96)  # 가로 화각 70도: 차로 폭 3.2 m
    usd_camera("/World/CamChase", (-9.0, LANE_Y + 3.6, 3.3), look_quat((-9.0, 3.6, 3.3), (-1.0, 0.0, 0.5)), 22.0)
    # 1단계 실제 장비에 가까운 앞유리 카메라: 높이 1.3 m, 가로 화각 100도(초점 8.79 mm, 조리개 폭 20.955 mm), 8 m 앞 노면을 향함
    FWD_POS, FWD_LOOK = np.array([0.95, 0.0, 1.3]), np.array([6.95, 0.0, 0.0])
    usd_camera("/World/CamFwd", FWD_POS + np.array([0, LANE_Y, 0]), look_quat(FWD_POS, FWD_LOOK), 8.79)

need = {"preview": ["CamInspect", "CamHero"], "trials": ["CamInspect"],
        "stills": ["CamInspect", "CamHero", "CamClose", "CamSide"], "video": ["CamInspect", args.cam],
        "survey": ["CamCar", "CamChase"], "reach": [], "fwdcam": ["CamFwd"]}[args.mode]
cams = {n: Camera(prim_path=f"/World/{n}", resolution=(W, H)) for n in need}

world.reset()
for c in cams.values():
    c.initialize()
DOF = np.array([robot.get_dof_index(j) for j in JOINTS])


def set_arm(q):
    robot.set_joint_positions(np.asarray(q), joint_indices=DOF)
    robot.apply_action(ArticulationAction(joint_positions=np.asarray(q), joint_indices=DOF))


def cam_pose(name):
    M = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/{name}")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(M).T


def K_of(name):
    c = UsdGeom.Camera(stage.GetPrimAtPath(f"/World/{name}"))
    f = c.GetFocalLengthAttr().Get()
    fx = f / c.GetHorizontalApertureAttr().Get() * W
    fy = f / c.GetVerticalApertureAttr().Get() * H
    return np.array([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])


def render(n=8):
    for _ in range(n):
        world.step(render=True)


def grab(name, settle=0):
    if settle:
        render(settle)
    rgba = None
    for _ in range(60):
        rgba = cams[name].get_rgba()
        if rgba is not None and rgba.size and rgba[..., :3].max() > 0:
            break
        world.step(render=True)
    return np.ascontiguousarray(rgba[..., :3]).astype(np.uint8)


def save(img, path):
    Image.fromarray(img).save(path)
    print("saved", path, flush=True)


def load_patch(seed, distractors=False):
    r = make_patch_texture(seed, distractors)
    patch_tex.GetInput("file").Set(Sdf.AssetPath(str(r[0])))
    return (r[1], r[2]) if distractors else r[1]


def settle_texture(name, max_steps=80):
    """텍스처를 바꾼 뒤 화면이 바뀌지 않을 때까지 그린다(RTX가 텍스처를 늦게 올린다)."""
    prev = None
    for i in range(max_steps):
        world.step(render=True)
        if i % 4 == 3:
            img = grab(name)
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
            if prev is not None and np.abs(g - prev).mean() < 0.4:
                return img
            prev = g
    return grab(name)


# ---------------- 인식 → 계획 → 실행 ----------------
def perceive(img):
    K, T = K_of("CamInspect"), cam_pose("CamInspect")
    det = cc.detect_cracks(img, K, T, ground_z=0.0006)
    for d in det:
        d["cls"] = cc.classify_crack(d["w_mm"], d["len_mm"])
    det, _ = cc.apply_keepout(det)  # 맨홀 테두리(정원 호)는 균열이 아니고, 그 둘레는 작업 금지 구역
    return det, K, T


def execute_plan(det):
    """실링 대상 획을 가까운 순서로, 획마다 IK를 풀어 노즐 끝 경로를 만든다.
    반환: 동작 목록(관절, 노즐 끝, 실링 중 여부), 실링한 경로(획마다), IK 실패 점 수"""
    strokes = [d["xy"] for d in det if d["cls"] == "seal"]
    order = cc.plan(strokes, WS_C + np.array([0.3, 0.0]))
    q = Q_READY.copy()
    moves, sealed, fails, total = [], [], 0, 0
    for xy, _ in order:
        cur = []
        for k, p in enumerate(xy):
            tip = np.array([p[0], p[1], TIP_H])
            total += 1
            if k == 0:  # 위에서 내려온다
                for h in np.linspace(0.10, TIP_H, 10):
                    q2, ok = solve(np.array([p[0], p[1], h]), q)
                    if ok:
                        q = q2
                        moves.append((q.copy(), tip_of(q), False))
            q2, ok = solve(tip, q)
            if not ok:
                fails += 1
                if len(cur) > 1:
                    sealed.append(np.array(cur))
                cur = []
                continue
            q = q2
            t = tip_of(q)
            moves.append((q.copy(), t, True))
            cur.append(t[:2])
        if len(cur) > 1:
            sealed.append(np.array(cur))
        for h in np.linspace(TIP_H, 0.10, 8):  # 들어 올린다
            q2, ok = solve(np.array([xy[-1][0], xy[-1][1], h]), q)
            if ok:
                q = q2
                moves.append((q.copy(), tip_of(q), False))
    return moves, sealed, fails, total


def overlay(img, det, K, T, gt=None):
    vis = img.copy()
    if gt is not None:
        for c in gt:
            uv = cc.ground_to_pixel(c["pts"] + WS_C, K, T).astype(np.int32)
            cv2.polylines(vis, [uv], False, (60, 255, 60), 1, cv2.LINE_AA)
    col = {"seal": (0, 210, 255), "skip": (200, 200, 200), "human": (255, 60, 60)}
    for d in det:
        uv = cc.ground_to_pixel(d["xy"], K, T).astype(np.int32)
        cv2.polylines(vis, [uv], False, col[d["cls"]], 4, cv2.LINE_AA)
    return vis


def ribbon_prims(sealed, base="/World/Seal"):
    old = stage.GetPrimAtPath(base)
    if old and old.IsValid():
        stage.RemovePrim(base)
    for i, s in enumerate(sealed):
        rb = cc.ribbon(s, BAND_W, 0.0009)
        if rb:
            mesh(f"{base}/S{i}", rb[0], rb[1], rb[2], "sealant")


# ---------------- 모드 ----------------
t0 = time.time()
if args.mode == "preview":
    if args.sun:
        set_sun(*args.sun)
    dome.GetIntensityAttr().Set(float(args.dome))
    set_arm(Q_STOW)
    gt = load_patch(args.seed)
    img = settle_texture("CamInspect")
    det, K, T = perceive(img)
    print("K", K.round(1).tolist(), "\ncam K(isaac)", np.asarray(cams["CamInspect"].get_intrinsics_matrix()).round(1).tolist())
    print("det", [(round(d["w_mm"], 1), round(d["len_mm"]), d["cls"]) for d in det])
    save(img, OUT / "preview_inspect.png")
    save(overlay(img, det, K, T, gt), OUT / "preview_inspect_overlay.png")
    save(grab("CamHero", settle=10), OUT / "preview_hero.png")

elif args.mode == "trials":
    rng = np.random.default_rng(2026)
    rows = []
    set_arm(Q_STOW)
    for i in range(args.trials):
        seed = (3000 if args.distractors else 1000) + i
        overcast = rng.random() < 0.25
        el, az = rng.uniform(15, 70), rng.uniform(0, 360)
        inten = 0.0 if overcast else rng.uniform(1600, 3400)
        set_sun(el, az, inten)
        dome.GetIntensityAttr().Set(float(rng.uniform(700, 1300)))
        if args.distractors:
            gt_i, dz_i = load_patch(seed, True)
            dz_w = [{**z, "pts": z["pts"] + WS_C} if z["kind"] == "sealed" else
                    ({**z, "c": (z["c"][0] + WS_C[0], z["c"][1] + WS_C[1])} if z["kind"] == "manhole" else {**z, "y": z["y"] + WS_C[1]})
                    for z in dz_i]
        else:
            gt_i, dz_w = load_patch(seed), []
        set_arm(Q_STOW)
        img = settle_texture("CamInspect")
        det, K, T = perceive(img)
        moves, sealed, fails, total = execute_plan(det)
        ev = cc.evaluate([{"pts": c["pts"] + WS_C, "w": c["w"]} for c in gt_i], sealed, BAND_W * 1000,
                         human_paths=[d["xy"] for d in det if d["cls"] == "human"], distractors=dz_w)
        path_len = sum(np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in sealed)
        row = {"seed": seed, "sun": {"elev": el, "azim": az, "intensity": inten, "overcast": overcast},
               "det": [{"w_mm": d["w_mm"], "len_mm": d["len_mm"], "cls": d["cls"]} for d in det],
               "ik_fail": fails, "ik_total": total, "seal_path_m": float(path_len),
               "seal_time_s": float(path_len / TIP_SPEED), "eval": ev,
               "distractors": [z["kind"] for z in dz_w],
               "flagged_manhole": sum(1 for d in det if d.get("structure") == "manhole")}
        rows.append(row)
        cov = [g["covered"] for g in ev["gt"] if g["class"] == "seal"]
        print(f"[{i + 1}/{args.trials}] seed {seed} sun {el:.0f}/{az:.0f}{' overcast' if overcast else ''} "
              f"gt {[(round(g['w_mm'], 1), g['class']) for g in ev['gt']]} det {len(det)} "
              f"cover {np.round(cov, 3).tolist()} false {ev['false_seal_mm']:.0f}mm {ev['false_by_kind_mm']} "
              f"dz {[z['kind'] for z in dz_w]} ik_fail {fails}/{total}", flush=True)
        if i < 6:
            save(overlay(img, det, K, T, gt_i), OUT / f"trial_{seed}_overlay.png")
    name = "trials_distractors.json" if args.distractors else "trials.json"
    (OUT / name).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print("wrote", OUT / name)

elif args.mode == "survey":
    set_sun(48, 145, 2600)

    def place_car(xc):
        car_t.Set(Gf.Vec3d(float(xc), LANE_Y, 0.0))
        stage.GetPrimAtPath("/World/CamCar").GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, CAR_CAM[0] + np.array([xc, LANE_Y, 0]))))
        stage.GetPrimAtPath("/World/CamChase").GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(xc - 9.0), LANE_Y + 3.6, 3.3))

    SPEED_KMH, STEP_M = 30.0, 1.5
    xs = np.arange(SV_XS[0] - 1.0 + 2.2, SV_XS[-1] + 1.0 + 4.0, STEP_M)  # 카메라 발자국(차 기준 x -4.0 ~ -2.2)이 모든 구간을 지나게
    strokes, pots = [], []
    K = K_of("CamCar")
    for fi, xc in enumerate(xs):
        place_car(xc)
        render(10 if fi == 0 else 6)
        img = grab("CamCar")
        T = cam_pose("CamCar")
        if args.save_frames:
            (OUT / "frames").mkdir(exist_ok=True)
            np.savez_compressed(OUT / "frames" / f"f{fi:03d}.npz", img=img, K=K, T=T)
        det = cc.detect_cracks(img, K, T, ground_z=0.0006)
        for d in det:
            d["cls"] = cc.classify_crack(d["w_mm"], d["len_mm"])
        det, _ = cc.apply_keepout(det)
        det = [d for d in det if np.median(np.abs(d["xy"][:, 1] - LANE_Y)) <= 1.55]  # 자기 차로 안만
        for d in det:
            strokes.append({"frame": fi, "xy": d["xy"].tolist(), "w_mm": d["w_mm"], "len_mm": d["len_mm"], "cls": d["cls"]})
        for pt in cc.detect_potholes(img, K, T, ground_z=0.0006):
            if abs(pt["c"][1] - LANE_Y) <= 1.55:
                pots.append({"frame": fi, "c": list(pt["c"]), "d_mm": pt["d_mm"]})
        print(f"[{fi + 1}/{len(xs)}] car x {xc:.1f} strokes {len(det)} potholes {len(pots)}", flush=True)
        if abs(xc - (SV_XS[2] + 3.2)) < STEP_M / 2 or abs(xc - (SV_XS[5] + 3.2)) < STEP_M / 2:
            tag = "p2" if abs(xc - (SV_XS[2] + 3.2)) < STEP_M / 2 else "p5"
            vis = overlay(img, det, K, T)
            for pt in cc.detect_potholes(img, K, T, ground_z=0.0006):
                uv = cc.ground_to_pixel(np.array([pt["c"]]), K, T)[0]
                rr = pt["d_mm"] / 2000 / (cc._mm_per_px(K, T, 0.0006, img.shape) / 1000)
                cv2.circle(vis, (int(uv[0]), int(uv[1])), int(rr * 1.3), (255, 60, 60), 5, cv2.LINE_AA)
            save(img, OUT / f"survey_cam_{tag}_raw.png")
            save(vis, OUT / f"survey_cam_{tag}_overlay.png")
            save(grab("CamChase", settle=12), OUT / f"survey_chase_{tag}.png")
    gt_out = [{**{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in g_.items()}} for g_ in sv_gt]
    for g_ in gt_out:
        if g_["kind"] == "crack":
            L = float(np.linalg.norm(np.diff(np.asarray(g_["pts"]), axis=0), axis=1).sum() * 1000)
            g_["len_mm"], g_["w_med"] = L, float(np.median(g_["w"]))
            g_["cls"] = cc.classify_crack(g_["w_med"], L)
    res = {"speed_kmh": SPEED_KMH, "step_m": STEP_M, "frames": len(xs), "patch_x": SV_XS.tolist(), "patch_kind": SV_KIND,
           "lane_y": LANE_Y, "gt": gt_out, "strokes": strokes, "potholes": pots}
    (OUT / "survey.json").write_text(json.dumps(res, ensure_ascii=False))
    print("wrote", OUT / "survey.json")
    # 짧은 주행 영상(추적 카메라): 시속 30 km = 30 fps에서 한 장에 0.28 m
    import imageio.v2 as imageio
    wr = imageio.get_writer(str(OUT / "survey_chase.mp4"), fps=30, codec="libx264", quality=8, macro_block_size=8)
    for xc in np.arange(SV_XS[1] + 2.0, SV_XS[3] + 2.0, SPEED_KMH / 3.6 / 30):
        place_car(xc)
        render(2)
        wr.append_data(grab("CamChase"))
    wr.close()
    print("saved", OUT / "survey_chase.mp4")

elif args.mode == "reach":
    # 한 번 정차해 노즐 끝이 닿는 노면 범위: 노면 격자마다 노즐을 아래로 세운 자세(실링 높이 TIP_H)의 역기구학을 푼다.
    # 트럭 몸체(받침 뒤 x > -0.25 m)는 빼고, 충돌 검사는 하지 않는다.
    step = 0.05
    xs_r = np.arange(-2.0, -0.25 + 1e-9, step)
    ys_r = np.arange(LANE_Y - 2.0, LANE_Y + 2.0 + 1e-9, step)
    seeds = [Q_READY, Q_SEED, Q_STOW]
    ok_grid = np.zeros((len(xs_r), len(ys_r)), bool)
    for i, x in enumerate(xs_r):
        for j, y in enumerate(ys_r):
            for s in seeds:
                _, ok = solve(np.array([x, y, TIP_H]), s)
                if ok:
                    ok_grid[i, j] = True
                    break
    area = float(ok_grid.sum() * step * step)
    lane = (ys_r >= LANE_Y - 1.75) & (ys_r <= LANE_Y + 1.75)
    lat = [float((ok_grid[i] & lane).sum() * step) for i in range(len(xs_r))]
    best = int(np.argmax(lat))
    rows_any = np.where(ok_grid.any(1))[0]
    res = {"step_m": step, "tip_h_m": TIP_H, "x_range": [float(xs_r[0]), float(xs_r[-1])],
           "reach_area_m2": area,
           "max_lateral_in_lane_m": lat[best], "max_lateral_at_x": float(xs_r[best]),
           "longitudinal_m": float((rows_any[-1] - rows_any[0] + 1) * step) if len(rows_any) else 0.0,
           "lane_width_m": 3.5,
           "lateral_by_x": {f"{x:.2f}": w for x, w in zip(xs_r, lat)},
           "grid": ok_grid.astype(int).tolist(), "xs": xs_r.tolist(), "ys": ys_r.tolist()}
    (OUT / "reach.json").write_text(json.dumps(res))
    print("reach area", round(area, 2), "m2, lateral max", lat[best], "m at x", xs_r[best],
          "longitudinal", res["longitudinal_m"], flush=True)

elif args.mode == "fwdcam":
    # 앞유리 카메라 시점 렌더와 거리별 노면 화소 크기(카메라 행렬로 계산)
    set_sun(48, 145, 2600)
    for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/Car")):  # 버스처럼 앞이 평평한 차를 가정해 차체(보닛)는 숨김
        if pr.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(pr).MakeInvisible()
    K = K_of("CamFwd")
    res = {"cam_h_m": float(FWD_POS[2]), "hfov_deg": 100.0, "res": [W, H], "shots": [], "gsd": {}}
    for k, dist in [(1, 4.0), (2, 6.0), (4, 9.0)]:
        xc = float(SV_XS[k] - FWD_POS[0] - dist)
        car_t.Set(Gf.Vec3d(xc, LANE_Y, 0.0))
        stage.GetPrimAtPath("/World/CamFwd").GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, FWD_POS + np.array([xc, LANE_Y, 0]))))
        render(16)
        img = grab("CamFwd", settle=8)
        T = cam_pose("CamFwd")
        save(img, OUT / f"fwd_p{k}_raw.png")
        cracks = [g for g in sv_gt if g["kind"] == "crack" and g["patch"] == k]
        uv = [cc.ground_to_pixel(np.asarray(g["pts"]), K, T, 0.0006).tolist() for g in cracks]
        res["shots"].append({"patch": k, "dist_m": dist, "car_x": xc, "cracks_uv": uv,
                             "cracks_w_med_mm": [float(np.median(g["w"])) for g in cracks]})
        if not res["gsd"]:
            x0 = xc + FWD_POS[0]
            for d in (3.0, 5.0, 7.0, 10.0, 15.0):
                p = np.array([[x0 + d, LANE_Y], [x0 + d, LANE_Y + 0.1], [x0 + d + 0.1, LANE_Y]])
                q = cc.ground_to_pixel(p, K, T, 0.0006)
                res["gsd"][f"{d:.0f}"] = {"lateral_mm_per_px": float(100 / np.linalg.norm(q[1] - q[0])),
                                         "longitudinal_mm_per_px": float(100 / np.linalg.norm(q[2] - q[0])),
                                         "v_px": float(q[0][1])}
    (OUT / "fwdcam.json").write_text(json.dumps(res))
    print("gsd", {d: (round(v["lateral_mm_per_px"], 1), round(v["longitudinal_mm_per_px"], 1)) for d, v in res["gsd"].items()}, flush=True)

elif args.mode in ("stills", "video"):
    set_sun(48, 145, 2600)
    gt = load_patch(args.seed)
    set_arm(Q_STOW)
    img = settle_texture("CamInspect")
    det, K, T = perceive(img)
    moves, sealed, fails, total = execute_plan(det)
    print("det", [(round(d["w_mm"], 1), round(d["len_mm"]), d["cls"]) for d in det], "ik_fail", fails, "/", total)
    if args.mode == "stills":
        save(img, OUT / "still_inspect_raw.png")
        save(overlay(img, det, K, T), OUT / "still_inspect_overlay.png")
        # 실링 도중: 절반쯤 진행한 자세와 그때까지의 띠
        n_seal = sum(1 for m in moves if m[2])
        half, cnt, part = None, 0, []
        for q, t, on in moves:
            if on:
                cnt += 1
                part.append(t[:2])
            if cnt >= n_seal * 0.55:
                half = q
                break
        set_arm(half if half is not None else Q_READY)
        ribbon_prims([np.array(part)] if len(part) > 1 else [])
        render(30)
        for n in ("CamHero", "CamClose", "CamSide"):
            save(grab(n, settle=6), OUT / f"still_{n[3:].lower()}_mid.png")
        # 끝난 뒤: 띠 전체, 팔은 접고 하향 카메라로 확인
        ribbon_prims(sealed)
        set_arm(Q_STOW)
        render(30)
        save(grab("CamInspect", settle=10), OUT / "still_inspect_after.png")
        save(grab("CamHero", settle=6), OUT / "still_hero_after.png")
    else:
        import imageio.v2 as imageio
        vid_path = OUT / f"seal_{args.cam[3:].lower()}.mp4"
        wr = imageio.get_writer(str(vid_path), fps=30, codec="libx264", quality=8, macro_block_size=8)
        fps, done, cur = 30.0, [], []
        step = TIP_SPEED / fps
        # 정지 화면 1초 → 접은 자세에서 준비 자세로 → 실링
        for _ in range(30):
            world.step(render=True)
            wr.append_data(grab(args.cam))
        for a in np.linspace(0, 1, 45):
            set_arm((1 - a) * Q_STOW + a * Q_READY)
            world.step(render=True)
            wr.append_data(grab(args.cam))
        acc, last_t = 0.0, None
        for q, t, on in moves:
            if on:
                cur.append(t[:2])
            elif len(cur) > 1:
                done.append(np.array(cur))
                cur = []
            if on and last_t is not None:
                acc += np.linalg.norm(t[:2] - last_t[:2])
                if acc < step:
                    last_t = t
                    continue
                acc = 0.0
            last_t = t
            set_arm(q)
            ribbon_prims(done + ([np.array(cur)] if len(cur) > 1 else []))
            world.step(render=True)
            wr.append_data(grab(args.cam))
        for a in np.linspace(0, 1, 45):
            set_arm((1 - a) * moves[-1][0] + a * Q_STOW if moves else Q_STOW)
            world.step(render=True)
            wr.append_data(grab(args.cam))
        for _ in range(45):
            world.step(render=True)
            wr.append_data(grab(args.cam))
        wr.close()
        print("saved", vid_path)

print(f"done in {time.time() - t0:.0f}s", flush=True)
app.close()
