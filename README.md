# crackseal-sim

도로 균열을 포트홀이 되기 전에 찾고 메울 수 있는지 NVIDIA Isaac Sim 5.1로 해 본 가상 실험입니다.

*Feasibility experiments in NVIDIA Isaac Sim 5.1 for finding road cracks from a vehicle camera and sealing them with a truck-mounted robot arm before they turn into potholes.*

| 로봇 팔이 차로를 가로지르는 균열을 따라 메움 | 하향 카메라로 찾은 균열(하늘색) |
|---|---|
| ![작업 트럭과 로봇 팔](docs/robot_hero.jpg) | ![균열 인식 결과](docs/trial_overlay.jpg) |
| ![옆에서 본 실링](docs/robot_side.jpg) | ![주행하며 노면을 찍는 탐지 차량](docs/survey_car.jpg) |

요약 영상(52초): https://youtu.be/AqsKZ_4jKtI

## 무엇을 따져 봤나

지자체 도로 예방정비 아이디어(시 차량 카메라로 균열을 찾고, 봄과 가을에 묶어 메우고, 겨울 뒤 다시 확인)를 실제 도로에 내놓기 전에, 두 가지를 가상 도로에서 먼저 시험했습니다.

- 눈(탐지). 차에 단 값싼 카메라로 달리면서 균열을 찾을 수 있나? 폭까지 잴 수 있나?
- 손(실링). 작업 트럭 뒤에 얹은 협동로봇 팔(UR10e)이 하향 카메라로 균열을 다시 찾아 노즐로 따라갈 수 있나? 차로 폭 전체에 닿나? 트럭이 비뚤게 서면 어떻게 되나?

실험 결과로 계획을 고친 것이 이 저장소의 요점입니다. 앞유리 카메라로는 폭을 잴 수 없다는 결과가 나와서 "달리면서는 위치만 찾고 폭은 멈춰서 잰다"로 바꿨습니다. 팔이 한 번에 차로 폭의 69%에만 닿아서 "트럭을 옆으로 옮겨 두 번 선다"로 바꿨습니다.

## 결과

모든 숫자는 `sim/out/*.json`에 있고, 아래 스크립트로 다시 만들 수 있습니다.

| 실험 | 결과 | 파일 |
|---|---|---|
| 노즐이 균열을 덮은 비율(무작위 균열과 조명 40회, 노즐 경로 ±20 mm 안에 균열 폭 전체) | 96% | `trials_summary.json` |
| 맨홀, 차선, 이미 메운 띠를 섞은 30회 | 덮음 95%, 균열 아닌 곳 실링 0 mm | `trials_distractors_summary.json` |
| 3.5 m 차로를 가로지르는 균열에 팔이 닿는 폭 | 정차 1번 69%, 좌우 0.6 m씩 옮겨 2번 100% | `reach_lane.json` |
| 정차 오차(앞뒤와 좌우 ±15 cm, 방향 ±3°, 무작위 4,000번) | 평균 97.5%, 하위 5% 93%, 같은 쪽 최대 오차 81% | `reach_robust.json` |
| 카메라와 팔의 위치 맞춤 오차(가장 나쁜 방향) | 10 mm까지 95%, 15 mm면 32% | `calib_offset.json` |
| 앞유리 카메라(높이 1.3 m, 화각 100°) 6 m 앞 | 화소 하나가 진행 방향 약 36 mm, 1\~17 mm 균열이 모두 1.5\~2.8화소 선이라 굵기로 구별 불가 | `fwdcam_lines.json` |
| 하향 카메라 폭 측정(정지) | 폭 오차 중앙값 1.8 mm. 주행 번짐을 넣어도 셔터 1/2,000초까지는 정지 때와 같은 7곳 중 6곳을 찾음(폭 오차는 2.8 mm로 커짐) | `blur_summary.json` |
| 시간당 실링 길이(노즐 10 cm/s 등 가정값) | 균열 약 130 m | `robot_throughput.json` |

## 직접 만든 것과 받아 온 것

커밋이 하나뿐이라 만든 과정은 기록에 없습니다. `sim/` 아래의 스크립트 열한 개(균열 생성, 인식, 노즐 경로, 평가, 도달과 오차 분석)와 `sim/out/`의 결과 json은 이 저장소에서 만든 것입니다. UR10e 모델과 운동학 설정은 Isaac Sim 기본 에셋을 불러와 씁니다.

## 한계

결과를 읽을 때 꼭 같이 봐야 합니다.

- 균열은 컴퓨터로 만든 선형 균열이라 실제보다 또렷합니다(거북등 균열은 없음).
- 로봇 팔은 역기구학으로 계산한 자세를 재생할 뿐입니다. 차량 진동, 팔의 흔들림, 실링재 흐름은 없습니다.
- 인식은 학습 없는 규칙 기반 영상 처리(방향별 골짜기 응답, 이력 문턱, 길쭉한 덩어리, 골격 순서)입니다. 실제 장비라면 학습한 분할 모델을 쓸 것입니다.
- 주행 번짐은 정지 영상에 계산으로 입힌 것입니다(센서 잡음, 롤링 셔터 없음).
- 시간당 실링 길이는 정차 횟수만 실험값이고 나머지는 가정값입니다.

## 구성

```
sim/
  crackseal_core.py     Isaac 없는 부분: 아스팔트와 균열 생성, 인식, 노즐 경로, 평가, 균열 등급(classify_crack)
  crack_sim.py          Isaac Sim 본체 (--mode preview|trials|stills|video|survey|reach|fwdcam)
  summarize_trials.py   trials.json → trials_summary.json
  survey_map.py         주행 탐지 평가와 지도 그림
  survey_blur.py        셔터별 주행 번짐 실험 (Isaac 없이)
  fwdcam_measure.py     앞유리 카메라 선 굵기 측정 (Isaac 없이)
  reach_lane.py         차로 폭 도달 (Isaac 없이)
  reach_robust.py       정차 오차 몬테카를로 (Isaac 없이)
  calib_offset.py       위치 맞춤 오차 허용 (Isaac 없이)
  robot_throughput.py   시간당 실링 길이 (Isaac 없이)
  test_core_offline.py  Isaac 없이 인식 파이프라인 점검
  out/                  실험 결과 json
docs/                   README 그림
```

균열을 로봇이 메울지, 사람에게 넘길지, 두고 볼지는 `crackseal_core.classify_crack` 한 함수에 모아 두었습니다(기본값: 폭 3\~20 mm만 실링). 기술이 아니라 정책 판단이라 따로 뺐습니다.

## 실행

Isaac Sim 없이 도는 분석은 일반 파이썬 환경에서 됩니다.

```bash
pip install -r requirements.txt
python sim/reach_robust.py        # → sim/out/reach_robust.json
python sim/calib_offset.py        # → sim/out/calib_offset.json
python sim/summarize_trials.py    # trials.json 요약
python sim/test_core_offline.py /tmp/crackseal_check
```

렌더링이 필요한 실험은 Isaac Sim 5.1(RTX GPU 필요)에 딸린 파이썬으로 돌립니다.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
python sim/crack_sim.py --mode trials --trials 40                 # 손: 무작위 40회
python sim/crack_sim.py --mode trials --trials 30 --distractors   # 손: 방해물 섞기
python sim/crack_sim.py --mode reach                              # 팔 도달 격자 → reach_lane.py, reach_robust.py
python sim/crack_sim.py --mode survey --save_frames --out out_exp # 눈: 주행 탐지 → survey_blur.py out_exp
python sim/crack_sim.py --mode fwdcam --out out_exp               # 눈: 앞유리 시점 → fwdcam_measure.py out_exp
```

UR10e 모델과 운동학 설정은 Isaac Sim 기본 에셋에서 불러오므로 이 저장소에 들어 있지 않습니다. 그림 속 한글은 Noto Sans CJK 글꼴(`/usr/share/fonts/opentype/noto/`)을 쓰고, 없으면 기본 글꼴로 넘어갑니다.

## 라이선스

MIT. 자세한 내용은 [LICENSE](LICENSE)를 보세요. Isaac Sim과 UR10e 에셋은 NVIDIA의 라이선스를 따릅니다.
