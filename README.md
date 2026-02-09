# 🎮 Spot the Difference — 검지 포인팅 숨은그림찾기

MediaPipe Hands 기반 검지 포인팅으로 사진 속 코믹 낙서를 찾는 게임

## 📁 파일 구조

```
gaze_puzzle/
├── main.py               # 게임 실행 진입점
├── hand_tracker.py        # MediaPipe Hands 검지 추적 모듈
├── puzzle_generator.py    # 사진 기반 코믹 낙서 퍼즐 생성기
├── requirements.txt       # Python 패키지 목록
├── README.md
└── assets/                # 퍼즐 사진 (jpg/png)
    ├── 01_marathon.jpg
    ├── 02_hobbit_door.jpg
    └── ...
```

## 🔧 환경 설정

```bash
cd gaze_puzzle
python3 -m venv gaze_venv
source gaze_venv/bin/activate
pip install -r requirements.txt
```

## ▶️ 실행

```bash
source gaze_venv/bin/activate
python main.py
```

## 🎮 조작법

| 입력 | 동작 |
|------|------|
| 검지 포인팅 | 변형 그림의 낙서를 가리키기 (0.8초 유지 → 발견!) |
| N 키 | 새 게임 / 다음 레벨 |
| R 키 | 현재 레벨 재시작 |
| Q 키 | 종료 |

## 🖼️ 사진 추가

`assets/` 폴더에 jpg 또는 png 파일을 넣으면 자동으로 게임에 반영됩니다.

## 🎨 코믹 낙서 종류 (14종)

콧수염, 뿔, 왕관, 하트, 별, 안경, 번개, 화살표, 소용돌이, 고양이 귀, 날개, 천사 링, 반창고, 꽃

## 📊 난이도

| 레벨 | 차이점 수 | 낙서 크기 |
|------|---------|---------|
| 1 | 3~4개 | 큼 (25~40px) |
| 2 | 4~6개 | 중간 (18~32px) |
| 3+ | 5~8개 | 작음 (12~22px) |
