# MediaPipe YOLO Pinch Detect

웹캠에서 두 가지 AI 기능을 함께 실행하는 실험 프로젝트입니다.

- MediaPipe Hands: 엄지와 검지를 붙이는 제스처를 감지하고 화면에 원을 생성합니다.
- YOLO detect: 카메라 프레임에서 `eye`, `nose`, `mouth`, `hand`를 탐지해 박스를 표시합니다.

## 실행 방법

1. Python 패키지를 설치합니다.

```bash
python3 -m pip install -r requirements.txt
```

2. 학습된 YOLO 모델을 `outputs/yolo-best.pt` 위치에 둡니다.

3. 서버를 실행합니다.

```bash
./start-yolo-mediapipe.sh
```

4. 브라우저에서 엽니다.

```text
http://localhost:8000/index.html
```

## 구조

- `outputs/index.html`: MediaPipe Hands와 YOLO 탐지 결과를 함께 보여주는 웹 페이지
- `outputs/mediapipe-pinch-circles.html`: 같은 웹 페이지의 기존 파일명 호환본
- `work/run_yolo_app.py`: 정적 HTML 서버와 `/detect` YOLO API를 함께 제공하는 Python 서버
- `start-yolo-mediapipe.sh`: 로컬 실행 스크립트

## 참고

`*.pt` 모델 파일은 용량이 크고 GitHub 일반 저장소에 바로 올리기 애매해서 `.gitignore`에 포함했습니다. 모델까지 공유하려면 GitHub Releases나 Git LFS를 사용하는 편이 좋습니다.
