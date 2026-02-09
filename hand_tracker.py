"""
손 포인팅 추적 모듈 - MediaPipe Hands 기반
검지 손가락 끝(INDEX_FINGER_TIP) 좌표로 커서 이동
"""
import cv2
import numpy as np
import mediapipe as mp


class HandTracker:
    """MediaPipe Hands 기반 검지 포인팅 추적기"""
    
    # MediaPipe Hands 랜드마크 인덱스
    INDEX_FINGER_TIP = 8       # 검지 끝
    INDEX_FINGER_DIP = 7       # 검지 두번째 마디
    INDEX_FINGER_PIP = 6       # 검지 세번째 마디
    MIDDLE_FINGER_TIP = 12     # 중지 끝
    THUMB_TIP = 4              # 엄지 끝
    WRIST = 0                  # 손목
    
    def __init__(self, smoothing=0.4, max_hands=1):
        """
        Args:
            smoothing: 좌표 스무딩 계수 (0~1, 클수록 빠른 반응)
            max_hands: 최대 감지 손 수
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        self.smoothing = smoothing
        self.prev_pos = None
        
        # 포인팅 상태
        self.is_pointing = False
    
    def process_frame(self, frame):
        """
        프레임에서 검지 끝 좌표 추출
        
        Returns:
            cursor_pos: (x, y) 검지 끝 픽셀 좌표
            is_pointing: 검지 포인팅 제스처 여부
            hand_landmarks: 전체 랜드마크 (디버그용)
            detected: 손 감지 여부
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        
        if not results.multi_hand_landmarks:
            self.is_pointing = False
            return None, False, None, False
        
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # 검지 끝 좌표
        tip = hand_landmarks.landmark[self.INDEX_FINGER_TIP]
        x, y = int(tip.x * w), int(tip.y * h)
        
        # 포인팅 제스처 판별
        self.is_pointing = self._check_pointing(hand_landmarks)
        
        # 스무딩 (EMA)
        pos = np.array([x, y], dtype=np.float64)
        if self.prev_pos is not None:
            pos = self.prev_pos * (1 - self.smoothing) + pos * self.smoothing
        self.prev_pos = pos
        
        return (int(pos[0]), int(pos[1])), self.is_pointing, hand_landmarks, True
    
    def _check_pointing(self, landmarks):
        """
        포인팅 제스처 판별
        검지가 펴져 있고, 중지가 접혀 있으면 포인팅
        """
        index_extended = landmarks.landmark[self.INDEX_FINGER_TIP].y < \
                        landmarks.landmark[self.INDEX_FINGER_PIP].y
        
        middle_folded = landmarks.landmark[self.MIDDLE_FINGER_TIP].y > \
                       landmarks.landmark[self.INDEX_FINGER_PIP].y
        
        return index_extended and middle_folded
    
    def cursor_to_screen(self, cursor_pos, frame_w, frame_h, screen_w, screen_h):
        """
        검지 좌표 → 화면 좌표 변환
        """
        x, y = cursor_pos
        
        margin = 0.15
        x_min = frame_w * margin
        x_max = frame_w * (1 - margin)
        y_min = frame_h * margin
        y_max = frame_h * (1 - margin)
        
        nx = np.clip((x - x_min) / (x_max - x_min), 0, 1)
        ny = np.clip((y - y_min) / (y_max - y_min), 0, 1)
        
        sx = int(nx * screen_w)
        sy = int(ny * screen_h)
        
        return (sx, sy)
    
    def draw_debug(self, frame, cursor_pos, is_pointing, hand_landmarks):
        """디버그 시각화"""
        h, w = frame.shape[:2]
        
        if hand_landmarks is not None:
            self.mp_draw.draw_landmarks(
                frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=(200, 200, 200), thickness=1, circle_radius=2),
                self.mp_draw.DrawingSpec(color=(255, 200, 0), thickness=2),
            )
        
        if cursor_pos:
            cx, cy = cursor_pos
            
            if is_pointing:
                color = (0, 255, 0)    # 초록: 포인팅 중
                label = "POINTING"
            else:
                color = (0, 165, 255)  # 주황: 손 감지, 비포인팅
                label = "HAND"
            
            cv2.circle(frame, (cx, cy), 15, color, 3)
            cv2.line(frame, (cx - 10, cy), (cx + 10, cy), color, 2)
            cv2.line(frame, (cx, cy - 10), (cx, cy + 10), color, 2)
            
            cv2.putText(frame, f"{label} ({cx}, {cy})",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            cv2.putText(frame, "Hand not detected - show your hand!",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return frame
    
    def release(self):
        """리소스 해제"""
        self.hands.close()


# ===== 독립 테스트 =====
if __name__ == "__main__":
    print("=" * 50)
    print(" HandTracker 독립 테스트 (MediaPipe Hands)")
    print(" 검지로 포인팅하여 커서를 움직여 보세요")
    print(" 초록 커서: 포인팅 중 (검지만 펴기)")
    print(" 주황 커서: 손 감지, 비포인팅")
    print(" 'q' 키: 종료")
    print("=" * 50)
    
    tracker = HandTracker(smoothing=0.4)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 웹캠을 열 수 없습니다.")
        exit(1)
    
    game_w, game_h = 400, 400
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        frame_h, frame_w = frame.shape[:2]
        
        cursor_pos, is_pointing, hand_landmarks, detected = tracker.process_frame(frame)
        frame = tracker.draw_debug(frame, cursor_pos, is_pointing, hand_landmarks)
        
        # 게임 영역 (우측 하단)
        game_area = np.ones((game_h, game_w, 3), dtype=np.uint8) * 40
        cv2.putText(game_area, "Game Area", (120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        
        targets = [(100, 150), (300, 200), (200, 320)]
        for tx, ty in targets:
            cv2.circle(game_area, (tx, ty), 30, (100, 100, 255), 2)
        
        if cursor_pos and detected:
            sx, sy = tracker.cursor_to_screen(cursor_pos, frame_w, frame_h, game_w, game_h)
            
            cursor_color = (0, 255, 0) if is_pointing else (0, 165, 255)
            cv2.circle(game_area, (sx, sy), 10, cursor_color, -1)
            cv2.circle(game_area, (sx, sy), 15, cursor_color, 2)
            
            if is_pointing:
                for tx, ty in targets:
                    dist = np.sqrt((sx - tx) ** 2 + (sy - ty) ** 2)
                    if dist < 30:
                        cv2.circle(game_area, (tx, ty), 30, (0, 255, 0), -1)
                        cv2.putText(game_area, "HIT!", (tx - 20, ty + 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        x_offset = frame_w - game_w - 10
        y_offset = frame_h - game_h - 10
        frame[y_offset:y_offset + game_h, x_offset:x_offset + game_w] = game_area
        cv2.rectangle(frame, (x_offset, y_offset),
                     (x_offset + game_w, y_offset + game_h), (255, 255, 255), 2)
        
        cv2.imshow("Hand Tracker Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    tracker.release()
    print("✅ 테스트 종료")
