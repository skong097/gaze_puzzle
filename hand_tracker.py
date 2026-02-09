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
    INDEX_FINGER_MCP = 5       # 검지 MCP
    MIDDLE_FINGER_TIP = 12     # 중지 끝
    MIDDLE_FINGER_MCP = 9      # 중지 MCP
    PINKY_MCP = 17             # 새끼 MCP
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
        
        # 손바닥/손등 판별
        self.is_palm = False          # 현재 손바닥이 보이는지
        
        # 플립 제스처 상태 머신
        import time
        self.flip_state = 'idle'      # idle → palm_ready → flipped
        self.flip_palm_start = 0      # 손바닥 보이기 시작 시각
        self.flip_triggered = False   # 플립 제스처 발동 여부
        self.flip_cooldown = 0        # 쿨다운 타이머
        self.PALM_HOLD_TIME = 0.5     # 손바닥 유지 시간
        self.FLIP_COOLDOWN = 1.5      # 연속 발동 방지 쿨다운
        
        # 주먹 제스처 (Restart)
        self.fist_start = 0
        self.fist_triggered = False
        self.fist_cooldown = 0
        self.FIST_HOLD_TIME = 1.5     # 주먹 1.5초 유지
        self.FIST_COOLDOWN = 2.0
        
        # 검지+중지 교차 제스처 (Quit)
        self.cross_start = 0
        self.cross_triggered = False
        self.cross_cooldown = 0
        self.CROSS_HOLD_TIME = 2.0    # 교차 2초 유지 (실수 방지)
        self.CROSS_COOLDOWN = 2.0
    
    def process_frame(self, frame):
        """
        프레임에서 검지 끝 좌표 추출
        
        Returns:
            cursor_pos: (x, y) 검지 끝 픽셀 좌표
            is_pointing: 검지 포인팅 제스처 여부
            hand_landmarks: 전체 랜드마크 (디버그용)
            detected: 손 감지 여부
        """
        import time
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        
        if not results.multi_hand_landmarks:
            self.is_pointing = False
            self.is_palm = False
            self._update_flip_gesture(False, False)
            self._update_fist_gesture(False)
            self._update_cross_gesture(False)
            return None, False, None, False
        
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # 검지 끝 좌표
        tip = hand_landmarks.landmark[self.INDEX_FINGER_TIP]
        x, y = int(tip.x * w), int(tip.y * h)
        
        # 포인팅 제스처 판별
        self.is_pointing = self._check_pointing(hand_landmarks)
        
        # 손바닥/손등 판별
        self.is_palm = self._check_palm(hand_landmarks)
        
        # 제스처 업데이트
        self._update_flip_gesture(self.is_palm, True)
        self._update_fist_gesture(self._check_fist(hand_landmarks))
        self._update_cross_gesture(self._check_cross(hand_landmarks))
        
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
    
    def _check_palm(self, landmarks):
        """
        손바닥/손등 판별 (외적 방향으로)
        거울 모드(flip) 기준: 손바닥이 카메라를 향하면 True
        """
        wrist = landmarks.landmark[self.WRIST]
        middle_mcp = landmarks.landmark[self.MIDDLE_FINGER_MCP]
        index_mcp = landmarks.landmark[self.INDEX_FINGER_MCP]
        pinky_mcp = landmarks.landmark[self.PINKY_MCP]
        
        # 벡터1: 손목 → 중지 MCP (손가락 방향)
        v1 = np.array([middle_mcp.x - wrist.x, middle_mcp.y - wrist.y])
        # 벡터2: 검지 MCP → 새끼 MCP (손 가로 방향)
        v2 = np.array([pinky_mcp.x - index_mcp.x, pinky_mcp.y - index_mcp.y])
        
        # 2D 외적 (z 성분)
        cross_z = v1[0] * v2[1] - v1[1] * v2[0]
        
        # 거울 모드에서: cross_z > 0 이면 손바닥
        return cross_z > 0
    
    def _update_flip_gesture(self, is_palm, detected):
        """
        플립 제스처 상태 머신
        idle → (손바닥 0.5초 유지) → palm_ready → (손등으로 전환) → flipped!
        """
        import time
        now = time.time()
        
        # 쿨다운 중이면 무시
        if now < self.flip_cooldown:
            self.flip_triggered = False
            return
        
        self.flip_triggered = False
        
        if not detected:
            self.flip_state = 'idle'
            return
        
        if self.flip_state == 'idle':
            if is_palm:
                self.flip_state = 'palm_hold'
                self.flip_palm_start = now
        
        elif self.flip_state == 'palm_hold':
            if not is_palm:
                # 손바닥 유지 안 됨 → 리셋
                self.flip_state = 'idle'
            elif now - self.flip_palm_start >= self.PALM_HOLD_TIME:
                # 0.5초 유지 완료 → 준비!
                self.flip_state = 'palm_ready'
        
        elif self.flip_state == 'palm_ready':
            if not is_palm:
                # 손등으로 전환됨 → 플립 발동!
                self.flip_triggered = True
                self.flip_state = 'idle'
                self.flip_cooldown = now + self.FLIP_COOLDOWN
                print("👋 플립 제스처 감지!")
    
    def get_flip_triggered(self):
        """플립 제스처가 발동되었는지 반환 (1회성)"""
        triggered = self.flip_triggered
        self.flip_triggered = False
        return triggered
    
    def get_flip_state_label(self):
        """현재 플립 상태 라벨 (디버그/UI용)"""
        import time
        if time.time() < self.flip_cooldown:
            return ""
        if self.flip_state == 'palm_hold':
            return "PALM..."
        elif self.flip_state == 'palm_ready':
            return "FLIP NOW!"
        return ""
    
    # ===== 주먹 제스처 (Restart) =====
    
    def _check_fist(self, landmarks):
        """
        주먹 쥐기 판별: 4개 손가락 TIP이 PIP보다 아래(접혀있음)
        """
        finger_tips = [8, 12, 16, 20]    # 검지, 중지, 약지, 새끼 TIP
        finger_pips = [6, 10, 14, 18]    # 검지, 중지, 약지, 새끼 PIP
        
        all_folded = True
        for tip_idx, pip_idx in zip(finger_tips, finger_pips):
            if landmarks.landmark[tip_idx].y < landmarks.landmark[pip_idx].y:
                all_folded = False
                break
        
        return all_folded
    
    def _update_fist_gesture(self, is_fist):
        """주먹 유지 타이머"""
        import time
        now = time.time()
        
        if now < self.fist_cooldown:
            self.fist_triggered = False
            return
        
        self.fist_triggered = False
        
        if is_fist:
            if self.fist_start == 0:
                self.fist_start = now
            elif now - self.fist_start >= self.FIST_HOLD_TIME:
                self.fist_triggered = True
                self.fist_start = 0
                self.fist_cooldown = now + self.FIST_COOLDOWN
                print("👊 주먹 제스처 감지! (Restart)")
        else:
            self.fist_start = 0
    
    def get_fist_triggered(self):
        """주먹 제스처 발동 여부"""
        triggered = self.fist_triggered
        self.fist_triggered = False
        return triggered
    
    def get_fist_progress(self):
        """주먹 유지 진행률 (0~1)"""
        import time
        if self.fist_start == 0 or time.time() < self.fist_cooldown:
            return 0.0
        return min((time.time() - self.fist_start) / self.FIST_HOLD_TIME, 1.0)
    
    # ===== 검지+중지 교차 제스처 (Quit) =====
    
    def _check_cross(self, landmarks):
        """
        검지+중지 교차 판별:
        검지와 중지가 펴져 있고, 나머지 접혀있고, 검지 TIP.x > 중지 TIP.x (교차)
        """
        # 검지, 중지 펴져있는지
        index_ext = landmarks.landmark[8].y < landmarks.landmark[6].y
        middle_ext = landmarks.landmark[12].y < landmarks.landmark[10].y
        
        # 약지, 새끼 접혀있는지
        ring_folded = landmarks.landmark[16].y > landmarks.landmark[14].y
        pinky_folded = landmarks.landmark[20].y > landmarks.landmark[18].y
        
        if not (index_ext and middle_ext and ring_folded and pinky_folded):
            return False
        
        # 교차 확인: 검지 TIP이 중지 TIP을 넘어감
        # 거울 모드에서: 검지 TIP.x와 중지 TIP.x 비교
        index_tip_x = landmarks.landmark[8].x
        middle_tip_x = landmarks.landmark[12].x
        index_mid_x = landmarks.landmark[7].x  # 검지 DIP
        middle_mid_x = landmarks.landmark[11].x  # 중지 DIP
        
        # TIP에서 교차: 검지 TIP이 중지 쪽으로 넘어감
        # (기본 상태에서는 검지 TIP.x < 중지 TIP.x 이지만 교차하면 역전)
        tip_crossed = index_tip_x > middle_tip_x
        mid_normal = index_mid_x < middle_mid_x  # DIP 레벨에서는 정상 순서
        
        return tip_crossed and mid_normal
    
    def _update_cross_gesture(self, is_cross):
        """교차 유지 타이머"""
        import time
        now = time.time()
        
        if now < self.cross_cooldown:
            self.cross_triggered = False
            return
        
        self.cross_triggered = False
        
        if is_cross:
            if self.cross_start == 0:
                self.cross_start = now
            elif now - self.cross_start >= self.CROSS_HOLD_TIME:
                self.cross_triggered = True
                self.cross_start = 0
                self.cross_cooldown = now + self.CROSS_COOLDOWN
                print("🤞 교차 제스처 감지! (Quit)")
        else:
            self.cross_start = 0
    
    def get_cross_triggered(self):
        """교차 제스처 발동 여부"""
        triggered = self.cross_triggered
        self.cross_triggered = False
        return triggered
    
    def get_cross_progress(self):
        """교차 유지 진행률 (0~1)"""
        import time
        if self.cross_start == 0 or time.time() < self.cross_cooldown:
            return 0.0
        return min((time.time() - self.cross_start) / self.CROSS_HOLD_TIME, 1.0)
    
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
        
        # 플립 제스처 상태 표시
        flip_label = self.get_flip_state_label()
        if flip_label:
            color = (0, 255, 255) if flip_label == "FLIP NOW!" else (200, 200, 0)
            cv2.putText(frame, flip_label, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 주먹 진행률 표시
        fist_prog = self.get_fist_progress()
        if fist_prog > 0:
            cv2.putText(frame, f"FIST {int(fist_prog*100)}%", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)
        
        # 교차 진행률 표시
        cross_prog = self.get_cross_progress()
        if cross_prog > 0:
            cv2.putText(frame, f"CROSS {int(cross_prog*100)}%", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2)
        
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
