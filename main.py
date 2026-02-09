"""
숨은 그림 찾기 게임 - 검지 포인팅 버전
전체화면(1280x720) + 웹캠 PIP + 검지로 차이점 찾기
"""
import cv2
import numpy as np
import time
from hand_tracker import HandTracker
from puzzle_generator import PhotoPuzzleGenerator


class PuzzleGame:
    """숨은 그림 찾기 게임 메인 클래스"""
    
    # 화면 설정
    SCREEN_W = 1280
    SCREEN_H = 720
    INFO_BAR_H = 60
    GAME_AREA_H = 660  # 720 - 60
    IMAGE_W = 600
    IMAGE_H = 500
    PIP_W = 200
    PIP_H = 150
    
    # 게임 설정
    DWELL_TIME = 0.8       # 차이점 위 0.8초 유지 시 발견
    HIT_RADIUS_BONUS = -5  # 판정 범위를 도형보다 약간 좁게
    
    # 색상
    COLOR_BG = (35, 35, 45)
    COLOR_INFO_BG = (25, 25, 35)
    COLOR_TEXT = (230, 230, 230)
    COLOR_ACCENT = (80, 200, 255)
    COLOR_FOUND = (80, 230, 80)
    COLOR_CURSOR = (0, 255, 0)
    COLOR_CURSOR_IDLE = (0, 165, 255)
    COLOR_DWELL = (0, 255, 255)
    
    def __init__(self):
        self.tracker = HandTracker(smoothing=0.4)
        # assets 폴더를 스크립트 기준으로 찾기
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        assets_dir = os.path.join(script_dir, 'assets')
        
        self.generator = PhotoPuzzleGenerator(assets_dir=assets_dir,
                                               target_w=self.IMAGE_W, target_h=self.IMAGE_H)
        
        # 게임 상태
        self.level = 1
        self.score = 0
        self.original = None
        self.modified = None
        self.differences = []
        self.found_count = 0
        self.total_diffs = 0
        
        # 타이머
        self.start_time = 0
        self.elapsed = 0
        
        # Dwell (응시 유지) 판정
        self.dwell_target = None     # 현재 가리키고 있는 차이점 인덱스
        self.dwell_start = 0         # 가리키기 시작 시각
        self.dwell_progress = 0.0    # 0~1 진행률
        
        # 게임 진행 상태
        self.state = 'ready'  # ready, playing, clear, gameover
        
        # 슬라이드쇼 (대기 화면용)
        self.slideshow_images = self._load_slideshow()
        self.slideshow_index = 0
        self.slideshow_last_change = time.time()
        self.slideshow_interval = 2.5  # 초
        
        # 이미지 위치 (화면 내)
        self.orig_x = 20
        self.orig_y = self.INFO_BAR_H + (self.GAME_AREA_H - self.IMAGE_H) // 2
        self.mod_x = self.IMAGE_W + 60
        self.mod_y = self.orig_y
        
        # 축하 파티클 시스템
        self.particles = []
        self.clear_time = 0  # 클리어 시점
        
        # 게임 모드
        self.mode = 'beginner'  # 'beginner' / 'intermediate'
    
    def new_puzzle(self):
        """새 퍼즐 생성"""
        num_diffs = 3 + self.level
        
        self.original, self.modified, self.differences = \
            self.generator.generate_puzzle(num_diffs=num_diffs, level=self.level, mode=self.mode)
        
        self.found_count = 0
        self.total_diffs = len(self.differences)
        self.start_time = time.time()
        self.dwell_target = None
        self.dwell_start = 0
        self.dwell_progress = 0.0
        self.state = 'playing'
        
        mode_label = "초급" if self.mode == 'beginner' else "중급"
        print(f"\n🎮 [{mode_label}] Level {self.level} 시작! 차이점 {self.total_diffs}개를 찾으세요!")
        for i, d in enumerate(self.differences):
            print(f"   {i+1}. {d['description']}")
    
    def check_hit(self, screen_x, screen_y):
        """
        화면 좌표가 변형 이미지의 차이점 위에 있는지 확인
        
        Returns:
            diff_index: 해당 차이점 인덱스 (없으면 -1)
        """
        # 변형 이미지 영역 내인지 확인
        rel_x = screen_x - self.mod_x
        rel_y = screen_y - self.mod_y
        
        if rel_x < 0 or rel_x >= self.IMAGE_W or rel_y < 0 or rel_y >= self.IMAGE_H:
            return -1
        
        # 차이점과의 거리 확인
        for i, diff in enumerate(self.differences):
            if diff['found']:
                continue
            dist = np.sqrt((rel_x - diff['x']) ** 2 + (rel_y - diff['y']) ** 2)
            if dist < diff['radius'] + self.HIT_RADIUS_BONUS:
                return i
        
        return -1
    
    def update_dwell(self, diff_index):
        """Dwell (응시 유지) 업데이트"""
        if diff_index >= 0:
            if self.dwell_target == diff_index:
                # 같은 차이점 계속 가리키는 중
                elapsed = time.time() - self.dwell_start
                self.dwell_progress = min(elapsed / self.DWELL_TIME, 1.0)
                
                if self.dwell_progress >= 1.0:
                    # 발견!
                    self.differences[diff_index]['found'] = True
                    self.found_count += 1
                    self.dwell_target = None
                    self.dwell_progress = 0.0
                    print(f"   ✅ 발견! {self.differences[diff_index]['description']} ({self.found_count}/{self.total_diffs})")
                    
                    if self.found_count >= self.total_diffs:
                        self.state = 'clear'
                        self.elapsed = time.time() - self.start_time
                        self.clear_time = time.time()
                        self._spawn_celebration()
                        print(f"\n🎉 Level {self.level} 클리어! ({self.elapsed:.1f}초)")
            else:
                # 새로운 차이점을 가리키기 시작
                self.dwell_target = diff_index
                self.dwell_start = time.time()
                self.dwell_progress = 0.0
        else:
            # 차이점 밖으로 나감
            self.dwell_target = None
            self.dwell_progress = 0.0
    
    def render(self, frame, cursor_screen, is_pointing):
        """게임 화면 렌더링"""
        screen = np.full((self.SCREEN_H, self.SCREEN_W, 3), self.COLOR_BG, dtype=np.uint8)
        
        # ===== 상단 정보바 =====
        cv2.rectangle(screen, (0, 0), (self.SCREEN_W, self.INFO_BAR_H), self.COLOR_INFO_BG, -1)
        
        if self.state == 'playing':
            elapsed = time.time() - self.start_time
            timer_text = f"Time: {elapsed:.1f}s"
        elif self.state == 'clear':
            timer_text = f"Time: {self.elapsed:.1f}s"
        else:
            timer_text = "Time: --"
        
        cv2.putText(screen, timer_text, (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_ACCENT, 2)
        
        cv2.putText(screen, f"Found: {self.found_count}/{self.total_diffs}", (300, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_FOUND, 2)
        
        cv2.putText(screen, f"Level: {self.level}", (580, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_TEXT, 2)
        
        # 모드 표시
        mode_label = "EASY" if self.mode == 'beginner' else "MEDIUM"
        mode_color = (0, 200, 100) if self.mode == 'beginner' else (0, 140, 255)
        cv2.putText(screen, mode_label, (750, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
        
        cv2.putText(screen, f"Score: {self.score}", (900, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_ACCENT, 2)
        
        # 조작 안내
        # 조작 안내 (우측 상단, 2번째 줄)
        cv2.putText(screen, "Flip:Next  Fist:Restart  Cross:Quit  [M]:Mode",
                   (self.SCREEN_W - 470, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1)
        
        # ===== 원본 이미지 =====
        if self.original is not None:
            # 라벨
            cv2.putText(screen, "ORIGINAL", (self.orig_x + 240, self.orig_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLOR_TEXT, 2)
            # 이미지
            screen[self.orig_y:self.orig_y + self.IMAGE_H,
                   self.orig_x:self.orig_x + self.IMAGE_W] = self.original
            # 테두리
            cv2.rectangle(screen,
                         (self.orig_x - 2, self.orig_y - 2),
                         (self.orig_x + self.IMAGE_W + 2, self.orig_y + self.IMAGE_H + 2),
                         (100, 100, 100), 2)
        
        # ===== 변형 이미지 =====
        if self.modified is not None:
            cv2.putText(screen, "FIND DIFFERENCES!", (self.mod_x + 180, self.mod_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLOR_ACCENT, 2)
            
            mod_display = self.modified.copy()
            
            # 발견된 차이점에 초록 원 표시
            for diff in self.differences:
                if diff['found']:
                    cv2.circle(mod_display, (diff['x'], diff['y']),
                             diff['radius'], (80, 230, 80), 3)
                    cv2.putText(mod_display, "OK", (diff['x'] - 12, diff['y'] + 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 230, 80), 2)
            
            screen[self.mod_y:self.mod_y + self.IMAGE_H,
                   self.mod_x:self.mod_x + self.IMAGE_W] = mod_display
            
            cv2.rectangle(screen,
                         (self.mod_x - 2, self.mod_y - 2),
                         (self.mod_x + self.IMAGE_W + 2, self.mod_y + self.IMAGE_H + 2),
                         (100, 100, 100), 2)
        
        # ===== Dwell 진행 표시 (커서에 작은 링으로만) =====
        if self.dwell_target is not None and cursor_screen and self.state == 'playing':
            cx, cy = cursor_screen
            angle = int(self.dwell_progress * 360)
            cv2.ellipse(screen, (cx, cy), (12, 12), -90, 0, angle, self.COLOR_DWELL, 2)
        
        # ===== 커서 표시 =====
        if cursor_screen and self.state == 'playing':
            cx, cy = cursor_screen
            color = self.COLOR_CURSOR if is_pointing else self.COLOR_CURSOR_IDLE
            cv2.circle(screen, (cx, cy), 8, color, -1)
            cv2.circle(screen, (cx, cy), 12, color, 2)
        
        # ===== 웹캠 PIP (하단 가운데) =====
        if frame is not None:
            pip = cv2.resize(frame, (self.PIP_W, self.PIP_H))
            pip_x = (self.SCREEN_W - self.PIP_W) // 2
            pip_y = self.SCREEN_H - self.PIP_H - 10
            screen[pip_y:pip_y + self.PIP_H, pip_x:pip_x + self.PIP_W] = pip
            cv2.rectangle(screen, (pip_x - 2, pip_y - 2),
                         (pip_x + self.PIP_W + 2, pip_y + self.PIP_H + 2),
                         self.COLOR_ACCENT, 2)
            cv2.putText(screen, "CAMERA", (pip_x + 60, pip_y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_ACCENT, 1)
        
        # ===== 상태별 오버레이 =====
        if self.state == 'ready':
            # 슬라이드쇼 표시
            if self.slideshow_images:
                now = time.time()
                if now - self.slideshow_last_change >= self.slideshow_interval:
                    self.slideshow_index = (self.slideshow_index + 1) % len(self.slideshow_images)
                    self.slideshow_last_change = now
                
                slide = self.slideshow_images[self.slideshow_index]
                # 양쪽에 동일 이미지 표시
                screen[self.orig_y:self.orig_y + self.IMAGE_H,
                       self.orig_x:self.orig_x + self.IMAGE_W] = slide
                screen[self.mod_y:self.mod_y + self.IMAGE_H,
                       self.mod_x:self.mod_x + self.IMAGE_W] = slide
                # 테두리
                cv2.rectangle(screen,
                             (self.orig_x - 2, self.orig_y - 2),
                             (self.orig_x + self.IMAGE_W + 2, self.orig_y + self.IMAGE_H + 2),
                             (100, 100, 100), 2)
                cv2.rectangle(screen,
                             (self.mod_x - 2, self.mod_y - 2),
                             (self.mod_x + self.IMAGE_W + 2, self.mod_y + self.IMAGE_H + 2),
                             (100, 100, 100), 2)
                # 사진 번호
                cv2.putText(screen,
                           f"{self.slideshow_index + 1} / {len(self.slideshow_images)}",
                           (self.SCREEN_W // 2 - 30, self.orig_y + self.IMAGE_H + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            
            self._draw_overlay(screen, "SPOT THE DIFFERENCE!",
                             "Wave palm then flip to start!", self.COLOR_ACCENT)
        
        elif self.state == 'clear':
            # 축하 파티클 렌더링
            self._update_and_draw_particles(screen)
            
            bonus = max(0, 100 - int(self.elapsed))
            self._draw_overlay(screen,
                             f"LEVEL {self.level} CLEAR!",
                             f"Time: {self.elapsed:.1f}s  |  Flip to next level!",
                             self.COLOR_FOUND)
        
        return screen
    
    def _spawn_celebration(self):
        """축하 파티클 생성 — 축포 + 별 + 하트"""
        import random
        self.particles = []
        
        # 축포 발사 위치 (좌, 중, 우 3곳에서)
        launch_points = [
            (100, self.SCREEN_H),
            (self.SCREEN_W // 2, self.SCREEN_H),
            (self.SCREEN_W - 100, self.SCREEN_H),
        ]
        
        colors = [
            (80, 200, 255),   # 노랑
            (80, 255, 80),    # 초록
            (255, 100, 100),  # 파랑
            (100, 100, 255),  # 빨강
            (255, 100, 255),  # 핑크
            (0, 200, 255),    # 주황
            (255, 255, 100),  # 시안
            (150, 100, 255),  # 보라
        ]
        
        shapes = ['circle', 'star', 'heart', 'square', 'diamond']
        
        for lx, ly in launch_points:
            for _ in range(40):
                angle = random.uniform(-3.14, 0)  # 위쪽으로
                speed = random.uniform(4, 14)
                self.particles.append({
                    'x': float(lx + random.randint(-30, 30)),
                    'y': float(ly),
                    'vx': speed * np.cos(angle) + random.uniform(-2, 2),
                    'vy': speed * np.sin(angle) - random.uniform(2, 6),
                    'size': random.randint(4, 12),
                    'color': random.choice(colors),
                    'shape': random.choice(shapes),
                    'life': random.uniform(2.0, 4.0),
                    'born': time.time(),
                    'gravity': random.uniform(0.08, 0.15),
                    'rotation': random.uniform(0, 360),
                    'rot_speed': random.uniform(-5, 5),
                })
    
    def _update_and_draw_particles(self, screen):
        """파티클 업데이트 + 렌더링"""
        now = time.time()
        alive = []
        
        for p in self.particles:
            age = now - p['born']
            if age > p['life']:
                continue
            
            # 물리 업데이트
            p['vy'] += p['gravity']
            p['x'] += p['vx']
            p['y'] += p['vy']
            p['rotation'] += p['rot_speed']
            
            # 알파 (서서히 사라짐)
            alpha = max(0, 1.0 - age / p['life'])
            
            x, y = int(p['x']), int(p['y'])
            s = int(p['size'] * alpha)
            if s < 1 or x < 0 or x >= self.SCREEN_W or y < 0 or y >= self.SCREEN_H:
                alive.append(p)
                continue
            
            # 색상에 알파 적용
            color = tuple(int(c * alpha) for c in p['color'])
            
            if p['shape'] == 'circle':
                cv2.circle(screen, (x, y), s, color, -1)
            
            elif p['shape'] == 'star':
                pts = []
                for i in range(5):
                    a = np.radians(p['rotation'] + i * 72)
                    pts.append([int(x + s * np.cos(a)), int(y + s * np.sin(a))])
                    a = np.radians(p['rotation'] + i * 72 + 36)
                    pts.append([int(x + s * 0.4 * np.cos(a)), int(y + s * 0.4 * np.sin(a))])
                cv2.fillPoly(screen, [np.array(pts, np.int32)], color)
            
            elif p['shape'] == 'heart':
                pts = []
                for a in np.linspace(0, 2 * np.pi, 20):
                    px = 16 * np.sin(a) ** 3
                    py = -(13 * np.cos(a) - 5 * np.cos(2*a) - 2 * np.cos(3*a) - np.cos(4*a))
                    pts.append([int(x + px * s / 16), int(y + py * s / 16)])
                cv2.fillPoly(screen, [np.array(pts, np.int32)], color)
            
            elif p['shape'] == 'square':
                half = s
                angle = np.radians(p['rotation'])
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                corners = []
                for dx, dy in [(-half, -half), (half, -half), (half, half), (-half, half)]:
                    rx = int(x + dx * cos_a - dy * sin_a)
                    ry = int(y + dx * sin_a + dy * cos_a)
                    corners.append([rx, ry])
                cv2.fillPoly(screen, [np.array(corners, np.int32)], color)
            
            elif p['shape'] == 'diamond':
                pts = np.array([
                    [x, y - s], [x + s, y], [x, y + s], [x - s, y]
                ], np.int32)
                cv2.fillPoly(screen, [pts], color)
            
            alive.append(p)
        
        self.particles = alive
    
    def _load_slideshow(self):
        """대기 화면용 슬라이드쇼 이미지 로드"""
        images = []
        for path in self.generator.image_paths:
            img = cv2.imread(path)
            if img is not None:
                resized = self.generator._resize_and_crop(img)
                images.append(resized)
        return images
    
    def _draw_overlay(self, screen, title, subtitle, color):
        """반투명 오버레이 표시"""
        overlay = screen.copy()
        cv2.rectangle(overlay, (200, 250), (1080, 470), (20, 20, 30), -1)
        cv2.addWeighted(overlay, 0.85, screen, 0.15, 0, screen)
        
        cv2.rectangle(screen, (200, 250), (1080, 470), color, 3)
        
        cv2.putText(screen, title, (320, 340),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        cv2.putText(screen, subtitle, (340, 420),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLOR_TEXT, 2)
    
    def run(self):
        """게임 메인 루프"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 웹캠을 열 수 없습니다.")
            return
        
        cv2.namedWindow("Spot the Difference", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Spot the Difference", self.SCREEN_W, self.SCREEN_H)
        
        print("=" * 50)
        print(" 🎮 숨은 그림 찾기 - 검지 포인팅")
        print(" 👋 손바닥→뒤집기 = 새 게임/다음 레벨")
        print(" 👊 주먹 쥐기(1.5초) = 재시작")
        print(" 🤞 검지+중지 교차(2초) = 종료")
        print(" [M] 모드 전환 (초급 ↔ 중급)")
        print(" [N]/[R]/[Q] 키도 동작")
        print("=" * 50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]
            
            # 검지 추적
            cursor_pos, is_pointing, hand_landmarks, detected = \
                self.tracker.process_frame(frame)
            
            # 디버그 그리기 (PIP용)
            frame = self.tracker.draw_debug(frame, cursor_pos, is_pointing, hand_landmarks)
            
            # 검지 → 게임 화면 좌표 변환
            cursor_screen = None
            if cursor_pos and detected and is_pointing:
                cursor_screen = self.tracker.cursor_to_screen(
                    cursor_pos, frame_w, frame_h, self.SCREEN_W, self.SCREEN_H)
            
            # 게임 로직
            if self.state == 'playing' and cursor_screen and is_pointing:
                diff_idx = self.check_hit(cursor_screen[0], cursor_screen[1])
                self.update_dwell(diff_idx)
            elif self.state == 'playing':
                self.dwell_target = None
                self.dwell_progress = 0.0
            
            # 플립 제스처 감지 → 다음 퍼즐 (ready/clear 상태에서만)
            if self.tracker.get_flip_triggered():
                if self.state in ('ready', 'clear'):
                    if self.state == 'clear':
                        self.score += max(0, 100 - int(self.elapsed)) + self.found_count * 20
                        self.level += 1
                    self.new_puzzle()
            
            # 주먹 제스처 감지 → 재시작 (playing 상태에서만)
            if self.tracker.get_fist_triggered():
                if self.state == 'playing':
                    self.new_puzzle()
            
            # 교차 제스처 감지 → 종료
            if self.tracker.get_cross_triggered():
                break
            
            # 렌더링
            screen = self.render(frame, cursor_screen, is_pointing)
            cv2.imshow("Spot the Difference", screen)
            
            # 키 입력
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('n'):
                if self.state == 'clear':
                    self.score += max(0, 100 - int(self.elapsed)) + self.found_count * 20
                    self.level += 1
                self.new_puzzle()
            elif key == ord('r'):
                self.new_puzzle()
            elif key == ord('m'):
                # 모드 전환
                if self.mode == 'beginner':
                    self.mode = 'intermediate'
                else:
                    self.mode = 'beginner'
                mode_label = "초급(낙서)" if self.mode == 'beginner' else "중급(YOLO)"
                print(f"🔄 모드 전환: {mode_label}")
                self.level = 1
                self.new_puzzle()
        
        cap.release()
        cv2.destroyAllWindows()
        self.tracker.release()
        print(f"\n최종 점수: {self.score}")
        print("✅ 게임 종료")


if __name__ == "__main__":
    game = PuzzleGame()
    game.run()
