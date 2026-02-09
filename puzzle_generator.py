"""
사진 기반 퍼즐 생성기 - 코믹 낙서 버전
원본 사진에 낙서/그래피티(콧수염, 뿔, 왕관, 하트, 별, 안경 등)를 추가하여 차이점 생성
블러 없이 또렷한 낙서 스타일
"""
import cv2
import numpy as np
import random
import glob
import os


class PhotoPuzzleGenerator:
    """사진 기반 코믹 낙서 퍼즐 생성기"""
    
    # 낙서 종류
    DOODLE_TYPES = [
        'mustache',     # 콧수염
        'horns',        # 뿔
        'crown',        # 왕관
        'heart',        # 하트
        'star',         # 별
        'glasses',      # 안경
        'lightning',    # 번개
        'arrow',        # 화살표
        'spiral',       # 소용돌이
        'cat_ears',     # 고양이 귀
        'wings',        # 날개
        'halo',         # 천사 링
        'bandaid',      # 반창고
        'flower',       # 꽃
    ]
    
    # 낙서 색상 (밝고 눈에 띄는)
    DOODLE_COLORS = [
        (30, 30, 220),    # 빨강
        (220, 50, 50),    # 파랑
        (30, 180, 30),    # 초록
        (20, 200, 255),   # 노랑
        (200, 50, 200),   # 보라
        (0, 165, 255),    # 주황
        (255, 100, 180),  # 핑크
        (0, 0, 0),        # 검정
        (255, 255, 255),  # 흰색
    ]
    
    def __init__(self, assets_dir='assets', target_w=600, target_h=500):
        self.assets_dir = assets_dir
        self.target_w = target_w
        self.target_h = target_h
        
        self.image_paths = sorted(
            glob.glob(os.path.join(assets_dir, '*.jpg')) +
            glob.glob(os.path.join(assets_dir, '*.png'))
        )
        self.current_index = random.randint(0, max(0, len(self.image_paths) - 1)) if self.image_paths else 0
        
        if not self.image_paths:
            print(f"⚠️ {assets_dir}/ 폴더에 이미지가 없습니다!")
    
    def generate_puzzle(self, num_diffs=4, level=1, image_index=None):
        if not self.image_paths:
            # 폴백: 단색 배경에 낙서
            original = np.full((self.target_h, self.target_w, 3), (230, 220, 210), dtype=np.uint8)
            modified = original.copy()
            differences = []
            used = []
            for _ in range(num_diffs):
                d = self._add_random_doodle(modified, level, used)
                if d:
                    differences.append(d)
                    used.append((d['x'], d['y'], d['radius']))
            return original, modified, differences
        
        if image_index is not None:
            idx = image_index % len(self.image_paths)
        else:
            idx = self.current_index % len(self.image_paths)
            self.current_index += 1
        
        img = cv2.imread(self.image_paths[idx])
        if img is None:
            original = np.full((self.target_h, self.target_w, 3), (230, 220, 210), dtype=np.uint8)
        else:
            original = self._resize_and_crop(img)
        
        modified = original.copy()
        
        if level == 1:
            num_diffs = min(num_diffs, 3)
        elif level == 2:
            num_diffs = min(num_diffs, 5)
        else:
            num_diffs = min(num_diffs, 7)
        
        differences = []
        used_regions = []
        
        for _ in range(num_diffs):
            diff = self._add_random_doodle(modified, level, used_regions)
            if diff:
                differences.append(diff)
                used_regions.append((diff['x'], diff['y'], diff['radius']))
        
        photo_name = os.path.basename(self.image_paths[idx])
        print(f"📷 사진: {photo_name}")
        
        return original, modified, differences
    
    def _resize_and_crop(self, img):
        h, w = img.shape[:2]
        scale = max(self.target_w / w, self.target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        x_start = (new_w - self.target_w) // 2
        y_start = (new_h - self.target_h) // 2
        return resized[y_start:y_start + self.target_h, x_start:x_start + self.target_w]
    
    def _find_free_region(self, size, used_regions, margin=50):
        for _ in range(200):
            x = random.randint(margin + size, self.target_w - margin - size)
            y = random.randint(margin + size, self.target_h - margin - size)
            overlap = False
            for ux, uy, ur in used_regions:
                if np.sqrt((x - ux)**2 + (y - uy)**2) < (size + ur) * 1.3:
                    overlap = True
                    break
            if not overlap:
                return x, y
        return None, None
    
    def _add_random_doodle(self, img, level, used_regions):
        """랜덤 낙서 추가"""
        if level == 1:
            size = random.randint(25, 40)
        elif level == 2:
            size = random.randint(18, 32)
        else:
            size = random.randint(12, 22)
        
        x, y = self._find_free_region(size, used_regions)
        if x is None:
            return None
        
        doodle_type = random.choice(self.DOODLE_TYPES)
        color = random.choice(self.DOODLE_COLORS)
        thickness = max(2, size // 10)
        
        if doodle_type == 'mustache':
            self._draw_mustache(img, x, y, size, color, thickness)
        elif doodle_type == 'horns':
            self._draw_horns(img, x, y, size, color, thickness)
        elif doodle_type == 'crown':
            self._draw_crown(img, x, y, size, color, thickness)
        elif doodle_type == 'heart':
            self._draw_heart(img, x, y, size, color, thickness)
        elif doodle_type == 'star':
            self._draw_star(img, x, y, size, color, thickness)
        elif doodle_type == 'glasses':
            self._draw_glasses(img, x, y, size, color, thickness)
        elif doodle_type == 'lightning':
            self._draw_lightning(img, x, y, size, color, thickness)
        elif doodle_type == 'arrow':
            self._draw_arrow(img, x, y, size, color, thickness)
        elif doodle_type == 'spiral':
            self._draw_spiral(img, x, y, size, color, thickness)
        elif doodle_type == 'cat_ears':
            self._draw_cat_ears(img, x, y, size, color, thickness)
        elif doodle_type == 'wings':
            self._draw_wings(img, x, y, size, color, thickness)
        elif doodle_type == 'halo':
            self._draw_halo(img, x, y, size, color, thickness)
        elif doodle_type == 'bandaid':
            self._draw_bandaid(img, x, y, size, color, thickness)
        elif doodle_type == 'flower':
            self._draw_flower(img, x, y, size, color, thickness)
        
        return {
            'type': doodle_type,
            'x': x, 'y': y,
            'radius': size + 5,
            'description': doodle_type,
            'found': False,
        }
    
    # ===== 낙서 그리기 함수들 =====
    
    def _draw_mustache(self, img, x, y, s, color, t):
        """콧수염"""
        pts = np.array([
            [x - s, y],
            [x - s//2, y - s//2],
            [x, y - s//4],
            [x + s//2, y - s//2],
            [x + s, y],
            [x + s//2, y + s//3],
            [x, y + s//6],
            [x - s//2, y + s//3],
        ], np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, (0, 0, 0), max(1, t//2))
    
    def _draw_horns(self, img, x, y, s, color, t):
        """뿔 (2개)"""
        # 왼쪽 뿔
        pts_l = np.array([
            [x - s//2, y + s//2],
            [x - s, y - s],
            [x - s//4, y - s//4],
        ], np.int32)
        cv2.fillPoly(img, [pts_l], color)
        cv2.polylines(img, [pts_l], True, (0, 0, 0), max(1, t//2))
        
        # 오른쪽 뿔
        pts_r = np.array([
            [x + s//2, y + s//2],
            [x + s, y - s],
            [x + s//4, y - s//4],
        ], np.int32)
        cv2.fillPoly(img, [pts_r], color)
        cv2.polylines(img, [pts_r], True, (0, 0, 0), max(1, t//2))
    
    def _draw_crown(self, img, x, y, s, color, t):
        """왕관"""
        pts = np.array([
            [x - s, y + s//3],
            [x - s, y - s//3],
            [x - s//2, y],
            [x, y - s],
            [x + s//2, y],
            [x + s, y - s//3],
            [x + s, y + s//3],
        ], np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, (0, 0, 0), max(1, t//2))
        # 보석
        for dx in [-s//2, 0, s//2]:
            cv2.circle(img, (x + dx, y - s//4), s//6, (0, 200, 255), -1)
    
    def _draw_heart(self, img, x, y, s, color, t):
        """하트"""
        pts = []
        for angle in np.linspace(0, 2 * np.pi, 50):
            px = 16 * np.sin(angle) ** 3
            py = -(13 * np.cos(angle) - 5 * np.cos(2*angle) - 2 * np.cos(3*angle) - np.cos(4*angle))
            pts.append([int(x + px * s / 18), int(y + py * s / 18)])
        pts = np.array(pts, np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, (0, 0, 0), max(1, t//2))
    
    def _draw_star(self, img, x, y, s, color, t):
        """별"""
        pts = []
        for i in range(5):
            angle = np.radians(-90 + i * 72)
            pts.append([int(x + s * np.cos(angle)), int(y + s * np.sin(angle))])
            angle = np.radians(-90 + i * 72 + 36)
            pts.append([int(x + s * 0.4 * np.cos(angle)), int(y + s * 0.4 * np.sin(angle))])
        pts = np.array(pts, np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, (0, 0, 0), max(1, t//2))
    
    def _draw_glasses(self, img, x, y, s, color, t):
        """안경"""
        r = s // 2
        cv2.circle(img, (x - r - 2, y), r, color, t)
        cv2.circle(img, (x + r + 2, y), r, color, t)
        cv2.line(img, (x - 2, y), (x + 2, y), color, t)
        cv2.line(img, (x - r*2 - 2, y), (x - r*2 - s//3, y - s//4), color, t)
        cv2.line(img, (x + r*2 + 2, y), (x + r*2 + s//3, y - s//4), color, t)
    
    def _draw_lightning(self, img, x, y, s, color, t):
        """번개"""
        pts = np.array([
            [x, y - s],
            [x - s//3, y - s//6],
            [x + s//6, y - s//6],
            [x - s//6, y + s],
            [x + s//3, y + s//6],
            [x - s//6, y + s//6],
        ], np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, (0, 0, 0), max(1, t//2))
    
    def _draw_arrow(self, img, x, y, s, color, t):
        """화살표"""
        angle = random.uniform(0, 2 * np.pi)
        dx = int(s * np.cos(angle))
        dy = int(s * np.sin(angle))
        # 몸통
        cv2.line(img, (x - dx, y - dy), (x + dx, y + dy), color, t + 1)
        # 화살촉
        head_angle1 = angle + np.radians(150)
        head_angle2 = angle - np.radians(150)
        h_len = s * 0.4
        cv2.line(img, (x + dx, y + dy),
                (int(x + dx + h_len * np.cos(head_angle1)),
                 int(y + dy + h_len * np.sin(head_angle1))), color, t + 1)
        cv2.line(img, (x + dx, y + dy),
                (int(x + dx + h_len * np.cos(head_angle2)),
                 int(y + dy + h_len * np.sin(head_angle2))), color, t + 1)
    
    def _draw_spiral(self, img, x, y, s, color, t):
        """소용돌이"""
        pts = []
        for i in range(60):
            angle = i * 0.3
            r = s * 0.05 * i
            px = int(x + r * np.cos(angle))
            py = int(y + r * np.sin(angle))
            pts.append((px, py))
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i+1], color, t)
    
    def _draw_cat_ears(self, img, x, y, s, color, t):
        """고양이 귀"""
        # 왼쪽 귀
        pts_l = np.array([
            [x - s, y + s//2],
            [x - s//2, y - s],
            [x, y + s//4],
        ], np.int32)
        cv2.fillPoly(img, [pts_l], color)
        # 안쪽 핑크
        inner_l = np.array([
            [x - s + s//4, y + s//4],
            [x - s//2, y - s//2],
            [x - s//6, y + s//6],
        ], np.int32)
        cv2.fillPoly(img, [inner_l], (150, 150, 255))
        
        # 오른쪽 귀
        pts_r = np.array([
            [x, y + s//4],
            [x + s//2, y - s],
            [x + s, y + s//2],
        ], np.int32)
        cv2.fillPoly(img, [pts_r], color)
        inner_r = np.array([
            [x + s//6, y + s//6],
            [x + s//2, y - s//2],
            [x + s - s//4, y + s//4],
        ], np.int32)
        cv2.fillPoly(img, [inner_r], (150, 150, 255))
    
    def _draw_wings(self, img, x, y, s, color, t):
        """날개"""
        # 왼쪽 날개
        cv2.ellipse(img, (x - s//2, y), (s, s//2), 30, 0, 360, color, t)
        # 오른쪽 날개
        cv2.ellipse(img, (x + s//2, y), (s, s//2), -30, 0, 360, color, t)
    
    def _draw_halo(self, img, x, y, s, color, t):
        """천사 링"""
        cv2.ellipse(img, (x, y - s//2), (s, s//3), 0, 0, 360, (0, 215, 255), t + 1)
        cv2.ellipse(img, (x, y - s//2), (s - 2, s//3 - 2), 0, 0, 360, (0, 255, 255), max(1, t - 1))
    
    def _draw_bandaid(self, img, x, y, s, color, t):
        """반창고"""
        angle = random.randint(-30, 30)
        # 바깥 사각형
        rect_pts = cv2.boxPoints(((x, y), (s * 2, s * 0.7), angle)).astype(np.int32)
        cv2.fillPoly(img, [rect_pts], (180, 210, 240))
        cv2.polylines(img, [rect_pts], True, (120, 160, 200), max(1, t//2))
        # 가운데 거즈
        inner = cv2.boxPoints(((x, y), (s * 0.6, s * 0.5), angle)).astype(np.int32)
        cv2.fillPoly(img, [inner], (200, 220, 245))
        # 구멍
        cv2.circle(img, (x - s//6, y), 2, (120, 160, 200), -1)
        cv2.circle(img, (x + s//6, y), 2, (120, 160, 200), -1)
    
    def _draw_flower(self, img, x, y, s, color, t):
        """꽃"""
        petal_color = color
        # 꽃잎 5개
        for i in range(5):
            angle = np.radians(i * 72 - 90)
            px = int(x + s * 0.5 * np.cos(angle))
            py = int(y + s * 0.5 * np.sin(angle))
            cv2.circle(img, (px, py), s // 3, petal_color, -1)
        # 가운데
        cv2.circle(img, (x, y), s // 4, (0, 200, 255), -1)
        cv2.circle(img, (x, y), s // 4, (0, 150, 200), max(1, t//2))
    
    def get_image_count(self):
        return len(self.image_paths)


# ===== 독립 테스트 =====
if __name__ == "__main__":
    import sys
    
    print("=" * 50)
    print(" PhotoPuzzleGenerator 독립 테스트 (코믹 낙서)")
    print(" 아무 키: 다음 사진")
    print(" 'q' 키: 종료")
    print("=" * 50)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.join(script_dir, 'assets')
    
    gen = PhotoPuzzleGenerator(assets_dir=assets_dir, target_w=600, target_h=500)
    print(f"📷 로드된 사진: {gen.get_image_count()}장\n")
    
    while True:
        original, modified, diffs = gen.generate_puzzle(num_diffs=4, level=2)
        
        debug_orig = original.copy()
        for d in diffs:
            cv2.circle(debug_orig, (d['x'], d['y']), d['radius'], (0, 0, 255), 2)
        
        combined = np.hstack([debug_orig, modified])
        cv2.putText(combined, "ORIGINAL (debug)", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "MODIFIED (find doodles!)", (620, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        print(f"\n차이점 {len(diffs)}개:")
        for i, d in enumerate(diffs):
            print(f"  {i+1}. [{d['type']}] at ({d['x']}, {d['y']})")
        
        cv2.imshow("Photo Puzzle Test", combined)
        
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
    
    cv2.destroyAllWindows()
    print("✅ 테스트 종료")
