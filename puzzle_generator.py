"""
사진 기반 퍼즐 생성기
초급: 코믹 낙서 (콧수염, 뿔, 왕관 등)
중급: YOLO 객체 감지 → 같은 카테고리 오브젝트 복제/변형하여 삽입
"""
import cv2
import numpy as np
import random
import glob
import os


class PhotoPuzzleGenerator:
    """사진 기반 퍼즐 생성기 (초급/중급)"""
    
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
        
        # YOLO 모델 (중급 모드용, 필요 시 로드)
        self.yolo_model = None
    
    def generate_puzzle(self, num_diffs=4, level=1, image_index=None, mode='beginner'):
        """
        퍼즐 생성
        mode: 'beginner' (코믹 낙서) / 'intermediate' (YOLO 객체 복제)
        """
        if not self.image_paths:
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
        
        if mode == 'intermediate':
            # 중급: YOLO 객체 복제
            differences = self._generate_yolo_diffs(original, modified, num_diffs)
            # YOLO로 부족하면 사진 영역 복제/변형으로 보충
            if len(differences) < num_diffs:
                for d in differences:
                    used_regions.append((d['x'], d['y'], d['radius']))
                for _ in range(num_diffs - len(differences)):
                    d = self._add_photo_diff(original, modified, level, used_regions)
                    if d:
                        differences.append(d)
                        used_regions.append((d['x'], d['y'], d['radius']))
        else:
            # 초급: 코믹 낙서
            for _ in range(num_diffs):
                diff = self._add_random_doodle(modified, level, used_regions)
                if diff:
                    differences.append(diff)
                    used_regions.append((diff['x'], diff['y'], diff['radius']))
        
        photo_name = os.path.basename(self.image_paths[idx])
        print(f"📷 사진: {photo_name} ({mode})")
        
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
    
    # ===== 중급: YOLO 객체 복제 =====
    
    def _load_yolo(self):
        """YOLO 모델 lazy 로드"""
        if self.yolo_model is None:
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO('yolov8n.pt')  # nano 모델 (빠름)
                print("✅ YOLO 모델 로드 완료")
            except ImportError:
                print("⚠️ ultralytics 미설치! → pip install ultralytics")
                print("   초급 모드(낙서)로 대체합니다.")
                return False
            except Exception as e:
                print(f"⚠️ YOLO 로드 실패: {e}")
                return False
        return True
    
    def _generate_yolo_diffs(self, original, modified, num_diffs):
        """YOLO로 객체 감지 후 복제/변형하여 차이점 생성"""
        if not self._load_yolo():
            return []
        
        # YOLO 추론
        results = self.yolo_model(original, verbose=False)
        if not results or len(results[0].boxes) == 0:
            print("   YOLO: 감지된 객체 없음")
            return []
        
        boxes = results[0].boxes
        detections = []
        
        for i in range(len(boxes)):
            conf = float(boxes.conf[i])
            if conf < 0.4:
                continue
            
            x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i]]
            w, h = x2 - x1, y2 - y1
            
            # 너무 작거나 너무 큰 객체 제외
            if w < 20 or h < 20 or w > self.target_w * 0.6 or h > self.target_h * 0.6:
                continue
            
            cls_id = int(boxes.cls[i])
            cls_name = self.yolo_model.names[cls_id]
            
            detections.append({
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'w': w, 'h': h,
                'conf': conf,
                'cls': cls_name,
                'cx': (x1 + x2) // 2,
                'cy': (y1 + y2) // 2,
            })
        
        if not detections:
            print("   YOLO: 적합한 객체 없음")
            return []
        
        print(f"   YOLO: {len(detections)}개 객체 감지 ({', '.join(d['cls'] for d in detections[:5])})")
        
        # 변형 방식 선택하여 차이점 생성
        differences = []
        random.shuffle(detections)
        used_regions = []
        
        for det in detections:
            if len(differences) >= num_diffs:
                break
            
            # 변형 방식 랜덤 선택
            diff_type = random.choice(['clone_shift', 'clone_flip', 'clone_scale', 'remove'])
            
            diff = None
            if diff_type == 'clone_shift':
                diff = self._yolo_clone_shift(original, modified, det, used_regions)
            elif diff_type == 'clone_flip':
                diff = self._yolo_clone_flip(original, modified, det, used_regions)
            elif diff_type == 'clone_scale':
                diff = self._yolo_clone_scale(original, modified, det, used_regions)
            elif diff_type == 'remove':
                diff = self._yolo_remove(original, modified, det, used_regions)
            
            if diff:
                differences.append(diff)
                used_regions.append((diff['x'], diff['y'], diff['radius']))
        
        return differences
    
    def _find_paste_location(self, det, used_regions, margin=30):
        """객체를 붙여넣을 빈 위치 찾기"""
        w, h = det['w'], det['h']
        
        for _ in range(100):
            x = random.randint(margin, self.target_w - w - margin)
            y = random.randint(margin, self.target_h - h - margin)
            cx, cy = x + w // 2, y + h // 2
            
            # 원본 객체와 겹치지 않는지
            if abs(cx - det['cx']) < w and abs(cy - det['cy']) < h:
                continue
            
            # 기존 차이점과 겹치지 않는지
            overlap = False
            for ux, uy, ur in used_regions:
                if np.sqrt((cx - ux)**2 + (cy - uy)**2) < (max(w, h)//2 + ur) * 1.2:
                    overlap = True
                    break
            
            if not overlap:
                return x, y
        
        return None, None
    
    def _seamless_paste(self, modified, patch, x, y):
        """Seamless cloning으로 자연스럽게 합성"""
        h_p, w_p = patch.shape[:2]
        cx, cy = x + w_p // 2, y + h_p // 2
        
        # 대상 영역이 화면 내인지 확인
        if cx <= 0 or cy <= 0 or cx >= self.target_w or cy >= self.target_h:
            return False
        if y < 0 or x < 0 or y + h_p > self.target_h or x + w_p > self.target_w:
            return False
        
        # 마스크 (타원형)
        mask = np.zeros((h_p, w_p), dtype=np.uint8)
        cv2.ellipse(mask, (w_p//2, h_p//2), (w_p//2 - 2, h_p//2 - 2), 0, 0, 360, 255, -1)
        
        try:
            result = cv2.seamlessClone(patch, modified, mask, (cx, cy), cv2.NORMAL_CLONE)
            modified[:] = result
            return True
        except:
            # seamlessClone 실패 시 직접 붙여넣기
            modified[y:y+h_p, x:x+w_p] = patch
            return True
    
    def _yolo_clone_shift(self, original, modified, det, used_regions):
        """객체를 다른 위치에 복제"""
        x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
        patch = original[y1:y2, x1:x2].copy()
        
        px, py = self._find_paste_location(det, used_regions)
        if px is None:
            return None
        
        if self._seamless_paste(modified, patch, px, py):
            cx, cy = px + det['w'] // 2, py + det['h'] // 2
            return {
                'type': 'clone_shift',
                'x': cx, 'y': cy,
                'radius': max(det['w'], det['h']) // 2 + 5,
                'description': f"{det['cls']} 복제",
                'found': False,
            }
        return None
    
    def _yolo_clone_flip(self, original, modified, det, used_regions):
        """객체를 좌우 반전하여 다른 위치에 복제"""
        x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
        patch = original[y1:y2, x1:x2].copy()
        patch = cv2.flip(patch, 1)  # 좌우 반전
        
        px, py = self._find_paste_location(det, used_regions)
        if px is None:
            return None
        
        if self._seamless_paste(modified, patch, px, py):
            cx, cy = px + det['w'] // 2, py + det['h'] // 2
            return {
                'type': 'clone_flip',
                'x': cx, 'y': cy,
                'radius': max(det['w'], det['h']) // 2 + 5,
                'description': f"{det['cls']} 반전 복제",
                'found': False,
            }
        return None
    
    def _yolo_clone_scale(self, original, modified, det, used_regions):
        """객체를 크기 변형하여 다른 위치에 복제"""
        x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
        patch = original[y1:y2, x1:x2].copy()
        
        # 크기 변형 (70~90% 축소)
        scale = random.uniform(0.7, 0.9)
        new_w = max(15, int(det['w'] * scale))
        new_h = max(15, int(det['h'] * scale))
        patch = cv2.resize(patch, (new_w, new_h))
        
        # 위치 찾기 (축소된 크기 기준)
        small_det = det.copy()
        small_det['w'] = new_w
        small_det['h'] = new_h
        
        px, py = self._find_paste_location(small_det, used_regions)
        if px is None:
            return None
        
        if self._seamless_paste(modified, patch, px, py):
            cx, cy = px + new_w // 2, py + new_h // 2
            return {
                'type': 'clone_scale',
                'x': cx, 'y': cy,
                'radius': max(new_w, new_h) // 2 + 5,
                'description': f"{det['cls']} 축소 복제",
                'found': False,
            }
        return None
    
    def _yolo_remove(self, original, modified, det, used_regions):
        """객체 제거 (inpainting)"""
        h, w = modified.shape[:2]
        x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
        
        # 마스크 생성 (객체 영역)
        mask = np.zeros((h, w), dtype=np.uint8)
        cx, cy = det['cx'], det['cy']
        rw, rh = det['w'] // 2 - 3, det['h'] // 2 - 3
        cv2.ellipse(mask, (cx, cy), (rw, rh), 0, 0, 360, 255, -1)
        
        # inpainting
        modified[:] = cv2.inpaint(modified, mask, 10, cv2.INPAINT_TELEA)
        
        return {
            'type': 'remove',
            'x': cx, 'y': cy,
            'radius': max(det['w'], det['h']) // 2 + 5,
            'description': f"{det['cls']} 제거",
            'found': False,
        }
    
    # ===== 중급 보충: 사진 영역 복제/변형 =====
    
    PHOTO_DIFF_TYPES = ['region_clone', 'region_remove', 'region_color', 'region_flip', 'texture_swap']
    
    def _add_photo_diff(self, original, modified, level, used_regions):
        """사진 영역을 복제/변형하여 차이점 생성 (코믹 낙서 없이)"""
        if level == 1:
            patch_size = random.randint(35, 55)
        elif level == 2:
            patch_size = random.randint(25, 40)
        else:
            patch_size = random.randint(18, 30)
        
        diff_type = random.choice(self.PHOTO_DIFF_TYPES)
        
        if diff_type == 'region_clone':
            return self._photo_region_clone(original, modified, patch_size, used_regions)
        elif diff_type == 'region_remove':
            return self._photo_region_remove(modified, patch_size, used_regions)
        elif diff_type == 'region_color':
            return self._photo_region_color(modified, patch_size, used_regions)
        elif diff_type == 'region_flip':
            return self._photo_region_flip(modified, patch_size, used_regions)
        elif diff_type == 'texture_swap':
            return self._photo_texture_swap(original, modified, patch_size, used_regions)
        
        return None
    
    def _photo_find_free(self, size, used_regions, margin=40):
        """빈 영역 찾기"""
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
    
    def _photo_region_clone(self, original, modified, size, used_regions):
        """사진 내 특정 영역을 다른 위치에 seamless clone"""
        h, w = modified.shape[:2]
        
        # 소스 영역 (텍스처가 있는 곳 선택 - 분산이 높은 영역)
        best_src = None
        best_var = 0
        for _ in range(30):
            sx = random.randint(size + 5, w - size - 5)
            sy = random.randint(size + 5, h - size - 5)
            patch = original[sy-size:sy+size, sx-size:sx+size]
            var = np.var(patch)
            if var > best_var:
                best_var = var
                best_src = (sx, sy)
        
        if best_src is None or best_var < 100:
            return None
        
        sx, sy = best_src
        patch = original[sy-size:sy+size, sx-size:sx+size].copy()
        
        # 타겟 위치
        tx, ty = self._photo_find_free(size, used_regions)
        if tx is None:
            return None
        
        # seamless clone
        mask = np.zeros((size*2, size*2), dtype=np.uint8)
        cv2.ellipse(mask, (size, size), (size-3, size-3), 0, 0, 360, 255, -1)
        
        try:
            result = cv2.seamlessClone(patch, modified, mask, (tx, ty), cv2.NORMAL_CLONE)
            modified[:] = result
        except:
            return None
        
        return {
            'type': 'region_clone',
            'x': tx, 'y': ty,
            'radius': size + 3,
            'description': '영역 복제',
            'found': False,
        }
    
    def _photo_region_remove(self, modified, size, used_regions):
        """사진 내 영역을 inpainting으로 제거"""
        x, y = self._photo_find_free(size, used_regions)
        if x is None:
            return None
        
        h, w = modified.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (x, y), (size-3, size-3), 0, 0, 360, 255, -1)
        modified[:] = cv2.inpaint(modified, mask, 12, cv2.INPAINT_TELEA)
        
        return {
            'type': 'region_remove',
            'x': x, 'y': y,
            'radius': size + 3,
            'description': '영역 제거',
            'found': False,
        }
    
    def _photo_region_color(self, modified, size, used_regions):
        """사진 내 영역의 색조를 미묘하게 변경"""
        x, y = self._photo_find_free(size, used_regions)
        if x is None:
            return None
        
        x1 = max(0, x - size)
        y1 = max(0, y - size)
        x2 = min(self.target_w, x + size)
        y2 = min(self.target_h, y + size)
        
        region = modified[y1:y2, x1:x2].copy()
        
        # 원형 마스크
        mask = np.zeros(region.shape[:2], dtype=np.uint8)
        cx, cy = x - x1, y - y1
        cv2.ellipse(mask, (cx, cy), (size-3, size-3), 0, 0, 360, 255, -1)
        
        # 색조 변경
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV).astype(np.int16)
        hue_shift = random.choice([12, 18, 25, -12, -18, -25])
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + random.randint(-25, 25), 0, 255)
        shifted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        # 마스크 적용
        mask_3ch = cv2.merge([mask, mask, mask]) / 255.0
        blended = (shifted * mask_3ch + region * (1 - mask_3ch)).astype(np.uint8)
        modified[y1:y2, x1:x2] = blended
        
        return {
            'type': 'region_color',
            'x': x, 'y': y,
            'radius': size + 3,
            'description': '색조 변경',
            'found': False,
        }
    
    def _photo_region_flip(self, modified, size, used_regions):
        """사진 내 영역을 부분 좌우반전"""
        x, y = self._photo_find_free(size, used_regions)
        if x is None:
            return None
        
        x1 = max(0, x - size)
        y1 = max(0, y - size)
        x2 = min(self.target_w, x + size)
        y2 = min(self.target_h, y + size)
        
        region = modified[y1:y2, x1:x2].copy()
        flipped = cv2.flip(region, 1)
        
        mask = np.zeros(region.shape[:2], dtype=np.uint8)
        cx, cy = x - x1, y - y1
        cv2.ellipse(mask, (cx, cy), (size-3, size-3), 0, 0, 360, 255, -1)
        
        mask_3ch = cv2.merge([mask, mask, mask]) / 255.0
        blended = (flipped * mask_3ch + region * (1 - mask_3ch)).astype(np.uint8)
        modified[y1:y2, x1:x2] = blended
        
        return {
            'type': 'region_flip',
            'x': x, 'y': y,
            'radius': size + 3,
            'description': '부분 반전',
            'found': False,
        }
    
    def _photo_texture_swap(self, original, modified, size, used_regions):
        """두 영역의 텍스처를 교환"""
        h, w = modified.shape[:2]
        
        # 타겟 위치
        tx, ty = self._photo_find_free(size, used_regions)
        if tx is None:
            return None
        
        # 소스 위치 (멀리)
        sx, sy = None, None
        for _ in range(50):
            _sx = random.randint(size + 5, w - size - 5)
            _sy = random.randint(size + 5, h - size - 5)
            dist = np.sqrt((_sx - tx)**2 + (_sy - ty)**2)
            if dist > size * 4:
                sx, sy = _sx, _sy
                break
        if sx is None:
            return None
        
        # 소스 패치 추출
        src_patch = original[sy-size:sy+size, sx-size:sx+size].copy()
        
        # seamless clone
        mask = np.zeros((size*2, size*2), dtype=np.uint8)
        cv2.ellipse(mask, (size, size), (size-3, size-3), 0, 0, 360, 255, -1)
        
        try:
            result = cv2.seamlessClone(src_patch, modified, mask, (tx, ty), cv2.NORMAL_CLONE)
            modified[:] = result
        except:
            return None
        
        return {
            'type': 'texture_swap',
            'x': tx, 'y': ty,
            'radius': size + 3,
            'description': '텍스처 교환',
            'found': False,
        }
    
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
