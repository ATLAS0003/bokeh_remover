import cv2
import os
import shutil
import rawpy
import numpy as np

# --- 設定項目 ---
SOURCE_DIR = "./photos"
BLUR_DIR = "./blurred_photos"
THRESHOLD = 150.0  # エリアを絞ると最高スコアは高めに出るため、少し高めに設定（要微調整）
GRID_SIZE = 5      # 縦横の分割数（5の場合、5x5=25個のエリアに分割）

def MD_grid_blur_detector():
    if not os.path.exists(BLUR_DIR):
        os.makedirs(BLUR_DIR)

    valid_extensions = ('.cr2', '.cr3', '.nef', '.jpg', '.jpeg', '.png')

    for filename in os.listdir(SOURCE_DIR):
        if filename.lower().endswith(valid_extensions):
            image_path = os.path.join(SOURCE_DIR, filename)
            ext = os.path.splitext(filename)[1].lower()

            try:
                # 画像の読み込み（RAW / 通常画像）
                if ext in ['.cr2', '.cr3', '.nef']:
                    with rawpy.imread(image_path) as raw:
                        rgb = raw.postprocess(half_size=True, use_camera_wb=True)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                else:
                    image = cv2.imread(image_path)
                    if image is None:
                        continue
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                h, w = gray.shape
                max_variance = 0.0

                # 画像をグリッド状に分割して、各エリアのスコアを計算
                for i in range(GRID_SIZE):
                    for j in range(GRID_SIZE):
                        # 各エリアの座標を計算
                        y1, y2 = int(h / GRID_SIZE * i), int(h / GRID_SIZE * (i + 1))
                        x1, x2 = int(w / GRID_SIZE * j), int(w / GRID_SIZE * (j + 1))
                        
                        crop_area = gray[y1:y2, x1:x2]
                        
                        # エリアごとのシャープさを計算
                        variance = cv2.Laplacian(crop_area, cv2.CV_64F).var()
                        
                        # 全エリアの中で「最も高いスコア」を保持
                        if variance > max_variance:
                            max_variance = variance

                # 最もシャープな場所のスコアが、しきい値を下回っていたらブレと判定
                if max_variance < THRESHOLD:
                    print(f"[ブレ検出] {filename} (最高スコア: {max_variance:.2f})")
                    shutil.move(image_path, os.path.join(BLUR_DIR, filename))
                else:
                    print(f"[判定OK] {filename} (最高スコア: {max_variance:.2f})")

            except Exception as e:
                print(f"[エラー] {filename} の処理に失敗しました: {e}")

if __name__ == "__main__":
    MD_grid_blur_detector()