"""
Raw 이미지들을 하나의 grid 이미지로 병합하는 스크립트.

실행 예:
    python scripts/create_dataset_grid.py
"""

from PIL import Image
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_IMAGES_DIR = BASE_DIR / "data" / "raw" / "images_raw"
OUTPUT_DIR = BASE_DIR / "experiments" / "report"


def create_image_grid():
    """15개 scene 이미지를 grid로 병합"""
    image_files = sorted([f for f in RAW_IMAGES_DIR.glob("scene_*.png")])
    
    if not image_files:
        print(f"이미지를 찾을 수 없습니다: {RAW_IMAGES_DIR}")
        return
    
    # 이미지 로드
    images = []
    for img_file in image_files:
        img = Image.open(img_file)
        images.append(img)
    
    # 모든 이미지 크기 통일 (가장 큰 크기에 맞춤)
    max_width = max(img.width for img in images)
    max_height = max(img.height for img in images)
    
    # 이미지 크기 통일 (비율 유지하면서 리사이즈)
    resized_images = []
    for img in images:
        # 비율 유지하면서 리사이즈
        ratio = min(max_width / img.width, max_height / img.height)
        new_width = int(img.width * ratio)
        new_height = int(img.height * ratio)
        resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # 중앙 정렬을 위한 패딩
        padded = Image.new('RGB', (max_width, max_height), (255, 255, 255))
        x_offset = (max_width - new_width) // 2
        y_offset = (max_height - new_height) // 2
        padded.paste(resized, (x_offset, y_offset))
        resized_images.append(padded)
    
    # Grid 생성 (5x3)
    grid_cols = 5
    grid_rows = 3
    grid_width = max_width * grid_cols
    grid_height = max_height * grid_rows
    
    grid_image = Image.new('RGB', (grid_width, grid_height), (255, 255, 255))
    
    for idx, img in enumerate(resized_images):
        row = idx // grid_cols
        col = idx % grid_cols
        x = col * max_width
        y = row * max_height
        grid_image.paste(img, (x, y))
    
    # 저장
    output_path = OUTPUT_DIR / "dataset_grid.jpg"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grid_image.save(output_path, "JPEG", quality=95)
    print(f"[OK] Dataset grid image saved -> {output_path}")
    
    return output_path


if __name__ == "__main__":
    create_image_grid()
