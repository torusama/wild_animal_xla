"""Color formulas ported from source/24127318.py in 24127318_Lab01.zip.

Brightness uses signed arithmetic so the slider also supports darkening.
Histogram counting is vectorized; the grayscale, CDF and rounding are Lab01's.
The original misspelling ``constract`` is retained for traceability.
"""
import math

import numpy as np
from PIL import Image


# Tăng giảm độ sáng và chặn giá trị trong khoảng hợp lệ.
def brightness(img_2D, bright_num):
    # Dùng số có dấu để giảm sáng không bị tràn như uint16.
    res = img_2D.astype(float) + bright_num
    return np.clip(res, 0, 255).astype(np.uint8)


# Điều chỉnh độ tương phản theo công thức Lab01.
def constract(img_2D, factor):
    res = (img_2D.astype(float) - 128) * factor + 128
    return np.clip(res, 0, 255).astype(np.uint8)


# Biến đổi logarithm theo công thức Lab01.
def logarithm_trans(img_2D):
    res = (255 / math.log(1 + 255)) * np.log1p(img_2D.astype(float))
    return np.clip(res, 0, 255).astype(np.uint8)


# Cân bằng histogram ảnh xám bằng CDF của Lab01.
def histogram_equa(img_2D):
    gray = np.asarray(Image.fromarray(img_2D).convert('L'))
    # Đếm histogram như vòng lặp Lab01 nhưng nhanh hơn trên frame video.
    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    histogram /= gray.size
    for i in range(1, len(histogram)):
        histogram[i] += histogram[i - 1]
    lut = np.rint(255 * histogram).astype(np.uint8)
    return lut[gray]
