"""Lab 01 formulas adapted to signed arithmetic, RGB and a fixed video canvas.

Order: contrast, brightness, saturation, log, Lab01 grayscale equalization,
flip, affine transform, resize, Gaussian, median. Defaults are identity.
"""
from dataclasses import dataclass
from numbers import Real
import cv2
import numpy as np
from .lab01_color import brightness, constract, logarithm_trans, histogram_equa


@dataclass(frozen=True)
class FilterConfig:
    brightness: int = 0
    contrast: float = 1.0
    saturation: float = 1.0
    logarithm: bool = False
    equalize: bool = False
    flip: bool = False
    rotation: float = 0.0
    translate_x: float = 0.0
    translate_y: float = 0.0
    scale: float = 1.0
    resize: float = 1.0
    interpolation: str = 'bilinear'
    gaussian: int = 1
    median: int = 1

    # Kiểm tra miền giá trị và kiểu dữ liệu của filter.
    def __post_init__(self):
        # Chặn cấu hình sai trước khi tạo các tác vụ nền.
        for name in ('brightness', 'contrast', 'saturation', 'rotation',
                     'translate_x', 'translate_y', 'scale', 'resize'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
        if not -255 <= self.brightness <= 255 or self.contrast < 0 or self.saturation < 0:
            raise ValueError('Invalid color configuration')
        for name in ('logarithm', 'equalize', 'flip'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be a boolean')
        for k in (self.gaussian, self.median):
            if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > 31 or k % 2 == 0:
                raise ValueError('Kernel must be odd and between 1 and 31')
        if self.interpolation not in ('nearest', 'bilinear') or self.scale <= 0 or not 0.1 <= self.resize <= 4:
            raise ValueError('Invalid geometry configuration')


# Kiểm tra filter có làm đổi tọa độ ảnh hay không.
def has_geometric_changes(config):
    return (config.flip or config.rotation != 0 or config.translate_x != 0
            or config.translate_y != 0 or config.scale != 1 or config.resize != 1)


# Áp dụng chuỗi biến đổi màu, hình học và làm mịn.
def apply_filters(image, config=None, *, fixed_canvas=False):
    c = config or FilterConfig()
    a = np.asarray(image)
    if a.dtype != np.uint8:
        raise ValueError('Expected uint8 image')
    if a.ndim not in (2, 3) or min(a.shape[:2]) < 1:
        raise ValueError('Expected nonempty RGB image')
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 1:
        raise ValueError('Expected nonempty RGB image')
    a = a.copy()
    h, w = a.shape[:2]
    interp = cv2.INTER_NEAREST if c.interpolation == 'nearest' else cv2.INTER_LINEAR
    if c.contrast != 1:
        a = constract(a, c.contrast)
    if c.brightness != 0:
        a = brightness(a, c.brightness)
    if c.saturation != 1:
        hsv = cv2.cvtColor(a,cv2.COLOR_RGB2HSV)
        hsv[:,:,1] = np.clip(hsv[:,:,1].astype(float)*c.saturation,0,255).astype(np.uint8)
        a = cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    if c.logarithm:
        a = logarithm_trans(a)
    if c.equalize:
        # Lặp ảnh xám Lab01 thành ba kênh cho model RGB.
        a = np.repeat(histogram_equa(a)[:, :, None], 3, axis=2)
    if c.flip:
        a = cv2.flip(a,1)
    if any((c.rotation,c.translate_x,c.translate_y)) or c.scale != 1:
        matrix = cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),c.rotation,c.scale)
        matrix[:,2] += (c.translate_x,c.translate_y)
        a = cv2.warpAffine(a,matrix,(w,h),flags=interp,borderMode=cv2.BORDER_CONSTANT)
    if c.resize != 1:
        a = cv2.resize(a,(max(1,round(w*c.resize)),max(1,round(h*c.resize))),interpolation=interp)
        if fixed_canvas:
            # Video giữ canvas cũ sau thí nghiệm lấy mẫu lại.
            a = cv2.resize(a,(w,h),interpolation=interp)
    if c.gaussian > 1:
        a = cv2.GaussianBlur(a,(c.gaussian,c.gaussian),0,borderType=cv2.BORDER_REPLICATE)
    if c.median > 1:
        a = cv2.medianBlur(a,c.median)
    return a
