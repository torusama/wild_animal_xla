"""Lab 01 formulas adapted to signed arithmetic, RGB and a fixed video canvas.

Order: contrast/brightness, saturation, log, luminance equalization,
flip, affine transform, resize, Gaussian, median. Defaults are identity.
"""
from dataclasses import dataclass
import cv2
import numpy as np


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


def has_geometric_changes(config):
    return (config.flip or config.rotation != 0 or config.translate_x != 0
            or config.translate_y != 0 or config.scale != 1 or config.resize != 1)


def apply_filters(image, config=None, *, fixed_canvas=False):
    c = config or FilterConfig()
    a = np.asarray(image)
    if a.dtype != np.uint8:
        raise ValueError('Expected uint8 image')
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 1:
        raise ValueError('Expected nonempty RGB image')
    for k in (c.gaussian, c.median):
        if not isinstance(k, int) or k < 1 or k > 31 or k % 2 == 0:
            raise ValueError('Kernel must be odd and between 1 and 31')
    if c.interpolation not in ('nearest', 'bilinear') or c.scale <= 0 or not 0.1 <= c.resize <= 4:
        raise ValueError('Invalid geometry configuration')
    if not all(np.isfinite(v) for v in (c.brightness,c.contrast,c.saturation,c.rotation,c.translate_x,c.translate_y,c.scale,c.resize)):
        raise ValueError('Filter values must be finite')
    a = a.copy()
    h, w = a.shape[:2]
    interp = cv2.INTER_NEAREST if c.interpolation == 'nearest' else cv2.INTER_LINEAR
    if c.contrast != 1 or c.brightness != 0:
        a = np.clip((a.astype(np.float32)-128)*c.contrast+128+c.brightness,0,255).astype(np.uint8)
    if c.saturation != 1:
        hsv = cv2.cvtColor(a,cv2.COLOR_RGB2HSV)
        hsv[:,:,1] = np.clip(hsv[:,:,1].astype(float)*c.saturation,0,255).astype(np.uint8)
        a = cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    if c.logarithm:
        a = np.clip(np.log1p(a.astype(float))*255/np.log(256),0,255).astype(np.uint8)
    if c.equalize:
        ycc = cv2.cvtColor(a,cv2.COLOR_RGB2YCrCb)
        ycc[:,:,0] = cv2.equalizeHist(ycc[:,:,0])
        a = cv2.cvtColor(ycc,cv2.COLOR_YCrCb2RGB)
    if c.flip:
        a = cv2.flip(a,1)
    if any((c.rotation,c.translate_x,c.translate_y)) or c.scale != 1:
        matrix = cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),c.rotation,c.scale)
        matrix[:,2] += (c.translate_x,c.translate_y)
        a = cv2.warpAffine(a,matrix,(w,h),flags=interp,borderMode=cv2.BORDER_CONSTANT)
    if c.resize != 1:
        a = cv2.resize(a,(max(1,round(w*c.resize)),max(1,round(h*c.resize))),interpolation=interp)
        if fixed_canvas:
            # Resize is a resampling experiment; video always keeps its original canvas.
            a = cv2.resize(a,(w,h),interpolation=interp)
    if c.gaussian > 1:
        a = cv2.GaussianBlur(a,(c.gaussian,c.gaussian),0,borderType=cv2.BORDER_REPLICATE)
    if c.median > 1:
        a = cv2.medianBlur(a,c.median)
    return a
