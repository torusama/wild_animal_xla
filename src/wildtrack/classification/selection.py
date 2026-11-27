"""Activate a scene model only through an explicit, evaluated local selection."""
import hashlib
import json


# Đọc đường dẫn và hash của model được chấp nhận.
def scene_assets(root):
    baseline=dict(checkpoint=root/'models/wildtrack-vision.pt',
                  detector=root/'models/detection/MDV6-yolov10-e-1280.pt',version='unconfigured')
    path=root/'models/scene_selection.json'
    if not path.exists():return baseline
    selection=json.loads(path.read_text(encoding='utf-8'))
    if selection.get('schema')!=1 or selection.get('accepted') is not True:
        raise ValueError('Scene model selection is not accepted')
    assets=dict(version=selection['version'])
    for key in ('checkpoint','detector','report'):
        relative=selection[key]
        target=(root/relative).resolve()
        if not target.is_relative_to(root.resolve()):raise ValueError('Scene asset outside project')
        assets[key]=target
    report=json.loads(assets['report'].read_text(encoding='utf-8'))
    if report.get('promotion_eligible') is not True or not report.get('checks') or not all(v is True for v in report['checks'].values()):
        raise ValueError('Selected scene model has not passed acceptance')
    for key in ('checkpoint','detector'):
        digest=selection[key+'_sha256']
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid scene asset hash')
        assets[key+'_sha256']=digest
    return assets


# Xác minh weights đúng với cấu hình đã chọn.
def verify_scene_assets(assets):
    for key in ('checkpoint','detector'):
        expected=assets.get(key+'_sha256')
        if expected and hashlib.sha256(assets[key].read_bytes()).hexdigest()!=expected:
            raise ValueError('Selected '+key+' hash mismatch; rerun model acceptance')
