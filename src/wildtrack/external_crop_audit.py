"""Compare pilot image IDs to published external crop-classifier agreement flags.

Only a 115 MB member of the 9.9 GB public ZIP is downloaded by HTTP range.
No test images are included; this flags disagreement, not verified label errors.
"""
import csv
import io
import json
import re
import struct
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
URL = 'https://zenodo.org/api/records/18377860/files/speciesnet.zip/content'
SIZE = 9930798076
MEMBER = 'speciesnet/independent_classifier.csv'


class RangeReader(io.RawIOBase):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self):
        self.position = 0
        self.session = requests.Session()

    # Cho biết nguồn dữ liệu hỗ trợ thay đổi vị trí đọc.
    def seekable(self): return True
    # Cho biết nguồn dữ liệu có thể đọc được.
    def readable(self): return True
    # Trả vị trí đọc hiện tại trong nguồn dữ liệu.
    def tell(self): return self.position
    # Chuyển vị trí đọc trong nguồn dữ liệu.
    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else SIZE + offset
        return self.position
    # Đọc một đoạn dữ liệu từ nguồn HTTP hỗ trợ Range.
    def read(self, n=-1):
        if n < 0: n = SIZE - self.position
        if not n: return b''
        end = min(SIZE, self.position + n) - 1
        response = self.session.get(URL, headers={'Range': f'bytes={self.position}-{end}'}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206: raise ValueError('Server does not honor range requests')
        content = response.content
        self.position += len(content)
        return content


# Lấy một file từ kho dữ liệu từ xa.
def download_member(output):
    remote = RangeReader()
    with zipfile.ZipFile(remote) as archive:
        info = archive.getinfo(MEMBER)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError('Unexpected compression')
        remote.seek(info.header_offset)
        header = remote.read(30)
        fields = struct.unpack('<IHHHHHIIIHH', header)
        if fields[0] != 0x04034b50: raise ValueError('Bad ZIP local header')
        start = info.header_offset + 30 + fields[-2] + fields[-1]
        end = start + info.compress_size - 1
        print(f'Downloading {MEMBER}: {info.file_size} bytes', flush=True)
        with requests.get(URL, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=90) as response:
            response.raise_for_status()
            if response.status_code != 206: raise ValueError('Server did not honor range')
            checksum = 0; count = 0
            with output.open('xb') as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk); checksum = zlib.crc32(chunk, checksum); count += len(chunk)
            if count != info.file_size or checksum != info.CRC:
                raise ValueError('Downloaded ZIP member size or CRC mismatch')
    print('Published CSV verified by ZIP CRC', flush=True)


# Đánh giá đối chiếu nhãn trên các crop ngoài nguồn.
def main():
    out = ROOT / 'results/dataset/label_triage_20261125'
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'external_crop_agreement.csv'
    if not source.exists():
        partial = source.with_suffix('.csv.part')
        if partial.exists(): raise FileExistsError('Incomplete download exists; inspect it before retrying')
        download_member(partial)
        partial.replace(source)
    if source.stat().st_size != 115427832:
        raise ValueError('Incomplete external CSV; inspect it before retrying')
    with (ROOT / 'data/kaggle_presence_pilot_20261124/pilot_manifest.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    index = {Path(r['id']).stem.lower().replace('_', ''): r for r in rows}
    if len(index) != len(rows): raise ValueError('Ambiguous image basename')
    grouped = {}
    with source.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            match = re.search(r'_([a-z0-9]+)_crop\d+\.jpg$', row['filename'])
            if not match or match.group(1) not in index: continue
            base = match.group(1); pilot = index[base]
            if '_lilasafexp_' not in row['filename']:
                continue
            group = grouped.setdefault(base, {'id': pilot['id'], 'split': pilot['split'], 'class_slug': pilot['class_slug'],
                'local_name': pilot['local_name'], 'external_ground_label': row['gt_name'], 'crops_matched': 0,
                'crops_disagree': 0, 'external_filename_prefix': row['filename'].rsplit('_', 1)[0]})
            if group['external_ground_label'] != row['gt_name']:
                raise ValueError('Conflicting external sequence labels')
            if group['external_filename_prefix'] != row['filename'].rsplit('_', 1)[0]:
                raise ValueError('Ambiguous external image match')
            group['crops_matched'] += 1
            if row['correct'] == 'False': group['crops_disagree'] += 1
            elif row['correct'] != 'True': raise ValueError('Unexpected agreement flag')
    fields = ['id', 'split', 'class_slug', 'local_name', 'external_ground_label', 'crops_matched', 'crops_disagree']
    with (out / 'external_crop_disagreements.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); writer.writeheader()
        writer.writerows(g for g in grouped.values() if g['crops_disagree'])
    counts = {}
    for split in ('train', 'val'):
        subset = [g for g in grouped.values() if g['split'] == split]
        counts[split] = {'matched_images': len(subset), 'images_with_disagreement': sum(g['crops_disagree'] > 0 for g in subset),
                         'crops_matched': sum(g['crops_matched'] for g in subset),
                         'crops_disagree': sum(g['crops_disagree'] for g in subset),
                         'serengeti_matched': sum(g['id'].startswith('SER/') for g in subset)}
    summary = {'source': 'https://zenodo.org/records/18377860', 'member': MEMBER,
               'classifier': 'published independent DINOv2 crop classifier; NOT SpeciesNet',
               'selection': 'external detections above 0.5; image basename matching; train/val only',
               'counts': counts, 'interpretation': 'External prediction disagrees with sequence label on a crop; not verified error, not overall dataset error rate. Possible training overlap, especially SER. No label changes.'}
    (out / 'external_crop_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__': main()
