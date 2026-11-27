"""Fetch and prepare the openly licensed media used by the sample picker."""
import html
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1] / 'web' / 'samples'
ROOT.mkdir(parents=True, exist_ok=True)
SPECS = [
    ('giraffes', 'image', 'File:Savannah giraffes.jpg', 'Hươu cao cổ', 'Nhiều con'),
    ('lion', 'image', 'File:Lion portrait.jpg', 'Sư tử', 'Cận cảnh'),
    ('tiger', 'image', 'File:Indian Tiger at Bhadra wildlife sanctuary.jpg', 'Hổ', 'Ngoài tự nhiên'),
    ('elephant-zebra', 'image', 'File:Elephant and Zebra in Hwange.jpg', 'Voi & ngựa vằn', 'Nhiều loài'),
    ('landscape', 'image', 'File:Savanna landscape at Sabi Sand.jpg', 'Thảo nguyên', 'Cảnh trống'),
    ('dog', 'image', 'File:Agnes the Golden Retriever.jpg', 'Chó', 'Ngoài tập lớp'),
    ('cheetah', 'image', 'File:Savanna the Cheetah napping at the Cincinnati Zoo.jpg', 'Báo săn', 'Nằm nghỉ'),
    ('leopard', 'image', 'File:Leopard Tree AdF.jpg', 'Báo hoa mai', 'Trên cây'),
    ('camel', 'image', 'File:Camel in Gobi Desert 01.jpg', 'Lạc đà', 'Sa mạc'),
    ('elephant', 'image', 'File:African bush elephants (Loxodonta africana) female with six-week-old baby.jpg', 'Voi mẹ & voi con', 'Nhiều con'),
    ('crocodile', 'image', 'File:A Nile Crocodile.jpg', 'Cá sấu', 'Ngoài tự nhiên'),
    ('penguin', 'image', 'File:African penguin, Cape Town ( 1050598).jpg', 'Chim cánh cụt', 'Ven biển'),
    ('dolphin', 'image', 'File:Bottlenose dolphin with young.JPG', 'Cá heo', 'Trên mặt nước'),
    ('monkey', 'image', 'File:Macaca nigra self-portrait large.jpg', 'Khỉ', 'Cận cảnh'),
    ('deer', 'image', 'File:014 Wild Red Deer Switzerland Photo by Giles Laurent.jpg', 'Hươu', 'Trong rừng'),
    ('snake', 'image', 'File:Boiga jaspidea, Jasper cat snake.jpg', 'Rắn', 'Cận cảnh'),
    ('lion-video', 'video', 'File:Lion (Panthera leo) sniffing at the ground.webm', 'Sư tử', 'Chuyển động'),
    ('giraffe-video', 'video', 'File:Giraffes (Giraffa camelopardalis) in zoo.webm', 'Hươu cao cổ', 'Nhiều con'),
    ('elephant-video', 'video', 'File:Elephant drinking water - KNP - 001.ogv', 'Voi', 'Ngoài tự nhiên'),
    ('cheetah-video', 'video', 'File:Cheetah (Acinonyx jubatus) purring and calling its brother.webm', 'Báo săn', 'Cận cảnh'),
    ('leopard-video', 'video', 'File:Leopard (Panthera pardus) female resting in a tree ....webm', 'Báo hoa mai', 'Trên cây'),
    ('penguin-video', 'video', 'File:20130924 African penguins walking.webm', 'Chim cánh cụt', 'Nhiều con'),
    ('dolphin-video', 'video', "File:Aerial view of a pod of Indo-Pacific bottlenose dolphins (Tursiops aduncus) with calves at Gordon's Bay, Sydney, 27 December 2020.webm", 'Cá heo', 'Nhìn từ trên cao'),
    ('wild-dog-video', 'video', 'File:African Wild Dogs (Lycaon pictus).webm', 'Chó hoang châu Phi', 'Ngoài tập lớp'),
]
session = requests.Session()
session.headers['User-Agent'] = 'WildTrackSamplePicker/1.0 (educational research demo; Wikimedia Commons sources)'


# Bỏ thẻ HTML để giữ lại nội dung nguồn ảnh.
def plain(value):
    return html.unescape(re.sub(r'<[^>]+>', '', value)).strip()


manifest_path = ROOT / 'manifest.json'
existing = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else []
by_id = {item['id']: item for item in existing}
pending = [item for item in SPECS if item[0] not in by_id or any(
    not (ROOT / by_id[item[0]][key].split('/')[-1]).is_file() for key in ('file','poster'))]
if not pending:
    print('All samples are already present.')
    raise SystemExit(0)
response = session.get('https://commons.wikimedia.org/w/api.php', params={
    'action': 'query', 'titles': '|'.join(item[2] for item in pending),
    'prop': 'imageinfo|videoinfo', 'iiprop': 'url|extmetadata', 'iiurlwidth': 800,
    'viprop': 'url|derivatives', 'format': 'json',
}, timeout=60)
response.raise_for_status()
pages = {page['title']: page for page in response.json()['query']['pages'].values()}
for key, kind, title, label, case in pending:
    page = pages[title]
    info = page['imageinfo'][0]
    meta = info['extmetadata']
    media_url = info.get('thumburl', info['url']).split('?')[0]
    if kind == 'video':
        video_info = page['videoinfo'][0]
        derivatives = video_info.get('derivatives', [])
        media_url = next((x['src'] for x in derivatives if x['transcodekey'] == '480p.vp9.webm'),
                         next((x['src'] for x in derivatives if x['transcodekey'] == '360p.mpeg4.mov'), video_info['url']))
    for attempt in range(4):
        source = session.get(media_url, timeout=180)
        if source.status_code != 429:break
        time.sleep(3 * (attempt + 1))
    source.raise_for_status()
    ext = 'jpg' if kind == 'image' else 'mp4'
    dest = ROOT / f'{key}.{ext}'
    if kind == 'image':
        from io import BytesIO
        image = ImageOps.exif_transpose(Image.open(BytesIO(source.content))).convert('RGB')
        image.thumbnail((1280, 1280))
        image.save(dest, quality=87, optimize=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / 'source'
            original.write_bytes(source.content)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-i', str(original),
                            '-t', '6', '-vf', 'scale=640:-2,fps=12', '-an', '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)], check=True)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-i', str(dest),
                            '-frames:v', '1', str(ROOT / f'{key}-poster.jpg')], check=True)
    by_id[key] = {'id': key, 'type': kind, 'label': label, 'case': case,
                     'file': f'/samples/{dest.name}',
                     'poster': f'/samples/{key}-poster.jpg' if kind == 'video' else f'/samples/{dest.name}',
                     'source': info['descriptionurl'], 'author': plain(meta.get('Artist', {}).get('value', '')),
                     'license': plain(meta.get('LicenseShortName', {}).get('value', '')),
                     'licenseUrl': meta.get('LicenseUrl', {}).get('value', ''),
                     'modified': 'Rút ngắn, giảm kích thước và bỏ âm thanh' if kind == 'video' else 'Giảm kích thước'}
    manifest_path.write_text(json.dumps(list(by_id.values()), ensure_ascii=False, indent=2), encoding='utf-8')
    print(key, dest.stat().st_size, flush=True)
