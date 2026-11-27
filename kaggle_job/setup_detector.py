"""Download the official compact MegaDetector weights, checking the published MD5."""
import hashlib
import json
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
URL='https://zenodo.org/api/records/15398270/files/MDV6-yolov10-c.pt/content'
EXPECTED_MD5='1ecc38fbe462320ea33bf3c57e9e1561'


# Tải weights MegaDetector và xác minh mã băm.
def main():
    out=ROOT/'models/detection';out.mkdir(parents=True,exist_ok=True)
    path=out/'MDV6-yolov10-c.pt'
    if not path.exists():
        temporary=path.with_suffix('.partial')
        with requests.get(URL,stream=True,timeout=(20,120)) as response:
            response.raise_for_status()
            with temporary.open('wb') as f:
                for block in response.iter_content(1024*1024):f.write(block)
        if hashlib.md5(temporary.read_bytes()).hexdigest()!=EXPECTED_MD5:
            raise ValueError('MegaDetector checksum mismatch')
        temporary.rename(path)
    if hashlib.md5(path.read_bytes()).hexdigest()!=EXPECTED_MD5:
        raise ValueError('Existing detector does not match the official file')
    metadata=dict(source=URL,documentation='https://github.com/microsoft/MegaDetector',
                  license='AGPL-3.0',md5=EXPECTED_MD5,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  category_mapping={'0':'animal','1':'person','2':'vehicle'})
    (out/'provenance.json').write_text(json.dumps(metadata,indent=2))
    print('Verified detector:',path)


if __name__=='__main__':main()
