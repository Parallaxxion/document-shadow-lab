"""Restore and verify the frozen public Chinese supplement; never select by outputs.

Run from any working directory:
  python scripts/prepare_public_chinese.py             # offline verification
  python scripts/prepare_public_chinese.py --download  # restore missing files
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/public_chinese'

def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={'User-Agent': 'DIP-course-public-data-reproducer'})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()

def restore(record: dict, allow_download: bool) -> None:
    target = ROOT / record['image']
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if record['source'] == 'OSR Natural':
        member = record['archive_member']
        existing = ROOT / 'data/raw' / member
        if existing.exists():
            shutil.copy2(existing, target)
            return
        archive = ROOT / 'data/downloads/Natural_Original.zip'
        if not archive.exists():
            archive = DATA / 'sources/Natural_Original.zip'
            if not archive.exists():
                if not allow_download:
                    raise FileNotFoundError(f'Missing {target}; rerun with --download')
                archive.write_bytes(fetch(record['download_url']))
        with zipfile.ZipFile(archive) as zipped:
            content = zipped.read(member)
    else:
        if not allow_download:
            raise FileNotFoundError(f'Missing {target}; rerun with --download')
        # Immutable Git blob API avoids mutable branch heads and raw-host timeouts.
        blob = json.loads(fetch(record['blob_api_url']))
        if blob.get('sha') != record['git_blob_sha1'] or blob.get('encoding') != 'base64':
            raise ValueError('Unexpected Git blob response')
        content = base64.b64decode(blob['content'])
    if hashlib.sha256(content).hexdigest() != record['sha256']:
        raise ValueError(f'Download SHA-256 mismatch for {target.name}')
    target.write_bytes(content)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    records = manifest['images']
    for record in records:
        restore(record, args.download)
        path = ROOT / record['image']
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'SHA-256 mismatch: {path}')
        with Image.open(path) as image:
            image.load()
            if list(image.size) != [record['width'], record['height']]:
                raise ValueError(f'Size mismatch: {path}')
    byid = {r['id']: r for r in records}
    rois = json.loads((DATA / 'rois.json').read_text())['rois']
    for roi in rois:
        image = byid[roi['image_id']]
        x0, y0, x1, y1 = roi['box']
        if not (0 <= x0 < x1 <= image['width'] and 0 <= y0 < y1 <= image['height']):
            raise ValueError(f'Invalid ROI: {roi["id"]}')
        if image['exif_orientation'] != 1:
            raise ValueError('ROI coordinates currently only support orientation-1 originals')
    print(json.dumps({'verified_images': len(records), 'newly_downloaded': manifest['new_images'],
                      'previously_available': manifest['previously_available_images'],
                      'verified_rois': len(rois), 'paired_reference_images': 0}, ensure_ascii=False))

if __name__ == '__main__':
    main()
