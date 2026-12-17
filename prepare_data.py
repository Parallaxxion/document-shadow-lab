"""Download official OSR archives, verify hashes and create content-group splits."""
import argparse, hashlib, json, subprocess, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FILES=['Control_Original01.zip','Control_Original02.zip','Control_GT01.zip','Control_GT02.zip','Control_Mask01.zip','Control_Mask02.zip','Natural_Original.zip','Control.txt','Natural.txt','LICENSE','README.md']
BASE='https://raw.githubusercontent.com/BingshuCV/DocumentShadowRemoval/master/'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');args=parser.parse_args()
    downloads=ROOT/'data/downloads';downloads.mkdir(parents=True,exist_ok=True)
    checksum_path=ROOT/'data/source_hashes.json'
    expected=json.loads(checksum_path.read_text()) if checksum_path.exists() else {}
    for name in FILES:
        p=downloads/name
        if not p.exists():
            if not args.download: raise FileNotFoundError(f'{p}: run with --download')
            subprocess.run(['curl','-L','--fail','--retry','2','--max-time','180',BASE+name,'-o',str(p)],check=True)
        if name in expected and hashlib.sha256(p.read_bytes()).hexdigest()!=expected[name]:
            raise ValueError('SHA-256 mismatch: '+name)
        if name.endswith('.zip'):
            with zipfile.ZipFile(p) as z:
                for f in z.infolist():
                    if '__MACOSX' in f.filename or f.is_dir():continue
                    dest=ROOT/'data/raw'/f.filename
                    if not dest.resolve().is_relative_to((ROOT/'data/raw').resolve()):raise ValueError('Unsafe archive')
                    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(f))
    hashes={n:hashlib.sha256((downloads/n).read_bytes()).hexdigest() for n in FILES}
    (ROOT/'data/source_hashes.json').write_text(json.dumps(hashes,indent=2))
    print('Extracted:',len(list((ROOT/'data/raw').rglob('*'))))
if __name__=='__main__':main()
