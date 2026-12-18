from pathlib import Path
from PIL import Image
import sys
Path('photos').mkdir(exist_ok=True)
for f in sorted(Path(sys.argv[1]).glob('*.JPG')):
    im=Image.open(f)
    im.draft('RGB',(1350,900))
    im=im.resize((1200,800),Image.Resampling.LANCZOS).transpose(Image.Transpose.ROTATE_270)
    im.save('photos/'+f.stem[-4:]+'.png')
