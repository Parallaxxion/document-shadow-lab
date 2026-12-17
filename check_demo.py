from pathlib import Path
from gradio_client import Client, handle_file
from PIL import Image
import numpy as np
from document_demo import ROOT, PARAMS, correct, as_rgb
sample=ROOT/'results/public_chinese/outputs/osr_Test015/input.png'
assert sample.exists()
client=Client('http://127.0.0.1:7862',verbose=False)
x=as_rgb(sample,960)
for strength in (PARAMS[1],0):
    result=client.predict(handle_file(str(sample)),960,strength,api_name='/process')
    assert len(result)==8
    expected=correct(x,strength)[0]
    assert np.array_equal(np.asarray(Image.open(result[6])),expected)
    if strength==0: assert np.array_equal(x,expected)
    print(result[-1])
