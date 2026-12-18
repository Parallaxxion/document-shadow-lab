from fastapi.testclient import TestClient
from studio_server import app
import base64
from PIL import Image
from io import BytesIO
import numpy as np
client=TestClient(app)
assert client.get('/').status_code==200
for i in range(4):
    raw=client.get('/sample/'+str(i)).content
    for mode,power in [('reading',.85),('ocr',1),('scan',1),('natural',1),('hd',1)]:
        url=f'/process?mode={mode}&side=960&power={power}'
        d=client.post(url+'&lab=true',content=raw).json()
        assert all(d[k].startswith('data:image/png') for k in ('original','output','edge','stroke','v2','v3','reading'))
        if mode in ('ocr','reading'):assert d['output']==d['v2' if mode=='ocr' else 'reading']
        if mode in ('natural','hd','scan'):
            assert d['output']==d['v5' if mode=='scan' else mode]
            zero=client.post(f'/process?mode={mode}&power=0',content=raw).json()
            assert zero['original']==zero['output']
        assert client.post(url+'&pdf=true',content=raw).content.startswith(b'%PDF')
    d=client.post('/process?power=0',content=raw).json()
    assert d['original']==d['output']
assert client.post('/process',content=b'invalid').status_code==422
print('Four samples, five modes, PDF, diagnostics, zero gain and invalid upload passed')
