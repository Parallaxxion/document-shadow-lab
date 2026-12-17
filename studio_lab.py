import numpy as np
from src.adaptive import adaptive
from src.local_correction import edge_map

def inspect_stages(x,power,encode):
    v3,v2,d,c=adaptive(x,.50,power)
    w=edge_map(x,d,c)
    def plane(t):return encode(np.rint(t*255).astype('uint8'))
    return dict(v2=encode(v2),v3=encode(v3),background=encode(d['background']),
                confidence=plane(c),edge=plane(w),stroke=plane(d['stroke_weight']))
