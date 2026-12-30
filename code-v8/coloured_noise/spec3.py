import numpy as np
exec(open('spec.py').read().split('for p,r in')[0])
for s in [0.02,0.05,0.3,0.6,1,2,3,5,8]:
    a=np.linalg.eigvals(M(s,s,192,36)).real.max(); b=np.linalg.eigvals(M(s,s,256,36)).real.max()
    c=max(np.linalg.eigvals(M(s,r,192,36)).real.max() for r in [-8,-4,-2,-1,0,1,2,4,8])
    print(f's={s}: p=r=s: {a:.4f} (N=192) {b:.4f} (N=256); max over r at p=s: {c:.3f}')
