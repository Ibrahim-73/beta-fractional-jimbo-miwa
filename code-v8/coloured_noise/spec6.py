import numpy as np
exec(open('spec.py').read().split('for p,r in')[0])
for s,N,L in [(0.05,192,36),(0.05,384,72),(0.1,192,36),(0.1,384,72),(0.3,384,72)]:
    ev=np.linalg.eigvals(M(s,s,N,L)); e=ev[np.argmax(ev.real)]
    j=ev[np.argmin(np.abs(ev-2j*s))]
    print(f's={s} L={L}: most unstable {np.round(e,5)}  | nearest to 2is={2*s}i: {np.round(j,5)}')
