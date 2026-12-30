import numpy as np
exec(open('spec.py').read().split('for p,r in')[0])
print('convergence at p=r=0.3')
for N,L in [(128,30),(192,36),(256,36),(256,48),(320,60)]:
    ev=np.linalg.eigvals(M(0.3,0.3,N,L)); e=ev[np.argmax(ev.real)]; print(N,L,np.round(e,6))
print('scan max Re (N=192,L=36)')
g=[-1,-0.6,-0.3,-0.1,0,0.1,0.3,0.6,1]
for p in g:
    print(p,' '.join(f'{np.linalg.eigvals(M(p,r)).real.max():7.3f}' for r in g))
