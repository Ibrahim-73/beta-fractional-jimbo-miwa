import numpy as np, time, scipy.linalg as sl
from spde_solver import *
exec(open('spec.py').read().split('for p,r in')[0])
# Test A: scalar noise against the exact random-translation solution
for dt in [0.02,0.01,0.005]:
    S=Solver(dt=dt); n=int(round(1/dt)); rng=np.random.default_rng(1)
    fine=rng.standard_normal(200)*np.sqrt(1/200); inc=fine.reshape(n,-1).sum(1); q=0.3
    t=time.time(); W=S.run(np.zeros(S.K.shape,complex),1.0,lambda j:q*inc[j]*np.ones((S.Nx,S.Nz)))
    w=S.inv(W)+S.V; ex=1/np.cosh((S.xi[:,None,None]-q*inc.sum())/np.sqrt(2))**2
    print(f'A dt={dt}: max error {np.abs(w-ex).max():.3e}  shift {q*inc.sum():.4f}  ({time.time()-t:.1f}s)')
# Test B: growth rate of the oblique mode (0.3,0.3) against the independent eigen-solver
ev,vec=np.linalg.eig(M(0.3,0.3,96,36.0)); i=np.argmax(ev.real)
x,k,D=ops(96,36.0); cols=[np.cos(2*np.pi*n*(x+18)/36) for n in range(1,48)]+[np.sin(2*np.pi*n*(x+18)/36) for n in range(1,48)]
Q=np.array(cols).T*np.sqrt(2/96); mode=Q@vec[:,i]
S=Solver(dt=0.01); X,Z=np.meshgrid(S.x,S.z,indexing='ij')
w0=1e-6*np.real(mode[:,None,None]*np.exp(1j*0.3*(X+Z))[None])
W=S.fwd(w0)*S.mask
def amp(W): return abs(np.vdot(W[:,1,1],W[:,1,1]))**0.5
W1=S.run(W,4.0); W2=S.run(W1,4.0)
print('B predicted rate',ev[i].real,' measured',np.log(amp(W2)/amp(W1))/4.0)
