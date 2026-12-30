import numpy as np, json
from experiments import *
def diag(S,w):
    Phi,d2=fit(S,w); return float(np.sqrt(d2.mean())), float((Phi**2).mean())
def run(dt=0.01,Nxi=96,Nx=16,q=0.3,ell=1):
    S=Solver(Nxi=Nxi,Nx=Nx,Nz=Nx,dt=dt); f=noise_modes(2,S.k0,ell,Nx,Nx)
    return diag(S,one(S,f,q,path(42,len(f),400)))
out=dict(dt={d:run(dt=d) for d in [0.02,0.01,0.005,0.0025]},Nxi={n:run(Nxi=n) for n in [64,96,128,192]},Nx={n:run(Nx=n) for n in [12,16,24]})
json.dump(out,open('conv.json','w')); print(json.dumps(out))
