import numpy as np, json, sys, time
from spde_solver import *
exec(open('spec.py').read().split('for p,r in')[0])
V1=lambda x:1/np.cosh(x/np.sqrt(2))**2
dV1=lambda x:-np.sqrt(2)*V1(x)*np.tanh(x/np.sqrt(2))
def fit(S,w):
    """column-wise best shift Phi and shape residual"""
    xi=S.xi[:,None,None]
    Phi=np.zeros(w.shape[1:])
    for _ in range(8):
        d=dV1(xi-Phi); r=w-V1(xi-Phi); Phi-= (r*d).sum(0)/(d*d).sum(0)
    r=w-V1(xi-Phi)
    return Phi, (r**2).sum(0)/(V1(S.xi)**2).sum()
def path(seed,nm,nfine=100,T=1.0):
    return np.random.default_rng(seed).standard_normal((nfine,nm))*np.sqrt(T/nfine)
def one(S,f,q,beta,T=1.0):
    n=int(round(T/S.dt)); inc=beta.reshape(n,-1,beta.shape[1]).sum(1)
    W=S.run(np.zeros(S.K.shape,complex),T,lambda j:q*np.tensordot(inc[j],f,1))
    return S.inv(W)+S.V
def ensemble(q,ell,M,tag,Mc=2):
    S=Solver(dt=0.01); f=noise_modes(Mc,S.k0,ell,S.Nx,S.Nz)
    i1=np.argmin(abs(S.xi-1.125)); sum1=np.zeros((S.Nxi,)); sum2=np.zeros((S.Nxi,)); D=[];P=[];C=[]
    for m in range(M):
        w=one(S,f,q,path(5000+m,len(f)))
        Phi,d2=fit(S,w); D.append(d2.mean()); P.append((Phi**2).mean())
        sum1+=w.mean((1,2)); sum2+=(w**2).mean((1,2))
        a=w[i1]-V1(S.xi[i1])
        C.append([np.mean(w[i1]*np.roll(w[i1],-s,0)) for s in range(S.Nx//2+1)]+[w[i1].mean()])
    mean=sum1/M; var=sum2/M-mean**2; C=np.array(C); mw=C[:,-1].mean()
    cov=C[:,:-1].mean(0)-mw**2
    D=np.array(D);P=np.array(P)
    json.dump(dict(q=q,ell=ell,M=M,Mc=Mc,xi=S.xi.tolist(),mean=mean.tolist(),var=var.tolist(),
      D=float(np.sqrt(D.mean())),D_se=float(D.std(ddof=1)/np.sqrt(M)/(2*np.sqrt(D.mean()))),
      phivar=float(P.mean()),phivar_se=float(P.std(ddof=1)/np.sqrt(M)),sep=S.x[:S.Nx//2+1].tolist(),cov=cov.tolist(),xi_cov=float(S.xi[i1])),open(f'ens_{tag}.json','w'))
    print(tag,'D',np.sqrt(D.mean()),'PhiVar',P.mean(),'q^2T',q*q,'corr(d_max)',cov[-1]/cov[0])
if __name__=='__main__':
    for spec in sys.argv[1:]:
        q,ell,M=spec.split(','); t=time.time(); ensemble(float(q),float(ell),int(M),f'q{q}_l{ell}'); print(' time',time.time()-t)
