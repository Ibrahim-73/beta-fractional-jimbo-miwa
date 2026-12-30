"""exact first-order (linearized) second moments, per transverse Fourier mode"""
import numpy as np, json
exec(open('spec.py').read().split('for p,r in')[0])
N,L,k0,T=96,36.0,0.3,1.0
x=-L/2+L*np.arange(N)/N
Q=np.array([np.cos(2*np.pi*n*(x+L/2)/L) for n in range(1,N//2)]+[np.sin(2*np.pi*n*(x+L/2)/L) for n in range(1,N//2)]).T*np.sqrt(2/N)
V=1/np.cosh(x/np.sqrt(2))**2; dV=-np.sqrt(2)*V*np.tanh(x/np.sqrt(2)); b=Q.T@dV
s,w=np.polynomial.legendre.leggauss(24); s=(s+1)*T/2; w=w*T/2
cache={}
def mode(i,j):
    if (i,j) not in cache:
        ev,R=np.linalg.eig(M(k0*i,k0*j,N,L)); c=np.linalg.solve(R,b)
        U=np.array([Q@(R@(np.exp(ev*t)*c)) for t in s])          # e^{Ms} V'
        proj=U@dV/(dV@dV); res=U-proj[:,None]*dV
        cache[(i,j)]=((w@(np.abs(U)**2)), w@np.abs(proj)**2, w@(np.abs(res)**2).sum(1))
    return cache[(i,j)]
def moments(q,ell,Mc):
    I=[(i,j) for i in range(-Mc,Mc+1) for j in range(-Mc,Mc+1)]
    mu=np.array([np.exp(-(k0*ell)**2*(i*i+j*j)/2) for i,j in I]); mu/=mu.sum()
    var=0;ph=0;sh=0
    for (i,j),m in zip(I,mu):
        a,c,d=mode(i,j); var=var+m*a; ph+=m*c; sh+=m*d
    return q*q*var, q*q*ph, np.sqrt(q*q*sh/(V@V))
if __name__=='__main__':
    out={}
    for q,ell in [(0.1,4),(0.2,4),(0.3,1),(0.3,4),(0.3,8),(0.05,1),(0.05,4)]:
        v,p,D=moments(q,ell,2); out[f'{q},{ell}']=dict(phivar=p,D=D,varmax=v.max())
        print(f'q={q} l={ell}: PhiVar={p:.6f} (q^2T={q*q:.4f}) D={D:.5f} maxVar={v.max():.6f}')
    trunc={}
    for ell in [0,1,4]:
        trunc[ell]=[(Mc,*[float(z) for z in moments(0.1,ell,Mc)[1:]]) for Mc in [1,2,3,4,6,8]]
        print('ell',ell,' '.join(f'Mc={m}:D={d:.3g}' for m,_,d in trunc[ell]))
    json.dump(dict(cases=out,trunc=trunc),open('linear.json','w'))
