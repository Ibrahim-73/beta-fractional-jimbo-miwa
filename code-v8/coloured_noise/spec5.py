import numpy as np, scipy.linalg as sl, scipy.sparse as sp, scipy.sparse.linalg as spl
exec(open('spec.py').read().split('for p,r in')[0])
# independent check: 4th-order finite differences, generalized problem  lambda * D w = D( omega D w ) - 1/2 L-terms
def fd(p,r,N,L):
    h=L/N; x=-L/2+h*np.arange(N)
    def circ(c,off):
        A=np.zeros((N,N))
        for cc,o in zip(c,off): A+=cc*np.roll(np.eye(N),o,axis=1)
        return A
    D=circ([1,-8,8,-1],[-2,-1,1,2])/(12*h); I=np.eye(N); V=np.diag(1/np.cosh(x/np.sqrt(2))**2)
    # unknown v (profile perturbation), with w = D v ; v(-L/2)=0
    Dp=D+1j*p*I
    Lv=Dp@(Dp@Dp@D + 6*V@D + 3j*p*V - 3*D - 3j*r*I)
    B=D.astype(complex); A=-0.5*D@D-0.5*Lv
    keep=np.arange(1,N)            # v(left)=0; constant multiplier g closes the system
    one=np.ones((N,1))
    ev=sl.eigvals(np.hstack([A[:,keep],one]), np.hstack([B[:,keep],0*one]))
    ev=ev[np.isfinite(ev)&(np.abs(ev)<1e3)]
    return ev
for p,r in [(0.3,0.3),(1.0,0.3),(2.0,2.0)]:
    a=np.linalg.eigvals(M(p,r,192,36)); e=a[np.argmax(a.real)]
    for N in [240,360]:
        b=fd(p,r,N,36); near=b[np.argmin(np.abs(b-e))]
        print((p,r),'spectral',np.round(e,4),'FD',N,np.round(near,4))
