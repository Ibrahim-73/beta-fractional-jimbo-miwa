"""Pseudo-spectral 3D solver (xi, X, Z) for the slope w = u_xi of
   2 d(u_Y) + L(u) dT + 2 d_Y[(d_Y u) o dW^Q(X,Z,T)] = 0,   a=b=c=1, omega=-1/2, front U=sqrt2 tanh(xi/sqrt2).
 State: w_pert = w - V, zero xi-mean (fixed jump of u). Coordinates at fixed phase: d_X=d_xi+d_x, d_Y=d_xi, d_Z=d_xi+d_z.
 dw = [ -w_xi/2 - (1/2) P d_X( w_XX + 6 V w + 3 w^2 + 3 (V+w) v_x - 3 w - 3 v_z ) ] dT  - d_xi[ w_total o dW^Q ]
 Splitting: ETDRK2 half step (drift) / exact column-wise shift (noise) / half step: converges to the Stratonovich solution."""
import numpy as np, scipy.fft as fft
class Solver:
    def __init__(s,Nxi=96,Nx=16,Nz=16,L=36.0,k0=0.3,dt=0.01):
        s.Nxi,s.Nx,s.Nz,s.L,s.k0,s.dt=Nxi,Nx,Nz,L,k0,dt
        s.xi=-L/2+L*np.arange(Nxi)/Nxi; Lt=2*np.pi/k0
        s.x=Lt*np.arange(Nx)/Nx; s.z=Lt*np.arange(Nz)/Nz
        k=2*np.pi*fft.fftfreq(Nxi,L/Nxi); p=k0*fft.fftfreq(Nx,1/Nx); r=k0*fft.fftfreq(Nz,1/Nz)
        s.k=k; s.K,s.P,s.R=np.meshgrid(k,p,r,indexing='ij')
        s.V=(1/np.cosh(s.xi/np.sqrt(2))**2)[:,None,None]
        mask=lambda n:np.abs(fft.fftfreq(n,1/n))<n/3
        s.mask=(mask(Nxi)[:,None,None]&mask(Nx)[None,:,None]&mask(Nz)[None,None,:])&(np.abs(s.K)>0)
        s.ik_inv=np.zeros_like(s.K,complex); nz=s.K!=0; s.ik_inv[nz]=1/(1j*s.K[nz])
        A=np.zeros_like(s.K,complex); K,P,R=s.K,s.P,s.R
        A[nz]=-0.5j*K[nz]-0.5j*(K+P)[nz]*(-(K+P)[nz]**2-3-3*R[nz]/K[nz])
        s.A=np.where(s.mask,A,0); s.coef={}
    def etd(s,h):
        if h not in s.coef:
            z=s.A*h; small=np.abs(z)<1e-3; zz=np.where(small,1,z)
            p1=np.where(small,1+z/2+z*z/6,(np.exp(zz)-1)/zz); p2=np.where(small,.5+z/6+z*z/24,(np.exp(zz)-1-zz)/zz**2)
            s.coef[h]=(np.exp(z),h*p1,h*p2)
        return s.coef[h]
    ax=(-3,-2,-1)
    def fwd(s,f): return fft.fftn(f,axes=s.ax,workers=-1)
    def inv(s,F): return fft.ifftn(F,axes=s.ax,workers=-1).real
    def nonlin(s,W):
        w=s.inv(W); J=W*s.ik_inv
        v=s.inv(J); v=v-v[...,:1,:,:]                       # v=0 at upstream boundary
        vx=fft.ifft(1j*s.P[0]*fft.fft(v,axis=-2),axis=-2).real
        G=6*s.V*w+3*w*w+3*(s.V+w)*vx
        return np.where(s.mask,-0.5j*(s.K+s.P)*s.fwd(G),0)
    def drift(s,W,h):
        E,f1,f2=s.etd(h); N0=s.nonlin(W); a=E*W+f1*N0
        return a+f2*(s.nonlin(a)-N0)
    def shift(s,W,d):                                        # exact noise flow: w_total(xi) -> w_total(xi-d(x,z))
        wk=fft.fft(s.inv(W),axis=-3)
        ws=fft.ifft(wk*np.exp(-1j*s.k[:,None,None]*d[...,None,:,:]),axis=-3).real
        Vs=1/np.cosh((s.xi[:,None,None]-d[...,None,:,:])/np.sqrt(2))**2
        return np.where(s.mask,s.fwd(ws+Vs-s.V),0)
    def run(s,W,T,dW=None):
        n=int(round(T/s.dt))
        for j in range(n):
            W=s.drift(W,s.dt/2)
            if dW is not None: W=s.shift(W,dW(j))
            W=s.drift(W,s.dt/2)
        return W
def noise_modes(Mc,k0,ell,Nx,Nz):
    """real orthonormal Fourier modes with Gaussian spectrum; sum of pointwise variances = 1"""
    x=2*np.pi/k0*np.arange(Nx)/Nx; z=2*np.pi/k0*np.arange(Nz)/Nz; X,Z=np.meshgrid(x,z,indexing='ij')
    f=[];lam=[]
    for i in range(-Mc,Mc+1):
        for j in range(-Mc,Mc+1):
            if (i,j)<(0,0): continue
            l=np.exp(-(k0*ell)**2*(i*i+j*j)/2); ph=k0*(i*X+j*Z)
            if i==0 and j==0: f.append(np.ones_like(X)); lam.append(l)
            else:
                f+= [np.cos(ph),np.sin(ph)]; lam+=[2*l,2*l] if False else [2*l,2*l]
    f=np.array(f); lam=np.array(lam)
    var=(lam[:,None,None]*f**2).sum(0)
    return f*np.sqrt(lam)[:,None,None]/np.sqrt(var.mean())
