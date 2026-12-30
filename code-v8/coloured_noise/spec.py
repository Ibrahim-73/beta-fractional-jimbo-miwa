import numpy as np
def ops(N,L):
    x=-L/2+L*np.arange(N)/N
    k=2*np.pi*np.fft.fftfreq(N,L/N); 
    F=np.fft.fft(np.eye(N),axis=0); Fi=np.fft.ifft(np.eye(N),axis=0)
    D=np.real(Fi@np.diag(np.where(np.abs(k)==np.abs(k).max(),0,1j*k))@F)
    return x,k,D
def M(p,r,N=192,L=36.0):
    x,k,D=ops(N,L); I=np.eye(N)
    V=np.diag(1/np.cosh(x/np.sqrt(2))**2)
    # antiderivative of zero-mean w with v(-L/2)=0
    kk=k.copy(); inv=np.zeros(N,complex); inv[kk!=0]=1/(1j*kk[kk!=0]); inv[N//2]=0
    F=np.fft.fft(I,axis=0); Fi=np.fft.ifft(I,axis=0)
    J=np.real(Fi@np.diag(inv)@F); J=J-J[0,:][None,:]
    Pi=I-np.ones((N,N))/N
    Dp=D+1j*p*I
    inner=Dp@Dp+6*V-3*I+(3j*p*V-3j*r*I)@J
    A=-0.5*D-0.5*(Dp@inner)      # omega=-1/2
    # orthonormal basis of zero-mean, Nyquist-free functions
    cols=[np.cos(2*np.pi*n*(x+L/2)/L) for n in range(1,N//2)]+[np.sin(2*np.pi*n*(x+L/2)/L) for n in range(1,N//2)]
    Q=np.array(cols).T*np.sqrt(2/N)
    return Q.T@(Pi@A)@Q
for p,r in [(0,0),(0.05,0),(0.1,0),(0.2,0),(0,0.05),(0,0.1),(0,0.2),(0.3,0.3),(1.0,0),(0,1.0)]:
    ev=np.linalg.eigvals(M(p,r)); i=np.argsort(-ev.real)
    near=ev[np.argsort(np.abs(ev))][:2]
    print(f'p={p} r={r}: max Re={ev.real.max():.5f}; two nearest 0:',np.round(near,5))
