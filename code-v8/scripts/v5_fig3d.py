import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import gamma
FIG='../out/figures'
plt.rcParams.update({'font.size':8,'font.family':'serif'})
gx,gw=hermegauss(200); gw=gw/np.sqrt(2*np.pi)
U=lambda x:np.sqrt(2)*np.tanh(x/np.sqrt(2)); V=lambda x:1/np.cosh(x/np.sqrt(2))**2
S=-8.0; om=-0.5
def phase(x,t,al):  # y=z=0, a=b=c=1, constant phase shift S
    k=1/gamma(al); return ((x+k)**al+2*k**al)/al - om*(t+k)**al/al + S
def surf(X,Y,Z,xl,yl,zl,fn,cmap='viridis',el=28,az=-60):
    fig=plt.figure(figsize=(5.6,4.2)); ax=fig.add_subplot(111,projection='3d')
    p=ax.plot_surface(X,Y,Z,cmap=cmap,rcount=150,ccount=150,linewidth=0,antialiased=False)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_zlabel(zl); ax.view_init(el,az)
    fig.colorbar(p,ax=ax,shrink=.6,pad=.1); fig.savefig(f'{FIG}/{fn}.png',dpi=600,bbox_inches='tight',pad_inches=.25); plt.close(fig)
x=np.linspace(0,14,300); t=np.linspace(0,14,300); X,Tm=np.meshgrid(x,t); xi=phase(X,Tm,0.8)
surf(X,Tm,U(xi),'$x$','$t$','$U$','fig3d_kink')
surf(X,Tm,V(xi),'$x$','$t$','$V$','fig3d_slope','magma')
xx=np.linspace(-6,6,250); T=np.linspace(0,4,200); XX,TT=np.meshgrid(xx,T)
c=XX-om*TT; vals=U(c[...,None]-0.3*np.sqrt(TT)[...,None]*gx); M=(vals*gw).sum(-1); Var=((vals-M[...,None])**2*gw).sum(-1)
surf(XX,TT,M,'$X$','$T$',r'$\mathrm{E}[u]$','fig3d_mean')
surf(XX,TT,Var,'$X$','$T$',r'$\mathrm{Var}(u)$','fig3d_var','inferno')
al=np.linspace(0.5,1.0,200); x2=np.linspace(0,14,300); X2,A=np.meshgrid(x2,al)
surf(X2,A,U(phase(X2,4.0,A)),'$x$',r'$\alpha$','$U$','fig3d_alpha')
print('phase range',phase(X,Tm,0.8).min(),phase(X,Tm,0.8).max(),'var max',Var.max())
