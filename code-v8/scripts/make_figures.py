import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import gamma as Gamma
import os
FIG='../out/figures'; os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':7.5,'figure.dpi':600,'savefig.dpi':600,'font.family':'serif'})
# Gauss-Hermite (probabilists') nodes for E[f(c - s Z)], Z~N(0,1)
GH_x, GH_w = hermegauss(200); GH_w = GH_w/np.sqrt(2*np.pi)
Ufun=lambda x: np.sqrt(2)*np.tanh(x/np.sqrt(2))
def mean_var(c,q,T):
    if q==0 or T==0: u=Ufun(c); return u, 0*u
    s=q*np.sqrt(T); m=np.sum(GH_w*Ufun(c[...,None]-s*GH_x),axis=-1); m2=np.sum(GH_w*Ufun(c[...,None]-s*GH_x)**2,axis=-1)
    return m, m2-m**2
def cov(c1,c2,q,T):
    s=q*np.sqrt(T); f=Ufun(c1[...,None]-s*GH_x)*Ufun(c2[...,None]-s*GH_x)
    return np.sum(GH_w*f,axis=-1)-np.sum(GH_w*Ufun(c1[...,None]-s*GH_x),-1)*np.sum(GH_w*Ufun(c2[...,None]-s*GH_x),-1)
rng=np.random.default_rng(20261225)
c=np.linspace(-6,8,1401)
omega=-0.5

# Fig 1: Family 1 slope and kink (kappa=Delta=2)
x=np.linspace(-8,8,1601)
V=1/np.cosh(x/np.sqrt(2))**2; U=Ufun(x)
fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
ax[0].plot(x,V,'k'); ax[0].set_xlabel(r'$\xi$'); ax[0].set_ylabel(r'$V(\xi)=U^{\prime}(\xi)$'); ax[0].set_title('(a) slope: bright soliton')
ax[1].plot(x,U,'k'); ax[1].set_xlabel(r'$\xi$'); ax[1].set_ylabel(r'$U(\xi)$'); ax[1].set_title('(b) integrated profile: kink')
for a_ in ax: a_.grid(alpha=.3)
fig.text(0.5,-0.02,r'Family 1 ($\kappa=\Delta=2$, $\mu=2$, $\lambda=0.5$, $\nu=a=b=c=1$)',ha='center',fontsize=7)
fig.tight_layout(); fig.savefig(f'{FIG}/fig1_family1_deterministic.png',bbox_inches='tight'); plt.close(fig)

# Fig 2: singular families (coth, Delta>0 and tan, Delta<0)
xx=np.linspace(-6,6,20001)
phi2=-1-(np.sqrt(2)/2)/np.tanh(np.sqrt(2)*xx/2)
V2=-1-4*phi2-2*phi2**2
phiT=-0.5+np.sqrt(7)/2*np.tan(np.sqrt(7)*xx/2)
VT=-4-2*phiT-2*phiT**2
V2[np.abs(V2)>40]=np.nan; VT[np.abs(VT)>40]=np.nan
fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
ax[0].plot(xx,V2,'k',lw=.8); ax[0].set_ylim(-10,10); ax[0].set_xlabel(r'$\xi$'); ax[0].set_ylabel(r'$V(\xi)$'); ax[0].set_title('(a) Family 2 (coth): singular at $\\xi=0$')
ax[1].plot(xx,VT,'k',lw=.8); ax[1].set_ylim(-30,30); ax[1].set_xlabel(r'$\xi$'); ax[1].set_title(r'(b) Family 5 (tan, $\Delta=-7$): poles')
for a_ in ax: a_.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{FIG}/fig2_singular_families.png',bbox_inches='tight'); plt.close(fig)

# Fig 3: deterministic kink and random-phase realizations (q=0.3, T=1, c=xi0-omega*T with xi0=0.5)
T=1.0; q=0.3; cen=0.5+0.5*T
fig,ax=plt.subplots(figsize=(6.2,3.0))
for i in range(6):
    z=rng.standard_normal()
    ax.plot(c,Ufun(c-q*np.sqrt(T)*z),lw=.6,alpha=.7,color='0.45')
ax.plot(c,Ufun(c),'k',lw=1.6,label=r'deterministic $U(\xi)$')
ax.plot([],[],color='0.45',lw=.6,label='6 random-phase realizations ($q_k=0.3$, $T=1$)')
ax.set_xlabel(r'$\xi$'); ax.set_ylabel(r'$u$'); ax.set_xlim(-4,6); ax.legend(loc='lower right'); ax.grid(alpha=.3)
ax.set_title('Random translation of the exact kink (shape unchanged per realization)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig3_realizations.png',bbox_inches='tight'); plt.close(fig)

# Fig 4: ensemble mean profiles vs noise intensity (T=1)
fig,ax=plt.subplots(figsize=(6.2,3.0))
for q_,st in [(0,'k-'),(0.1,'--'),(0.3,'-.'),(0.5,':')]:
    m,_=mean_var(c,q_,1.0); ax.plot(c,m,st,lw=1.2,label=f'$q_k={q_}$')
ax.set_xlabel(r'$\bar\xi=\xi_0-\omega T$'); ax.set_ylabel(r'$\mathrm{E}[u]$'); ax.set_xlim(-4,6); ax.legend(); ax.grid(alpha=.3)
ax.set_title('Ensemble mean: Gaussian smoothing of the kink ($T=1$)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig4_ensemble_mean.png',bbox_inches='tight'); plt.close(fig)

# Fig 5: variance profiles at different stochastic times (q=0.3)
fig,ax=plt.subplots(figsize=(6.2,3.0))
for T_,st in [(0.1,'k-'),(0.5,'--'),(1.0,'-.'),(2.0,':')]:
    _,v=mean_var(c,0.3,T_); ax.plot(c,v,st,lw=1.2,label=f'$T={T_}$')
ax.set_xlabel(r'$\bar\xi$'); ax.set_ylabel(r'$\mathrm{Var}(u)$'); ax.set_xlim(-4,6); ax.legend(); ax.grid(alpha=.3)
ax.set_title('Variance profiles of the random-phase field ($q_k=0.3$)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig5_variance_profiles.png',bbox_inches='tight'); plt.close(fig)

# Fig 6: parameter sweeps: (a) variance heatmap over (q,T) at c=1; (b) alpha coordinate sweep
qs=np.array([0.0,0.1,0.2,0.3,0.5]); Ts=np.array([0.1,0.5,1.0,2.0])
G=np.array([[mean_var(np.array(1.0),qq,TT)[1] for qq in qs] for TT in Ts])
fig,ax=plt.subplots(1,2,figsize=(6.8,2.9),gridspec_kw={'width_ratios':[1,1.1]})
im=ax[0].imshow(G,origin='lower',cmap='viridis',aspect='auto')
ax[0].set_xticks(range(len(qs))); ax[0].set_xticklabels(qs); ax[0].set_yticks(range(len(Ts))); ax[0].set_yticklabels(Ts)
ax[0].set_xlabel('$q_k$'); ax[0].set_ylabel('$T$'); ax[0].set_title(r'(a) Var$(u)$ at $\bar\xi=1$')
for i in range(len(Ts)):
    for j in range(len(qs)): ax[0].text(j,i,f'{G[i,j]:.3f}',ha='center',va='center',fontsize=5.5,color='w' if G[i,j]<G.max()/2 else 'k')
fig.colorbar(im,ax=ax[0],fraction=.046)
xphys=np.linspace(-0.5,2.0,400)
for al,st in [(0.6,'k-'),(0.8,'--'),(1.0,'-.')]:
    xi0=(1/al)*(xphys+1/Gamma(al))**al
    ax[1].plot(xphys,Ufun(xi0),st,lw=1.1,label=f'$\\alpha={al}$')
ax[1].set_xlabel('physical $x$'); ax[1].set_ylabel('$u$ (deterministic)'); ax[1].set_title('(b) $\\alpha$ changes the coordinate map only'); ax[1].legend(); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{FIG}/fig6_parameter_sweeps.png',bbox_inches='tight'); plt.close(fig)

# Fig 7: spatial covariance vs separation (q=0.3,T=1), analytic + MC markers
sep=np.linspace(0,5,200); c1=np.full_like(sep,0.5+0.5)
cv=cov(c1,c1+sep,0.3,1.0)
fig,ax=plt.subplots(figsize=(6.0,2.9))
ax.plot(sep,cv,'k',lw=1.3,label='analytic (common Brownian motion)')
Zs=np.random.default_rng(20261225).standard_normal(20000)
for s_ in [0.0,0.5,1.0,2.0,4.0]:
    u1=Ufun(1.0-0.3*Zs); u2=Ufun(1.0+s_-0.3*Zs)
    ax.plot(s_,np.cov(u1,u2)[0,1],'o',ms=3.5,color='C3',label='Monte Carlo ($N=20000$)' if s_==0 else None)
ax.set_xlabel(r'separation $\Delta\xi$'); ax.set_ylabel(r'$\mathrm{Cov}(u(\xi_1),u(\xi_2))$'); ax.grid(alpha=.3); ax.legend()
ax.set_title('Spatial covariance under common transport noise ($q_k=0.3$, $T=1$)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig7_spatial_covariance.png',bbox_inches='tight'); plt.close(fig)
print('figures written:', sorted(os.listdir(FIG)))
