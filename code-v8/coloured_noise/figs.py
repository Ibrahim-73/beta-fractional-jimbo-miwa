import numpy as np, json, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('spec.py').read().split('for p,r in')[0])
os.makedirs('figures',exist_ok=True); plt.rcParams.update({'font.size':8,'font.family':'serif'})
g=np.linspace(-1.2,1.2,33); G=np.array([[np.linalg.eigvals(M(p,r,96,36)).real.max() for r in g] for p in g])
L=json.load(open('linear.json'))
fig,ax=plt.subplots(1,2,figsize=(6.6,2.7))
im=ax[0].pcolormesh(g,g,np.maximum(G,0),shading='nearest',cmap='magma'); fig.colorbar(im,ax=ax[0],label=r'$\max\,\mathrm{Re}\,\lambda$')
ax[0].set_xlabel('$r$'); ax[0].set_ylabel('$p$'); ax[0].set_title('(a) transverse growth rate')
for ell,st in [('0','o-'),('1','s--'),('4','^-.')]:
    ax[1].semilogy([t[0] for t in L['trunc'][ell]],[t[2] for t in L['trunc'][ell]],st,label=rf'$\ell={ell}$',ms=3)
ax[1].set_xlabel('noise cutoff $M_c$'); ax[1].set_ylabel('shape measure $D$'); ax[1].set_title('(b) truncation, $q=0.1$, $T=1$'); ax[1].legend(); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig('figures/fig_stab.png',dpi=600); plt.close(fig)
E={k:json.load(open(f'ens_{k}.json')) for k in ['q0.3_l1','q0.3_l4','q0.3_l8']}
xi=np.array(E['q0.3_l1']['xi']); V=lambda x:1/np.cosh(x/np.sqrt(2))**2
gx,gw=np.polynomial.hermite_e.hermegauss(120); gw=gw/np.sqrt(2*np.pi)
S=V(xi[:,None]-0.3*gx); sm=S@gw; sv=(S**2)@gw-sm**2
fig,ax=plt.subplots(1,3,figsize=(6.9,2.4))
ax[0].plot(xi,sm,'k',label='scalar (exact)'); ax[1].plot(xi,sv,'k')
for k,st in [('q0.3_l1','C3--'),('q0.3_l4','C0-.'),('q0.3_l8','C2:')]:
    e=E[k]; ax[0].plot(xi,e['mean'],st,label=rf"$\ell={e['ell']:.0f}$"); ax[1].plot(xi,e['var'],st)
    ax[2].plot(e['sep'],np.array(e['cov'])/e['cov'][0],st)
ax[2].axhline(1,color='k',lw=1)
for a,t,xl in zip(ax,['(a) mean of $w$','(b) variance of $w$','(c) correlation'],[r'$\xi$',r'$\xi$','separation in $X$']): a.set_title(t); a.set_xlabel(xl); a.grid(alpha=.3)
ax[0].set_xlim(-6,6); ax[1].set_xlim(-6,6); ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig('figures/fig_colored.png',dpi=600); plt.close(fig)
