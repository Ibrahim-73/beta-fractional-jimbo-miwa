"""New v6 calculations: uncertain-propagation illustration, coherence time, transport vs amplitude noise."""
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import integrate, optimize
from scipy.special import gamma
import os
HERE=os.environ.get('OUT','../out'); FIG=f'{HERE}/figures'; os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({'font.size':8,'font.family':'serif'})
phi=lambda z:np.exp(-z*z/2)/np.sqrt(2*np.pi)
def E(f): return integrate.quad(lambda z:f(z)*phi(z),-12,12,epsabs=1e-13,epsrel=1e-13,limit=400)[0]
U=lambda x:np.sqrt(2)*np.tanh(x/np.sqrt(2))
R={}
# ---- 1. uncertain propagation (illustrative)
al=0.8; H=2.0; L=500.0; D=7200.0; s0=300.0
tau=lambda t:(t+1/gamma(al))**al/al; t0=tau(0.0); d1=tau(1.0)-t0
qk=np.sqrt(2)*s0/(L*np.sqrt(d1))
rows=[]
fig,ax=plt.subplots(3,1,figsize=(6.0,5.6),sharex=True)
for a_,t in zip(ax,[0.5,1.0,3.0]):
    d=tau(t)-t0; s=s0*np.sqrt(d/d1); xf=D*d
    rows.append(dict(t=t,T=tau(t),dT=d,s=s,xf=xf,lo=xf-1.96*s,hi=xf+1.96*s))
    x=np.linspace(-1500,xf+2500 if False else 24000,3000); x=np.linspace(xf-1800,xf+1800,500)
    det=H/2*np.tanh((x-xf)/L)
    m=np.array([E(lambda z:H/2*np.tanh((xx-xf-s*z)/L)) for xx in x])
    m2=np.array([E(lambda z:(H/2*np.tanh((xx-xf-s*z)/L))**2) for xx in x]); sd=np.sqrt(np.maximum(m2-m*m,0))
    r=x-xf
    a_.fill_between(r,m-2*sd,m+2*sd,color='0.82',label=r'mean $\pm$ 2 SD')
    a_.plot(r,H/2*np.tanh((r-1.96*s)/L),'C3:',lw=1,label='exact pointwise 95% limits'); a_.plot(r,H/2*np.tanh((r+1.96*s)/L),'C3:',lw=1)
    a_.plot(r,det,'k',lw=1.2,label='deterministic'); a_.plot(r,m,'C0--',lw=1.2,label='ensemble mean')
    a_.set_title(f't = {t} h  (s = {s:.0f} m)'); a_.set_ylabel('u (m)'); a_.grid(alpha=.3)
ax[0].legend(fontsize=6,loc='lower right'); ax[2].set_xlabel(r'$x-x_f(t)$ (m)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig_app.png',dpi=600); plt.close(fig)
dh=d1*(L/s0)**2; th=(al*(t0+dh))**(1/al)-1/gamma(al)
R['app']=dict(alpha=al,H=H,L=L,D=D,s0=s0,tau0=t0,dtau1=d1,qk=qk,rows=rows,t_s_equals_L=th)
# ---- 2. coherence time: peak of ensemble-mean slope
S=lambda sig:E(lambda z:1/np.cosh(sig*z/np.sqrt(2))**2)
sig=optimize.brentq(lambda s:S(s)-0.5,0.1,20,xtol=1e-12,rtol=1e-14)
coh=[]
for q in [0.1,0.2,0.3,0.5]:
    T=(sig/q)**2; t=(al*(t0+T))**(1/al)-1/gamma(al); coh.append(dict(q=q,Tcoh=T,tcoh=t,S=S(q*np.sqrt(T))))
R['coh']=dict(sigma_star=sig,residual=S(sig)-0.5,rows=coh)
qq=np.linspace(0.08,0.55,200)
fig,ax=plt.subplots(figsize=(5.0,2.7)); ax.plot(qq,(sig/qq)**2,'k',label=r'$T_{coh}=(\sigma_*/q_k)^2$')
ax.plot([r['q'] for r in coh],[r['Tcoh'] for r in coh],'o',color='C3'); ax.set_yscale('log')
ax.set_xlabel(r'$q_k$'); ax.set_ylabel(r'$T_{coh}$'); ax.grid(alpha=.3,which='both'); ax.legend()
fig.tight_layout(); fig.savefig(f'{FIG}/fig_coh.png',dpi=600); plt.close(fig)
# ---- 3. transport vs amplitude noise
q,T,c=0.3,1.0,1.0
def tr(x):
    m=E(lambda z:U(x-q*np.sqrt(T)*z)); return m, E(lambda z:(U(x-q*np.sqrt(T)*z)-m)**2)
mc,vc=tr(c); s2=np.log(1+vc/U(c)**2)/T; sg=np.sqrt(s2)
x=np.linspace(-6,6,601); M=np.array([tr(v) for v in x]); va=U(x)**2*(np.exp(s2*T)-1)
i=np.argmax(M[:,1])
R['cmp']=dict(q=q,T=T,centre=c,U=U(c),vtr=vc,sigma=sg,mtr=mc,mamp=U(c),vmax_tr=M[i,1],xmax_tr=x[i],vsup_amp=2*(np.exp(s2*T)-1),
  check_vamp=U(c)**2*(np.exp(s2*T)-1))
fig,ax=plt.subplots(1,2,figsize=(6.4,2.6))
ax[0].plot(x,M[:,0],'k',label='transport'); ax[0].plot(x,U(x),'C3--',label='amplitude'); ax[0].set_title('(a) ensemble mean'); ax[0].set_xlabel(r'$\bar\xi$')
ax[1].plot(x,M[:,1],'k'); ax[1].plot(x,va,'C3--'); ax[1].plot(c,vc,'ko',ms=3); ax[1].set_title('(b) variance'); ax[1].set_xlabel(r'$\bar\xi$')
for a_ in ax: a_.grid(alpha=.3)
ax[0].legend(); fig.tight_layout(); fig.savefig(f'{FIG}/fig_cmp.png',dpi=600); plt.close(fig)
json.dump(R,open(f'{HERE}/v6_results.json','w'),indent=1,default=float)
print(json.dumps(R,indent=1,default=float))
