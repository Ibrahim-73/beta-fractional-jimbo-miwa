import json, numpy as np
from scipy import integrate
OUT='../out'
Ufun=lambda x: np.sqrt(2)*np.tanh(x/np.sqrt(2))
Ufun2=lambda x: 2*np.tanh(x/np.sqrt(2))**2
phi=lambda z: np.exp(-0.5*z*z)/np.sqrt(2*np.pi)
def E(f,cen,sig):
    return integrate.quad(lambda z: f(cen-sig*z)*phi(z),-np.inf,np.inf,limit=400,epsabs=1e-13,epsrel=1e-13)[0]
q,T,c=0.3,1.0,1.0+0.0  # c = xi0 - omega*T with xi0=0.5 => 0.5+0.5=1.0
sig=q*np.sqrt(T)
m_a=E(Ufun,c,sig); v_a=E(Ufun2,c,sig)-m_a**2
res={'analytic_mean':m_a,'analytic_var':v_a,'replicates':[],'N_convergence':[]}
# 1) independent replicates, N=20000 each
errs_m=[];errs_v=[];inside_m=0;inside_v=0;R=40
for r in range(R):
    rng=np.random.default_rng(1000+r)
    u=Ufun(c-q*np.sqrt(T)*rng.standard_normal(20000))
    m=u.mean(); v=u.var(ddof=1); sem=np.sqrt(v/20000); sev=v*np.sqrt(2/19999)
    errs_m.append(m-m_a); errs_v.append(v-v_a)
    inside_m+= abs(m-m_a)<=1.96*sem; inside_v+= abs(v-v_a)<=1.96*sev
    res['replicates'].append(dict(seed=1000+r,mean=m,var=v))
res['replicate_summary']=dict(R=R,N=20000,mean_bias=float(np.mean(errs_m)),mean_bias_SE=float(np.std(errs_m,ddof=1)/np.sqrt(R)),
    var_bias=float(np.mean(errs_v)),var_bias_SE=float(np.std(errs_v,ddof=1)/np.sqrt(R)),
    frac_mean_in_95CI=inside_m/R, frac_var_in_95CI=inside_v/R)
# 2) N-convergence (one long stream, prefixes)
rng=np.random.default_rng(20261225); Zbig=rng.standard_normal(200000)
for N in [1000,5000,20000,100000,200000]:
    u=Ufun(c-q*np.sqrt(T)*Zbig[:N]); v=u.var(ddof=1)
    res['N_convergence'].append(dict(N=N,mean=u.mean(),mean_err=abs(u.mean()-m_a),var=v,var_err=abs(v-v_a),
        mean_SE=np.sqrt(v/N), var_SE=v*np.sqrt(2/(N-1))))
json.dump(res,open(f'{OUT}/mc_convergence.json','w'),indent=2,default=float)
print('analytic mean %.8f var %.8f'%(m_a,v_a))
print('replicate summary:',res['replicate_summary'])
for r in res['N_convergence']: print(r['N'],'mean_err %.2e (SE %.2e)  var_err %.2e (SE %.2e)'%(r['mean_err'],r['mean_SE'],r['var_err'],r['var_SE']))
print('sample mean of Z (seed 20261225, N=20000):', np.random.default_rng(20261225).standard_normal(20000).mean())
