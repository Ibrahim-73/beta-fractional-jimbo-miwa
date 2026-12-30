import json, numpy as np, sympy as sp
from scipy import integrate
OUT='../out'
phi=lambda z: np.exp(-0.5*z*z)/np.sqrt(2*np.pi)
def E(f,c,s): return integrate.quad(lambda z:f(c-s*z)*phi(z),-12,12,epsabs=1e-15,epsrel=1e-14,limit=400)[0]
def moments(U,c,s):
    m=E(U,c,s); v=E(lambda x:(U(x)-m)**2,c,s); m4=E(lambda x:(U(x)-m)**4,c,s); return m,v,m4
seVar=lambda v,m4,N: np.sqrt((m4-v*v*(N-3)/(N-1))/N)
U=lambda x: np.sqrt(2)*np.tanh(x/np.sqrt(2))
m,v,m4=moments(U,1.0,0.3)
print('mean %.8f var %.10f mu4 %.6e'%(m,v,m4))
res={'mu4':m4,'var':v,'N':{}}
for N in [1000,5000,20000,100000,200000]:
    res['N'][N]=(seVar(v,m4,N),np.sqrt(v/N)); print(N,'SEvar exact %.3e  SEmean(analytic var) %.3e'%(seVar(v,m4,N),np.sqrt(v/N)))
mc=json.load(open(f'{OUT}/mc_convergence.json'))
for r in mc['N_convergence']: print('table SE mean',r['N'],'%.3e'%r['mean_SE'])
reps=mc['replicates']; se=seVar(v,m4,20000)
cov=np.mean([abs(r['var']-v)<=1.96*se for r in reps]); res['cov_var_exact']=float(cov)
print('variance coverage with exact SE:',cov)
# kink-type branch: kappa=-Delta=-2, a=b=c=1 -> omega=(kappa-3)/2=-2.5
om=-2.5
V2=lambda x: -2/3+1/np.cosh(x/np.sqrt(2))**2
U2=lambda x: -2*x/3+np.sqrt(2)*np.tanh(x/np.sqrt(2))
x=sp.symbols('x'); Ue=-sp.Rational(2,3)*x+sp.sqrt(2)*sp.tanh(x/sp.sqrt(2))
ode=sp.diff(Ue,x,4)+6*sp.diff(Ue,x)*sp.diff(Ue,x,2)-(2*sp.Rational(-5,2)+3)*sp.diff(Ue,x,2)
print('ODE4 residual kink-type:',sp.simplify(ode.rewrite(sp.exp)))
q,T,xi0,N=0.3,1.0,0.5,20000; c=xi0-om*T
Z=np.random.default_rng(20261225).standard_normal(N); kink=[]
for name,f in [('U',U2),('V',V2)]:
    m,v,m4=moments(f,c,q*np.sqrt(T)); s=f(c-q*np.sqrt(T)*Z); mm=s.mean(); vv=s.var(ddof=1)
    kink.append(dict(q=name,c=c,am=m,mm=mm,em=abs(mm-m),sem=np.sqrt(v/N),av=v,mv=vv,ev=abs(vv-v),sev=seVar(v,m4,N),mu4=m4))
    print(name,kink[-1])
res['kink']=kink
json.dump(res,open(f'{OUT}/v5_stats.json','w'),indent=1,default=float)
