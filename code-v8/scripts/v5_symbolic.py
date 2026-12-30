import sympy as sp
x=sp.symbols('xi'); a=sp.symbols('a',positive=True); s=sp.symbols('s',positive=True)  # s=sqrt|Delta|
def res(V,kap): 
    R=sp.diff(V,x,2)+3/a*V**2-kap*V
    return sp.simplify(sp.factor(sp.simplify(R.rewrite(sp.exp))))
D=s**2
cases={
 'tanh k=+D':(a*D/2/sp.cosh(s*x/2)**2, D),
 'tanh k=-D':(-a*D/3+a*D/2/sp.cosh(s*x/2)**2, -D),
 'coth k=+D':(-a*D/2/sp.sinh(s*x/2)**2, D),
 'coth k=-D':(-a*D/3-a*D/2/sp.sinh(s*x/2)**2, -D),
 'tan k=Delta=-s^2':(-a*s**2/2/sp.cos(s*x/2)**2, -s**2),
 'tan k=-Delta=+s^2':(a*s**2/3-a*s**2/2/sp.cos(s*x/2)**2, s**2),
 'cot k=Delta=-s^2':(-a*s**2/2/sp.sin(s*x/2)**2, -s**2),
 'cot k=-Delta=+s^2':(a*s**2/3-a*s**2/2/sp.sin(s*x/2)**2, s**2),
 'rational k=0':(-2*a/x**2, 0)}
for n,(V,k) in cases.items(): print(n,'residual =',res(V,k))
# closed forms agree with A0+A1 phi+A2 phi^2
lam,mu,nu=sp.symbols('lambda mu nu')
def build(ph,Dl,kap): return a*(kap-mu**2-8*lam*nu)/6-2*a*mu*nu*ph-2*a*nu**2*ph**2
import random
vals={a:sp.Rational(5,4),mu:sp.Rational(7,3),nu:sp.Rational(4,5),x:sp.Rational(3,7)}
for sign,l in [('pos',sp.Rational(1,3)),('neg',3)]:
    Dv=(mu**2-4*l*nu).subs(vals); q=sp.sqrt(abs(Dv))
    if Dv>0:
        phs={'tanh':-mu/(2*nu)-q/(2*nu)*sp.tanh(q*x/2),'coth':-mu/(2*nu)-q/(2*nu)*sp.coth(q*x/2)}
    else:
        phs={'tan':-mu/(2*nu)+q/(2*nu)*sp.tan(q*x/2),'cot':-mu/(2*nu)-q/(2*nu)*sp.cot(q*x/2)}
    for nm,ph in phs.items():
        for k in (1,-1):
            key=[c for c in cases if c.startswith(nm+' ') and (('k=+D' in c or 'k=Delta' in c) if k==1 else ('k=-D' in c or 'k=-Delta' in c))][0]
            d=(build(ph,Dv,k*Dv).subs(lam,l)-cases[key][0].subs(s,q)).subs(vals)
            print('match',key,sp.N(d,30))
# rational limit
ph=-mu/(2*nu)-1/(nu*x); l=mu**2/(4*nu)
print('rational match',sp.simplify(build(ph,0,0).subs(lam,l)-(-2*a/x**2)))
# redundancy identities
t=sp.symbols('t')
for n,L,R in [('coth+csch',sp.coth(t)+1/sp.sinh(t),sp.coth(t/2)),('coth-csch',sp.coth(t)-1/sp.sinh(t),sp.tanh(t/2)),
 ('tan+sec',sp.tan(t)+1/sp.cos(t),sp.tan(t/2+sp.pi/4)),('tan-sec',sp.tan(t)-1/sp.cos(t),sp.tan(t/2-sp.pi/4)),
 ('cot+csc',sp.cot(t)+1/sp.sin(t),sp.cot(t/2)),('cot-csc',sp.cot(t)-1/sp.sin(t),-sp.tan(t/2)),
 ('tanh+isech',sp.tanh(t)+sp.I/sp.cosh(t),sp.tanh(t/2+sp.I*sp.pi/4))]:
    print(n,[abs(complex(sp.N((L-R).subs(t,v),25)))<1e-20 for v in (sp.Rational(1,3),sp.Rational(9,7))])
