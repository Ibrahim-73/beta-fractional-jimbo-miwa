"""Full Riccati coefficient solution, branch construction and residuals (all computed, none hard-coded).
Assumptions: a != 0, nu != 0; k, m > 0; Delta = mu^2 - 4*lambda*nu."""
import sympy as sp
xi=sp.symbols('xi',real=True); a,nu=sp.symbols('a nu',nonzero=True); lam,mu,kap,ph=sp.symbols('lambda mu kappa phi')
k,m=sp.symbols('k m',positive=True); A0,A1,A2=sp.symbols('A0 A1 A2')
D=lambda e: sp.diff(e,ph)*(lam+mu*ph+nu*ph**2)
V=A0+A1*ph+A2*ph**2
eqs=sp.Poly(sp.expand(D(D(V))+3*V**2/a-kap*V),ph).all_coeffs()
print('Coefficient equations (phi^4..phi^0):'); [print('  ',sp.factor(e)) for e in eqs]
sols=sp.solve(eqs,[A0,A1,A2,kap],dict=True)
print('All solution sets:'); 
for s in sols: print('  ',{str(k_):sp.factor(v) for k_,v in s.items()})
def zero(e): 
    r=sp.simplify(sp.factor(sp.together(e.rewrite(sp.exp))))
    return r
branches=[ # name, Delta, sign, w(xi), V, U
 ('tanh +',4*k**2, 1,-k*sp.tanh(k*xi), 2*a*k**2/sp.cosh(k*xi)**2, 2*a*k*sp.tanh(k*xi)),
 ('tanh -',4*k**2,-1,-k*sp.tanh(k*xi), -4*a*k**2/3+2*a*k**2/sp.cosh(k*xi)**2, -4*a*k**2*xi/3+2*a*k*sp.tanh(k*xi)),
 ('coth +',4*k**2, 1,-k*sp.coth(k*xi), -2*a*k**2/sp.sinh(k*xi)**2, 2*a*k*sp.coth(k*xi)),
 ('coth -',4*k**2,-1,-k*sp.coth(k*xi), -4*a*k**2/3-2*a*k**2/sp.sinh(k*xi)**2, -4*a*k**2*xi/3+2*a*k*sp.coth(k*xi)),
 ('tan +',-4*m**2, 1, m*sp.tan(m*xi), -2*a*m**2/sp.cos(m*xi)**2, -2*a*m*sp.tan(m*xi)),
 ('tan -',-4*m**2,-1, m*sp.tan(m*xi), 4*a*m**2/3-2*a*m**2/sp.cos(m*xi)**2, 4*a*m**2*xi/3-2*a*m*sp.tan(m*xi)),
 ('cot +',-4*m**2, 1,-m*sp.cot(m*xi), -2*a*m**2/sp.sin(m*xi)**2, 2*a*m*sp.cot(m*xi)),
 ('cot -',-4*m**2,-1,-m*sp.cot(m*xi), 4*a*m**2/3-2*a*m**2/sp.sin(m*xi)**2, 4*a*m**2*xi/3+2*a*m*sp.cot(m*xi)),
 ('rational',0,1,-1/xi,-2*a/xi**2, 2*a/xi)]
for n,Dl,s,w,Vb,Ub in branches:
    phi=(w-mu/2)/nu; l=(mu**2-Dl)/(4*nu); K=s*Dl
    aux=zero(sp.diff(phi,xi)-l-mu*phi-nu*phi**2)
    A0v=a*(K-mu**2-8*l*nu)/6
    build=zero(A0v-2*a*mu*nu*phi-2*a*nu**2*phi**2-Vb)
    der=zero(sp.diff(Ub,xi)-Vb)
    res=zero(sp.diff(Vb,xi,2)+3*Vb**2/a-K*Vb)
    print(f'{n:9s} aux={aux} ansatz-V={build} U\'-V={der} residual={res}')
# translation equivalences
for i,j in [(4,6),(5,7)]:
    d=zero((branches[i][4].subs(xi,xi+sp.pi/(2*m))-branches[j][4]))
    print('translation',branches[i][0],'->',branches[j][0],'difference',d)
