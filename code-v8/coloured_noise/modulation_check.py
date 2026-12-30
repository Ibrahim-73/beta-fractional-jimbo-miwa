"""Symbolic checks: (i) exactness failure of U(xi-Phi), (ii) solvability / shape correction, (iii) amplitude-noise drift."""
import sympy as sp
x,X,Z,T=sp.symbols('xi X Z T')
U=sp.sqrt(2)*sp.tanh(x/sp.sqrt(2)); V=sp.diff(U,x)
def zero(e): return sp.simplify(sp.factor(sp.together(e.rewrite(sp.exp))))
# (i) residual of u=U(xi-Phi(X,Z)) with a=b=c=1, omega=-1/2.  Coordinates: xi=X+Y+Z-omega T
F=sp.Function('U'); Phi=sp.Function('Phi')(X,Z)
s=sp.symbols('s')
dX=lambda f: sp.diff(f,X)+sp.diff(f,s); dY=lambda f: sp.diff(f,s); dZ=lambda f: sp.diff(f,Z)+sp.diff(f,s)
u=F(s-Phi)
L=dX(dX(dX(dY(u))))+3*dX(dX(u))*dY(u)+3*dX(u)*dX(dY(u))-3*dX(dZ(u))
R=sp.expand((L+dY(u)*0 + sp.diff(u,s,2)).doit())
g=[F(s-Phi).diff(s,n) for n in range(5)]
p=1-sp.diff(Phi,X); q=1-sp.diff(Phi,Z); PXX=sp.diff(Phi,X,2); PXXX=sp.diff(Phi,X,3); PXZ=sp.diff(Phi,X,Z)
claimed=p**3*g[4]+6*p**2*g[1]*g[2]-3*p*q*g[2]+g[2]-3*p*PXX*g[3]-PXXX*g[2]-3*PXX*g[1]**2+3*PXZ*g[1]
print('(i) residual formula difference:', sp.simplify(sp.expand(R-claimed.doit())))
# (ii) solvability: H w = c1 V + c2 V^2, H=-1/2 d^2 + 1 - 3V, c1=-2 Phi_X, c2=3/2 Phi_X
w1=1/sp.cosh(x/sp.sqrt(2))**2*(1-sp.sqrt(2)*x*sp.tanh(x/sp.sqrt(2)))
H=lambda w:-sp.diff(w,x,2)/2+w-3*V*w
for pt in [sp.Rational(1,7),sp.Rational(4,5),sp.Rational(23,10)]:
    print('(ii) H w1 - (-2V+3V^2/2) at',pt,':',sp.N((H(w1)-(-2*V+sp.Rational(3,2)*V**2)).subs(x,pt),30))
print('(ii) symbolic:',zero(H(w1)-(-2*V+sp.Rational(3,2)*V**2)))
print('(ii) integral of w1:', sp.N(sp.Integral(w1,(x,-60,60)),20))
# (iii) Ito drift of M = exp(sig W - sig^2 T/2): Stratonovich dM = sig M o dW - sig^2 M/2 dT
sig,W=sp.symbols('sigma W'); M=sp.exp(sig*W-sig**2*T/2)
print('(iii) Ito drift of M:', sp.simplify(sp.diff(M,T)+sp.diff(M,W,2)/2), '; d<sig M,W>/2 =', sp.simplify(sig*sp.diff(M,W)/(2*M)),'* M')
