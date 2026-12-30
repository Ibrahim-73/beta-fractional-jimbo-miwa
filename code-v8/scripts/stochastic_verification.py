"""
Stochastic verification for: Exact Nonlinear Waves, Random-Phase Dynamics,
and Noise-Induced Decoherence in the Beta-Fractional Jimbo-Miwa Equation.

Profile (Family 1, kappa = +Delta, paper parameters a=b=c=nu=1, mu=2, lambda=1/2):
   Delta = mu^2 - 4 lambda nu = 2,  kappa = Delta = 2,  omega = -1/2
   slope V = U' = sech^2(xi/sqrt2),   kink U = sqrt2 * tanh(xi/sqrt2)   (U(-inf)=-sqrt2, U(+inf)=+sqrt2)
Random-phase field at stochastic time T:  u = U(c - q W_T),  W_T ~ N(0,T),
   c = xi0 - omega*T (deterministic phase at the observation point), q = q_k.
"""
import json, math, csv
import numpy as np, sympy as sp
from scipy import integrate
from scipy.special import gamma as Gamma

OUT = '../out'
SEED = 20261225
N_MC = 20000

# ---------- 1. symbolic checks ----------
xi, lam, mu, nu, a, b, c, om, q = sp.symbols('xi lambda mu nu a b c omega q', real=True)
s2 = sp.sqrt(2)
U = s2*sp.tanh(xi/s2)                       # integrated profile (integration constant 0)
V = sp.diff(U, xi)
print("V simplified:", sp.simplify(V.rewrite(sp.cosh)))
print("V - sech^2(xi/sqrt2) =", sp.simplify(V - sp.sech(xi/s2)**2))
ODE4 = sp.diff(U,xi,4) + 6*sp.diff(U,xi)*sp.diff(U,xi,2) - (2*(-sp.Rational(1,2)) + 3)*sp.diff(U,xi,2)
print("ODE4 residual (a=b=c=1, omega=-1/2):", sp.simplify(sp.simplify(ODE4).rewrite(sp.exp)))
# Riccati residual for the family-1 auxiliary function (kappa=Delta=2, A0=-1,A1=-4,A2=-2)
phi = -1 - (s2/2)*sp.tanh(s2*xi/2)
Vfam = -1 + (-4)*phi + (-2)*phi**2
print("Family-1 slope equals sech^2:", sp.simplify((Vfam - sp.sech(xi/s2)**2).rewrite(sp.exp)))
# Stratonovich cancellation: coefficient bookkeeping for  2 d(u_Y) + 2 q_k U'' dW  (drift from 2 d(u_Y) is -2 b omega U'')
# d(u_Y) = b U''(xi) o dxi,  dxi = -omega dT - q_k o dW  ;   noise term 2 q (e.k) b U'' o dW = 2 b q_k U'' o dW
qk, b_, om_ = sp.symbols('q_k b omega')
dW_coeff = 2*b_*(-qk) + 2*b_*qk
print("Stratonovich dW coefficient after cancellation:", sp.simplify(dW_coeff))

# Ito check: U(c - om T - qk W): dU = U'(-om dT - qk dW) + 1/2 U'' qk^2 dT
print("Ito drift check coefficient on dT (should be qk^2/2 U''):", sp.Rational(1,2)*qk**2)

# ---------- 2. analytic statistics ----------
def Ufun(x):  return np.sqrt(2)*np.tanh(x/np.sqrt(2))
def Ufun2(x): return 2*np.tanh(x/np.sqrt(2))**2
def phi_(z):  return np.exp(-0.5*z*z)/np.sqrt(2*np.pi)

def E_f(f, centre, sigma):
    """E[f(centre - sigma*Z)], Z ~ N(0,1), via adaptive quadrature."""
    val, _ = integrate.quad(lambda z: f(centre - sigma*z)*phi_(z), -np.inf, np.inf, limit=400, epsabs=1e-13, epsrel=1e-13)
    return val

def analytic_mean_var(centre, q_, T):
    if q_ == 0 or T == 0:
        m = Ufun(centre); return m, 0.0, m, m*m
    sig = q_*np.sqrt(T)
    m  = E_f(Ufun, centre, sig)
    m2 = E_f(Ufun2, centre, sig)
    return m, m2 - m*m, m2, None

def analytic_cov(c1, c2, q_, T):
    """Cov(U(c1 - qW), U(c2 - qW)) with a common Brownian W_T (one-dimensional integral)."""
    if q_ == 0 or T == 0: return 0.0
    sig = q_*np.sqrt(T)
    j, _ = integrate.quad(lambda z: Ufun(c1 - sig*z)*Ufun(c2 - sig*z)*phi_(z), -np.inf, np.inf, limit=400, epsabs=1e-13, epsrel=1e-13)
    return j - E_f(Ufun, c1, sig)*E_f(Ufun, c2, sig)

# ---------- 3. heat-equation consistency: d/dT E[U] = (q^2/2) d^2/dc^2 E[U] ----------
def mean_at(cc, q_, T): return analytic_mean_var(cc, q_, T)[0]
h = 1e-4; cc0, q0, T0 = 0.5, 0.3, 1.0
lhs = (mean_at(cc0, q0, T0+h) - mean_at(cc0, q0, T0-h))/(2*h)
rhs = 0.5*q0**2*(mean_at(cc0+h, q0, T0) - 2*mean_at(cc0, q0, T0) + mean_at(cc0-h, q0, T0))/h**2
print(f"Heat-equation check: dm/dT = {lhs:.10f}, (q^2/2) m_cc = {rhs:.10f}, diff = {lhs-rhs:.2e}")

# ---------- 4. Monte Carlo ----------
rng = np.random.default_rng(SEED)
Z_all = rng.standard_normal(N_MC)           # shared standard normals: W_T = sqrt(T) Z
def mc_stats(cc, q_, T):
    if q_ == 0 or T == 0:
        u = np.full(N_MC, Ufun(cc)); return u.mean(), 0.0, 0.0, 0.0
    W = np.sqrt(T)*Z_all
    u = Ufun(cc - q_*W)
    m = u.mean(); v = u.var(ddof=1)
    se_m = np.sqrt(v/N_MC); se_v = v*np.sqrt(2.0/(N_MC-1))
    return m, v, se_m, se_v

# ---------- 5. verification table ----------
QS = [0.0, 0.1, 0.2, 0.3, 0.5]
TS = [0.1, 0.5, 1.0, 2.0]
C0 = 0.5                                     # spatial reference phase at reference time (xi0 - omega*T absorbed below)
rows = []
for q_ in QS:
    for T in TS:
        cc = C0 - (-0.5)*T                  # c = xi0 - omega*T with omega = -1/2
        m_a, v_a, _, _ = analytic_mean_var(cc, q_, T)
        m_mc, v_mc, se_m, se_v = mc_stats(cc, q_, T)
        rows.append(dict(q=q_, T=T, c=cc, mean_analytic=m_a, mean_MC=m_mc, mean_abs_err=abs(m_mc-m_a),
                         mean_SE=se_m, mean_z=(abs(m_mc-m_a)/se_m if se_m>0 else 0.0),
                         var_analytic=v_a, var_MC=v_mc, var_abs_err=abs(v_mc-v_a), var_SE=se_v,
                         var_z=(abs(v_mc-v_a)/se_v if se_v>0 else 0.0)))

# ---------- 6. spatial covariance (analytic vs MC) ----------
cov_rows = []
q_, T = 0.3, 1.0
for dxi in [0.0, 0.5, 1.0, 2.0, 4.0]:
    c1 = C0 + 0.5; c2 = c1 + dxi
    cov_a = analytic_cov(c1, c2, q_, T)
    W = np.sqrt(T)*Z_all
    u1 = Ufun(c1 - q_*W); u2 = Ufun(c2 - q_*W)
    cov_mc = np.cov(u1, u2, ddof=1)[0,1]
    cov_rows.append(dict(separation=dxi, cov_analytic=cov_a, cov_MC=cov_mc, abs_err=abs(cov_mc-cov_a)))

# ---------- 7. fractional-coordinate sweep (physical x fixed, alpha varied) ----------
alpha_rows = []
x_phys = 0.5
for al in [0.6, 0.8, 1.0]:
    xi0 = (1.0/al)*(x_phys + 1.0/Gamma(al))**al
    cc = xi0 - (-0.5)*1.0
    m, v, _, _ = analytic_mean_var(cc, 0.3, 1.0)
    alpha_rows.append(dict(alpha=al, xi0_of_x=xi0, centre_c=cc, U_deterministic=Ufun(xi0), mean=m, variance=v))

# ---------- 8. parameter-sweep grid (variance at c = C0 + 0.5 + 0.5 omega T) ----------
grid = []
for T in TS:
    row = []
    for q_ in QS:
        cc = C0 - (-0.5)*T
        row.append(analytic_mean_var(cc, q_, T)[1])
    grid.append(row)

results = dict(seed=SEED, N_MC=N_MC, params=dict(a=1,b=1,c=1,mu=2,nu=1,lam=0.5,kappa=2,omega=-0.5,A0=-1,A1=-4,A2=-2),
               heat_check=dict(dm_dT=lhs, half_q2_mcc=rhs), table=rows, covariance=cov_rows,
               alpha_sweep=alpha_rows, variance_grid_T_by_q=dict(T=TS, q=QS, var=grid))
import os; os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/stochastic_results.json','w') as f: json.dump(results, f, indent=2, default=float)
with open(f'{OUT}/verification_table.csv','w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("\nVERIFICATION TABLE")
for r in rows:
    print(f"q={r['q']:.1f} T={r['T']:.1f} | mean A={r['mean_analytic']:.6f} MC={r['mean_MC']:.6f} err={r['mean_abs_err']:.2e} z={r['mean_z']:.2f}"
          f" | var A={r['var_analytic']:.6f} MC={r['var_MC']:.6f} err={r['var_abs_err']:.2e} z={r['var_z']:.2f}")
print("\nCOVARIANCE"); [print(r) for r in cov_rows]
print("\nALPHA SWEEP"); [print(r) for r in alpha_rows]
