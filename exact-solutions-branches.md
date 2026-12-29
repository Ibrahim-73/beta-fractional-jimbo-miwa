# Exact solutions of the two admissible Riccati branches

Travelling-wave reduction of the beta-fractional Jimbo–Miwa equation,
with $V=U'$ and travelling variable $\xi$:

$$a^3 b\,V''+3a^2b\,V^2-(2b\omega+3ac)V=0,\qquad a\ne0,\ b\ne0.$$

Riccati ansatz

$$V=\kappa_0+\kappa_1\Phi+\kappa_2\Phi^2,\qquad
\Phi'=\lambda+\mu\Phi+\sigma\Phi^2,\qquad \sigma\ne0,$$

with discriminant $\Delta=\mu^2-4\lambda\sigma$ and dispersion
parameter $\kappa=(2b\omega+3ac)/(a^3b)$.

## The two nontrivial admissible branches

**Branch I** ($\kappa=+\Delta$):
$$\kappa_0=-2a\lambda\sigma,\quad \kappa_1=-2a\mu\sigma,\quad
\kappa_2=-2a\sigma^2,\quad
\omega=\frac{-3ac+a^3b\Delta}{2b}.$$

**Branch II** ($\kappa=-\Delta$):
$$\kappa_0=-\frac{a}{3}\left(\mu^2+2\lambda\sigma\right),\quad
\kappa_1=-2a\mu\sigma,\quad \kappa_2=-2a\sigma^2,\quad
\omega=\frac{-3ac-a^3b\Delta}{2b}.$$

Both branches make every coefficient of $\Phi^0,\dots,\Phi^4$ in the
residual vanish identically (see `verification-riccati-branches.wl`).

## Compact form

Since $\Phi'=\lambda+\mu\Phi+\sigma\Phi^2$, the branches collapse to

$$V_{\mathrm I}=-2a\sigma\Phi',\qquad
V_{\mathrm{II}}=-\frac{a\Delta}{3}-2a\sigma\Phi',$$

so, integrating $U'=V$ with an arbitrary constant $C$,

$$U_{\mathrm I}=C-2a\sigma\Phi,\qquad
U_{\mathrm{II}}=C-\frac{a\Delta}{3}\xi-2a\sigma\Phi.$$

The two branches therefore differ only by the linear background term
$-(a\Delta/3)\xi$ (and coincide when $\Delta=0$).

## Explicit solutions by discriminant regime

### 1. $\Delta>0$ — hyperbolic (kink-type)

$$\Phi(\xi)=\frac{-\mu-\sqrt{\Delta}\,
\tanh\!\left(\frac{\sqrt{\Delta}}{2}(\xi-\xi_0)\right)}{2\sigma}$$

$$U_{\mathrm I}=C+a\mu+a\sqrt{\Delta}\,
\tanh\!\left(\frac{\sqrt{\Delta}}{2}(\xi-\xi_0)\right)$$

$$U_{\mathrm{II}}=C+a\mu-\frac{a\Delta}{3}\xi+a\sqrt{\Delta}\,
\tanh\!\left(\frac{\sqrt{\Delta}}{2}(\xi-\xi_0)\right)$$

$$V_{\mathrm I}=\frac{a\Delta}{2}\,
\operatorname{sech}^2\!\left(\frac{\sqrt{\Delta}}{2}(\xi-\xi_0)\right),
\qquad
V_{\mathrm{II}}=V_{\mathrm I}-\frac{a\Delta}{3}.$$

### 2. $\Delta<0$ — trigonometric (periodic, singular)

$$\Phi(\xi)=\frac{-\mu+\sqrt{-\Delta}\,
\tan\!\left(\frac{\sqrt{-\Delta}}{2}(\xi-\xi_0)\right)}{2\sigma}$$

$$U_{\mathrm I}=C+a\mu-a\sqrt{-\Delta}\,
\tan\!\left(\frac{\sqrt{-\Delta}}{2}(\xi-\xi_0)\right)$$

$$U_{\mathrm{II}}=C+a\mu-\frac{a\Delta}{3}\xi-a\sqrt{-\Delta}\,
\tan\!\left(\frac{\sqrt{-\Delta}}{2}(\xi-\xi_0)\right)$$

$$V_{\mathrm I}=-\frac{a(-\Delta)}{2}\,
\sec^2\!\left(\frac{\sqrt{-\Delta}}{2}(\xi-\xi_0)\right),
\qquad
V_{\mathrm{II}}=V_{\mathrm I}-\frac{a\Delta}{3}.$$

These profiles are singular where the tangent blows up; mean/variance
statistics under transport noise apply only to the bounded
$\Delta>0$ family (and to $V$ on intervals avoiding singularities).

### 3. $\Delta=0$ — rational

$$\Phi(\xi)=-\frac{\mu}{2\sigma}-\frac{1}{\sigma(\xi-\xi_0)}$$

Both branches coincide:

$$U_{\mathrm I}=U_{\mathrm{II}}=C+a\mu+\frac{2a}{\xi-\xi_0},
\qquad
V_{\mathrm I}=V_{\mathrm{II}}=-\frac{2a}{(\xi-\xi_0)^2}.$$

## Notes

- $\xi_0$ and $C$ are arbitrary constants.
- The remaining algebraic solutions of the coefficient system are the
  trivial branches $\kappa_1=\kappa_2=0$ and
  $\kappa_0=\kappa_1=\kappa_2=0$, which give constant $V$ and are
  discarded.
- Under transport noise the random-phase form is obtained by replacing
  $\xi$ with $\xi-\sigma_a W(T)$ in the bounded profiles above, which
  preserves each profile pathwise; see the manuscript for the
  mean/variance/covariance statistics.
