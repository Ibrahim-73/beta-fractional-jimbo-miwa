(* ============================================================
   Stochastic beta-fractional Jimbo-Miwa equation
   Symbolic verification of the two admissible Riccati branches

   Travelling-wave reduction (V = U'):
       a^3 b V'' + 3 a^2 b V^2 - (2 b omega + 3 a c) V = 0
   Riccati ansatz:
       V = k0 + k1 phi + k2 phi^2,
       phi' = lambda + mu phi + sigma phi^2
   Assumptions: a != 0, b != 0, sigma != 0.
   Discriminant: Delta = mu^2 - 4 lambda sigma.
   ============================================================ *)

ClearAll[a, b, c, lambda, mu, sigma, phi, k0, k1, k2, omega, Delta];

Delta = mu^2 - 4 lambda sigma;

(* V'' expressed through the Riccati equation *)
vExpr  = k0 + k1 phi + k2 phi^2;
vpExpr = D[vExpr, phi] (lambda + mu phi + sigma phi^2);
vppExpr = D[vpExpr, phi] (lambda + mu phi + sigma phi^2);

residual = Expand[a^3 b vppExpr + 3 a^2 b vExpr^2
                  - (2 b omega + 3 a c) vExpr];

(* Coefficient equations eq0 ... eq4 (no Phi^n assignments) *)
eqs = Table[Coefficient[residual, phi, i] == 0, {i, 0, 4}];
Print["Coefficient equations:"];
Print[eqs];

solutions = Solve[eqs, {k0, k1, k2, omega}];
Print["All solutions (including trivial branches):"];
Print[solutions];

(* The two nontrivial admissible branches *)
branchI = {k0 -> -2 a lambda sigma,
           k1 -> -2 a mu sigma,
           k2 -> -2 a sigma^2,
           omega -> (-3 a c + a^3 b Delta)/(2 b)};

branchII = {k0 -> -(a/3) (mu^2 + 2 lambda sigma),
            k1 -> -2 a mu sigma,
            k2 -> -2 a sigma^2,
            omega -> (-3 a c - a^3 b Delta)/(2 b)};

(* Final checks: BOTH branches *)
checkI  = FullSimplify[residual /. branchI] === 0;
checkII = FullSimplify[residual /. branchII] === 0;
Print["Branch I residual is zero:  ", checkI];
Print["Branch II residual is zero: ", checkII];

(* Dispersion parameter kappa = (2 b omega + 3 a c)/(a^3 b) *)
kappaI  = FullSimplify[(2 b (omega /. branchI)  + 3 a c)/(a^3 b)];
kappaII = FullSimplify[(2 b (omega /. branchII) + 3 a c)/(a^3 b)];
Print["Branch I:  kappa = ", kappaI,  "   (= +Delta)"];
Print["Branch II: kappa = ", kappaII, "   (= -Delta)"];

(* Compact forms, using phi' = lambda + mu phi + sigma phi^2:
   Branch I:  V = -2 a sigma phi'
   Branch II: V = -(a Delta)/3 - 2 a sigma phi'
   Hence, with U' = V:
   Branch I:  U = C - 2 a sigma phi
   Branch II: U = C - (a Delta xi)/3 - 2 a sigma phi        *)
compactI  = FullSimplify[(vExpr /. branchI)
                         + 2 a sigma (lambda + mu phi + sigma phi^2)] === 0;
compactII = FullSimplify[(vExpr /. branchII)
                         + a Delta/3
                         + 2 a sigma (lambda + mu phi + sigma phi^2)] === 0;
Print["Compact form Branch I verified:  ", compactI];
Print["Compact form Branch II verified: ", compactII];
