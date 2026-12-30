# Code for manuscript v8

Python 3.12; install with: pip install -r requirements.txt

## scripts/ (deterministic and scalar-noise results; run inside scripts/)
    python3 v7_riccati_verify.py
    python3 v5_symbolic.py > ../out/v5_symbolic_log.txt
    python3 stochastic_verification.py
    python3 mc_convergence.py
    python3 v5_stats.py
    python3 v6_calc.py
    python3 make_figures.py
    python3 v5_fig3d.py

## coloured_noise/ (new in v8; run inside coloured_noise/)
    python3 modulation_check.py   # symbolic: non-exactness residual, shape correction, Ito drift
    python3 spec.py               # transverse spectrum
    python3 spec2.py              # grid/box convergence and scan
    python3 spec3.py              # large and small wavenumbers
    python3 spec5.py              # independent finite-difference check
    python3 spec6.py              # long-wave branch
    python3 test1.py              # 3D solver tests: exact solution, growth rate
    python3 linear.py             # linearized moments, truncation study (writes linear.json)
    python3 experiments.py 0.1,4,200
    python3 experiments.py 0.3,4,80 0.3,1,80 0.3,8,40
    python3 conv.py               # refinement study
    python3 figs.py               # figures (needs the outputs of linear.py and experiments.py)

spde_solver.py is the 3D pseudo-spectral solver. The two experiment commands took about
3 and 2.5 minutes on one CPU core. The saved .json results are included.
