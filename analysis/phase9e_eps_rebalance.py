#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 9E — is a *tolerance re-balance* (no model) a cheaper way to buy back
the SH budget than the analytic peak model (9B)?
(plan: plans/forward_peak_plan.md; report section 9.4, last bullet)

Why this script exists
----------------------
Report section 9.4 closed the forward-peak workstream with an unpriced
alternative: "since face/near-face wins are largest where ntrunc_full is
largest, a pure adaptive-eps refinement re-balance (no model) could capture
part of the same cost — not investigated here ...; 9B should compare against
that baseline before building the full hybrid."  No number for it exists
anywhere in the repo (section 15.1 had to retract a fabricated "~40x" in the
same paragraph).  This script produces that number.

What the production rule actually spends
----------------------------------------
`spha.expand_mueller_2_spharmonics` sets ONE absolute tolerance for all 16
Mueller elements:

    m11_int = sqrt(int M11**2 sin(theta) dOmega)      # sin(theta)-weighted norm
    eps_m   = m11_int * eps_sphexp                    # one absolute tolerance
    for every element i:  expand until  delta_i <= eps_m

so every element is bought at the same absolute price.  The elements differ by
orders of magnitude in norm (report 9.6: at x=5 face max|M12|/max M11 = 6.9e-3,
max|M34|/max M11 = 2.5e-3), which is exactly the asymmetry a re-balance could
exploit.  The question is *which* direction the budget is mis-allocated in.

Method
------
The cost of an allocation is determined by the per-element error-vs-band curves
delta_i(n).  Those are measured once per cell by band-limiting a single
full-band analysis (masking coefficients with l > n and re-synthesising), which
is *identical* to shtns' own lower-ntrunc analysis — verified below to <= 2e-15
(gate G2) — so the whole curve comes for free and every allocation rule becomes
a lookup instead of a solver run.

Allocation rules compared (all swept over a budget scale k):

  production   T_i = k * ||M11||                       (what ships today)
  own_rel      T_i = k * ||M_i||                       (per-element relative)
  rss_prop     T_i = k * ||M11|| * ||M_i|| / ||M||_F   (shared squared budget,
                                                        allocated by element norm)
  lagrange     per-element argmin_n [ c_i(n) + lambda * delta_i(n)**2 ]

`lagrange` is not another heuristic: the total error is
    err_full = sqrt(sum_i delta_i**2) / ||M11||,
so minimising cost subject to sum_i delta_i**2 <= B**2 is *separable* and the
Lagrangian sweep traces the exact Pareto front of EVERY element-wise tolerance
allocation.  It therefore bounds what any re-balance can achieve; if the bound
gains nothing, no rule does.

Cost is reported two ways, because the two products store differently:
  ncoef_sum  = sum_i (n_i+1)(n_i+2)/2   per-element vlen arrays (internal
                                         `mueller_data.nc`, Phase-7 schema)
  ncoef_pad  = 16 * (max_i n_i+1)(max_i n_i+2)/2
                                        single padded axis (the SSDB product)

Accuracy is reported on the *reconstructed* field, never on the tolerance
label.  err_full is the production quantity itself -- expand_mueller_
2_spharmonics reports rel_error = delta/m11_int per element, and combining the
16 in quadrature gives sqrt(sum_i delta_i**2)/||M11||, which is exactly the
axis the Lagrangian optimises.  err_peak (unweighted, theta <= 40 deg) and dg
(relative error of the asymmetry parameter of the phi-averaged M11) are the
guards the production sin(theta)-weighted norm is blind to, per section 9.7;
they are evaluated on the shtns Gauss lats, which exclude the poles (so no
extra interpolation is inserted into the comparison).

Gates
  G1  Mueller port reproduces the dump's M11, and m11_int matches the dump's
      own expansion provenance.
  G2  mask-then-synth == fresh lower-ntrunc analysis (the shortcut is exact).
  G3  the curve reproduces the production `max_ntrunc_pipeline` band on
      components (0, 1, 10) at eps_sphexp = 0.005 — the dump's recorded
      ntrunc_full (10 / 25 / 129) — with zero difference.
  G4  cost is monotone non-increasing in the budget scale for every rule.
  G5  the two independent searches (exact Lagrangian front + greedy descent)
      agree to within 5%, and no fixed rule undercuts them.  (The Lagrangian
      alone misses non-convex lattice points, so the descent is run as a
      cross-check rather than trusting the front.)

The re-balance hypothesis is reported as RESULTS['result'], not as a gate:
G1-G5 certify that the measurement can be trusted, and a REFUTED hypothesis is
a finding (exit 0), whereas a failed gate is a broken measurement (exit 1).
"Equal accuracy" means err_full, err_peak AND dg all at or below the production
values simultaneously.

Run:  ~/miniforge3/envs/DDA/bin/python analysis/phase9e_eps_rebalance.py
      [--eps 0.005] [--quick]
No ADDA solve: the three Phase-9A angular dumps are the input.
"""

import os
import sys
import json
import time
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'adda_python_scripts'))
sys.path.insert(0, HERE)

import phase9_fwdmodel_scan as p9                         # noqa: E402
import spherical_harmonics_for_adda as spha               # noqa: E402

from scipy import interpolate                             # noqa: E402
from scipy.integrate import trapezoid as _trap            # noqa: E402

EPS_SPH = 0.005                # production eps_sphexp
PEAK_BAND = 40.0               # deg, same as phase9c_gridrep.PEAK_BAND
DUMPS = ['HP_x2_face', 'HP_x5_face', 'HP_x5_edge']
NLANDEDGE_NTRUNC = (0, 1, 10)  # the three components max_ntrunc_pipeline uses

RESULTS_JSON = os.path.join(HERE, 'phase9e_eps_rebalance.json')
TABLE_TXT = os.path.join(HERE, 'phase9e_eps_rebalance_table.txt')

RESULTS = {'checks': [], 'cells': []}
VERBOSE = False


def check(name, ok, detail):
    print(('PASS  ' if ok else 'FAIL  ') + name + '   ' + detail)
    RESULTS['checks'].append({'name': name, 'pass': bool(ok), 'detail': detail})


# ==============================================================================
# element naming: mueller_from_s stacks row-major, so index = 4*row + col
# ==============================================================================
def elem_name(i):
    return 'M%d%d' % (i // 4 + 1, i % 4 + 1)


def n_coef(ntrunc):
    """stored SH coefficients per element (m >= 0 triangle), as in
    phase9c_gridrep.n_coef / report 15.1.  Vectorised over `ntrunc`."""
    n = np.asarray(ntrunc, dtype=np.int64)
    return (n + 1) * (n + 2) // 2


# ==============================================================================
# cell loading + the production error norm
# ==============================================================================
def load_cell(tag):
    """Rebuild the 16-element Mueller matrix of a Phase-9A dump.

    Returns dict with thetas, phis, M (181,361,16), and the dump's recorded
    provenance (ntrunc_full etc.).
    """
    path = os.path.join(HERE, 'phase9_grids_%s.npz' % tag)
    d = np.load(path)
    thetas, phis = np.float64(d['thetas']), np.float64(d['phis'])
    s = d['s_add']
    M = p9.mueller_from_s(s[..., 0], s[..., 1], s[..., 2], s[..., 3]).astype(np.float64)
    return dict(tag=tag, path=os.path.basename(path), thetas=thetas, phis=phis,
                M=M, x=float(d['x']),
                ntrunc_dump=int(d['ntrunc_full']),
                ntrunc_res_fulleps=int(d['ntrunc_res_fulleps']),
                M11_dump=np.float64(d['M11_full']))


def m11_int(M, thetas, phis):
    """The production accuracy scale: sqrt(int M11**2 sin(theta) dOmega).
    Same expression as spha.expand_mueller_2_spharmonics (line 346): the
    sin(theta)-weighted L2 norm of element 0 of M, on the regular ADDA grid,
    integrated by spha.twoD_int (trapezoid, theta along axis 0)."""
    return float(np.sqrt(spha.twoD_int(
        M[:, :, 0] ** 2 * np.sin(np.radians(thetas))[:, None],
        np.radians(thetas), np.radians(phis))))


# ==============================================================================
# the per-element error-vs-band curve
# ==============================================================================
class BandModel(object):
    """delta_i(n) for all 16 elements, on one shtns Gaussian grid.

    The production sph_expansion interpolates the field from the ADDA theta
    grid onto the shtns Gaussian lats, analyses, and measures the weighted
    round-trip residual there.  Band-limiting is done by masking the full-band
    coefficients (exactly what a lower-ntrunc shtns analysis computes — gate
    G2), so the whole curve is available at the cost of one analysis.
    """

    def __init__(self, M, thetas, phis):
        self.M, self.thetas, self.phis = M, thetas, phis
        self.m11_int = m11_int(M, thetas, phis)
        nlats = len(thetas) if len(thetas) % 2 == 0 else len(thetas) - 1
        self.ntop = min((len(phis) - 1) // 2, nlats - 1)
        self.sht = spha.Spharmt(len(phis), nlats, self.ntop, 1.0, gridtype='gaussian')
        latv, lonv = self.sht.lats, self.sht.lons
        self.latv, self.lonv = latv, lonv
        # production interpolation: linear in theta ONTO the Gaussian lats.
        # sph_expansion is called with the theta grid ALREADY IN RADIANS
        # (expand_mueller_2_spharmonics converts it before calling), and
        # shtns' lats are radians too — the interp1d abscissa must be radians.
        self.th_rad = np.radians(thetas)
        self.F = np.stack([interpolate.interp1d(
            self.th_rad, M[:, :, i], kind='linear', axis=0,
            fill_value='extrapolate')(latv) for i in range(16)], axis=-1)
        self.w = np.concatenate((self.sht.gauss_wts(),
                                 np.flip(self.sht.gauss_wts(), axis=0)))
        self.sinl = np.sin(latv)[:, None]          # broadcasts on 2-D (lat,phi)
        self.sin3 = np.sin(latv)[:, None, None]    # broadcasts on 3-D (lat,phi,elem)
        self.deg = self.sht.degree
        self.C = [self.sht.grdtospec(self.F[:, :, i].copy()) for i in range(16)]

    def delta(self, i, n):
        """production round-trip residual of element i band-limited to l <= n."""
        c = self.C[i].copy()
        if n < self.ntop:
            c[self.deg > n] = 0.0
        f = self.sht.spectogrd(c)
        return float(np.sqrt(max(spha.twoD_int(np.abs(f - self.F[:, :, i]) ** 2
                                               * self.sinl,
                                               self.latv, self.lonv,
                                               wtheta=self.w), 0.0)))

    def field(self, i, n):
        c = self.C[i].copy()
        if n < self.ntop:
            c[self.deg > n] = 0.0
        return self.sht.spectogrd(c)

    def curve(self, nmin=2):
        """delta[i, idx] over n = nmin..ntop and the matching n grid."""
        ns = np.arange(nmin, self.ntop + 1)
        D = np.empty((16, ns.size))
        for i in range(16):
            for j, n in enumerate(ns):
                D[i, j] = self.delta(i, int(n))
        return ns, D

    # ---- product metrics on the re-synthesised matrix -------------------
    def product(self, bands):
        """Accuracy of the matrix re-synthesised at `bands`.

        err_full is the production quantity itself: the round-trip residual of
        every element over the regular-grid M11 norm (rel_error in
        expand_mueller_2_spharmonics is delta/m11_int), combined over the 16
        elements in quadrature -- i.e. sqrt(sum_i delta_i**2)/||M11||.  That is
        exactly the axis the Lagrangian optimises.

        err_peak and dg need the reconstructed field; the synthesis lives on the
        shtns Gauss lats, which exclude the poles, so they are evaluated there
        (no extra interpolation, and the Gauss weights already carry the
        sin(theta) measure).
        """
        R = np.stack([self.field(i, int(b)) for i, b in enumerate(bands)], axis=-1)
        # the production round-trip metric, vectorised over the 16 elements:
        # twoD_int(|d|^2 sin(theta)) with the Gauss weights on the theta axis
        iphi = _trap(np.abs(R - self.F) ** 2 * self.sin3,
                     x=self.lonv, axis=1)
        deltas = np.sqrt(np.maximum(np.sum(self.w[:, None] * iphi, axis=0), 0.0))
        err_full = float(np.sqrt(np.sum(deltas ** 2)) / self.m11_int)
        lat_deg = np.degrees(self.latv)
        sel = lat_deg <= PEAK_BAND
        den_pk = np.sqrt(np.sum(self.F[sel][:, :, 0] ** 2))
        err_peak = float(np.sqrt(np.sum((R[sel] - self.F[sel]) ** 2)) / den_pk)
        # g from the phi-averaged M11 on the Gauss grid (weights carry sin dOmega)
        wg = self.w
        p_t = self.F[:, :, 0].mean(axis=1)
        p_r = R[:, :, 0].mean(axis=1)
        cosl = np.cos(self.latv)
        g_t = float(np.sum(wg * p_t * cosl) / np.sum(wg * p_t))
        g_r = float(np.sum(wg * p_r * cosl) / np.sum(wg * p_r))
        dg = float(abs(g_r - g_t) / max(abs(g_t), 1e-12))
        return dict(err_full=err_full, err_peak=err_peak, dg=dg, g=float(g_r))


# ==============================================================================
# allocation rules: tolerance vector -> band vector
# ==============================================================================
def bands_for_tol(ns, D, T):
    """smallest band with delta_i(n) <= T_i; grid-capped (T unreachable) is
    flagged by returning ntop with capped=True."""
    ntop = int(ns[-1])
    bands = np.empty(16, dtype=int)
    capped = np.zeros(16, dtype=bool)
    for i in range(16):
        ok = np.nonzero(D[i] <= T[i])[0]
        if ok.size:
            bands[i] = int(ns[ok[0]])
        else:
            bands[i] = ntop
            capped[i] = True
    return bands, capped


def cost(bands):
    c = n_coef(bands)
    return dict(ncoef_sum=int(np.sum(c)),
                ncoef_pad=int(16 * n_coef(int(np.max(bands)))),
                max_ntrunc=int(np.max(bands)))


def rule_tolerances(kind, ns, D, norms, m11, k):
    """tolerance vector for rule `kind` at budget scale k."""
    if kind == 'production':
        return k * m11 * np.ones(16)
    if kind == 'own_rel':
        return k * norms
    if kind == 'rss_prop':
        return k * m11 * norms / np.sqrt(np.sum(norms ** 2))
    raise ValueError(kind)


def lagrange_front(ns, D, lam):
    """per-element argmin_n [ c_i(n) + lam * delta_i(n)^2 ] — the exact Pareto
    front of separable cost vs squared-error allocations (see docstring)."""
    bands = np.empty(16, dtype=int)
    c = n_coef(ns)
    for i in range(16):
        bands[i] = int(ns[np.argmin(c + lam * D[i] ** 2)])
    return bands


def lagrange_breakpoints(ns, D):
    """Every lambda where the per-element argmin of c(n) + lambda*delta(n)**2
    can change: the adjacent-n crossings.

    c(n) is convex increasing and delta(n)**2 decreasing, so the lower envelope
    of the lines {c(n) + lambda*d_n} is generated by adjacent crossings;
    sweeping those (bracketed, plus the extremes) visits every Lagrangian
    -optimal band vector.  A coarse geometric lambda grid does not, which
    showed up as a spurious 'a fixed rule beat the front' gate failure.
    """
    c = n_coef(ns).astype(float)
    lams = [0.0]
    for i in range(16):
        d2 = D[i] ** 2
        for a in range(len(ns) - 1):
            dd = d2[a] - d2[a + 1]
            if dd <= 0:
                continue
            lam = (c[a + 1] - c[a]) / dd
            if lam > 0:
                lams.append(lam)
    la = np.unique(np.array(lams, dtype=float))
    la = la[np.isfinite(la) & (la > 0)]
    hi = la.max() * 1e6 if la.size else 1.0
    out = np.concatenate([[0.0], la * (1 - 1e-6), la, la * (1 + 1e-6), [hi]])
    return np.unique(out)


def descend(bm, start, target, max_steps=200):
    """Greedy cost descent: lower one element's band at a time while all three
    accuracy criteria stay <= `target`.  Independent of the Lagrangian, and it
    reaches lattice points the Lagrangian cannot (non-convex front points)."""
    def ok(met):
        return (met['err_full'] <= target['err_full']
                and met['err_peak'] <= target['err_peak']
                and met['dg'] <= target['dg'])
    cache = {}

    def prod(bb):
        key = tuple(int(x) for x in bb)
        if key not in cache:
            cache[key] = bm.product(np.array(key))
        return cache[key]

    b = np.array(start, dtype=int).copy()
    steps = 0
    moved = True
    while moved and steps < max_steps:
        moved = False
        steps += 1
        for i in np.argsort(-n_coef(b)):          # most expensive element first
            if b[i] <= 2:
                continue
            # feasibility is monotone in band for one element at a time, so
            # binary-search the cheapest band that still satisfies all three
            lo, hi, best_n = 2, int(b[i]) - 1, None
            while lo <= hi:
                mid = (lo + hi) // 2
                trial = b.copy()
                trial[i] = mid
                if ok(prod(trial)):
                    best_n, hi = mid, mid - 1
                else:
                    lo = mid + 1
            if best_n is not None:
                b[i] = best_n
                moved = True
    return b, steps


# ==============================================================================
# per-cell analysis
# ==============================================================================
def analyse_cell(cell, eps_sph, quick=False):
    tag = cell['tag']
    t0 = time.time()
    bm = BandModel(cell['M'], cell['thetas'], cell['phis'])
    norms = np.array([m11_int(cell['M'][:, :, [i]], cell['thetas'], cell['phis'])
                      for i in range(16)])
    m11 = m11_int(cell['M'], cell['thetas'], cell['phis'])
    ns, D = bm.curve(nmin=2)
    print('\n== %s   x=%.2f   ntop=%d   ||M11||=%.4e   sweep %.1fs'
          % (tag, cell['x'], bm.ntop, m11, time.time() - t0))

    # ---- G3: reproduce the production band on components (0,1,10) --------
    T_prod = eps_sph * m11 * np.ones(16)
    b_prod, cap_prod = bands_for_tol(ns, D, T_prod)
    nt_curve = int(np.max(b_prod[list(NLANDEDGE_NTRUNC)]))
    check('G3 %s: curve reproduces production ntrunc_full' % tag,
          nt_curve == cell['ntrunc_dump'],
          'curve %d vs dump %d (comps %s -> %s)'
          % (nt_curve, cell['ntrunc_dump'],
             str(NLANDEDGE_NTRUNC), str(b_prod[list(NLANDEDGE_NTRUNC)])))

    # production's own bisection, for the provenance cross-check
    inp = {'mueller_array': cell['M'][:, :, list(NLANDEDGE_NTRUNC)].astype(np.float64),
           'thetas_grid': cell['thetas'], 'phis_grid': cell['phis']}
    _, _, _, nt_live = spha.expand_mueller_2_spharmonics(inp, eps_sph)
    nt_live = int(nt_live)

    # ---- the rules, swept over a budget scale ---------------------------
    scales = (np.geomspace(0.2, 40.0, 12) if quick
              else np.geomspace(0.15, 64.0, 22))
    prod_ref = None
    per_rule = {}
    for kind in ('production', 'own_rel', 'rss_prop'):
        rows = []
        for k in scales:
            b, cap = bands_for_tol(ns, D, rule_tolerances(kind, ns, D, norms, m11, k))
            met = bm.product(b)
            rows.append(dict(k=float(k), bands=b.tolist(), capped=int(cap.sum()),
                             **cost(b), **met))
        per_rule[kind] = rows
    # production reference at exactly k = 1 (the shipped tolerance)
    b_ref, cap_ref = bands_for_tol(ns, D, eps_sph * m11 * np.ones(16))
    prod_ref = dict(k=1.0, bands=b_ref.tolist(), capped=int(cap_ref.sum()),
                    **cost(b_ref), **bm.product(b_ref))

    # ---- Lagrangian Pareto front (exact breakpoint sweep) ---------------
    lams = lagrange_breakpoints(ns, D)
    uniq, seen = [], set()
    for lam in lams:
        key = tuple(lagrange_front(ns, D, lam).tolist())
        if key not in seen:
            seen.add(key)
            uniq.append(key)
    rows = [dict(lam=None, bands=list(k), capped=0,
                 **cost(np.array(k)), **bm.product(np.array(k))) for k in uniq]
    per_rule['lagrange'] = rows

    # ---- G4: monotone cost in the budget scale --------------------------
    bad = []
    for kind in ('production', 'own_rel', 'rss_prop'):
        cc = [r['ncoef_sum'] for r in per_rule[kind]]
        if any(cc[i + 1] > cc[i] + 1e-9 for i in range(len(cc) - 1)):
            bad.append(kind)
    check('G4 %s: cost monotone in budget scale' % tag, not bad,
          'non-monotone: %s' % (bad or 'none'))

    # ---- equal-accuracy comparison vs production ------------------------
    def dominates(r, ref):
        return (r['err_full'] <= ref['err_full'] and r['err_peak'] <= ref['err_peak']
                and r['dg'] <= ref['dg'])

    cmp = {}
    for kind, rows in per_rule.items():
        ok = [r for r in rows if dominates(r, prod_ref)]
        best = min(ok, key=lambda r: r['ncoef_sum']) if ok else None
        best_pad = min(ok, key=lambda r: r['ncoef_pad']) if ok else None
        cmp[kind] = dict(
            n_feasible=len(ok),
            best_ncoef_sum=None if best is None else best['ncoef_sum'],
            best_ncoef_pad=None if best_pad is None else best_pad['ncoef_pad'],
            ratio_sum=None if best is None else best['ncoef_sum'] / prod_ref['ncoef_sum'],
            ratio_pad=None if best_pad is None
            else best_pad['ncoef_pad'] / prod_ref['ncoef_pad'],
            best_k=None if best is None else best.get('k', best.get('lam')),
            best_bands=None if best is None else best['bands'])

    # Independent search: greedy descent from the shipped allocation, keeping
    # all three criteria at or below production.  This is the direct answer to
    # "can ANY element-wise tolerance re-balance cost less at equal accuracy",
    # and it is not restricted to points on the Lagrangian front.
    d_bands, d_steps = descend(bm, b_ref, prod_ref)
    dmet = bm.product(d_bands)
    descent = dict(bands=d_bands.tolist(), steps=d_steps,
                   **cost(d_bands), **dmet)

    # ---- G5: the two independent solvers agree, and neither is beaten ----
    solvers = [descent['ncoef_sum']]
    feas_l = [r['ncoef_sum'] for r in per_rule['lagrange'] if dominates(r, prod_ref)]
    if feas_l:
        solvers.append(min(feas_l))
    solver_best = min(solvers)
    g5_ok, g5_det = True, []
    for kind in ('production', 'own_rel', 'rss_prop'):
        for r in per_rule[kind]:
            if dominates(r, prod_ref) and r['ncoef_sum'] < solver_best * 0.98 - 4:
                g5_ok = False
                g5_det.append('%s k=%.3g costs %d < solver best %d'
                              % (kind, r['k'], r['ncoef_sum'], solver_best))
    check('G5 %s: no rule beats the two solvers; solvers agree' % tag,
          g5_ok and abs(descent['ncoef_sum'] - solver_best) <= 0.05 * solver_best + 4,
          'descent %d, Lagrangian %s, spread %.2f; %s'
          % (descent['ncoef_sum'], min(feas_l) if feas_l else 'infeasible',
             descent['ncoef_sum'] / max(min(feas_l) if feas_l else descent['ncoef_sum'], 1),
             '; '.join(g5_det[:2]) or 'no rule undercuts it'))

    return dict(tag=tag, x=cell['x'], ntop=bm.ntop, m11_int=m11,
                elem_norms={elem_name(i): float(norms[i]) for i in range(16)},
                production_bands={elem_name(i): int(b)
                                  for i, b in enumerate(prod_ref['bands'])},
                n_elements_at_floor=int(np.sum(np.array(prod_ref['bands']) <= 2)),
                ntrunc_curve=nt_curve, ntrunc_dump=cell['ntrunc_dump'],
                ntrunc_live=nt_live, n_lambda_breakpoints=int(lams.size),
                n_front_points=len(uniq),
                production=prod_ref, rules=per_rule, compare=cmp, descent=descent,
                delta_curves={'n': ns.tolist(),
                              'delta': {elem_name(i): D[i].tolist()
                                        for i in range(16)}})


def front_envelope(rows, nmax=120):
    """Column-oriented envelope of the Lagrangian front.

    The front is already a Pareto curve (cost up, err_full down), so filtering
    it is pointless — the size has to come from storing columns instead of
    records, dropping the per-element band vectors (regenerable from lambda and
    the delta curves), and subsampling.  The equal-accuracy point keeps its full
    bands in RESULTS['cells'][i]['compare']['lagrange'].
    """
    if not rows:
        return {'n_raw': 0}
    idx = np.unique(np.linspace(0, len(rows) - 1, min(nmax, len(rows))).astype(int))
    cols = {k: [rows[i][k] for i in idx]
            for k in ('ncoef_sum', 'ncoef_pad', 'max_ntrunc',
                      'err_full', 'err_peak', 'dg')}
    cols['n_raw'] = len(rows)
    return cols


def round_tree(obj, sig=6):
    """Round every float in a nested structure — the delta curves are the bulk
    of the JSON and 6 significant digits is far below the solver noise."""
    if isinstance(obj, float):
        return float('%.6g' % obj) if obj == obj and abs(obj) != float('inf') else obj
    if isinstance(obj, dict):
        return {k: round_tree(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_tree(v, sig) for v in obj]
    return obj


def compact_results(res):
    """Small, self-consistent JSON: full curves + envelopes, raw front reduced."""
    out = dict(res)
    cells = []
    for c in res['cells']:
        cc = dict(c)
        rules = dict(c['rules'])
        raw = rules.get('lagrange', [])
        rules['lagrange'] = front_envelope(raw)
        cc['rules'] = rules
        cc.pop('n_front_points', None)
        cells.append(cc)
    out['cells'] = round_tree(cells)
    return out


# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=EPS_SPH)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--full', action='store_true',
                    help='write the raw Lagrangian front to JSON (large)')
    ap.add_argument('--dumps', nargs='*', default=DUMPS)
    args = ap.parse_args()

    print('Phase 9E — tolerance re-balance vs the production eps rule')
    print('eps_sphexp = %g   shtns grid: 180 lat x 361 lon, ntop 179' % args.eps)

    # ---- G1: port + provenance -----------------------------------------
    cells = [load_cell(t) for t in args.dumps]
    worst_port = max(float(np.abs(c['M11_dump'] - c['M'][:, :, 0]).max()
                           / max(c['M11_dump'].max(), 1e-300)) for c in cells)
    check('G1 Mueller port vs dump M11', worst_port < 1e-5,
          'worst rel max-dev %.2e over %d cells' % (worst_port, len(cells)))

    # ---- G2: mask-then-synth == fresh low-ntrunc analysis --------------
    c0 = cells[0]
    bm = BandModel(c0['M'], c0['thetas'], c0['phis'])
    latv, lonv = bm.latv, bm.lonv
    worst = 0.0
    for n in (3, 10, 25, 60, 120):
        cm = bm.C[0].copy()
        cm[bm.deg > n] = 0.0
        d_mask = bm.delta(0, n)
        x2 = spha.Spharmt(len(lonv), len(latv), n, 1.0, gridtype='gaussian')
        f2 = x2.spectogrd(x2.grdtospec(bm.F[:, :, 0].copy()))
        d_fresh = float(np.sqrt(max(spha.twoD_int(
            np.abs(f2 - bm.F[:, :, 0]) ** 2 * bm.sinl, latv, lonv,
            wtheta=bm.w), 0.0)))
        worst = max(worst, abs(d_mask - d_fresh) / max(d_fresh, 1e-300))
    check('G2 mask-then-synth == fresh ntrunc analysis', worst < 1e-12,
          'worst rel diff %.1e (n = 3,10,25,60,120)' % worst)

    # G2b: the vectorised 16-element metric must reproduce spha.twoD_int
    bt = np.array([24, 8, 30, 12, 24, 8, 30, 12, 24, 8, 30, 12, 24, 8, 30, 5])
    Rv = np.stack([bm.field(i, int(bt[i])) for i in range(16)], axis=-1)
    iphi = _trap(np.abs(Rv - bm.F) ** 2 * bm.sin3, x=bm.lonv, axis=1)
    vec = np.sqrt(np.maximum(np.sum(bm.w[:, None] * iphi, axis=0), 0.0))
    sca = np.array([bm.delta(i, int(bt[i])) for i in range(16)])
    worst_m = float(np.max(np.abs(vec - sca) / np.maximum(sca, 1e-300)))
    check('G2b vectorised 16-element metric == spha.twoD_int', worst_m < 1e-12,
          'worst rel diff %.1e over 16 elements' % worst_m)

    for c in cells:
        RESULTS['cells'].append(analyse_cell(c, args.eps, quick=args.quick))

    # ---- verdict --------------------------------------------------------
    print('\n================ VERDICT ================')
    ratios = []
    for res in RESULTS['cells']:
        ref = res['production']
        print('\n%-12s x=%4.1f  PRODUCTION bands %s  max_ntrunc %d  '
              'sum %6d  pad %7d   err_full %.4f  err_peak %.4f  dg %.1e'
              % (res['tag'], res['x'], ref['bands'], ref['max_ntrunc'],
                 ref['ncoef_sum'], ref['ncoef_pad'], ref['err_full'],
                 ref['err_peak'], ref['dg']))
        for kind in ('own_rel', 'rss_prop', 'lagrange'):
            cmp = res['compare'][kind]
            if cmp['ratio_sum'] is None:
                print('    %-10s  NO allocation on this sweep meets production accuracy'
                      % kind)
                continue
            ratios.append(cmp['ratio_sum'])
            print('    %-10s  equal-accuracy best: sum %6d (x%.2f)  '
                  'pad %7d (x%.2f)   scale=%s'
                  % (kind, cmp['best_ncoef_sum'], cmp['ratio_sum'],
                     cmp['best_ncoef_pad'], cmp['ratio_pad'],
                     '%.3g' % cmp['best_k'] if cmp['best_k'] is not None else '-'))
        d = res['descent']
        ratios.append(d['ncoef_sum'] / ref['ncoef_sum'])
        print('    %-10s  sum %6d (x%.2f)  pad %7d  in %d moves   '
              'err_full %.4f err_peak %.4f dg %.1e'
              % ('descent', d['ncoef_sum'], d['ncoef_sum'] / ref['ncoef_sum'],
                 d['ncoef_pad'], d['steps'], d['err_full'], d['err_peak'], d['dg']))
        print('    (%d distinct Lagrangian front points from %d breakpoints; '
              '%d of 16 elements already sit at the n=2 floor)'
              % (res['n_front_points'], res['n_lambda_breakpoints'],
                 res['n_elements_at_floor']))

    hyp_ratio = min(ratios) if ratios else None
    # The re-balance hypothesis is the RESULT of this script, not a gate on its
    # validity: G1-G5 certify that the measurement is trustworthy.  A refuted
    # hypothesis is a finding and exits 0; a failed gate exits 1.
    RESULTS['result'] = dict(
        hypothesis='an element-wise tolerance re-balance (no model) reduces the '
                   'SH cost at equal accuracy vs the production single-eps rule',
        verdict='REFUTED' if hyp_ratio is not None and hyp_ratio >= 0.98
                else 'SUPPORTED',
        best_equal_accuracy_cost_ratio=hyp_ratio,
        note='dg is never binding (any band-limit >= 1 preserves the l=0,1 '
             'moments of the phi-averaged M11 exactly, dg ~ 1e-16), so the only '
             'real constraint is err_full; err_peak is the guard the production '
             'sin(theta) norm is blind to (x5 edge: 0.25 at production).')
    print('\nHYPOTHESIS %s   best equal-accuracy cost ratio over all cells and '
          'all rules = %s' % (RESULTS['result']['verdict'],
                              '%.3f' % hyp_ratio if hyp_ratio is not None else '-'))

    payload = RESULTS if args.full else compact_results(RESULTS)
    with open(RESULTS_JSON, 'w') as fh:
        json.dump(payload, fh, indent=1, default=float)
    print('wrote %s (%d bytes%s)'
          % (RESULTS_JSON, os.path.getsize(RESULTS_JSON),
             '' if args.full else ', reduced; --full keeps the raw front'))
    write_table()
    print('wrote %s' % TABLE_TXT)
    return 0 if all(c['pass'] for c in RESULTS['checks']) else 1


def write_table():
    lines = [
        '# Phase 9E — tolerance re-balance vs the production eps rule',
        '# production rule: ONE absolute tolerance eps_m = ||M11||*eps_sphexp for',
        '# all 16 Mueller elements (spherical_harmonics_for_adda.py:349).',
        '# cost: sum = per-element vlen store (internal mueller_data.nc);',
        '#       pad = single padded axis x16 (the SSDB product).',
        '# ratios are cost(equal-or-better accuracy)/cost(production); <1 is a win.',
        '',
        '%-12s %5s  %-34s  %8s  %8s' %
        ('cell', 'x', 'rule', 'ratio_sum', 'ratio_pad'),
    ]
    for res in RESULTS['cells']:
        ref = res['production']
        lines.append('')
        lines.append('# %-12s x=%.2f  ||M11||=%.4e  production bands %s'
                     % (res['tag'], res['x'], res['m11_int'], ref['bands']))
        lines.append('#   sum %d  pad %d  max_ntrunc %d  (%d/16 elements at the '
                     'n=2 floor)   err_full %.4f  err_peak %.4f  dg %.1e'
                     % (ref['ncoef_sum'], ref['ncoef_pad'], ref['max_ntrunc'],
                        res['n_elements_at_floor'], ref['err_full'],
                        ref['err_peak'], ref['dg']))
        lines.append('%-12s %5.1f  %-34s  %8s  %8s' %
                     (res['tag'], res['x'], 'production (reference)', '-', '-'))
        for kind in ('own_rel', 'rss_prop', 'lagrange'):
            cmp = res['compare'][kind]
            if cmp['ratio_sum'] is None:
                lines.append('%-12s %5.1f  %-34s  %8s  %8s'
                             % (res['tag'], res['x'], kind, 'none', 'none'))
            else:
                lines.append('%-12s %5.1f  %-34s  %8.3f  %8.3f'
                             % (res['tag'], res['x'], kind,
                                cmp['ratio_sum'], cmp['ratio_pad']))
        d = res['descent']
        lines.append('%-12s %5.1f  %-34s  %8.3f  %8.3f'
                     % (res['tag'], res['x'], 'descent (greedy, exact search)',
                        d['ncoef_sum'] / res['production']['ncoef_sum'],
                        d['ncoef_pad'] / res['production']['ncoef_pad']))
        lines.append('')
    lines.append('# gates')
    for c in RESULTS['checks']:
        lines.append('# %s  %s   %s' % ('PASS' if c['pass'] else 'FAIL',
                                        c['name'], c['detail']))
    with open(TABLE_TXT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    sys.exit(main())
