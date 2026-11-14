#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 9C-0a — compact parametric forward-peak model: Q1/Q2 feasibility
(plan: plans/forward_peak_plan.md, section 9C-0; report section 9.6)

Why this script exists
----------------------
Phase 9A proved the *amplitude-level* eikonal model (f = cF + g) and measured
the residual SH demand per (vertex, theta_inc) cell.  For the SSDB that is not
directly usable: the product stores the **orientation-averaged** phase matrix,
so a per-orientation descriptor cannot be shipped (the beta/alpha/gamma average
and the Wigner reframing are linear on the Mueller matrix, whereas the split is
quadratic per orientation).  The SSDB route therefore needs a model that lives
at MUELLER level on the *already averaged* field: M = M_param + M_res, with
M_param a compact (a few numbers) analytic forward-peak profile.

This script answers the two questions that decide whether that route is viable
at all, and it does so on data that already exists — the Phase-9A angular dumps
(analysis/phase9_grids_*.npz): s_add, s_mod, g, M11_full on the full
production 181x361 grid for three cells.  No ADDA solve is run.

  Q1  Does a 2-3 parameter radial profile (Airy / damped Airy / Gaussian /
      Lorentzian) capture the peak well enough that the Mueller-level residual
      needs as few SH coefficients as the eikonal amplitude split?
      Metric: production expansion rule (spha.expand_mueller_2_spharmonics,
      eps_sphexp = 0.005, components M11/M12/M34) under the FULL-eps criterion
      (eps scaled to the full-field M11 norm; never own-eps).
      PASS if ntrunc(res_param) <= 1.2 * ntrunc(res_eikonal) on the winning
      cells, i.e. the compact fit loses <= 20% of the physics model's gain.

  Q2  Is the peak polarization-neutral (scalar-diffraction pattern)?
      If yes the descriptor is ONE scalar profile plus the incident
      polarization state; if no, per-element profiles are needed (3-6 numbers).
      Metric: ||M_data - M_scalar(M11_data)|| / ||M_data|| over the forward
      cone (sin(theta)-weighted Frobenius), where M_scalar is the Mueller
      pattern of a scalar amplitude (s1 = s2, s3 = s4 = 0):
      M11 = M22 = 2|s|^2, M33 = M44 = |s|^2, all off-diagonals 0.
      PASS if <= 0.05 in the cone.

Also reported (predictive for the averaged product): the same fit on the
phi-averaged M11 (a cheap proxy for the azimuthal mixing of the ARO average)
and the descriptor/coefficient size comparison.

Conventions: all Mueller ports and the expansion call are taken verbatim from
phase9_fwdmodel_scan.py (port self-check vs ADDA's mueller_scatgrid <= 7.4e-11),
so numbers here are comparable with phase9_results.json.

Run:  ~/miniforge3/envs/DDA/bin/python analysis/phase9c_paramfit.py [--figure]
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
from scipy.special import j1
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'adda_python_scripts'))
sys.path.insert(0, HERE)

import spherical_harmonics_for_adda as spha               # noqa: E402
import phase9_fwdmodel_scan as p9                         # noqa: E402

EPS_SPH = 0.005          # production eps_sphexp
CONE = 30.0              # forward-cone definition (deg), as in Phase 9A
CONE_TAPER = 40.0        # model support edge: cos^2 taper CONE -> CONE_TAPER
# legitimate Mueller-level model candidates (airy_nowin is an artifact control)
CANDIDATES = ('airy', 'airy_damped', 'gauss', 'lorentz',
              'eik_m11_2d', 'eik_m11_axial')
# free descriptor parameters per profile family (A is profiled out, so it is
# not counted here; it is still one number in the shipped descriptor)
N_PARAM = {'airy': 2, 'airy_damped': 3, 'gauss': 2, 'lorentz': 3}
C0 = 299792458.0
RESULTS_JSON = os.path.join(HERE, 'phase9c_results.json')
TABLE_TXT = os.path.join(HERE, 'phase9c_table.txt')
FIGURE_PNG = os.path.join(HERE, 'phase9c_paramfit.png')

# npz call sign -> phase9_results.json cell tag
CELLMAP = {
    'HP_x2_face': 'HongPlate_Id9_x2_face',
    'HP_x5_face': 'HongPlate_Id9_x5_face',
    'HP_x5_edge': 'HongPlate_Id9_x5_edge',
}

RESULTS = {'checks': [], 'cells': []}


def check(name, ok, detail):
    print(('PASS  ' if ok else 'FAIL  ') + name + '   ' + detail)
    RESULTS['checks'].append({'name': name, 'pass': bool(ok), 'detail': detail})


# ==============================================================================
# compact profile families (intensity level, radial about the incidence dir)
# ==============================================================================

def _airy(z):
    """2 J1(z)/z (normalised to 1 at z=0, i.e. the disk amplitude)."""
    z = np.asarray(z, dtype=float)
    out = np.ones_like(z)
    m = np.abs(z) > 1e-9
    out[m] = 2.0 * j1(z[m]) / z[m]
    return out


def prof_airy(th_deg, a_um, k_per_um, gamma=0.0, **kw):
    """(2J1(z)/z)^2 with z = k a sin(theta); optional exp(-gamma z^2) damping.
    a_um = effective silhouette radius [um].  gamma >= 0 (0 = plain Airy)."""
    s = np.sin(np.radians(th_deg))
    z = k_per_um * a_um * s
    p = _airy(z) ** 2
    if gamma:
        p = p * np.exp(-gamma * z ** 2)
    return p


def prof_gauss(th_deg, s0, k_per_um=0.0, **kw):
    """exp(-(sin(theta)/s0)^2) — width set in sin(theta), no ring structure."""
    s = np.sin(np.radians(th_deg))
    return np.exp(-(s / s0) ** 2)


def prof_lorentz(th_deg, s0, p, k_per_um=0.0, **kw):
    """(1 + (sin(theta)/s0)^2)^(-p) — flexible smooth falloff control."""
    s = np.sin(np.radians(th_deg))
    return (1.0 + (s / s0) ** 2) ** (-p)


def forward_window(th_deg, cone=CONE, edge=CONE_TAPER):
    """Support window of a forward-cone model: 1 inside the cone, cos^2 taper
    to 0 at `edge`, identically 0 beyond.

    Two reasons this is mandatory, not cosmetic:
      * every radial family above is written in sin(theta), which is blind to
        the backscatter pole (sin 180 = 0) — untapered, the model inserts a
        spurious second peak of the full forward amplitude at theta=180
        (measured: model M11(180) = 3258 vs ADDA 1461 at x=5 face);
      * the model is only physically valid in the forward cone (Phase 9A:
        actively wrong at grazing incidence), so a real implementation must
        zero it outside anyway.
    """
    th = np.asarray(th_deg, dtype=float)
    w = np.ones_like(th)
    ramp = (th > cone) & (th < edge)
    w[ramp] = 0.5 * (1.0 + np.cos(np.pi * (th[ramp] - cone) / (edge - cone)))
    w[th >= edge] = 0.0
    return w


def _profiled_ls(M, P, w):
    """amplitude A is linear in the profile -> profile it out."""
    den = np.sum(w * P * P)
    if den <= 0:
        return 0.0, 0.0, np.inf
    A = np.sum(w * P * M) / den
    sse = np.sum(w * (M - A * P) ** 2)
    return A, den, sse


def fit_profile(M, th, mask, kind, k_per_um=1.0, a_guess=100.0,
                a_bounds=(2.0, 5000.0), gamma_free=False):
    """least-squares fit of a compact radial profile to a 1-D intensity field.

    M, th    : 1-D arrays (theta grid, deg) — use the phi-averaged field
    mask     : fit domain (forward cone)
    kind     : 'airy' | 'airy_damped' | 'gauss' | 'lorentz'
    returns dict with A, params, model array (same shape as th), quality
    """
    w = np.sin(np.radians(th))[mask]

    def unpack(x):
        if kind == 'airy':
            a = np.exp(x[0])
            return dict(a_um=a, gamma=0.0)
        if kind == 'airy_damped':
            return dict(a_um=np.exp(x[0]), gamma=np.exp(x[1]))
        if kind == 'gauss':
            return dict(s0=np.exp(x[0]))
        if kind == 'lorentz':
            return dict(s0=np.exp(x[0]), p=np.exp(x[1]))
        raise ValueError(kind)

    def make(thv, prm):
        if kind in ('airy', 'airy_damped'):
            return prof_airy(thv, prm['a_um'], k_per_um, prm.get('gamma', 0.0))
        if kind == 'gauss':
            return prof_gauss(thv, prm['s0'])
        return prof_lorentz(thv, prm['s0'], prm['p'])

    def sse_of(x):
        prm = unpack(x)
        P = make(th, prm)[mask]
        _, _, sse = _profiled_ls(M[mask], P, w)
        return sse

    x0 = [np.log(max(a_guess, a_bounds[0] * 1.01))]
    if kind == 'airy_damped':
        x0 = [np.log(max(a_guess, a_bounds[0] * 1.01)), np.log(0.05)]
    elif kind == 'gauss':
        x0 = [np.log(0.1)]
    elif kind == 'lorentz':
        x0 = [np.log(0.1), np.log(1.0)]

    if kind in ('airy', 'airy_damped'):
        # bracket-aware 1-D search over a (gamma fixed at 0) or 2-D Nelder-Mead
        if kind == 'airy':
            f = lambda la: sse_of([la])   # noqa: E731
            r = minimize_scalar(f, bounds=(np.log(a_bounds[0]),
                                           np.log(a_bounds[1])),
                                method='bounded',
                                options=dict(xatol=1e-4))
                # bounded Brent over log(a); refine once on a finer bracket
            best = r.x
        else:
            r = minimize(sse_of, x0, method='Nelder-Mead',
                         options=dict(maxiter=400, xatol=1e-4, fatol=1e-12))
            best = r.x
    else:
        r = minimize(sse_of, x0, method='Nelder-Mead',
                     options=dict(maxiter=400, xatol=1e-5, fatol=1e-12))
        best = r.x

    prm = unpack(np.atleast_1d(best))
    P = make(th, prm)
    A, _, sse = _profiled_ls(M[mask], P[mask], w)
    model = A * P
    # quality metrics
    num = np.sqrt(np.sum(w * (M[mask] - model[mask]) ** 2))
    den = np.sqrt(np.sum(w * M[mask] ** 2))
    peak_ratio = float(model[0] / M[0]) if M[0] != 0 else np.nan
    return dict(kind=kind, A=float(A), model=model,
                params={k: float(v) for k, v in prm.items()},
                nparam=N_PARAM[kind],
                sse=float(sse), rel_rms=float(num / den if den > 0 else np.nan),
                peak_ratio=peak_ratio)


# ==============================================================================
# production SH-expansion rule (verbatim from phase9_fwdmodel_scan.eval_cell)
# ==============================================================================

def m11_int(Mat, thetas, phis):
    TH, PH = np.meshgrid(np.radians(phis), np.radians(thetas))[::-1]
    return np.sqrt(spha.twoD_int(Mat[:, :, 0] ** 2 * np.sin(TH),
                                 np.radians(thetas), np.radians(phis)))


def max_ntrunc_pipeline(Mat, eps_rel, thetas, phis):
    comps = Mat[:, :, (0, 1, 10)].astype(np.float64)
    inp = {'mueller_array': comps,
           'thetas_grid': thetas, 'phis_grid': phis}
    _, _, _, nt_ = spha.expand_mueller_2_spharmonics(inp, eps_rel)
    return int(nt_)


def scalar_mueller_pattern(M11):
    """Mueller pattern of a scalar amplitude (s1=s2=s, s3=s4=0):
    with a1=a2=|s|^2, a3=a4=0 the BH/ADDA port gives
    M11=M22=M33=M44=|s|^2 (components 0,5,10,15) and all others 0.
    (Verified algebraically against p9.mueller_from_s; the earlier M33=M11/2
    guess was wrong and kept half the peak in the residual.)"""
    out = np.zeros(M11.shape + (16,))
    out[..., 0] = M11
    out[..., 5] = M11
    out[..., 10] = M11
    out[..., 15] = M11
    return out


# ==============================================================================
# per-cell analysis
# ==============================================================================

def analyse(npz_path, p9cell):
    d = np.load(npz_path, allow_pickle=True)
    thetas = np.asarray(d['thetas'], dtype=float)
    phis = np.asarray(d['phis'], dtype=float)
    s_add = np.asarray(d['s_add'])
    s_mod = np.asarray(d['s_mod'])
    g_sav = np.asarray(d['g'])
    x = float(d['x'])
    D_um = float(p9cell['D_um'])
    f_Hz = float(p9cell['f_GHz']) * 1e9
    lamb = C0 / f_Hz * 1e6                    # um
    k = 2 * np.pi / lamb                      # 1/um
    Dmax = float(np.float64(p9cell['path'].split('Dmax')[1].split('um')[0]))
    a_geom = 0.5 * Dmax

    tag = CELLMAP[os.path.basename(npz_path)[len('phase9_grids_'):-len('.npz')]]

    # --- Mueller fields from the saved amplitudes (same port as Phase 9A)
    M_full = p9.mueller_from_s(s_add[..., 0], s_add[..., 1],
                               s_add[..., 2], s_add[..., 3])
    M_eik = p9.mueller_from_s(s_mod[..., 0], s_mod[..., 1],
                              s_mod[..., 2], s_mod[..., 3])
    M_res_eik = p9.mueller_from_s(g_sav[..., 0], g_sav[..., 1],
                                  g_sav[..., 2], g_sav[..., 3])

    cone = thetas < CONE
    print('\n=== %s  x=%.2f  D=%.0fum  Dmax=%.0fum' % (tag, x, D_um, Dmax))

    # ---------------------------------------------------------------- sanity
    dM11 = np.max(np.abs(M_full[:, :, 0] - np.asarray(d['M11_full'], float)))
    rel_san = dM11 / max(np.abs(M_full[:, :, 0]).max(), 1e-300)

    ntr_full = max_ntrunc_pipeline(M_full, EPS_SPH, thetas, phis)
    scale = m11_int(M_full, thetas, phis) / max(
        m11_int(M_res_eik, thetas, phis), 1e-300)
    ntr_res_eik = max_ntrunc_pipeline(M_res_eik, EPS_SPH * min(scale, 1e12),
                                      thetas, phis)
    print('  sanity: M11 port rel=%.2e   ntrunc full=%d (npz %d)   '
          'eik residual full-eps=%d (npz %d)'
          % (rel_san, ntr_full, int(d['ntrunc_full']), ntr_res_eik,
             int(d['ntrunc_res_fulleps'])))

    # ------------------------------------------------------- Q2: scalar test
    M_scal = scalar_mueller_pattern(M_full[:, :, 0])
    w3 = (np.sin(np.radians(thetas))[:, None, None]) * np.ones((1, phis.size, 16))
    dm = M_full - M_scal
    num = np.sqrt(np.sum(w3[cone] * dm[cone] ** 2))
    den = np.sqrt(np.sum(w3[cone] * M_full[cone] ** 2))
    scal_res_cone = float(num / den)
    num_a = np.sqrt(np.sum(w3 * dm ** 2))
    den_a = np.sqrt(np.sum(w3 * M_full ** 2))
    scal_res_all = float(num_a / den_a)

    # per-element cone content (normalised by the cone M11 max)
    m11_max = np.max(M_full[:, :, 0][cone])
    elem = {}
    for i in range(16):
        if i == 0:
            continue
        elem[i] = float(np.max(np.abs(M_full[:, :, i][cone])) / m11_max)

    # eikonal model's own scalar-ness (should be ~machine zero)
    M_eik_scal = scalar_mueller_pattern(M_eik[:, :, 0])
    dm_e = M_eik - M_eik_scal
    num_e = np.sqrt(np.sum(w3[cone] * dm_e[cone] ** 2))
    den_e = np.sqrt(np.sum(w3[cone] * M_eik[cone] ** 2))
    scal_res_model = float(num_e / max(den_e, 1e-300))

    # ------------------------------------------------------ Q1: profile fits
    # azimuthal structure of the peak (how radial is it?)
    M11_phi = np.mean(M_full[:, :, 0], axis=1)
    band = (thetas > 2.0) & (thetas < CONE)
    phi_rel = float(np.mean(np.std(M_full[band, :, 0], axis=1)
                            / np.maximum(np.mean(M_full[band, :, 0], axis=1),
                                         1e-300)))

    fits = {}
    for kind in ('airy', 'airy_damped', 'gauss', 'lorentz'):
        fits[kind] = fit_profile(M11_phi, thetas, cone, kind, k_per_um=k,
                                 a_guess=a_geom)

    # --- candidate 2-D M11 models -------------------------------------------
    # every candidate is support-limited to the forward cone (forward_window);
    # without the window a sin(theta)-based profile puts the full forward
    # amplitude on the theta=180 pole (measured 3258 vs ADDA 1461) and the
    # resulting residual is dominated by that artifact
    win = forward_window(thetas)[:, None]

    # (i) the compact families, radial by construction (1-D descriptor)
    variants = {}
    for kind, fit in fits.items():
        variants[kind] = np.broadcast_to(fit['model'][:, None],
                                         M_full[:, :, 0].shape) * win
    # reference: the same fit WITHOUT the support window (artifact quantified)
    variants['airy_nowin'] = np.broadcast_to(fits['airy']['model'][:, None],
                                             M_full[:, :, 0].shape)

    # (ii) 2-D INFORMATION UPPER BOUND: the eikonal model's own M11 shape
    #      (the exact 2-D screen interference pattern) with ONE fitted real
    #      amplitude.  Separates "the 1-D descriptor is too poor" from "a
    #      Mueller-level split cannot work at all".
    M11_eik = M_eik[:, :, 0]
    wfit = np.sin(np.radians(thetas))[:, None] * np.ones((1, phis.size))
    wfit = np.where(cone[:, None], wfit, 0.0)
    A_eik = (np.sum(wfit * M11_eik * M_full[:, :, 0])
             / np.sum(wfit * M11_eik ** 2))
    variants['eik_m11_2d'] = A_eik * M11_eik * win
    variants['eik_m11_axial'] = A_eik * np.broadcast_to(
        M11_eik.mean(axis=1)[:, None], M11_eik.shape) * win

    # --- residual cost per variant (production full-eps rule) ---------------
    m11_res = {}
    w2 = np.sin(np.radians(thetas))[:, None]
    res_scale = np.sqrt(np.sum(w2 * M_full[:, :, 0] ** 2))
    for kind, P2d in variants.items():
        M_param = scalar_mueller_pattern(P2d)
        M_res = M_full - M_param
        sc = m11_int(M_full, thetas, phis) / max(
            m11_int(M_res, thetas, phis), 1e-300)
        r2 = M_res[:, :, 0] ** 2
        f_cone = np.sqrt(np.sum(w2[cone] * r2[cone])) / res_scale
        f_out = np.sqrt(np.sum(w2[~cone] * r2[~cone])) / res_scale
        m11_res[kind] = dict(
            ntrunc_fulleps=max_ntrunc_pipeline(M_res, EPS_SPH * min(sc, 1e12),
                                              thetas, phis),
            nparam=fits[kind]['nparam'] if kind in fits else 1,
            rel_rms=fits[kind]['rel_rms'] if kind in fits else None,
            peak_ratio=fits[kind]['peak_ratio'] if kind in fits else None,
            params=fits[kind]['params'] if kind in fits else {'A': float(A_eik)},
            res_frac_cone=float(f_cone), res_frac_out=float(f_out),
            outer_leak=float(np.max(np.abs(M_param[~cone, :, 0]))
                             / max(m11_max, 1e-300)),
        )

    # --- support-window sweep: the window's own edge is a broadband feature.
    # When the peak is broad (small x) the field's total bandwidth is small,
    # so a hard/tapered cut-off can cost MORE coefficients than the model
    # saves.  Give each family its best edge before deciding.
    wsw = {}
    for kind in ('airy', 'airy_damped', 'lorentz', 'gauss'):
        best = None
        for edge in (35.0, 40.0, 50.0, 60.0, 75.0, 90.0, 120.0, 180.0):
            win_e = forward_window(thetas, CONE, edge)[:, None]
            P2d = np.broadcast_to(fits[kind]['model'][:, None],
                                  M_full[:, :, 0].shape) * win_e
            M_res = M_full - scalar_mueller_pattern(P2d)
            sc = m11_int(M_full, thetas, phis) / max(
                m11_int(M_res, thetas, phis), 1e-300)
            n = max_ntrunc_pipeline(M_res, EPS_SPH * min(sc, 1e12),
                                    thetas, phis)
            if best is None or n < best[1]:
                best = (edge, n)
        wsw[kind] = dict(best_edge=best[0], ntrunc_best=best[1])

    # --- cross-term decomposition: the structural reason a MUELLER-level
    # model cannot keep the amplitude-level gain.  M[f] - M[F] = M[g] +
    # 2Re(F (x) g*)  (Eq. 1.9.9); the cross term is FIRST order in g, the
    # stored eikonal residual M[g] is SECOND order.  ntrunc of the cross term
    # alone tells whether any Mueller-level model can be cheap.
    M_diff = M_full - M_eik                     # M[f] - M[F]  (consumer level)
    M_cross = M_diff - M_res_eik                # 2Re(F (x) g*)
    sc_d = m11_int(M_full, thetas, phis) / max(
        m11_int(M_diff, thetas, phis), 1e-300)
    sc_c = m11_int(M_full, thetas, phis) / max(
        m11_int(M_cross, thetas, phis), 1e-300)
    ntr_diff = max_ntrunc_pipeline(M_diff, EPS_SPH * min(sc_d, 1e12),
                                   thetas, phis)
    ntr_cross = max_ntrunc_pipeline(M_cross, EPS_SPH * min(sc_c, 1e12),
                                    thetas, phis)
    fr = lambda A: float(np.sqrt(np.sum(w2[cone] * A[cone, :, 0] ** 2))  # noqa: E731
                         / res_scale)
    decomp = dict(ntrunc_Mdiff=ntr_diff, ntrunc_cross=ntr_cross,
                  ntrunc_Mg=ntr_res_eik,
                  frac_cone_Mdiff=fr(M_diff), frac_cone_cross=fr(M_cross),
                  frac_cone_Mg=fr(M_res_eik))

    # expansion of the compact fit applied as an axisymmetric Mueller model
    # (the fit is radial by construction, so the 2-D model equals its own
    # phi average)
    row = dict(tag=tag, x=x, D_um=D_um, Dmax_um=Dmax, k_per_um=k,
               a_geom_um=a_geom,
               model_valid=bool(p9cell['ratio_total'] <= 1.0
                                and p9cell['Cext_model'] > 0.0),
               model_validity=dict(ratio_total=float(p9cell['ratio_total']),
                                   Cext_model=float(p9cell['Cext_model'])),
               sanity_rel=float(rel_san),
               ntrunc_full=ntr_full, ntrunc_full_npz=int(d['ntrunc_full']),
               ntrunc_res_eikonal=ntr_res_eik,
               ntrunc_res_eikonal_npz=int(d['ntrunc_res_fulleps']),
               q2=dict(scal_res_cone=scal_res_cone,
                       scal_res_all=scal_res_all,
                       scal_res_model=scal_res_model,
                       phi_rel_std=phi_rel,
                       elem_cone_max=elem),
               q1=m11_res,
               q1_window_sweep=wsw,
               q1_decomposition=decomp,
               fits={kind: {k: v for k, v in fit.items() if k != 'model'}
                     for kind, fit in fits.items()})
    RESULTS['cells'].append(row)

    print('  Q2  scalar residual: cone=%.3e  sphere=%.3e  (model %.1e)   '
          'peak phi-std=%.3f%s' % (scal_res_cone, scal_res_all,
                                   scal_res_model, phi_rel,
                                   '' if row['model_valid'] else
                                   '   [MODEL-INVALID cell: 9A gate rejects'
                                   ' it — excluded from the Q1/Q2 verdicts]'))
    print('      cone max |Mij|/maxM11:  M12=%.2e M21=%.2e M33=%.2e M34=%.2e '
          'M44=%.2e' % (elem[1], elem[4], elem[10], elem[11], elem[15]))
    print('  Q1  ntrunc full=%d  eikonal residual=%d' % (ntr_full, ntr_res_eik))
    print('      decomposition: ntrunc M[f]-M[F]=%d   cross term=%d   M[g]=%d'
          % (ntr_diff, ntr_cross, ntr_res_eik))
    print('      cone L2 fraction of full field: M[f]-M[F]=%.2e  cross=%.2e  '
          'M[g]=%.2e' % (decomp['frac_cone_Mdiff'],
                         decomp['frac_cone_cross'], decomp['frac_cone_Mg']))
    for kind, rr in m11_res.items():
        rms = '  -  ' if rr['rel_rms'] is None else '%.3f' % rr['rel_rms']
        print('      %-13s %d par  ntrunc=%3d  rel_rms=%s  res(cone)=%.2e '
              'res(out)=%.2e' % (kind, rr['nparam'], rr['ntrunc_fulleps'],
                                 rms, rr['res_frac_cone'], rr['res_frac_out']))
    print('      window sweep (best support edge): ' + '  '.join(
        '%s:%d@%.0f' % (k, v['ntrunc_best'], v['best_edge'])
        for k, v in wsw.items()))
    return row


# ==============================================================================
# main
# ==============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--figure', action='store_true', help='write diagnostics png')
    args = ap.parse_args()

    p9json = json.load(open(p9.RESULTS_JSON))
    cells = {c['tag']: c for c in p9json['cells']}

    npzs = sorted(glob.glob(os.path.join(HERE, 'phase9_grids_*.npz')))
    if not npzs:
        raise SystemExit('no phase9_grids_*.npz dumps — run phase9_dump_grids.py')

    for path in npzs:
        stem = os.path.basename(path)[len('phase9_grids_'):-len('.npz')]
        tag = CELLMAP[stem]
        analyse(path, cells[tag])

    # ----------------------------------------------------------- gates
    san = max(c['sanity_rel'] for c in RESULTS['cells'])
    check('Q0 Mueller port reproduces npz M11', san < 1e-3,
          'worst rel %.2e' % san)
    dnf = max(abs(c['ntrunc_full'] - c['ntrunc_full_npz'])
              for c in RESULTS['cells'])
    check('Q0 ntrunc(full) reproduces Phase 9A', dnf == 0,
          'max |delta ntrunc| = %d' % dnf)
    dne = max(abs(c['ntrunc_res_eikonal'] - c['ntrunc_res_eikonal_npz'])
              for c in RESULTS['cells'])
    check('Q0 ntrunc(eikonal residual, full-eps) reproduces Phase 9A',
          dne <= 2, 'max |delta ntrunc| = %d (complex64 dump rounding)' % dne)

    # Q1/Q2 verdicts are scoped to the cells where the analytic model is
    # physically valid (Phase-9A gate: |g|/|f| <= 1 and C_ext,model > 0).
    valid = [c for c in RESULTS['cells'] if c['model_valid']]
    invalid = [c for c in RESULTS['cells'] if not c['model_valid']]
    print('\nvalidity scope: %d cell(s) pass the 9A gate, %d excluded (%s)'
          % (len(valid), len(invalid),
             ', '.join('%s: |g|/|f|=%.2f, Cext_model=%.0f'
                       % (c['tag'], c['model_validity']['ratio_total'],
                          c['model_validity']['Cext_model'])
                       for c in invalid) or 'none'))

    # Q1: best legitimate candidate vs the eikonal amplitude split
    for c in RESULTS['cells']:
        best = min((k for k in CANDIDATES),
                   key=lambda k: c['q1'][k]['ntrunc_fulleps'])
        print('%s%s: best candidate %s -> ntrunc %d '
              '(eikonal amplitude split %d, best window sweep %d)'
              % (c['tag'], '' if c['model_valid'] else ' [invalid]', best,
                 c['q1'][best]['ntrunc_fulleps'], c['ntrunc_res_eikonal'],
                 min(v['ntrunc_best'] for v in c['q1_window_sweep'].values())))

    worst_ratio = max(
        min([c['q1'][k]['ntrunc_fulleps'] for k in CANDIDATES]
            + [v['ntrunc_best'] for v in c['q1_window_sweep'].values()])
        / max(c['ntrunc_res_eikonal'], 1) for c in valid)
    check('Q1 compact model retains the eikonal gain (<=1.2x)', worst_ratio <= 1.2,
          'worst ntrunc ratio vs eikonal = %.2f (model-valid cells)' % worst_ratio)

    worst_scal = max(c['q2']['scal_res_cone'] for c in valid)
    check('Q2 peak is scalar-diffraction like (cone residual <= 0.05)',
          worst_scal <= 0.05,
          'worst cone scalar residual = %.3e (model-valid cells)' % worst_scal)

    with open(RESULTS_JSON, 'w') as fh:
        json.dump(RESULTS, fh, indent=1)

    lines = ['Phase 9C-0a — compact parametric peak model (Q1/Q2)',
             '%-26s %5s %8s %8s | %6s %6s %6s %7s %6s %6s %7s | %8s'
             % ('cell', 'x', 'ntr_full', 'eik_res', 'airy', 'a_damp', 'lorent',
                'airy_nw', 'eik2d', 'eik1d', 'sweep', 'scal_res'),
             '-' * 120]
    for c in RESULTS['cells']:
        q = c['q1']
        lines.append('%-26s %5.1f %8d %8d | %6d %6d %6d %7d %6d %6d %7d | %8.2e%s'
                     % (c['tag'], c['x'], c['ntrunc_full'],
                        c['ntrunc_res_eikonal'],
                        q['airy']['ntrunc_fulleps'],
                        q['airy_damped']['ntrunc_fulleps'],
                        q['lorentz']['ntrunc_fulleps'],
                        q['airy_nowin']['ntrunc_fulleps'],
                        q['eik_m11_2d']['ntrunc_fulleps'],
                        q['eik_m11_axial']['ntrunc_fulleps'],
                        min(v['ntrunc_best'] for v in
                            c['q1_window_sweep'].values()),
                        c['q2']['scal_res_cone'],
                        '' if c['model_valid'] else '  [9A-invalid]'))
    lines.append('')
    lines.append('nparam: airy 2, airy_damped 3, gauss 2, lorentz 3')
    lines.append('eik2d  = A * M11_eikonal (2-D screen shape, 1 real parameter)')
    lines.append('eik1d  = A * phi-average of M11_eikonal (axisymmetric control)')
    lines.append('sweep  = best over support-window edges 35..180 deg, all families')
    lines.append('airy_nw = airy WITHOUT the forward-cone support window; it puts')
    lines.append('          the full forward amplitude on the theta=180 pole')
    lines.append('          (sin 180 = 0) -> artifact reference, not a candidate')
    lines.append('ntrunc = full-eps residual rule, production eps_sphexp=0.005')
    lines.append('[9A-invalid] = |g|/|f|>1 or Cext_model<0: 9A gate rejects the')
    lines.append('          model there, so this cell is outside the Q1/Q2 verdicts')
    with open(TABLE_TXT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('\nwrote %s\nwrote %s' % (RESULTS_JSON, TABLE_TXT))

    if args.figure:
        make_figure()

    return RESULTS


def make_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cells = RESULTS['cells']
    fig, axs = plt.subplots(1, len(cells), figsize=(4.2 * len(cells), 3.6),
                            sharey=False)
    if len(cells) == 1:
        axs = [axs]
    for ax, c in zip(axs, cells):
        d = np.load(os.path.join(HERE, 'phase9_grids_%s.npz'
                                 % [k for k, v in CELLMAP.items()
                                    if v == c['tag']][0]), allow_pickle=True)
        thetas = np.asarray(d['thetas'], float)
        M = np.asarray(d['M11_full'], float)
        Mphi = M.mean(axis=1)
        sel = thetas <= 45
        ax.semilogy(thetas[sel], Mphi[sel], 'k-', lw=1.6, label='ADDA M11')
        for kind, style in (('airy', 'r--'), ('airy_damped', 'b:'),
                            ('lorentz', 'g-.')):
            fit = fit_profile(Mphi, thetas, thetas < CONE, kind,
                              k_per_um=c['k_per_um'], a_guess=c['a_geom_um'])
            ax.semilogy(thetas[sel], fit['model'][sel], style, lw=1.1,
                        label='%s (%d par)' % (kind, fit['nparam']))
        ax.set_title('%s x=%.1f' % (c['tag'], c['x']), fontsize=9)
        ax.set_xlabel('scattering angle [deg]')
        ax.set_ylabel('M11 [arb.]')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_PNG, dpi=140)
    print('wrote %s' % FIGURE_PNG)


if __name__ == '__main__':
    main()
