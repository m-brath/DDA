#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 9C-0b — angular *representation* of the ARO product, given a free
format and a free angular grid.

Follow-up to 9C-0a (analysis/phase9c_paramfit.py, report section 9.6).  9C-0a
showed that an analytic forward-peak model cannot be compressed into SH
coefficients at Mueller level (the residual carries the cross term).  It did
NOT test the two things the SSDB format actually leaves free:

  A) the evaluation / quadrature grid.  The current ARO reader synthesises the
     SH on exactly len(za_inc) = 19 points (10 deg spacing) because of an ARTS
     convention (za_inc == za_sca), and rttov.assp2g trapz-integrates the
     asymmetry parameter on that same grid.  How much accuracy does that cost
     relative to what is actually stored?

  B) the representation itself.  The SSDB carries tabulated phase matrices on
     per-entry za_scat / aa_scat grids (that is how the TRO branch works), with
     no uniformity requirement.  A non-uniform grid costs O(nodes), an SH
     expansion costs O(ntrunc^2) with ntrunc ~ x because the forward peak is
     GLOBAL in that basis.  Where do the two cross over at EQUAL accuracy?

No ADDA solves: runs on the Phase-9A angular dumps (full production 181x361
grid, cells x=2 face / x=5 face / x=5 edge).

Metrics (all under the production full-eps normalisation, eps_sphexp = 0.005
relative to the *full-field* M11 norm, never own-eps):

  g            asymmetry parameter, g = int p cos(t) sin(t) dt / int p sin(t) dt
               with p = phi-averaged M11 -- exactly the quantity rttov.assp2g
               forms by trapz on za_grid.
  err(rep)     sqrt( sum w (M_rep - M_true)^2 ) / sqrt( sum w M_true_11^2 ),
               w = sin(theta), summed over all 16 elements  -> directly
               comparable with the production eps_sphexp.

Part A decomposes the consumer's g error into
  quadrature  (exact field, 19 nodes)  vs  truncation  (ntrunc, fine grid).
Part B grows a non-uniform (theta, phi) node set greedily until all three
criteria hold (full-eps err, forward-peak err, moment err) and compares its
size with the SH coefficient count at the production ntrunc.
Part C (--bandscan) repeats B on band-limited versions of the widest-bandwidth
dump (lmax = 10..90) to test whether the tabulation win/loss scales with the
band limit -- the question a 3-cell comparison cannot answer.

Run:  ~/miniforge3/envs/DDA/bin/python analysis/phase9c_gridrep.py [--figure]
      ~/miniforge3/envs/DDA/bin/python analysis/phase9c_gridrep.py --bandscan
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
from numpy.polynomial import legendre as npleg
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'adda_python_scripts'))
sys.path.insert(0, HERE)

import phase9_fwdmodel_scan as p9                         # noqa: E402
import adda_control_functions as acf                      # noqa: E402
import spherical_harmonics_for_adda as spha               # noqa: E402

EPS_SPH = 0.005          # production eps_sphexp
LMAX_GL = 400            # Gauss-Legendre nodes for the Legendre projection
RESULTS_JSON = os.path.join(HERE, 'phase9c_gridrep.json')
TABLE_TXT = os.path.join(HERE, 'phase9c_gridrep_table.txt')
FIGURE_PNG = os.path.join(HERE, 'phase9c_gridrep.png')

CELLMAP = {
    'HP_x2_face': 'HongPlate_Id9_x2_face',
    'HP_x5_face': 'HongPlate_Id9_x5_face',
    'HP_x5_edge': 'HongPlate_Id9_x5_edge',
}

RESULTS = {"checks": [], "cells": [],
           "errata_2026_11_16": (
               "The 'consumer' err_full/err_peak numbers in this file are SUPERSEDED. "
               "The 19 za_inc values are the INCIDENCE grid; the scattering-angle "
               "dependence (and the forward peak) is stored in the SH coefficient axis, "
               "and the reader's 19-node table reproduces p(0) exactly (theta=0 is a "
               "node). The residual cost is the lobe shape between the 10-degree nodes "
               "at high x. Corrected, end-to-end numbers on the delivered products: "
               "analysis/phase9c19_reader_check.py -> phase9c19_reader_check.json; "
               "see report section 9.7 A' and manual section 1.9.9.")}
VERBOSE = False


def check(name, ok, detail):
    print(('PASS  ' if ok else 'FAIL  ') + name + '   ' + detail)
    RESULTS['checks'].append({'name': name, 'pass': bool(ok), 'detail': detail})


# ==============================================================================
# helpers
# ==============================================================================

def greedy_theta_g(f_avg, theta_deg, tol):
    """1-D node growth driven by the *moment* (g) error, not by L2.

    A tabulation is integrated by the consumer with trapz on its own nodes, so
    the relevant refinement criterion is the error of that quadrature, not the
    interpolation error of the field.  Splits the interval with the largest
    deviation between the coarse trapezoid and the fine-grid integral.
    """
    th = theta_deg
    rad = np.radians(th)
    q1 = f_avg * np.sin(rad) * np.cos(rad)
    q0 = f_avg * np.sin(rad)
    tot1 = np.trapezoid(q1, th)
    tot0 = np.trapezoid(q0, th)
    g_true = tot1 / tot0
    nodes = [0, len(th) - 1]
    hist = []
    for _ in range(200):
        idx = np.array(nodes)
        g = float(np.trapezoid(q1[idx], th[idx]) / np.trapezoid(q0[idx], th[idx]))
        rel = abs(g - g_true) / abs(g_true)
        hist.append((len(nodes), rel, g))
        if rel <= tol:
            break
        best, best_i = -1.0, None
        for a, b in zip(nodes[:-1], nodes[1:]):
            if b - a < 2:
                continue
            e1 = abs(np.trapezoid(q1[a:b + 1], th[a:b + 1])
                     - 0.5 * (q1[a] + q1[b]) * (th[b] - th[a]))
            e0 = abs(np.trapezoid(q0[a:b + 1], th[a:b + 1])
                     - 0.5 * (q0[a] + q0[b]) * (th[b] - th[a]))
            e = e1 / abs(tot1) + e0 / abs(tot0)
            if e > best:
                best, best_i = e, (a, b)
        if best_i is None:
            break
        a, b = best_i
        nodes.append(a + (b - a) // 2)
        nodes = sorted(set(nodes))
    return np.array(nodes), g_true, hist


def n_coef(ntrunc):
    """number of stored SH coefficients per element (m >= 0 triangle)."""
    return (ntrunc + 1) * (ntrunc + 2) // 2


def g_from_profile(p, theta_deg):
    """assp2g's formula on a 1-D phase function p(theta)."""
    th = np.radians(theta_deg)
    sw = np.abs(np.sin(th))
    return float(np.trapezoid(p * np.cos(th) * sw, theta_deg)
                 / np.trapezoid(p * sw, theta_deg))


def legendre_truncate(f_avg, theta_deg, lmax):
    """Band-limit a 1-D theta profile to l <= lmax.

    f(theta) = sum_l a_l P_l(cos theta); coefficients by Gauss-Legendre
    projection (no grid-alias assumption).  Returns (f_trunc, a_l).
    """
    x, w = npleg.leggauss(LMAX_GL)
    th_gl = np.degrees(np.arccos(x))                     # decreasing 180 -> 0
    order = np.argsort(th_gl)
    th_gl, x, w = th_gl[order], x[order], w[order]
    f_gl = np.interp(th_gl, theta_deg, f_avg)            # native 1 deg grid
    a = np.zeros(lmax + 1)
    for l in range(lmax + 1):
        Pl = npleg.legval(x, [0] * l + [1])
        a[l] = (2 * l + 1) / 2.0 * np.sum(w * f_gl * Pl)
    # evaluate on the requested theta grid
    mu = np.cos(np.radians(theta_deg))
    out = np.zeros_like(theta_deg, dtype=float)
    for l in range(lmax + 1):
        out += a[l] * npleg.legval(mu, [0] * l + [1])
    return out, a


def rep_error(M_rep, M_true, theta_deg):
    """full-eps relative error over all 16 elements, w = sin(theta)."""
    w = np.sin(np.radians(theta_deg))[:, None, None]
    d = (M_rep - M_true) ** 2
    num = np.sqrt(np.sum(w * d))
    den = np.sqrt(np.sum(w * M_true[:, :, 0] ** 2))
    return float(num / den)


PEAK_BAND = 40.0          # deg; the forward lobe at x <= 5 lives below this


def peak_error(M_rep, M_true, theta_deg):
    """unweighted relative error inside the forward-peak band.

    The production full-eps norm carries w = sin(theta) and therefore
    *deliberately* discounts the forward lobe (sin -> 0 at theta -> 0).  A
    representation can pass it and still have a badly wrong phase function at
    small theta -- which is what g and any scattering-angle-resolved consumer
    see.  This metric closes that hole.
    """
    sel = theta_deg <= PEAK_BAND
    d = (M_rep[sel] - M_true[sel]) ** 2
    num = np.sqrt(np.sum(d))
    den = np.sqrt(np.sum(M_true[sel][:, :, 0] ** 2))
    return float(num / den)


def tab_metrics(f_lin, f_true, theta_deg):
    """the three criteria a tabulated phase function must satisfy."""
    g_t = g_from_profile(f_true, theta_deg)
    g_r = g_from_profile(f_lin, theta_deg)
    w = np.sin(np.radians(theta_deg))
    err_full = float(np.sqrt(np.sum(w * (f_lin - f_true) ** 2))
                     / np.sqrt(np.sum(w * f_true ** 2)))
    sel = theta_deg <= PEAK_BAND
    err_peak = float(np.sqrt(np.sum((f_lin[sel] - f_true[sel]) ** 2))
                     / np.sqrt(np.sum(f_true[sel] ** 2)))
    dg = float(abs(g_r - g_t) / max(abs(g_t), 1e-12))
    return dict(err_full=err_full, err_peak=err_peak, dg=dg, g=float(g_r))


def refine_grid_mixed(M, theta_deg, phis, tol_full=EPS_SPH, tol_dg=1e-3,
                      tol_peak=EPS_SPH, max_nodes=4000):
    """Grow a non-uniform (theta, phi) node set until *all three* criteria hold.

    Criteria are evaluated on the FULL 16-element matrix through the same
    metrics as the SH route (err_full, err_peak, and dg from the phi-averaged
    M11 interpolated on the node grid).  The refiner spends nodes where the
    currently violated criterion is worst, using the per-interval share of

        J = err_full/tol_full + err_peak/tol_peak + dg/tol_dg

    This is the honest "tabulation at equal accuracy" comparison: same field,
    same three tolerances, node count vs SH coefficient count.
    """
    th = np.asarray(theta_deg, dtype=float)
    nth, nph = M.shape[0], M.shape[1]
    nu = nph - 1 if nph > 1 else nph            # drop the duplicate phi=360
    M11 = M[:, :, 0]
    f_avg = M11.mean(axis=1)                    # reference phi-average
    g_true = g_from_profile(f_avg, th)

    th_n, ph_n = [0, nth - 1], [0]
    hist = []
    for _ in range(max_nodes):
        ta = np.array(sorted(th_n))
        pa = np.array(sorted(set(p % nu for p in ph_n)))
        R = grid_reconstruct(M, ta, pa)
        met = dict(err_full=rep_error(R, M, th),
                   err_peak=peak_error(R, M, th))
        g_r = g_from_profile(R[:, :, 0].mean(axis=1)[ta], th[ta])
        met['dg'] = float(abs(g_r - g_true) / max(abs(g_true), 1e-12))
        met['g'] = float(g_r)
        hist.append((len(ta), len(pa), met))
        if (met['err_full'] <= tol_full and met['err_peak'] <= tol_peak
                and met['dg'] <= tol_dg):
            break

        res2 = (R - M) ** 2
        w = np.sin(np.radians(th))[:, None, None]
        mf = w * res2                                     # full-eps weight
        mp = res2 * (th[:, None, None] <= PEAK_BAND)      # forward band
        c_th_f = np.concatenate([[0.0], np.cumsum(mf.sum(axis=(1, 2)))])
        c_th_p = np.concatenate([[0.0], np.cumsum(mp.sum(axis=(1, 2)))])
        c_ph_f = np.concatenate([[0.0], np.cumsum(mf[:, :nu, :].sum(axis=(0, 2)))])
        c_ph_p = np.concatenate([[0.0], np.cumsum(mp[:, :nu, :].sum(axis=(0, 2)))])
        tot_f = max(c_th_f[-1], 1e-300)
        tot_p = max(c_th_p[-1], 1e-300)

        # moment (g) error of each theta interval, vs the exact integral
        rad = np.radians(th)
        q1 = f_avg * np.sin(rad) * np.cos(rad)
        q0 = f_avg * np.sin(rad)
        tot1 = max(abs(np.trapezoid(q1, th)), 1e-300)
        tot0 = max(abs(np.trapezoid(q0, th)), 1e-300)

        best_th, best_i = -1.0, None
        for a, b in zip(ta[:-1], ta[1:]):
            if b - a < 2:
                continue
            sl = slice(int(a), int(b) + 1)
            share = ((c_th_f[b + 1] - c_th_f[a]) / tot_f
                     + (c_th_p[b + 1] - c_th_p[a]) / tot_p)
            e1 = abs(np.trapezoid(q1[sl], th[sl])
                     - 0.5 * (q1[a] + q1[b]) * (th[b] - th[a])) / tot1
            e0 = abs(np.trapezoid(q0[sl], th[sl])
                     - 0.5 * (q0[a] + q0[b]) * (th[b] - th[a])) / tot0
            share += (e1 + e0) / tol_dg
            if share > best_th:
                best_th, best_i = share, (int(a), int(b))

        best_ph, best_pi = -1.0, None
        for a, b0 in zip(pa, list(pa[1:]) + [pa[0] + nu]):
            if b0 <= nu:
                sq_f = c_ph_f[b0] - c_ph_f[a]
                sq_p = c_ph_p[b0] - c_ph_p[a]
            else:
                sq_f = (c_ph_f[nu] - c_ph_f[a]) + c_ph_f[b0 - nu]
                sq_p = (c_ph_p[nu] - c_ph_p[a]) + c_ph_p[b0 - nu]
            share = sq_f / tot_f + sq_p / tot_p
            if share > best_ph:
                best_ph, best_pi = share, (int(a), int(b0 % nu))

        added = False
        if best_i is not None and best_th >= best_ph:
            a, b = best_i
            th_n.append((a + b) // 2)
            added = a < b
        elif best_pi is not None and best_ph > 0:
            a, b = best_pi
            span = (b - a) % nu or nu
            if span >= 2:
                mid = (a + span // 2) % nu
                if mid not in ph_n:
                    ph_n.append(mid)
                    added = True
        if not added:
            break
        th_n = sorted(set(th_n))
        ph_n = sorted(set(p % nu for p in ph_n))
    return (np.array(sorted(th_n)), np.array(sorted(set(p % nu for p in ph_n))),
            hist)


def grid_reconstruct(M, th_n, ph_n):
    """bilinear reconstruction on (th_n, ph_n) nodes, periodic in phi."""
    ph_ext = np.concatenate([ph_n, [360.0]]) if ph_n[-1] != 360.0 else ph_n
    vals = M[np.ix_(th_n, ph_n % M.shape[1])]
    if ph_ext.size == ph_n.size + 1:
        vals = np.concatenate([vals, vals[:, :1]], axis=1)
    itp = RegularGridInterpolator((th_n.astype(float), ph_ext.astype(float)),
                                 vals, method='linear', bounds_error=False,
                                 fill_value=None)
    TH, PH = np.meshgrid(np.arange(M.shape[0], dtype=float),
                         np.arange(M.shape[1], dtype=float), indexing='ij')
    pts = np.stack([TH.ravel(), PH.ravel()], axis=1)
    return itp(pts).reshape(M.shape)


def greedy_nodes(M, theta_deg, target, n_sh=None, verbose=False):
    """Grow non-uniform (theta, phi) nodes until err <= target.

    Alternates between the axis whose worst interval carries more error mass.
    Nodes are native grid points, so no off-grid interpolation is introduced.
    Interval masses come from cumulative sums, so a step costs one
    reconstruction only.  Stops early once the node count is clearly not
    competitive with the SH count (n_sh).
    """
    nth, nph = M.shape[0], M.shape[1]
    th_n = [0, nth - 1]
    ph_n = [0]
    w = np.sin(np.radians(theta_deg))[:, None, None]
    hist = []

    def err_of(th_n, ph_n):
        R = grid_reconstruct(M, np.array(sorted(th_n)), np.array(sorted(ph_n)))
        return rep_error(R, M, theta_deg), R

    err, R = err_of(th_n, ph_n)
    hist.append((len(th_n), len(ph_n), err))
    limit = 600 if n_sh is None else min(600, max(40, 5 * n_sh))
    while err > target and len(th_n) + len(ph_n) < limit:
        res2 = w * (R - M) ** 2
        # native phi grid carries a duplicate 360 == 0; keep the periodic
        # mass accounting on the unique part only
        nu = nph - 1 if (M.shape[1] > 1 and nph > 1) else nph
        m_th = res2.sum(axis=(1, 2))                  # per native theta
        m_ph = res2[:, :nu, :].sum(axis=(0, 2))       # per native phi
        c_th = np.concatenate([[0.0], np.cumsum(m_th)])
        c_ph = np.concatenate([[0.0], np.cumsum(m_ph)])

        th_sorted = sorted(th_n)
        best_th, best_th_i = -1.0, None
        for a, b in zip(th_sorted[:-1], th_sorted[1:]):
            mass = c_th[b + 1] - c_th[a]              # inclusive of b
            if mass > best_th:
                best_th, best_th_i = mass, (a, b)

        ph_sorted = sorted(set(p % nu for p in ph_n))
        best_ph, best_ph_i = -1.0, None
        for a, b0 in zip(ph_sorted, ph_sorted[1:] + [ph_sorted[0] + nu]):
            if b0 < nu:
                mass = c_ph[b0] - c_ph[a]
            elif b0 == nu:
                mass = c_ph[nu] - c_ph[a]
            else:
                mass = (c_ph[nu] - c_ph[a]) + c_ph[b0 - nu]
            if mass > best_ph:
                best_ph, best_ph_i = mass, (a % nu, b0 % nu)

        added = False
        # prefer theta (the peak lives in theta); require a real gap
        a, b = best_th_i
        if b - a >= 2:
            th_n.append(a + (b - a) // 2)
            added = True
        elif best_ph > 0:
            a, b = best_ph_i
            span = (b - a) % nu
            if span == 0:
                span = nu            # single node -> one full periodic interval
            if span >= 2:
                mid = (a + span // 2) % nu
                if mid not in ph_n:
                    ph_n.append(mid)
                    added = True
        if not added:
            break
        th_n = sorted(set(th_n))
        ph_n = sorted(set(p % nu for p in ph_n))
        err, R = err_of(th_n, ph_n)
        hist.append((len(th_n), len(ph_n), err))
        if verbose:
            print('      nodes %3d x %2d  err=%.2e' % (len(th_n), len(ph_n), err))
    return np.array(sorted(th_n)), np.array(sorted(ph_n)), err, hist


def bandlimit_M(M, lmax, ntrunc_max=90):
    """Band-limit the full 16-element Mueller field to l <= lmax.

    Uses the production transform machinery (orthonormal shtns, no
    Condon-Shortley phase) on the native regular grid (360 x 181; the
    duplicate phi=360 column is dropped).  The native 1 deg grid supports
    l <= 90, which is enough for the scaling scan.  Returns (M_bl, ntrunc_eff).
    """
    nth, nph = M.shape[0], M.shape[1]
    x = spha.Spharmt(nph - 1, nth, ntrunc_max, 1, gridtype='regular')
    out = np.empty_like(M, dtype=np.float64)
    ls = None
    for k in range(M.shape[2]):
        f = np.ascontiguousarray(M[:, :nph - 1, k], dtype=np.float64)
        c = x.grdtospec(f)
        if ls is None:
            ls, _ = acf.sph_lm_indices(c.size)
        g = x.spectogrd(np.where(ls <= lmax, c, 0))
        # wrap the periodic phi column back
        out[:, :nph - 1, k] = g
        out[:, nph - 1, k] = g[:, 0]
    return out


def bandscan(M, theta_deg, phis, lmax_list):
    """Cost of tabulation vs SH as a function of the band limit.

    The widest-bandwidth dump is band-limited to lmax (a legitimate 'what if
    the field only had this bandwidth' experiment, no new solve), then both
    budgets are measured on the *same* field: n_SH = (lmax+1)(lmax+2)/2 vs the
    mixed-criteria node count.
    """
    rows = []
    for L in lmax_list:
        Mbl = bandlimit_M(M, L)
        n_sh = n_coef(L)
        th_n, ph_n, hist = refine_grid_mixed(Mbl, theta_deg, phis)
        met = hist[-1][2]
        n_tab = int(th_n.size * ph_n.size)
        # fair storage comparison: SH coefficients are complex64 (8 bytes),
        # tabulated samples are float32 (4 bytes)
        bytes_ratio = 4.0 * n_tab / (8.0 * n_sh)
        rows.append(dict(lmax=int(L), n_sh=int(n_sh),
                         n_theta=int(th_n.size), n_phi=int(ph_n.size),
                         n_tab=n_tab, ratio=float(n_tab / n_sh),
                         bytes_ratio=float(bytes_ratio),
                         metrics={k: float(v) for k, v in met.items()}))
        print('  C) lmax=%3d  n_SH=%5d   tab %3d x %2d = %5d  count %6.2f  '
              'bytes %5.2f  (err_full %.4f err_peak %.4f dg %.1e)'
              % (L, n_sh, th_n.size, ph_n.size, n_tab, n_tab / n_sh,
                 bytes_ratio, met['err_full'], met['err_peak'], met['dg']))
    return rows


# ==============================================================================
# per-cell analysis
# ==============================================================================

def analyse(npz_path, p9cell):
    d = np.load(npz_path, allow_pickle=True)
    thetas = np.asarray(d['thetas'], dtype=float)
    phis = np.asarray(d['phis'], dtype=float)
    s = np.asarray(d['s_add'])
    x = float(d['x'])
    ntrunc = int(d['ntrunc_full'])

    M = p9.mueller_from_s(s[..., 0], s[..., 1], s[..., 2], s[..., 3])
    M11 = M[:, :, 0]
    # phi-average (m=0 sector): the quantity that drives g and the scalar
    # phase function, and the only part assp2g uses
    f_avg = M11.mean(axis=1)

    valid = bool(p9cell['ratio_total'] <= 1.0 and p9cell['Cext_model'] > 0.0)
    tag = CELLMAP[os.path.basename(npz_path)[len('phase9_grids_'):-len('.npz')]]
    print('\n=== %s  x=%.2f  ntrunc=%d%s'
          % (tag, x, ntrunc, '' if valid else '   [9A-invalid]'))

    # ---------------- A) how much does the 19-node grid cost? --------------
    g_fine = g_from_profile(f_avg, thetas)
    th19 = np.linspace(0, 180, 19)
    f19 = np.interp(th19, thetas, f_avg)          # exact field, 19 nodes
    g_exact_19 = g_from_profile(f19, th19)

    f_tr, a = legendre_truncate(f_avg, thetas, ntrunc)
    g_trunc_fine = g_from_profile(f_tr, thetas)
    f_tr19 = np.interp(th19, thetas, f_tr)
    g_trunc_19 = g_from_profile(f_tr19, th19)

    # what the consumer actually sees today: the stored SH sampled on the
    # 19 za_inc nodes and interpolated back to the scattering grid
    f_cons = np.interp(thetas, th19, f_tr19)
    met_cons = tab_metrics(f_cons, f_avg, thetas)

    # renormalisation slope: a truncation that flattens the peak is absorbed
    # by the RT normalisation -> report the *normalised* phase function error
    # (the quantity a delta-scaling would restitute) as well
    def g_rel(g):
        return float((g - g_fine) / max(abs(g_fine), 1e-12))

    print('  A) g: truth(fine)=%.5f | quad-only(19)=%.5f (%+.1f%%) | '
          'trunc-only=%.5f (%+.1f%%) | trunc+19=%.5f (%+.1f%%)'
          % (g_fine, g_exact_19, 100 * g_rel(g_exact_19),
             g_trunc_fine, 100 * g_rel(g_trunc_fine),
             g_trunc_19, 100 * g_rel(g_trunc_19)))
    print('     consumer view (SH@19 nodes -> interp): err_peak=%.3f '
          'err_full=%.4f   <- peak smeared by the 19-node interface'
          % (met_cons['err_peak'], met_cons['err_full']))

    # ---------------- B) tabulation vs SH at equal accuracy ---------------
    n_sh = n_coef(ntrunc)

    # reference metrics of the SH route at the production ntrunc: this is
    # what "0.005 full-eps" actually buys, stated in all three metrics
    met_sh = tab_metrics(f_tr, f_avg, thetas)

    # B1: L2-driven (full-eps field error) node growth
    th_n, ph_n, err_tab, hist = greedy_nodes(M, thetas, EPS_SPH,
                                             n_sh=n_sh, verbose=VERBOSE)
    n_tab = th_n.size * ph_n.size
    R = grid_reconstruct(M, th_n, ph_n)
    met_l2 = dict(tab_metrics(R[:, :, 0].mean(axis=1), f_avg, thetas))
    met_l2['err_full'] = float(err_tab)
    met_l2['err_peak'] = peak_error(R, M, thetas)
    print('  B1) L2 tabulation to err_full<=%.3f: %d theta x %d phi = %d '
          'samples  vs SH %d coeffs  -> ratio %.2f'
          % (EPS_SPH, th_n.size, ph_n.size, n_tab, n_sh, n_tab / n_sh))
    print('      but: |dg|/g=%+.1f%%  err_peak=%.3f   <- full-eps norm blind'
          ' to the forward lobe' % (100 * (met_l2['g'] - g_fine) / g_fine,
                                    met_l2['err_peak']))

    # B2: moment-only sizing (as in the first cut of this script)
    g_sizes = {}
    for tol in (1e-2, 1e-3):
        nodes_g, g_ref, hist_g = greedy_theta_g(f_avg, thetas, tol)
        f_lin = np.interp(thetas, thetas[nodes_g], f_avg[nodes_g])
        met = tab_metrics(f_lin, f_avg, thetas)
        g_sizes[tol] = dict(n=int(nodes_g.size), g=float(g_ref), hist=hist_g,
                            nodes=[int(v) for v in nodes_g], met=met)
        print('  B2) g-only sizing |dg|/g<=%.0e: %2d theta nodes  (%d samples,'
              ' ratio %.2f)   err_full=%.3f err_peak=%.3f'
              % (tol, nodes_g.size, nodes_g.size, nodes_g.size / n_sh,
                 met['err_full'], met['err_peak']))

    # B3: the honest equal-accuracy comparison -- 2-D (theta, phi) nodes
    # until err_full, err_peak AND dg all meet the production tolerances
    nodes_m, phis_m, hist_m = refine_grid_mixed(M, thetas, phis)
    met_m = dict(hist_m[-1][2])
    n_tab_mixed = nodes_m.size * phis_m.size
    print('  B3) mixed (err_full+err_peak+dg) tabulation: %d theta x %d phi = '
          '%d samples  vs SH %d coeffs  -> ratio %.2f'
          % (nodes_m.size, phis_m.size, n_tab_mixed, n_sh,
             n_tab_mixed / n_sh))
    print('      SH@ntrunc metrics: err_full=%.3f err_peak=%.3f |dg|/g=%.1e'
          % (met_sh['err_full'], met_sh['err_peak'], met_sh['dg']))
    print('      tab metrics      : err_full=%.3f err_peak=%.3f |dg|/g=%.1e'
          % (met_m['err_full'], met_m['err_peak'], met_m['dg']))
    print('      g from SH@19 (today): %.5f (%+.2f%%)'
          % (g_trunc_19, 100 * g_rel(g_trunc_19)))

    row = dict(tag=tag, x=x, ntrunc=ntrunc, model_valid=valid,
               g=dict(truth=float(g_fine),
                      quad19=float(g_exact_19),
                      trunc=float(g_trunc_fine),
                      trunc19=float(g_trunc_19),
                      tab=float(met_l2['g'])),
               met_consumer={k: float(v) for k, v in met_cons.items()},
               met_sh={k: float(v) for k, v in met_sh.items()},
               met_l2={k: float(v) for k, v in met_l2.items()},
               met_mixed={k: float(v) for k, v in met_m.items()},
               size=dict(n_sh=int(n_sh), n_tab=int(n_tab),
                         n_theta=int(th_n.size), n_phi=int(ph_n.size),
                         ratio=float(n_tab / n_sh),
                         n_theta_g_1e2=g_sizes[1e-2]['n'],
                         n_theta_g_1e3=g_sizes[1e-3]['n'],
                         ratio_g_1e2=g_sizes[1e-2]['n'] / n_sh,
                         ratio_g_1e3=g_sizes[1e-3]['n'] / n_sh,
                         n_theta_mixed=int(nodes_m.size),
                         n_phi_mixed=int(phis_m.size),
                         n_tab_mixed=int(n_tab_mixed),
                         ratio_mixed=float(n_tab_mixed / n_sh),
                         bytes_mixed=float(4.0 * n_tab_mixed / (8.0 * n_sh)),
                         bytes_l2=float(4.0 * n_tab / (8.0 * n_sh)),
                         bytes_g3=float(4.0 * g_sizes[1e-3]['n']
                                        / (8.0 * n_sh))),
               g_driven={('%g' % k): dict(n=v['n'], g=v['g'], nodes=v['nodes'],
                                          met={kk: float(vv) for kk, vv in
                                               v['met'].items()})
                         for k, v in g_sizes.items()},
               err_tab=float(err_tab),
               theta_nodes=[int(v) for v in th_n],
               phi_nodes=[int(v) for v in ph_n],
               mixed_nodes=[int(v) for v in nodes_m],
               mixed_phis=[int(v) for v in phis_m],
               mixed_hist=[[int(a), int(b), {k: float(vv) for k, vv in m.items()}]
                           for a, b, m in hist_m],
               greedy_hist=[[int(a), int(b), float(c)] for a, b, c in hist])
    RESULTS['cells'].append(row)
    return row


# ==============================================================================
# main
# ==============================================================================

def main():
    global VERBOSE
    ap = argparse.ArgumentParser()
    ap.add_argument('--figure', action='store_true')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--bandscan', action='store_true',
                    help='also run the band-limit scan (part C, ~1 min)')
    args = ap.parse_args()
    VERBOSE = args.verbose

    p9json = json.load(open(p9.RESULTS_JSON))
    cells = {c['tag']: c for c in p9json['cells']}
    npzs = sorted(glob.glob(os.path.join(HERE, 'phase9_grids_*.npz')))
    if not npzs:
        raise SystemExit('no phase9_grids_*.npz dumps')

    for path in npzs:
        stem = os.path.basename(path)[len('phase9_grids_'):-len('.npz')]
        analyse(path, cells[CELLMAP[stem]])

    # ------------------------------------------------------- C) band scan
    if args.bandscan:
        # widest-bandwidth dump: everything above l=90 cannot be represented
        # on the native 1 deg grid anyway, so the scan covers 10..90
        path = os.path.join(HERE, 'phase9_grids_HP_x5_edge.npz')
        d = np.load(path, allow_pickle=True)
        M = p9.mueller_from_s(*[np.asarray(d['s_add'])[..., k] for k in range(4)])
        print('\n=== C) band-limit scan on %s (ntrunc_full=%d)'
              % ('HongPlate_Id9_x5_edge', int(d['ntrunc_full'])))
        RESULTS['bandscan'] = dict(
            tag='HongPlate_Id9_x5_edge',
            ntrunc_full=int(d['ntrunc_full']),
            rows=bandscan(M.astype(np.float64), np.asarray(d['thetas'], float),
                          np.asarray(d['phis'], float),
                          [10, 20, 40, 60, 90]))

    # ------------------------------------------------------------ gates
    # A0: the 19-node comparison must be free of *interpolation* error, i.e.
    # 0/10/.../180 must be native nodes of the 1 deg grid (so any deviation
    # is purely the quadrature truncation, which is the effect we measure)
    th19 = np.linspace(0, 180, 19)
    check('A0 19-node grid is native (no interpolation error)',
          bool(np.max(np.abs(th19 - np.round(th19))) == 0),
          'all 19 nodes are integers -> only quadrature error is measured')

    # A: the 19-node grid must be worse than the fine grid for a peaked field
    worst_q = max(abs(c['g']['quad19'] - c['g']['truth']) for c in RESULTS['cells'])
    check('A1 19-node quadrature distorts g (vs fine grid)',
          worst_q > 1e-3, 'worst |dg| = %.3e' % worst_q)

    # A2: SH truncation alone must preserve g (moments <= ntrunc are exact
    # under a band-limit).  The residual ~1e-5 is the numerical floor of the
    # GL projection (linear interpolation of the 1 deg field onto Gauss
    # nodes), not a truncation error -- it is 3 orders below the 19-node
    # quadrature effect measured in A1.  This is the fact that makes the
    # representation question a *consumer-side* question.
    worst_t = max(abs(c['g']['trunc'] - c['g']['truth']) for c in RESULTS['cells'])
    check('A2 SH truncation preserves g to the projection floor',
          worst_t < 1e-4, 'worst |dg| = %.3e (A1 is %.1e)'
          % (worst_t, worst_q))

    # B0: the moment-driven refiner must actually reach its tolerance
    bad = []
    for c in RESULTS['cells']:
        for tol, v in c['g_driven'].items():
            rel = abs(v['g'] - c['g']['truth']) / abs(c['g']['truth'])
            if rel > float(tol) * 1.0000001:
                bad.append((c['tag'], tol, rel))
    check('B0 g-driven node growth reaches its target',
          not bad, 'worst overshoot: %s' % (bad if bad else 'none'))

    # B1: the L2-only grid must be rejected by the peak/moment criteria --
    # this is the measurement that showed the production norm's blind spot
    bad_l2 = [c['tag'] for c in RESULTS['cells']
              if c['met_l2']['dg'] > 1e-2 or c['met_l2']['err_peak'] > 5 * EPS_SPH]
    check('B1 full-eps-sized tabulation fails the peak/moment criteria',
          bool(bad_l2), 'misses at: %s' % (', '.join(bad_l2) if bad_l2 else 'none'))

    # B2: the mixed refiner must meet all three tolerances
    worst_f = max(c['met_mixed']['err_full'] for c in RESULTS['cells'])
    worst_p = max(c['met_mixed']['err_peak'] for c in RESULTS['cells'])
    worst_g = max(c['met_mixed']['dg'] for c in RESULTS['cells'])
    check('B2 mixed refiner meets err_full/err_peak/dg targets',
          worst_f <= EPS_SPH and worst_p <= EPS_SPH and worst_g <= 1e-3 + 1e-12,
          'worst err_full=%.3f err_peak=%.3f dg=%.1e'
          % (worst_f, worst_p, worst_g))

    # A3: what today's consumer sees (stored SH sampled on 19 nodes) must be
    # far worse at the peak than what is stored -> pure interface loss
    worst_c = max(c['met_consumer']['err_peak'] for c in RESULTS['cells'])
    check('A3 19-node interface is the dominant error at the peak',
          worst_c > 10 * EPS_SPH,
          'worst consumer err_peak = %.3f (production eps = %.3f)'
          % (worst_c, EPS_SPH))

    # C: the band scan must show a decreasing count ratio (tabulation cost
    # saturates while n_SH ~ lmax^2), i.e. the crossover is a large-ntrunc
    # phenomenon -- this is what a 3-cell comparison cannot resolve
    if 'bandscan' in RESULTS:
        rows = RESULTS['bandscan']['rows']
        dec = all(rows[i + 1]['ratio'] < rows[i]['ratio'] for i in range(len(rows) - 1))
        check('C1 tab/SH count ratio decreases with band limit', dec,
              'ratios ' + ' > '.join('%.1f' % r['ratio'] for r in rows))

    # B: report the crossover
    print('\nsize ratio L2-tab/SH: ' + ', '.join(
        '%s %.2f' % (k, c['size']['ratio']) for k, c in
        ((c['tag'], c) for c in RESULTS['cells'])))
    print('size ratio mixed-tab/SH: ' + ', '.join(
        '%s %.2f' % (c['tag'], c['size']['ratio_mixed'])
        for c in RESULTS['cells']))

    with open(RESULTS_JSON, 'w') as fh:
        json.dump(RESULTS, fh, indent=1)

    lines = ['Phase 9C-0b — angular representation with a free format/grid',
             '',
             'A) asymmetry parameter g  (truth = full 1 deg field, trapz)',
             '%-24s %9s %9s %9s %9s %9s' % ('cell', 'truth', 'quad19',
                                            'trunc', 'trunc+19', 'tab_L2*')]
    for c in RESULTS['cells']:
        g = c['g']
        lines.append('%-24s %9.5f %9.5f %9.5f %9.5f %9.5f%s'
                     % (c['tag'], g['truth'], g['quad19'], g['trunc'],
                        g['trunc19'], g['tab'],
                        '' if c['model_valid'] else '  [9A-invalid]'))
    lines += ['', 'A2) what the consumer sees today (stored SH sampled on the 19 '
              'za_inc nodes, interpolated back):',
              '%-24s %9s %9s %12s' % ('cell', 'err_full', 'err_peak',
                                      'g(19-node trapz)')]
    for c in RESULTS['cells']:
        m = c['met_consumer']
        lines.append('%-24s %9.4f %9.4f %+11.2f%%'
                     % (c['tag'], m['err_full'], m['err_peak'],
                        100 * (c['g']['trunc19'] - c['g']['truth']) / c['g']['truth']))
    lines += ['  (*) tab_L2 = g of the L2-sized tabulation -> NOT equal accuracy;',
              '      see B1, it is off by 1-13% and is listed only to show that.',
              '',
              'B) stored numbers per element',
              'criteria: err_full <= %.3f (production), err_peak <= %.3f '
              '(forward band th<=%.0f deg), |dg|/g <= 1e-3'
              % (EPS_SPH, EPS_SPH, PEAK_BAND),
              'SH@ntrunc metrics (what "full-eps" actually buys):',
              '%-24s %6s %8s %9s %9s %9s'
              % ('cell', 'ntrunc', 'n_SH', 'err_full', 'err_peak', '|dg|/g')]
    for c in RESULTS['cells']:
        m = c['met_sh']
        lines.append('%-24s %6d %8d %9.4f %9.4f %9.1e'
                     % (c['tag'], c['ntrunc'], c['size']['n_sh'],
                        m['err_full'], m['err_peak'], m['dg']))
    lines += ['',
              'bytes ratio = 4*N_tab / (8*n_SH)  (float32 table vs complex64 SH)',
              'tabulation node counts per element:',
              '%-24s %8s %8s %8s %8s %8s %7s %7s %7s %7s'
              % ('cell', 'n_thL2', 'n_th_g2', 'n_th_g3', 'n_th_mix',
                 'n_ph_mix', 'r_L2', 'r_g3', 'r_mix', 'b_mix')]
    for c in RESULTS['cells']:
        z = c['size']
        lines.append('%-24s %8d %8d %8d %8d %8d %7.2f %7.2f %7.2f %7.2f'
                     % (c['tag'], z['n_theta'], z['n_theta_g_1e2'],
                        z['n_theta_g_1e3'], z['n_theta_mixed'],
                        z['n_phi_mixed'], z['ratio'], z['ratio_g_1e3'],
                        z['ratio_mixed'], z['bytes_mixed']))
    lines += ['',
              'mixed metrics at n_th_mix x n_ph_mix (all three criteria met):',
              '%-24s %9s %9s %9s' % ('cell', 'err_full', 'err_peak', '|dg|/g')]
    for c in RESULTS['cells']:
        m = c['met_mixed']
        lines.append('%-24s %9.4f %9.4f %9.1e'
                     % (c['tag'], m['err_full'], m['err_peak'], m['dg']))
    lines += ['',
              'g(19-node trapz) is what rttov.assp2g forms today from za_grid;',
              'its error vs the 1 deg field is the pure quadrature loss.',
              'n_thL2 = L2-only tabulation; it PASSES err_full but fails',
              '         err_peak / g -> the production norm has a blind spot',
              '         at the forward lobe (w=sin(theta) -> 0).',
              'n_th_mix / n_ph_mix = honest equal-accuracy 2-D tabulation.',
              'ratio < 1 -> that representation is smaller than SH at ntrunc.']

    if 'bandscan' in RESULTS:
        bs = RESULTS['bandscan']
        lines += ['',
                  'C) band-limit scan on %s (ntrunc_full=%d): the node count'
                  % (bs['tag'], bs['ntrunc_full']),
                  '   saturates while n_SH grows as lmax^2 -> the ratio falls.',
                  '%-8s %8s %8s %8s %8s %8s'
                  % ('lmax', 'n_SH', 'n_th', 'n_phi', 'count', 'bytes')]
        for r in bs['rows']:
            lines.append('%-8d %8d %8d %8d %8.2f %8.2f'
                         % (r['lmax'], r['n_sh'], r['n_theta'], r['n_phi'],
                            r['ratio'], r['bytes_ratio']))
    with open(TABLE_TXT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    with open(RESULTS_JSON, 'w') as fh:
        json.dump(RESULTS, fh, indent=1)
    print('\nwrote %s\nwrote %s' % (RESULTS_JSON, TABLE_TXT))

    if args.figure:
        make_figure()
    return RESULTS


def make_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(11, 6.9))
    ax0, ax1 = axs[0]
    ax2, ax3 = axs[1]
    for c in RESULTS['cells']:
        stem = [k for k, v in CELLMAP.items() if v == c['tag']][0]
        d = np.load(os.path.join(HERE, 'phase9_grids_%s.npz' % stem),
                    allow_pickle=True)
        thetas = np.asarray(d['thetas'], float)
        M11 = np.asarray(d['M11_full'], float).mean(axis=1)
        ntr = c['ntrunc']
        f_tr, _ = legendre_truncate(M11, thetas, ntr)
        sel = thetas <= 40
        ax0.semilogy(thetas[sel], M11[sel], '-', lw=1.4,
                     label='%s (ADDA)' % c['tag'])
        ax0.semilogy(thetas[sel], f_tr[sel], '--', lw=1.0,
                     label='%s SH l<=%d' % (c['tag'], ntr))
        # SH sampled on the 19 nodes the ARTS reader uses today
        th19 = np.linspace(0, 180, 19)
        ax0.semilogy(th19[th19 <= 40],
                     np.interp(th19, thetas, f_tr)[th19 <= 40], '.',
                     ms=3.5, label='%s @19 nodes' % c['tag'])
        h = c['mixed_hist']
        nn = np.array([a * b for a, b, _ in h], dtype=float)
        ax1.loglog(nn, [m['err_full'] for _, _, m in h], '-', lw=1.1,
                   label='%s err_full' % c['tag'])
        ax1.loglog(nn, [m['err_peak'] for _, _, m in h], '--', lw=1.0,
                   label='%s err_peak' % c['tag'])
        ax2.loglog(nn, [m['dg'] for _, _, m in h], '-', lw=1.1,
                   label=c['tag'])
        ax2.axvline(c['size']['n_sh'], color='gray', ls=':', lw=1.0)
    for ax in (ax1, ax2):
        ax.axhline(EPS_SPH, color='k', ls=':', lw=0.8)
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=6)
    ax2.axhline(1e-3, color='k', ls=':', lw=0.8)
    ax0.set_xlabel('scattering angle [deg]')
    ax0.set_ylabel('phi-averaged M11 [arb.]')
    ax0.set_title('forward peak: field, SH, and the 19 nodes')
    ax0.legend(fontsize=5.5)
    ax0.grid(alpha=0.3)
    ax1.set_xlabel('# tabulated samples (theta x phi)')
    ax1.set_ylabel('error')
    ax1.set_title('equal-accuracy tabulation vs SH')
    ax2.set_xlabel('# tabulated samples')
    ax2.set_ylabel('|dg| / g')
    ax2.set_title('moment error (dotted: 1e-3, gray: n_SH)')

    # panel 4: band-limit scan
    if 'bandscan' in RESULTS:
        rows = RESULTS['bandscan']['rows']
        L = [r['lmax'] for r in rows]
        ax3.semilogy(L, [r['ratio'] for r in rows], '-o', ms=4, lw=1.4,
                     label='tab/SH (count)')
        ax3.semilogy(L, [r['bytes_ratio'] for r in rows], '--s', ms=4, lw=1.4,
                     label='tab/SH (bytes)')
        for c in RESULTS['cells']:
            ax3.axhline(c['size']['bytes_mixed'], color='gray', ls=':',
                        lw=0.8)
        ax3.axhline(1.0, color='k', ls='-', lw=0.8)
        ax3.set_xlabel('band limit lmax of the field')
        ax3.set_ylabel('tabulation cost / SH cost')
        ax3.set_title('band-limit scan (x=5 edge dump)')
        ax3.grid(alpha=0.3, which='both')
        ax3.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURE_PNG, dpi=140)
    print('wrote %s' % FIGURE_PNG)


if __name__ == '__main__':
    main()