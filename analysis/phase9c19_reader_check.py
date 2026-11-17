#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 9C-0b errata — what the consumer's 19-point *tabulation* actually costs.

Background (report section 9.7, manual section 1.9.9).  The first 9C-0b write-up
read `grid_size_theta = nza = 19` as an angular-resolution limit of the product
and concluded "the reader throws the forward peak away".  It does not:

  * `phaMat_data_real(phaMatElem, aa_inc, za_inc, sph_coeffs_scat)` carries the
    *scattering-angle* dependence in the SH coefficient axis.  19 is `za_inc`,
    the INCIDENCE grid.
  * `assp.py` sets `za_sca := za_inc` only because of the ARTS convention
    `za_inc == za_sca`; `sph.create_regular_representation` synthesises on
    >= 2*ntrunc+2 polar points and then interpolates DOWN to 19.
  * theta = 0 is a node of that 19-point grid and interpolation never moves a
    node, so p(0) is reproduced exactly.  What degrades is the lobe SHAPE
    between the 10-degree nodes, and only for narrow (high-x) lobes.

This script measures that on the two delivered 886 GHz products (end-to-end:
coefficients read from the SSDB NetCDF, then pushed through the consumer's own
`create_regular_representation`) and applies the same metric to the Phase-9A
single-orientation dumps for the high-x upper bound.  The stored coefficient axis
is capped per cell at the Phase-8 export rule 10*(x+4x^(1/3)+2) (861 slots =
l_max 40, 1081 = l_max 45), but the **M11** coefficients above l = 2-3 are below
1e-3 of the l = 0 term: the effective band of **M11** is tiny and the peak
structure is stored in full many times over (gate G5).  This is M11 ONLY: the
mixed elements M12/M21/M22/M33 genuinely fill the axis -- see
`phase9c19_band_provenance.py` / report 9.9, gate G5 must never be quoted as
"the product needs only band 2-3".

Metric: both fields are normalised by the NATIVE integral, so `err_*` is a pure
shape error and the table's own trapezoidal integral is reported separately.
This is the difference to the original run, which normalised each table by its
own coarse integral (folding the trapz weight error -- up to 17 % at x=5 face --
into the shape metric).

No ADDA solves.  Usage:  python analysis/phase9c19_reader_check.py [--json PATH]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from netCDF4 import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRIPTS = os.path.join(REPO, 'adda_python_scripts')
RESULTS = os.path.join(REPO, 'adda_results')
sys.path.insert(0, SCRIPTS)

import adda_control_functions as acf                              # noqa: E402
import adda_orientational_avg_spharmonics_functions as aoa        # noqa: E402

PEAK_BAND = 40.0      # deg, same band as the original 9C-0b `err_peak`
N_NATIVE = 181        # the production scattering-angle grid
N_READER = 19         # len(za_inc) in the delivered product
EFF_REL = 1e-3        # effective-band threshold, rel. to the cell's max M11 coeff


# ----------------------------------------------------------------------------
#  metric
# ----------------------------------------------------------------------------
def shape_metrics(p_native, th_native, p_table, th_table):
    """Pure shape error of a tabulated profile against the native one.

    Both are normalised by the NATIVE integral (no per-table renormalisation).
    """
    p_tab_on_native = np.interp(th_native, th_table, p_table)
    w = np.sin(np.deg2rad(th_native))
    omega = np.deg2rad(th_native)
    i_nat = np.trapezoid(p_native * w, omega)
    i_tab = np.trapezoid(p_tab_on_native * w, omega)
    P = p_native / i_nat
    T = p_tab_on_native / i_nat
    band = th_native <= PEAK_BAND
    err_peak = np.sqrt(np.sum(w[band] * (T[band] - P[band]) ** 2)
                       / np.sum(w[band] * P[band] ** 2))
    err_full = np.sqrt(np.sum(w * (T - P) ** 2) / np.sum(w * P ** 2))
    return {'p0_ratio': float(p_tab_on_native[0] / p_native[0]),
            'err_peak': float(err_peak),
            'err_full': float(err_full),
            'table_integral_rel': float(i_tab / i_nat - 1.0)}


# ----------------------------------------------------------------------------
#  source 1: the delivered SSDB product, through the consumer's own code
# ----------------------------------------------------------------------------
def stored_cell(glob_pattern, label):
    files = sorted(glob.glob(os.path.join(RESULTS, glob_pattern),
                             recursive=True))
    if not files:
        raise SystemExit('no SSDB file for %s (pattern %s)' % (label, glob_pattern))
    path = files[0]
    with Dataset(path) as nc:
        ss = nc['SingleScatteringData']
        pm = np.asarray(ss.variables['phaMat_data_real'][:])   # (16,1,19,ncoef)
        za = np.asarray(ss.variables['za_inc'][:]).ravel()
    ls, _ = acf.sph_lm_indices(pm.shape[-1])
    ls = np.asarray(ls)
    ntrunc = int(ls.max())   # NOMINAL band from the array length: the export
    # capped the coefficient axis per cell at the Phase-8 rule
    # ntrunc_cap = export_sph_margin * (x + 4x^(1/3) + 2), margin 10
    # (=> 40 slots at x=0.093, 45 at x=0.186), far above what the cell carries.
    # Effective band of M11 ONLY (the mixed elements fill the axis, see
    # phase9c19_band_provenance.py / report 9.9): highest l carrying >= 1e-3 of
    # the cell's largest M11 coefficient (same threshold family as the
    # eps_sphexp=0.005 acceptance).
    eff = []
    for i in range(pm.shape[2]):
        a = np.abs(pm[0, 0, i, :])          # M11 at incidence i
        sel = np.nonzero(a > EFF_REL * a.max())[0]
        eff.append(int(ls[sel].max()))
    ntrunc_eff = (min(eff), max(eff))

    def reader(idx, n_theta):
        od = {'phase_matrix_sph': pm[:, 0, idx, :][None, None, :, :]}
        # the reader returns (phase_matrix_reg, theta_s, phi_s), all in degrees;
        # phase_matrix_reg is (beta, incidence, element, theta, phi)
        reg, th, _phi = aoa.create_regular_representation(
            od, ntrunc, grid_size_theta=n_theta, gridtype='regular',
            full_phi=False)
        # element 0 is M11 (phaMat_index[0,0] == 1); phi-averaged with equal
        # weights because the regular phi ring is uniform
        return np.asarray(reg)[0, 0, 0].mean(axis=1), np.asarray(th)

    rows = []
    for i in range(pm.shape[2]):
        p_nat, th_nat = reader(i, N_NATIVE)
        p_tab, th_tab = reader(i, N_READER)
        row = shape_metrics(p_nat, th_nat, p_tab, th_tab)
        row['za_inc_deg'] = float(za[i])
        rows.append(row)
    return {'label': label, 'file': os.path.relpath(path, REPO),
            'source': 'stored SSDB product (through create_regular_representation)',
            'ntrunc': ntrunc, 'ntrunc_effective_m11': ntrunc_eff,
            'n_incidence': int(pm.shape[2]), 'rows': rows}


# ----------------------------------------------------------------------------
#  source 2: the Phase-9A single-orientation dumps (high-x upper bound)
# ----------------------------------------------------------------------------
def dump_cell(npz_name, label):
    path = os.path.join(HERE, npz_name)
    d = np.load(path, allow_pickle=True)
    th = np.asarray(d['thetas'], float)
    p_nat = np.asarray(d['M11_full'], float).mean(axis=1)   # phi average
    th19 = np.linspace(0.0, 180.0, N_READER)
    p_tab = np.interp(th19, th, p_nat)
    row = shape_metrics(p_nat, th, p_tab, th19)
    row['x'] = float(d['x'])
    return {'label': label, 'file': npz_name,
            'source': 'Phase-9A single-orientation dump',
            'ntrunc': int(np.asarray(d['ntrunc_full'])), 'rows': [row]}


# ----------------------------------------------------------------------------
#  aggregation / gates
# ----------------------------------------------------------------------------
def summarise(cell):
    rs = cell['rows']
    out = {'label': cell['label'], 'source': cell['source'],
           'ntrunc': cell['ntrunc'], 'n': len(rs)}
    if 'ntrunc_effective_m11' in cell:
        out['ntrunc_effective_m11'] = list(cell['ntrunc_effective_m11'])
    for key in ('p0_ratio', 'err_peak', 'err_full', 'table_integral_rel'):
        vals = [r[key] for r in rs]
        out[key] = {'min': min(vals), 'max': max(vals)}
    return out


def gates(cells):
    s = [summarise(c) for c in cells]
    by = {x['label']: x for x in s}
    checks = []

    # G1: the peak VALUE survives the reader in every cell, at every incidence
    worst = max(abs(x['p0_ratio']['max'] - 1.0) for x in s)
    worst = max(worst, max(abs(x['p0_ratio']['min'] - 1.0) for x in s))
    checks.append({'name': 'G1 19-node table reproduces p(0) exactly',
                   'pass': bool(worst < 1e-6),
                   'detail': 'worst |p(0) ratio - 1| = %.2e' % worst})

    # G2: the delivered low-x products lose nothing worth speaking of
    low = [x for x in s if x['source'].startswith('stored')]
    worst_low = max(x['err_full']['max'] for x in low)
    checks.append({'name': 'G2 delivered (x <= 0.2) products: err_full <= 0.02',
                   'pass': bool(worst_low <= 0.02),
                   'detail': 'worst err_full = %.4f' % worst_low})

    # G3: the loss is monotone in x on the dumps (the point of the errata)
    a = by['x=2 face']['err_full']['max']
    b = by['x=5 edge']['err_full']['max']
    c = by['x=5 face']['err_full']['max']
    checks.append({'name': 'G3 loss grows with bandwidth (x=2 < x=5 edge < face)',
                   'pass': bool(a < b < c),
                   'detail': 'err_full %.4f < %.4f < %.4f' % (a, b, c)})

    # G4: p(0) is never the damaged quantity, i.e. the errata's core claim
    worst_hi = max(x['err_full']['max'] for x in s)
    checks.append({'name': 'G4 high-x damage is shape, not peak value',
                   'pass': bool(worst < 1e-6 and worst_hi > 0.1),
                   'detail': 'p(0) off by %.1e while err_full reaches %.3f'
                             % (worst, worst_hi)})

    # G5: the delivered products' M11 needs only a tiny band.  The coefficient
    # axis is NOT padding: the Stokes-rotation-mixing elements fill it (report
    # 9.9), so this gate is an M11 statement only.
    hi_eff = [max(x['ntrunc_effective_m11']) for x in low]
    checks.append({'name': 'G5 delivered products: M11 effective band <= 5 '
                           '(peak structure stored in full)',
                   'pass': bool(all(e <= 5 for e in hi_eff)),
                   'detail': 'M11 effective l_max %s (nominal axis = Phase-8 '
                             'export cap, larger; mixed elements fill it)'
                             % hi_eff})
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', default=os.path.join(HERE,
                                                   'phase9c19_reader_check.json'))
    args = ap.parse_args()

    cells = [
        stored_cell('SSD/Azimuthally_random/**/HongPlate_Id9/**/'
                    '*Freq0886*T190K*.nc', 'x=0.09 HongPlate 886 GHz'),
        stored_cell('SSD/Azimuthally_random/**/LiuSectorSnowflake_Id3/**/'
                    '*Freq0886*T230K*.nc', 'x=0.19 Liu 886 GHz'),
        dump_cell('phase9_grids_HP_x2_face.npz', 'x=2 face'),
        dump_cell('phase9_grids_HP_x5_edge.npz', 'x=5 edge'),
        dump_cell('phase9_grids_HP_x5_face.npz', 'x=5 face'),
    ]
    checks = gates(cells)
    ok = all(c['pass'] for c in checks)

    payload = {'phase': '9C-0b errata',
               'question': 'what does the consumer 19-point tabulation cost?',
               'peak_band_deg': PEAK_BAND, 'n_native': N_NATIVE,
               'n_reader': N_READER,
               'cells': cells,
               'summary': [summarise(c) for c in cells],
               'checks': checks, 'ok': ok}
    with open(args.json, 'w') as fh:
        json.dump(payload, fh, indent=1)

    print('Phase 9C-0b errata — 19-point tabulation cost')
    print('cell                              ntrunc        p(0)      err_peak        err_full        table int')
    for x in payload['summary']:
        band = str(x['ntrunc'])
        if 'ntrunc_effective_m11' in x:
            band = '%d (%d-%d M11)' % (
                (x['ntrunc'],) + tuple(x['ntrunc_effective_m11']))
        print('%-33s %-13s  %.6f  %.4f..%.4f  %.4f..%.4f  %+.2f..%+.2f %%'
              % (x['label'], band, x['p0_ratio']['min'],
                 x['err_peak']['min'], x['err_peak']['max'],
                 x['err_full']['min'], x['err_full']['max'],
                 100 * x['table_integral_rel']['min'],
                 100 * x['table_integral_rel']['max']))
    print()
    for c in checks:
        print('  [%s] %-46s %s' % ('PASS' if c['pass'] else 'FAIL',
                                   c['name'], c['detail']))
    print('\nverdict: %s' % ('PASS' if ok else 'FAIL'))
    print('wrote %s' % args.json)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
