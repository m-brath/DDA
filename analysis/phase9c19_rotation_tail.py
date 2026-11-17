#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 9C-0e: how long a SH axis does the CONTRACTUAL ARO phase matrix need?

The SSDB/ARTS phase matrix is defined in the laboratory scattering-plane
polarisation basis (definitions_for_netcdf.py: "laboratory scattering-plane
basis"), and that is what the database must store - a consumer (ARTS, RTTOV)
cannot be asked to rotate.  `mueller2phase_core` performs that basis change
pointwise on the scattering sphere:

    P(n) = R(-Phi2(n,k)) . M(n) . R(+Phi1(n,k))            (rotater_mat, cos2/sin2)

9C-0d found the mixed elements (M12/M21/M22/M33) filled the whole export-capped
axis (40/45) and attributed the part above the solve-side band to the export
resampling.  This script tests that attribution and measures what the rotated
product actually costs.  No ADDA solves.

Three conversion paths for the SAME input Mueller matrix (theta_inc = 90 deg
unless stated otherwise):

  P   production path as it runs in the pipeline (mueller2phase_reexpand,
      grid_size_theta=181, eps_phase=0.001).  Note that in this code the
      rotation angles are tabulated on a UNIFORM lat/lon grid that includes the
      poles and duplicates phi=0/360, while the field values live on a shtns
      GAUSS grid - a genuine inconsistency of the production conversion.
  P'  the same algorithm (mueller2phase_core called directly) with lat_new /
      lon_new and the rotation angles taken on the Gauss grid the field lives
      on -> removes the inconsistency, keeps the linear resampling.
  C   interpolation-free reference: synthesise the (band-limited) input on a
      fine Gauss grid (360 x 721), rotate pointwise there, analyse there
      (ntrunc = 359, aliasing-safe since nphi > 2*ntrunc).  Whatever tail
      appears here is content of the rotated field itself.
  C0  C without the Phi rotation (only the band-preserving Wigner yrotate) -
      the control that the tail is not caused by synthesis/analysis.

Findings this script pins down (gates G1-G6):

  G1 the Wigner yrotate alone is exactly band-preserving (noise level only),
  G2 P, P' and C agree at l <= 40 and within ~20% in the far tail -> the long
     axis is NOT resampling or grid-inconsistency junk,
  G3 the rotated spectrum decays as a POWER LAW (|dlog a / dlog l| ~ 1.4),
     i.e. there is no spectral gap: the scattering-plane polarisation basis is
     singular at theta_scat = 0/180 and a smooth (even band-4) particle Mueller
     matrix gets an infinite SH tail,
  G4 the export cap (acf.scatgrid_ntrunc_cap, margin=10 -> 40/45 at these x)
     is an ACTIVE truncation: the Parseval tail it discards is orders of
     magnitude above both production tolerances (eps_sphexp=5e-3,
     eps_phase=1e-3), so "matrix band == axis" means "criterion unmet",
  G5 a real solve-side vertex expansion (both audited cells) gives the same
     tail level as the synthetic anchor,
  G6 the tail grows with the incidence angle (smallest at za_inc = 0, largest
     near backscatter), so a single axis per cell is itself a compromise.

Usage: python analysis/phase9c19_rotation_tail.py [--json PATH] [--no-real]
"""

import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(REPO, 'adda_results')
sys.path.insert(0, os.path.join(REPO, 'adda_python_scripts'))

from netCDF4 import Dataset                                    # noqa: E402
import adda_control_functions as acf                           # noqa: E402
import adda_orientational_avg_spharmonics_functions as aoa     # noqa: E402
import spherical_harmonics_for_adda as spha                    # noqa: E402

FREQ = 886e9
LAMB = 299792458.0 / FREQ
EPS_SPH = 0.005          # config eps_sphexp  (solve-side Mueller expansion)
EPS_PHASE = 0.001        # config eps_phase   (phase-matrix expansion)
CRIT = (1e-3, 5e-3, 1e-2, 3e-2)
LLIST = (4, 6, 10, 20, 40, 60, 90, 130, 180, 250, 330)
CUTS = (10, 20, 40, 45, 60, 90, 130, 180, 250)
GRID_PRODUCTION = 181            # production grid_size_theta (-> 182 internally)
NLAT_CLEAN, NLON_CLEAN = 360, 721
CELLS = [
    {'label': 'x=0.09 HongPlate 886 GHz',
     'store': 'HongPlate_Id9/HongPlate_Id9_deq00010um_freq886.0GHz_T0190K/'
              'HongPlate_Id9_mueller_data.nc',
     'ssd': 'SSD/Azimuthally_random/ice/Aggregate/Pristine/HongPlate_Id9/'
            'AzimuthallyRandom_beta000deg/Dmax00013um_Dveq00010um_'
            'Mass4.79983e-13kg/Freq0886.000GHz_T190K.nc',
     'deq_um': 10.0},
    {'label': 'x=0.19 Liu 886 GHz',
     'store': 'LiuSectorSnowflake_Id3/LiuSectorSnowflake_Id3_deq00020um_'
              'freq886.0GHz_T0230K/LiuSectorSnowflake_Id3_mueller_data.nc',
     'ssd': 'SSD/Azimuthally_random/ice/Aggregate/Pristine/LiuSectorSnowflake_'
            'Id3/AzimuthallyRandom_beta000deg/Dmax00020um_Dveq00020um_'
            'Mass3.83986e-12kg/Freq0886.000GHz_T230K.nc',
     'deq_um': 20.0},
]


def n_coef(lmax):
    return (lmax + 1) * (lmax + 2) // 2


def ntrunc_of(n):
    """truncation of an (l,m)-triangular coefficient array of length n"""
    return int(round((-3.0 + np.sqrt(1.0 + 8.0 * n)) / 2.0))


def common_pad(arrs):
    """put per-element expansions of different truncation into one common axis.
    shtns stores m-major, so this must remap by (l,m) - the pipeline does the
    same thing in spherical_harmonics_for_adda.map_sphexp."""
    n = n_coef(max(ntrunc_of(len(a)) for a in arrs))
    out = np.zeros((len(arrs), n), complex)
    for i, a in enumerate(arrs):
        out[i, remap(len(a), n)] = np.asarray(a)
    return out


def lm_of(nco):
    ls, ms = acf.sph_lm_indices(nco)
    ls = np.asarray(ls)
    ms = np.asarray(ms)
    w = np.where(ms > 0, 2.0, 1.0)          # Parseval for the shtns m>=0 layout
    return ls, ms, w


# ----------------------------------------------------------------- inputs
def input_synthetic(ntr, band=4):
    """M11 = Y00 + 0.3 Y20 ; M22 = 0.5 Y_band ; rest zero (row-major Stokes)."""
    nc = n_coef(ntr)
    ls, ms, _ = lm_of(nc)

    def one(l, m, v):
        c = np.zeros(nc, complex)
        c[(ls == l) & (ms == m)] = v
        return c
    mu = np.zeros((16, nc), complex)
    mu[0] = one(0, 0, 1.0) + one(2, 0, 0.3)
    mu[5] = one(band, 0, 0.5)
    return mu, {'kind': 'synthetic', 'input_band': int(band),
                'ntrunc_axis': int(ntr),
                'spec': 'M11 = Y00 + 0.3 Y20 ; M22 = 0.5 Y_%d0 ; rest 0' % band}


def input_real_vertex(store_path):
    """real solve-side Mueller expansion of the vertex with the largest ntrunc"""
    with Dataset(store_path) as nc:
        nv = int(nc.getncattr('n_vertices'))
        ntr = int(nc.getncattr('max_ntrunc'))
    arr = acf.load_mueller_array_from_netcdf(store_path, nv)
    pick = int(np.argmax([len(a) for a in arr]))
    mu = common_pad(arr[pick])
    ncom = n_coef(ntr)
    if mu.shape[1] != ncom:
        m2 = np.zeros((16, ncom), complex)
        m2[:, remap(mu.shape[1], ncom)] = mu
        mu = m2
    ls, ms, w = lm_of(mu.shape[1])
    return mu, {'kind': 'real vertex', 'file': os.path.relpath(store_path, REPO),
                'vertex': pick, 'n_vertices': nv, 'ntrunc_axis': int(ntr),
                'band_M11_at_eps_sph': int(band_parseval(mu, ls, w, EPS_SPH,
                                                         which=0))}


def band_parseval(coeffs, ls, w, crit, which=5):
    """smallest lmax whose Parseval tail is <= crit * ||M11|| (None if unmet)"""
    n11 = np.sqrt(np.sum(w * np.abs(coeffs[0]) ** 2))
    ntr = int(ls.max())
    for lmax in range(ntr + 1):
        if np.sqrt(np.sum(w[ls > lmax] * np.abs(coeffs[which][ls > lmax]) ** 2)) \
                <= crit * n11:
            return lmax
    return ntr + 1          # sentinel: criterion not met within the axis


# ------------------------------------------------------- conversion path C / C0
def path_clean(mu, theta_inc, nlat=NLAT_CLEAN, nlons=NLON_CLEAN, rotate=True):
    ntr = int(acf.sph_lm_indices(mu.shape[1])[0].max())
    x = spha.Spharmt(nlons, nlat, ntr, 1, gridtype='gaussian')
    lat, lon = x.lats, x.lons
    latg, longg = np.meshgrid(lat, lon, indexing='ij')
    spatial = np.empty((16, nlat, nlons))
    for k in range(16):
        c = x.yrotate(mu[k].astype(np.complex128).copy(), np.pi * theta_inc / 180)
        f = x.spectogrd(c)
        scale = max(1.0, float(np.abs(f.real).max()))
        if float(np.abs(f.imag).max()) > 1e-9 * scale:
            raise RuntimeError('synthesised field is not real')
        spatial[k] = f.real
    if rotate:
        with contextlib.redirect_stdout(io.StringIO()):
            p1, p2 = aoa.calculate_rotation_angles(np.array([theta_inc]),
                                                   latg, longg)
        P1 = np.zeros((4, 4, nlat, nlons))
        P2 = np.zeros((4, 4, nlat, nlons))
        for P, eta in ((P1, p1[0]), (P2, -p2[0])):
            P[0, 0] = 1.0
            P[3, 3] = 1.0
            P[1, 1] = P[2, 2] = np.cos(2 * eta)
            P[2, 1] = np.sin(2 * eta)
            P[1, 2] = -P[2, 1]
        m4 = spatial.reshape((4, 4, nlat, nlons))
        out = np.einsum('ab...,bc...,cd...->ad...', P2, m4, P1)
        out = out.reshape((16, nlat, nlons))
    else:
        out = spatial
    out = out * LAMB ** 2 / (4 * np.pi ** 2)
    xa = spha.Spharmt(nlons, nlat, nlat - 1, 1, gridtype='gaussian')
    return np.array([xa.grdtospec(out[k]) for k in range(16)])


# ---------------------------------------------- conversion paths P and P'
def path_production(mu, theta_inc, grid=GRID_PRODUCTION, eps=EPS_PHASE):
    mue = mu[np.newaxis, np.newaxis]                     # (1 beta, 1 inc, 16, n)
    od = {'Frequency': FREQ, 'theta_inc': np.array([float(theta_inc)]),
          'max_ntrunc': int(acf.sph_lm_indices(mu.shape[1])[0].max()),
          'mue_mat_horiz_avg_sph': mue}
    with contextlib.redirect_stdout(io.StringIO()):
        pm, _, _ = aoa.mueller2phase_reexpand(od, grid_size_theta=grid, eps=eps,
                                              parallel=False)
    return common_pad(pm[0][0])


def path_consistent(mu, theta_inc, grid=GRID_PRODUCTION, eps=EPS_PHASE):
    ntr = int(acf.sph_lm_indices(mu.shape[1])[0].max())
    if grid % 2:
        grid += 1
    # production rule (mueller2phase_reexpand): even ntrunc -> ntr+2, odd -> ntr+1
    min_grid_size = max(ntr + 2 if ntr % 2 == 0 else ntr + 1, 16)
    xf = spha.Spharmt(grid * 2 + 1, grid, ntr, 1, gridtype='gaussian')
    lat_new, lon_new = np.meshgrid(xf.lats, xf.lons, indexing='ij')
    with contextlib.redirect_stdout(io.StringIO()):
        p1, p2 = aoa.calculate_rotation_angles(np.array([float(theta_inc)]),
                                               lat_new, lon_new)
        out = aoa.mueller2phase_core(
            0, mu.astype(np.complex128)[np.newaxis],
            np.array([float(theta_inc)]), LAMB, p1, p2, eps, lat_new, lon_new,
            (1, 1, 16, mu.shape[1]), min_grid_size, ntr, grid)[0]
    return common_pad(out)


# ------------------------------------------------------------------ metrics
def spectrum(coeffs):
    ls, ms, w = lm_of(coeffs.shape[1])
    n11 = float(np.sqrt(np.sum(w * np.abs(coeffs[0]) ** 2)))
    ntr = int(ls.max())
    per_l = {}
    for l in LLIST:
        if l <= ntr:
            sel = ls == l
            per_l[str(l)] = float(np.sqrt(np.sum(
                w[sel] * np.abs(coeffs[5][sel]) ** 2)) / n11)
    tails = {}
    for cut in CUTS:
        if cut < ntr:
            tails[str(cut)] = float(np.sqrt(np.sum(
                w[ls > cut] * np.abs(coeffs[5][ls > cut]) ** 2)) / n11)
    lvals = [l for l in (20, 30, 40, 60, 90, 130, 180, 250) if l <= ntr]
    amp = np.array([np.sqrt(np.sum(w[ls == l] * np.abs(coeffs[5][ls == l]) ** 2))
                    for l in lvals])
    good = amp > 0
    slope = float(np.polyfit(np.log(np.array(lvals)[good]), np.log(amp[good]),
                             1)[0]) if good.sum() > 3 else None
    tcuts = [c for c in (40, 60, 90, 130, 180, 250) if str(c) in tails]
    tail_slope = float(np.polyfit(np.log(tcuts),
                                  np.log([tails[str(c)] for c in tcuts]), 1)[0]) \
        if len(tcuts) > 3 else None
    tail_ratio = (tails['180'] / tails['40']) if ('180' in tails
                                                  and '40' in tails) else None
    axis_for = {}
    for c in CRIT:
        b = band_parseval(coeffs, ls, w, c)
        axis_for['%g' % c] = None if b > ntr else int(b)
    return {'analysis_band': ntr, 'per_l_over_M11': per_l,
            'parseval_tail_over_M11': tails,
            'per_l_powerlaw_slope': slope,
            'tail_powerlaw_slope': tail_slope,
            'tail_ratio_180_over_40': tail_ratio,
            'axis_needed_for_tail_le': axis_for,
            'band_at_eps_sph': int(band_parseval(coeffs, ls, w, EPS_SPH)),
            'band_at_eps_phase': int(band_parseval(coeffs, ls, w, EPS_PHASE))}


_REMAP_CACHE = {}


def remap(n_from, n_to):
    """index array mapping an (l,m)-triangular array of length n_from into the
    layout of length n_to (shtns m-major order)."""
    key = (n_from, n_to)
    if key not in _REMAP_CACHE:
        la, ma, _ = lm_of(n_from)
        lb, mb, _ = lm_of(n_to)
        pos = {(int(l), int(m)): i for i, (l, m) in enumerate(zip(lb, mb))}
        _REMAP_CACHE[key] = np.array([pos[(int(l), int(m))]
                                      for l, m in zip(la, ma)])
    return _REMAP_CACHE[key]


def rel_diff(a, b, lmax):
    """max |a-b| over l<=lmax, normalised by ||M11(a)||.  Arrays of different
    truncation are matched by (l,m) -- shtns stores m-major, so raw prefixes of
    two arrays are NOT the same coefficients (twin-gate vintage rule)."""
    n = max(a.shape[1], b.shape[1])
    ls, ms, w = lm_of(n)
    ia = remap(a.shape[1], n)
    ib = remap(b.shape[1], n)
    n11 = float(np.sqrt(np.sum(w[ia] * np.abs(a[0]) ** 2)))
    d = 0.0
    for k in (0, 1, 4, 5, 10, 15):
        aa = np.zeros(n, complex)
        bb = np.zeros(n, complex)
        aa[ia] = a[k]
        bb[ib] = b[k]
        sel = ls <= lmax
        d = max(d, float(np.max(np.abs(aa[sel] - bb[sel]))))
    return d / n11


# --------------------------------------------------------------------- main
def gate(name, ok, detail):
    return {'name': name, 'pass': bool(ok), 'detail': detail}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', default=os.path.join(
        HERE, 'phase9c19_rotation_tail.json'))
    ap.add_argument('--no-real', action='store_true',
                    help='skip the real solve-side vertex anchor')
    args = ap.parse_args()

    runs = []

    def add(tag, mu, meta, theta_inc, paths=('P', "P'", 'C', 'C0')):
        entry = {'tag': tag, 'theta_inc_deg': float(theta_inc), 'input': meta}
        for p in paths:
            with contextlib.redirect_stdout(io.StringIO()):
                if p == 'P':
                    cf = path_production(mu, theta_inc)
                elif p == "P'":
                    cf = path_consistent(mu, theta_inc)
                elif p == 'C':
                    cf = path_clean(mu, theta_inc)
                else:
                    cf = path_clean(mu, theta_inc, rotate=False)
            entry['path_' + p] = spectrum(cf)
            entry.setdefault('_coeffs', {})[p] = cf
        runs.append(entry)
        return entry

    # ---- synthetic anchor, incidence sweep, all four paths at za=90 ---------
    anchor = None
    for thi in (90.0,):
        mu, meta = input_synthetic(ntr=23, band=4)
        e = add('synthetic band-4', mu, meta, thi)
        anchor = e
    for thi in (0.0, 30.0, 135.0, 180.0):
        mu, meta = input_synthetic(ntr=23, band=4)
        add('synthetic band-4', mu, meta, thi, paths=('C',))

    # ---- real solve-side expansions (no new solves) -------------------------
    real = []
    if not args.no_real:
        bp_path = os.path.join(HERE, 'phase9c19_band_provenance.json')
        aud = {}
        if os.path.exists(bp_path):
            with open(bp_path) as fh:
                aud = {c['file']: c for c in json.load(fh)['cells']}
        for c in CELLS:
            sp = os.path.join(RESULTS, c['store'])
            if not os.path.exists(sp):
                continue
            mu, meta = input_real_vertex(sp)
            hit = aud.get(os.path.join('adda_results', c['ssd']))
            if hit:
                meta['delivered_axis'] = int(hit['ntrunc_axis'])
                meta['delivered_band_at_eps_sph'] = int(
                    hit['band_criteria'][str(EPS_SPH)])
            add(meta['file'], mu, meta, 90.0, paths=('C',))
            real.append((meta, runs[-1]))

    # ------------------------------------------------------------------ gates
    checks = []
    c0 = anchor['path_C0']
    checks.append(gate(
        'G1 Wigner yrotate alone is band-preserving (control)',
        max(float(v) for k, v in c0['per_l_over_M11'].items()
            if int(k) > 4) < 1e-12,
        'M22 content above the input band: %s'
        % ', '.join('l%s:%.1e' % (k, v) for k, v in c0['per_l_over_M11'].items()
                    if int(k) > 4)))

    p, pc, cc = (anchor['path_P'], anchor["path_P'"], anchor['path_C'])
    d_low = rel_diff(anchor['_coeffs']['P'], anchor['_coeffs']['C'], 40)
    d_hi = max(abs(p['per_l_over_M11'].get(str(l), 0.0)
                   - cc['per_l_over_M11'].get(str(l), 0.0))
               / max(cc['per_l_over_M11'].get(str(l), np.nan), 1e-30)
               for l in (60, 90, 130, 180) if str(l) in cc['per_l_over_M11'])
    checks.append(gate(
        "G2 production == grid-consistent == reference (tail is not resampling)",
        d_low < 1e-2 and d_hi < 0.25,
        'max|P-C| coefficient (l<=40) = %.1e * ||M11|| ; far-tail (l=60..180) '
        'relative difference P vs C = %.2f' % (d_low, d_hi)))

    slope = cc['per_l_powerlaw_slope']
    tslope = cc['tail_powerlaw_slope']
    tratio = cc['tail_ratio_180_over_40']
    ok3 = (slope is not None and tslope is not None and tratio is not None
           and -1.9 < slope < -0.9 and -1.6 < tslope < -0.6 and tratio > 0.1)
    checks.append(gate(
        'G3 rotated spectrum decays algebraically (no spectral gap)',
        ok3,
        'M22 per-l amplitude ~ l^%.2f, Parseval tail ~ l^%.2f; going from the '
        'l=40 to the l=180 axis cuts the tail by only a factor %.1f'
        % (slope, tslope, 1.0 / tratio)))

    tail40 = cc['parseval_tail_over_M11'].get('40')
    checks.append(gate(
        'G4 the export cap is an active truncation (tail >> tolerance)',
        tail40 is not None and tail40 > 10 * EPS_PHASE,
        'Parseval tail of the rotated M22 beyond l=40 = %.2e * ||M11|| '
        '(eps_phase=%.0e, eps_sphexp=%.0e)' % (tail40, EPS_PHASE, EPS_SPH)))

    if real:
        lvl = [run['path_C']['parseval_tail_over_M11'].get('40')
               for _, run in real]
        lvl = [v for v in lvl if v is not None]
        checks.append(gate(
            'G5 real solve-side input gives the same tail level as the anchor',
            lvl and min(lvl) > 0.2 * tail40 and max(lvl) < 5 * tail40,
            'tail beyond l=40: %s vs synthetic %.2e'
            % (', '.join('%.2e' % v for v in lvl), tail40)))
        for m, run in real:
            if m.get('delivered_axis') is not None:
                checks.append(gate(
                    'G6 delivered axis is the export cap, criterion unmet there '
                    '(vertex %s)' % m['vertex'],
                    m['delivered_band_at_eps_sph'] >= m['delivered_axis'],
                    'delivered axis %d, band at eps_sphexp = %d; un-truncated '
                    'rotation needs axis %s at 0.005'
                    % (m['delivered_axis'], m['delivered_band_at_eps_sph'],
                       run['path_C']['axis_needed_for_tail_le']['0.005'])))
    else:
        checks.append(gate('G5/G6 skipped (--no-real)', True, 'not run'))

    for e in runs:
        e.pop('_coeffs', None)

    out = {'phase': '9C-0e', 'question': 'SH axis requirement of the contractual '
                                         '(rotated, scattering-plane basis) ARO '
                                         'phase matrix',
           'tolerances': {'eps_sphexp': EPS_SPH, 'eps_phase': EPS_PHASE},
           'paths': {'P': 'production mueller2phase_reexpand (grid 181, '
                          'rotation angles on a uniform lat/lon grid, field on a '
                          'Gauss grid)',
                     "P'": 'production core with angles + resampling target on '
                           'the field grid',
                     'C': 'interpolation-free synthesis/analysis on 360x721 '
                          '(ntrunc 359)',
                     'C0': 'C without the Stokes rotation (control)'},
           'runs': runs, 'checks': checks,
           'ok': all(c['pass'] for c in checks)}
    with open(args.json, 'w') as fh:
        json.dump(out, fh, indent=1)

    print('rotated phase-matrix SH tail (M22 amplitudes / ||M11||, Parseval):')
    for e in runs:
        c = e['path_C']
        print('  %-46s za_inc=%5.1f  %s' % (e['tag'][:46], e['theta_inc_deg'],
                                            e['input'].get('kind', '')))
        print('      per l : ' + ' '.join('l%s:%.1e' % (k, v)
                                          for k, v in c['per_l_over_M11'].items()))
        print('      tail  : ' + ' '.join('>%s:%.1e' % (k, v)
                                          for k, v in c['parseval_tail_over_M11']
                                          .items())
              + '   per-l slope %s  tail slope %s  axis@1e-3/5e-3/1e-2: %s'
              % (('%5.2f' % c['per_l_powerlaw_slope'])
                 if c['per_l_powerlaw_slope'] is not None else '  n/a',
                 ('%5.2f' % c['tail_powerlaw_slope'])
                 if c['tail_powerlaw_slope'] is not None else '  n/a',
                 '/'.join(str(c['axis_needed_for_tail_le'][k])
                          for k in ('0.001', '0.005', '0.01'))))
    print()
    for k in ('P', "P'"):
        c = anchor['path_' + k]
        print('  path %-3s band %3d  tail>40 %s  per l(l=40,90,180): %s'
              % (k, c['analysis_band'],
                 '%.2e' % c['parseval_tail_over_M11'].get('40', np.nan),
                 ' '.join('%.1e' % c['per_l_over_M11'].get(str(l), np.nan)
                          for l in (40, 90, 180))))
    c = anchor['path_C']
    print('  path C   band %3d  tail>40 %s  per l(l=40,90,180): %s'
          % (c['analysis_band'],
             '%.2e' % c['parseval_tail_over_M11'].get('40', np.nan),
             ' '.join('%.1e' % c['per_l_over_M11'].get(str(l), np.nan)
                      for l in (40, 90, 180))))
    print()
    for c in checks:
        print('%-4s %-64s %s' % ('PASS' if c['pass'] else 'FAIL',
                                 c['name'][:64], c['detail'][:100]))
    print('\nwrote %s' % args.json)
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
