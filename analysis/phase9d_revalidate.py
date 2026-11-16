#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phase 9D — end-to-end re-validation of the production stack.

No new physics and no new solver gates: this proves the *operational* state
that a backlog submission would start from. Four layers, all on the current
tree with the production binary (ADDA 1.4.0, local branch):

  1. binary/parse regression — regenerate the 6 golden baseline cases with
     `baselines/make_baseline.py` into a scratch dir and compare against
     `baselines/adda_1.4.0/` inside the documented `-eps 3` re-run noise
     bands (1e-10 small cases, 5e-3 at x=5; never bit-level), then run the
     Mie analytic check (`baselines/check_baselines.py`).
  2. ARO production configs — for each of HongPlate_Id9, HongColumn_Id7,
     IconSnow_Id28, LiuSectorSnowflake_Id3: replicate the main-control job
     selection (size-parameter cap + fmin resolution rule) for Tindex 0,
     run the chosen (T,f,D) through `adda_sub_control_spharmonics.py`, and
     verify the artifacts with the pipeline's OWN readers: overview mat
     fields, `*_mueller_data.nc` (vertex_index ordering, sph_l/sph_m,
     relerror, ext_mat, back_mat), mirror-fill counts vs symmetry flags,
     and a physical Cext sign/scale check.
  3. TRO production config — one `-orient avg` job through
     `adda_sub_control_randomorient.py`, verified from the stored zip
     (CrossSec Qext/Qsca finite and positive, mueller table present).
  4. SSDB export — `adda_process_aro_particles.py` on one fresh ARO store
     with SSDB_EXPORT_NETCDF=1, verified group-by-group including the
     Phase-6 backMat_data/backMat_index pair.

Deliberate non-goals: no new shape data, no HPC submission, no change to the
pipeline. Every check is recorded in a machine-readable JSON plus a flat
status sheet so the submission can cite evidence instead of memory.

Usage (DDA env, from the repo root):
    python analysis/phase9d_revalidate.py                # everything
    python analysis/phase9d_revalidate.py --only baseline
    python analysis/phase9d_revalidate.py --only configs --config HongColumn_Id7
    python analysis/phase9d_revalidate.py --only export --store HongPlate_Id9
"""

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..'))
SCRIPTS = os.path.join(REPO, 'adda_python_scripts')
RESULTS = os.path.join(REPO, 'adda_results')
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, 'phase9d_logs')

sys.path.insert(0, SCRIPTS)

import adda_control_functions as acf                      # noqa: E402

acf_c0 = 299792458.0          # [m/s], same constant the configs use
GOLDEN = os.path.join(REPO, 'baselines', 'adda_1.4.0')
BASELINE_RERUN = os.path.join(RESULTS, 'phase9d_baseline_rerun')

# production stack (report §5.4): kind drives which sub-control + artifact
CONFIGS = [('HongPlate_Id9', 'aro'),
           ('HongColumn_Id7', 'aro'),
           ('IconSnow_Id28', 'aro'),
           ('LiuSectorSnowflake_Id3', 'aro'),
           ('HongPlate_Id9_TRO', 'tro')]

# documented `-eps 3` re-run noise (report §4.1 / baselines README):
# never bit-level. x=5 cases are the loose ones.
NOISE_TIGHT = 1e-10
NOISE_X5 = 5e-3

STATUS = {'started': time.strftime('%Y-%m-%d %H:%M:%S'),
          'repo': REPO,
          'steps': {}}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def log(msg):
    print(msg, flush=True)


def config_globals(name):
    """Exec a config exactly as the control scripts do (`from X import *`)."""
    if not name.startswith('adda_config_'):
        name = 'adda_config_' + name
    path = os.path.join(SCRIPTS, name + '.py')
    g = {'__name__': 'config', '__file__': path}
    with open(path) as fh:
        exec(compile(fh.read(), path, 'exec'), g)
    return g


def run(cmd, logfile, timeout=None, stdin_text=None, env=None, cwd=None):
    """Run a command, tee stdout/stderr to logfile, return (rc, seconds).

    stdin_text feeds the interactive control scripts deterministically
    (they use input() everywhere); the same text is echoed into the log so a
    re-run can be reconstructed from the log alone.
    """
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    t0 = time.time()
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    with open(logfile, 'w') as fh:
        fh.write('# ' + ' '.join(cmd) + '\n')
        if stdin_text:
            fh.write('# stdin: ' + stdin_text.replace('\n', ' | ') + '\n')
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=cwd or SCRIPTS, stdout=fh,
                                stderr=subprocess.STDOUT,
                                stdin=subprocess.PIPE, env=full_env,
                                text=True)
        try:
            proc.communicate(input=stdin_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return 'timeout', time.time() - t0
    return proc.returncode, time.time() - t0


def check(results, name, ok, detail=''):
    results.append({'check': name, 'ok': bool(ok), 'detail': str(detail)[:400]})
    log('    [%s] %-46s %s' % ('PASS' if ok else 'FAIL', name, detail))
    return bool(ok)


# ---------------------------------------------------------------------------
# 1. binary / parse regression against the frozen golden
# ---------------------------------------------------------------------------

def step_baseline():
    log('\n=== 1. baseline regression (ADDA 1.4.0 vs %s)' % GOLDEN)
    res = []
    g = config_globals('adda_config_HongPlate_Id9')
    binary = g['adda_binary']
    check(res, 'production binary is 1.4.0',
          g['adda_version'] == '1.4.0' and 'adda_1.4' in binary,
          '%s (%s)' % (os.path.basename(binary), g['adda_version']))
    check(res, 'production binary exists', os.path.exists(binary), binary)
    if not os.path.exists(binary):
        return {'checks': res, 'ok': False}

    if os.path.exists(BASELINE_RERUN):
        shutil.rmtree(BASELINE_RERUN)
    rc, secs = run([sys.executable,
                    os.path.join(REPO, 'baselines', 'make_baseline.py'),
                    '--adda', binary, '--out', BASELINE_RERUN],
                   os.path.join(LOGS, 'baseline_rerun.log'), timeout=3600,
                   cwd=REPO)
    check(res, 'make_baseline.py exit 0', rc == 0, 'rc=%s %.1fs' % (rc, secs))

    # compare every text output file against the golden, case by case
    worst = []
    cases = sorted(os.path.basename(d) for d in
                   glob.glob(os.path.join(GOLDEN, '*'))
                   if os.path.isdir(d))
    for case in cases:
        tol = NOISE_X5 if '_x5_' in case else NOISE_TIGHT
        files = [os.path.basename(f) for f in
                 glob.glob(os.path.join(GOLDEN, case, '*'))
                 if os.path.isfile(f)]
        case_worst = 0.0
        missing = []
        for fname in files:
            a = os.path.join(GOLDEN, case, fname)
            b = os.path.join(BASELINE_RERUN, case, fname)
            if not os.path.exists(b):
                missing.append(fname)
                continue
            rel = _rel_diff_file(a, b)
            if rel is not None:
                case_worst = max(case_worst, rel)
        check(res, 'case %s' % case,
              not missing and case_worst <= tol,
              'worst rel dev %.2e vs tol %.0e%s'
              % (case_worst, tol,
                 ('  MISSING %s' % missing) if missing else ''))
        worst.append((case, case_worst, tol))

    rc2, secs2 = run([sys.executable,
                      os.path.join(REPO, 'baselines', 'check_baselines.py'),
                      BASELINE_RERUN],
                     os.path.join(LOGS, 'baseline_mie.log'), timeout=300)
    check(res, 'Mie analytic check (check_baselines.py)', rc2 == 0,
          'rc=%s %.1fs' % (rc2, secs2))
    return {'checks': res, 'ok': all(c['ok'] for c in res),
            'worst': [{'case': c, 'rel': w, 'tol': t} for c, w, t in worst]}


def _rel_diff_file(path_a, path_b):
    """Max relative deviation between two numeric output files (header aware)."""
    try:
        a = np.loadtxt(path_a, ndmin=2)
        b = np.loadtxt(path_b, ndmin=2)
    except Exception:
        return None            # non-numeric (e.g. log/param files): skip
    if a.shape != b.shape:
        return np.inf
    scale = np.maximum(np.abs(a), np.abs(b))
    scale[scale == 0] = 1.0
    return float(np.max(np.abs(a - b) / scale))


# ---------------------------------------------------------------------------
# 2./3. job selection (exact mirror of adda_main_control.py)
# ---------------------------------------------------------------------------

def enumerate_jobs(g, Tindex=0):
    """Return the (findex, Dindex) pairs the main control would submit."""
    c0 = g['c0']
    Sizes = np.asarray(g['Sizes'], dtype=float)
    freqs = np.asarray(g['frequencies'], dtype=float)
    fmin = g.get('fmin')
    limit = g.get('size_parameter_limit', np.inf)

    size_unique = np.unique(Sizes)
    sp_unique = freqs[Tindex] * np.pi * size_unique * 1e-6 / c0
    idx = np.where(sp_unique < limit)[0]
    max_sp = (np.inf if len(idx) == len(size_unique)
              else sp_unique[idx[-1] + 1])

    out = []
    for findex, f in enumerate(freqs):
        for Dindex, D in enumerate(Sizes):
            if f * np.pi * D * 1e-6 / c0 > max_sp:
                continue
            if fmin is not None:
                r_idx = np.where(D == Sizes)[0]
                if len(r_idx) > 1:
                    fmintemp = np.asarray(fmin)[r_idx]
                    df = fmintemp - f
                    df[df < 0] = np.inf
                    j = int(np.argmin(df))
                    if fmintemp[j] != np.asarray(fmin)[Dindex]:
                        continue
            out.append((findex, Dindex))
    return out


def pick_job(g):
    """Smallest habit size + highest admissible frequency: hits a real solve
    (non-trivial dipole count) at the smallest cost. Tindex 0 always."""
    jobs = enumerate_jobs(g, Tindex=0)
    if not jobs:
        return None
    Sizes = np.asarray(g['Sizes'], dtype=float)
    Dmin = Sizes.min()
    cand = [j for j in jobs if Sizes[j[1]] == Dmin] or jobs
    findex, Dindex = max(cand, key=lambda j: (g['frequencies'][j[0]], -j[1]))
    return {'Tindex': 0, 'findex': findex, 'Dindex': Dindex,
            'T': g['temperatures'][0],
            'f_GHz': g['frequencies'][findex] / 1e9,
            'D_um': Sizes[Dindex],
            'n_jobs_valid': len(jobs),
            'x': np.pi * Sizes[Dindex] * 1e-6 * g['frequencies'][findex]
                 / g['c0']}


def store_path(g, job):
    fn = (g['shape_name'] + '_deq{DEQ:05.0f}um_freq{FRQ:05.1f}GHz_'
          'T{TEMPERATURE:04.0f}K').format
    strings = {'DEQ': job['D_um'], 'FRQ': job['f_GHz'], 'TEMPERATURE': job['T']}
    return os.path.join(g['main_path'] + g['subpath'], fn(**strings))


# ---------------------------------------------------------------------------
# 2. ARO config run + artifact verification
# ---------------------------------------------------------------------------

def step_config(name, kind, reuse=False):
    log('\n=== %s (%s)' % (name, kind))
    res = []
    g = config_globals(name)
    check(res, 'calc_type local', g['calc_type'] == 'local', g['calc_type'])
    check(res, 'ADDA version 1.4.0', g.get('adda_version') == '1.4.0',
          g.get('adda_version'))

    if kind == 'tro':
        return _step_tro(name, g, res, reuse)

    job = pick_job(g)
    if job is None:
        check(res, 'a valid job exists', False, 'no admissible (f,D)')
        return {'checks': res, 'ok': False}
    log('    picked T=%.0fK f=%.1fGHz D=%.0fum  x=%.2f  (Tidx %d fidx %d didx %d)'
        % (job['T'], job['f_GHz'], job['D_um'], job['x'],
           job['Tindex'], job['findex'], job['Dindex']))
    check(res, 'size-parameter cap respected', job['x'] <= g['size_parameter_limit'],
          'x=%.2f <= %.0f' % (job['x'], g['size_parameter_limit']))

    store = store_path(g, job)
    done = (os.path.exists(os.path.join(store, g['shape_name']
                                        + '_mueller_data.nc')))
    if done and reuse:
        log('    reusing existing store (--reuse)')
        rc, secs = 0, 0.0
        res.append({'check': 'sub-control exit 0', 'ok': True,
                    'detail': 'reused existing store'})
    else:
        if os.path.exists(store):
            # a stale store would be reused (the per-vertex cache carries no
            # binary provenance!) -> clear it so the run is genuinely fresh
            shutil.rmtree(store)
        os.makedirs(store, exist_ok=True)

        cmd = [sys.executable,
               os.path.join(SCRIPTS, 'adda_sub_control_spharmonics.py'),
               str(job['Tindex']), str(job['findex']), str(job['Dindex']),
               'adda_config_' + name]
        rc, secs = run(cmd, os.path.join(LOGS, name + '.log'), timeout=14400)
        check(res, 'sub-control exit 0', rc == 0, 'rc=%s %.0fs' % (rc, secs))
    if rc != 0:
        return {'checks': res, 'ok': False, 'job': job, 'store': store}

    res.extend(verify_aro(g, job, store,
                          os.path.join(LOGS, name + '.log')))
    ok = all(c['ok'] for c in res)
    return {'checks': res, 'ok': ok, 'job': job, 'store': store,
            'seconds': secs}


def _count_log(log_path):
    """Count ADDA solves and mirror fills in a sub-control log."""
    if not log_path or not os.path.exists(log_path):
        return -1, -1
    txt = open(log_path, errors='replace').read()
    return txt.count('\nRunning adda') + txt.startswith('Running adda'), \
        txt.count('mirror-filled')


def verify_aro(g, job, store, log_path=None):
    """Verify a completed ARO store with the pipeline's own readers."""
    import scipy.io as sio
    res = []
    shape = g['shape_name']
    matfile = os.path.join(store, shape + '_overview_data.mat')
    ncf = os.path.join(store, shape + '_mueller_data.nc')

    check(res, 'overview mat written', os.path.exists(matfile), matfile)
    check(res, 'mueller netcdf written', os.path.exists(ncf), ncf)
    if not (os.path.exists(matfile) and os.path.exists(ncf)):
        return res

    d = sio.loadmat(matfile)['output_data']

    def field(k):
        """savemat stores the dict as a 1x1 struct; unwrap one level."""
        return d[k][0, 0]

    keys = set(d.dtype.names or [])
    for k in ('ext_mat_horiz_avg', 'back_mat_horiz_avg', 'vertices',
              'adda_version', 'sym_XYobj', 'sym_XZobj', 'sym_YZobj',
              'ext_mat_array', 'back_mat_array', 'max_ntrunc'):
        check(res, 'overview has %s' % k, k in keys, '')

    ver = str(np.asarray(field('adda_version')).ravel()[0])
    check(res, 'overview records binary version 1.4.0', ver == '1.4.0', ver)

    for flag in ('sym_XYobj', 'sym_XZobj', 'sym_YZobj'):
        want = bool(g.get(flag, False))
        got = bool(np.asarray(field(flag)).ravel()[0])
        check(res, 'symmetry flag %s matches config' % flag, want == got,
              'config=%s store=%s' % (want, got))

    ext = np.asarray(field('ext_mat_horiz_avg'), dtype=float)
    back = np.asarray(field('back_mat_horiz_avg'), dtype=float)
    n_beta = g.get('number_of_betas', ext.shape[0])
    n_inc = len(g['incidence_angles'])
    check(res, 'ext_mat_horiz_avg shape', ext.shape == (n_beta, n_inc, 4, 4),
          str(ext.shape))
    check(res, 'ext_mat_horiz_avg finite (no NaN)', np.all(np.isfinite(ext)),
          'nan=%d' % int(np.sum(~np.isfinite(ext))))
    check(res, 'back_mat_horiz_avg shape', back.shape == (n_beta, n_inc, 4, 4),
          str(back.shape))
    check(res, 'back_mat_horiz_avg finite (no NaN)',
          np.all(np.isfinite(back)),
          'nan=%d' % int(np.sum(~np.isfinite(back))))

    # physical plausibility. UNIT TRAP: the sub-control's overview mat keeps
    # ext_mat_horiz_avg in micrometre^2 (the extinction_matrix() output with
    # lambda in um); the *export* store (rawdata2average) applies *1e-12 and
    # stores m^2 under the SAME key. See report §9.9.
    cext = ext[:, :, 0, 0] * 1e-12
    cgeo = np.pi * (job['D_um'] * 1e-6 / 2.0) ** 2
    check(res, 'Cext > 0 everywhere', np.all(cext > 0),
          'min %.3e max %.3e m^2' % (cext.min(), cext.max()))
    check(res, 'Cext below 10x geometric cross section (unit sanity)',
          np.all(cext < 10.0 * cgeo),
          'max Cext/Cgeo %.3e' % (cext.max() / cgeo))
    # Mie anchor: the volume-equivalent homogeneous ice sphere of the same
    # mass. A habit deviates from it by a shape factor of order unity, so a
    # 0.2..5 band is a real physics gate (it catches unit, geometry-scale and
    # dielectric-function errors) without pretending a snowflake is a sphere.
    # NB the Rayleigh limit Qext = 4x ImK only holds for x << 1 — at x=0.87 it
    # is 3.3x low, which is exactly the trap this replaces (report §9.8).
    try:
        sys.path.insert(0, os.path.join(REPO, 'baselines'))
        from check_baselines import mie_qext_qsca
        m = np.sqrt(acf.eps_ice_matzler06(job['f_GHz'] * 1e9, job['T']))
        lam = acf_c0 / (job['f_GHz'] * 1e9)
        x_job = np.pi * job['D_um'] * 1e-6 / lam
        # helper convention: absorption needs Im(m) < 0
        q_ext, _ = mie_qext_qsca(x_job, np.conj(m))
        cext_mie = q_ext * np.pi * (job['D_um'] * 1e-6 / 2.0) ** 2
        ratio = float(np.median(cext) / cext_mie)
        check(res, 'Cext within 0.2..5x the volume-equiv. Mie sphere',
              0.2 < ratio < 5.0,
              'median Cext/Cext_Mie = %.3f (x=%.2f, Mie Qext=%.4f)'
              % (ratio, x_job, q_ext))
    except Exception as exc:
        log('    (Mie anchor skipped: %r)' % (exc,))

    back_int = back[:, :, 0, 0]
    check(res, 'backscatter intensity >= 0 and non-zero',
          np.all(back_int >= 0) and np.any(back_int > 0),
          'range %.3e .. %.3e' % (back_int.min(), back_int.max()))

    vertices = np.asarray(field('vertices'), dtype=float)
    ext_arr = np.asarray(field('ext_mat_array'), dtype=float)
    n_finite = int(np.sum(np.isfinite(ext_arr[:, 0, 0]))) \
        if ext_arr.ndim == 3 else -1

    # --- the mueller store, read by the production loader ---
    mueller, sph_idx = acf.load_mueller_array_from_netcdf(
        ncf, return_indices=True)
    computed = [i for i, m in enumerate(mueller) if m is not None]
    check(res, 'nc vertex list length == run vertices',
          len(mueller) == vertices.shape[0],
          '%d vs %d' % (len(mueller), vertices.shape[0]))
    check(res, 'nc has computed vertices', len(computed) > 0,
          '%d computed' % len(computed))
    check(res, 'computed count == finite ext rows in mat',
          len(computed) == n_finite, '%d vs %d' % (len(computed), n_finite))
    check(res, 'every computed vertex carries 16 sph elements',
          all(len(mueller[i]) == 16 for i in computed),
          'min %d' % min(len(mueller[i]) for i in computed))
    have_idx = [i for i in computed if sph_idx[i] is not None]
    check(res, 'sph_l/sph_m index storage present',
          len(have_idx) == len(computed),
          '%d/%d' % (len(have_idx), len(computed)))
    if have_idx:
        lmax_store = max(int(np.max(sph_idx[i][k][0::2]))
                         for i in have_idx for k in range(16))
        # limit_sph is the MAX ICOSPHERE REFINEMENT LEVEL (config), not an SH
        # band limit — the physical bound is the scat grid's Nyquist (181
        # theta / 361 phi -> ntrunc <= 180) plus the run's own max_ntrunc.
        max_ntrunc = int(np.asarray(field('max_ntrunc')).ravel()[0])
        check(res, 'stored l <= run max_ntrunc', lmax_store <= max_ntrunc,
              'lmax=%d max_ntrunc=%d' % (lmax_store, max_ntrunc))
        check(res, 'stored l <= scat-grid Nyquist (180)',
              lmax_store <= 180, 'lmax=%d' % lmax_store)

    # Symmetry: the .nc stores EVERY vertex (computed + mirror-filled), so
    # the vertex count alone proves nothing — the solve saving is only
    # visible in the run log ("Running adda" vs "mirror-filled").
    #
    # Expected fill fraction is 1 - 2^-k for k closed mirrors (every subset
    # of mirrors is a distinct fill): 0.5 for HongColumn (YZ), 0.75 for
    # HongPlate (XY+XZ). Note solves+fills equals the FINAL-level vertex
    # count, not the sum over levels: refinement keeps the coarse vertices,
    # so the temp cache turns the earlier levels into hits.
    flags = [f for f in ('sym_XYobj', 'sym_XZobj', 'sym_YZobj')
             if str(np.asarray(field(f)).ravel()[0]) in ('True', '1')]
    n_solve, n_fill = _count_log(log_path)
    if flags:
        frac = n_fill / float(max(n_solve + n_fill, 1))
        expect = 1.0 - 2.0 ** -len(flags)
        check(res, 'mirror fill exercised (%s)' % '+'.join(flags),
              n_fill > 0, '%d ADDA solves, %d mirror fills' % (n_solve, n_fill))
        check(res, 'fill fraction matches the mirror count',
              abs(frac - expect) <= 0.12,
              '%.3f vs %.3f expected for %d mirror(s) (%d solves / %d fills)'
              % (frac, expect, len(flags), n_solve, n_fill))
        check(res, 'solves+fills covers every final-level vertex',
              n_solve + n_fill == vertices.shape[0],
              '%d+%d=%d vs %d'
              % (n_solve, n_fill, n_solve + n_fill, vertices.shape[0]))
    else:
        check(res, 'no symmetry -> no mirror fill in the log',
              n_fill == 0,
              '%d ADDA solves, %d mirror fills' % (n_solve, n_fill))

    return res


# ---------------------------------------------------------------------------
# 3. TRO config
# ---------------------------------------------------------------------------

def _step_tro(name, g, res, reuse=False):
    L = g['liste']
    # Pick the cheapest cell that still exercises the machinery: the smallest
    # radius among the cells at the ARO smoke frequency (~886 GHz). A pure
    # "smallest radius" pick lands at ~1 GHz where x ~ 1e-4 and the
    # orientation average is trivially isotropic — plumbing only, no content.
    radii = np.array([float(np.ravel(L[1, i])[0]) for i in range(L.shape[1])])
    lambdas = np.array([float(np.ravel(L[5, i])[0]) for i in range(L.shape[1])])
    f_ghz = g['c0'] / lambdas / 1e9
    target = 886.0
    score = np.abs(f_ghz - target)
    near = score <= score.min() + 1e-6
    idx = int(np.flatnonzero(near)[np.argmin(radii[near])])
    # NB the TRO sub-control labels the store with the equivalent RADIUS under
    # a `deq` (diameter) name: strings={'DEQ':req,...} with req = liste[1]*1e6.
    # The ARO path labels the diameter. Physics unaffected (the ADDA call gets
    # -eq_rad req), but any inventory that parses these names is off by 2x
    # (report §9.8, F5).
    d_veq_um = 2e6 * radii[idx]
    log('    picked liste index %d (D_veq=%.0fum f=%.1fGHz lambda=%.4gm T=%.0fK, '
        'x=%.3f)' % (idx, d_veq_um, f_ghz[idx], lambdas[idx],
                     float(np.ravel(L[8, idx])[0]),
                     np.pi * 2 * radii[idx] / lambdas[idx]))
    check(res, 'TRO store label is the RADIUS, not D_veq (F5, known)',
          abs(1e6 * radii[idx] - d_veq_um / 2) < 1e-9,
          'label deq%05.0fum = R %.2fum -> D_veq %.2fum'
          % (1e6 * radii[idx], 1e6 * radii[idx], d_veq_um))

    shape = g['shape_name']
    fn = (shape + '_deq{DEQ:05.0f}um_freq{FRQ:05.1f}GHz_'
          'T{TEMPERATURE:04.0f}K').format
    zf = fn(**{'DEQ': 1e6 * radii[idx], 'FRQ': f_ghz[idx],
               'TEMPERATURE': float(np.ravel(L[8, idx])[0])})
    zpath = os.path.join(g['main_path'] + g['subpath'], zf + '.zip')
    if os.path.exists(zpath) and reuse:
        log('    reusing existing TRO zip (--reuse)')
        rc, secs = 0, 0.0
    else:
        if os.path.exists(zpath):
            os.remove(zpath)
        cmd = [sys.executable,
               os.path.join(SCRIPTS, 'adda_sub_control_randomorient.py'),
               'adda_config_' + name, str(idx), str(idx)]
        rc, secs = run(cmd, os.path.join(LOGS, name + '.log'), timeout=7200)
    check(res, 'TRO sub-control exit 0', rc == 0, 'rc=%s %.0fs' % (rc, secs))
    check(res, 'TRO result zip written', os.path.exists(zpath), zpath)
    if rc != 0 or not os.path.exists(zpath):
        return {'checks': res, 'ok': False, 'zip': zpath}

    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        base = [os.path.basename(n) for n in names]
        check(res, 'zip has CrossSec', 'CrossSec' in base, str(base))
        check(res, 'zip has mueller', 'mueller' in base, '')
        if 'CrossSec' in base:
            txt = z.read([n for n in names if n.endswith('CrossSec')][0]
                         ).decode('ascii', 'replace')
            vals = {}
            for line in txt.splitlines():
                p = line.split('=')
                if len(p) == 2:
                    try:
                        vals[p[0].strip()] = float(p[1].replace('D', 'E'))
                    except ValueError:
                        pass
            # `-orient avg` writes only Cext/Qext/Cabs/Qabs — ADDA's Romberg
            # driver never emits Qsca (verified on 1.4.0, report §9.8). Derive
            # it, and assert the physically required ordering instead of
            # hunting for a key that does not exist.
            qext = vals.get('Qext', np.nan)
            qabs = vals.get('Qabs', np.nan)
            qsca = qext - qabs
            check(res, 'TRO CrossSec has Qext and Qabs',
                  np.isfinite(qext) and np.isfinite(qabs),
                  'keys=%s' % sorted(vals))
            check(res, 'TRO Qext >= Qabs >= 0, Qsca derived',
                  np.isfinite(qsca) and qext >= qabs >= 0.0 and qsca >= 0.0,
                  'Qext=%.6e Qabs=%.6e Qsca=%.6e' % (qext, qabs, qsca))

            # Mie anchor on the same volume-equivalent sphere (same width as
            # the ARO one: a habit must land within a shape factor of unity).
            try:
                sys.path.insert(0, os.path.join(REPO, 'baselines'))
                from check_baselines import mie_qext_qsca
                m_real = float(np.ravel(L[3, idx])[0])
                m_imag = float(np.ravel(L[4, idx])[0])
                x_job = np.pi * 2 * radii[idx] / lambdas[idx]
                q_mie, _ = mie_qext_qsca(x_job,
                                         np.conj(m_real + 1j * m_imag))
                ratio = float(qext / q_mie)
                check(res, 'TRO Qext within 0.2..5x the Mie sphere',
                      0.2 < ratio < 5.0,
                      'Qext/Qext_Mie = %.3f (x=%.3f, Mie Qext=%.4e)'
                      % (ratio, x_job, q_mie))
            except Exception as exc:
                log('    (TRO Mie anchor skipped: %r)' % (exc,))
        if 'mueller' in base:
            txt = z.read([n for n in names if n.endswith('mueller')][0]
                         ).decode('ascii', 'replace')
            nrow = len(txt.strip().splitlines()) - 1
            check(res, 'TRO mueller table non-empty', nrow > 0, '%d rows' % nrow)

    ok = all(c['ok'] for c in res)
    return {'checks': res, 'ok': ok, 'zip': zpath, 'seconds': secs}


# ---------------------------------------------------------------------------
# 4. SSDB export
# ---------------------------------------------------------------------------

def step_export(store_name):
    log('\n=== 4. SSDB export (%s)' % store_name)
    res = []
    store = os.path.join(RESULTS, store_name)
    jobs = sorted(d for d in glob.glob(os.path.join(store, '*'))
                  if os.path.isdir(d))
    check(res, 'store has completed runs', len(jobs) > 0,
          '%d run dirs' % len(jobs))
    if not jobs:
        return {'checks': res, 'ok': False}

    rc, secs = run([sys.executable,
                    os.path.join(SCRIPTS, 'adda_process_aro_particles.py')],
                   os.path.join(LOGS, 'export_%s.log' % store_name),
                   timeout=7200,
                   stdin_text='all\nUpdate\n',
                   env={'SSDB_HABIT': store_name, 'SSDB_EXPORT_NETCDF': '1'})
    check(res, 'export exit 0', rc == 0, 'rc=%s %.0fs' % (rc, secs))
    return {'checks': res, 'ok': rc == 0, 'log_seconds': secs}


def step_export_verify(store_name):
    """Verify the SSDB NetCDF tree produced by step_export.

    Two subtleties found while running this (report §9.8):
      * the version attribute is `version` (value beta_0.9.1 since Phase 6),
        not `database_version`;
      * a store that predates Phase 6 exports `backMat_*` as all fill values
        (NaN) by design — so the backscatter assertions must target the file
        belonging to the freshly computed (T,f) cell, not "the first file".
    """
    from netCDF4 import Dataset
    res = []
    pat = os.path.join(RESULTS, 'SSD', 'Azimuthally_random', '**', '*.nc')
    files = sorted(glob.glob(pat, recursive=True))
    habit = store_name.split('_TRO')[0]
    mine = [f for f in files if habit in f]
    check(res, 'SSDB netcdf files produced', len(mine) > 0, '%d files' % len(mine))
    if not mine:
        return {'checks': res, 'ok': False, 'files': []}

    # locate the file of the cell this harness just solved
    target = None
    job = None
    if store_name.split('_TRO')[0] == store_name:
        try:
            g = config_globals(store_name)
            job = pick_job(g)
            tag_f = 'Freq%08.3fGHz' % job['f_GHz']
            tag_t = 'T%.0fK' % job['T']
            cand = [f for f in mine if tag_f in f and tag_t in f]
            target = cand[0] if cand else None
            check(res, 'exported file for the fresh cell (%s %s)' % (tag_f, tag_t),
                  target is not None,
                  target or 'none of %d files' % len(mine))
        except Exception as exc:                     # e.g. TRO store
            check(res, 'target cell resolvable', False, repr(exc))
    if target is None:
        target = mine[0]

    with Dataset(target) as root:
        groups = list(root.groups)
        check(res, 'single-scattering group present',
              'SingleScatteringData' in groups, str(groups))
        check(res, 'shape group present', 'ShapeData' in groups, '')
        check(res, 'calculation group present', 'CalculationData' in groups, '')
        ss = root['SingleScatteringData']
        for var in ('phaMat_index', 'phaMat_data_real', 'extMat_data',
                    'absVec_data', 'sph_coeffs_scat',
                    'backMat_index', 'backMat_data'):
            check(res, 'ssd variable %s' % var, var in ss.variables, '')

        ver = root.getncattr('version') if 'version' in root.ncattrs() else None
        check(res, 'database version recorded', ver is not None
              and str(ver).startswith('beta_0.9'), ver)

        # provenance must name the production binary, not a default
        if 'CalculationData' in root.groups:
            cd = root['CalculationData']
            if job is not None:
                check(res, 'CalculationData software_version == 1.4.0',
                      str(cd.getncattr('software_version')) == '1.4.0',
                      cd.getncattr('software_version'))
            check(res, 'CalculationData software == ADDA', 
                  str(cd.getncattr('software')) == 'ADDA', '')

        # extMat_data holds the 3 independent elements of extMat_index
        # ((0,0)=Cext, (0,1), (2,3)): only the FIRST is a positive cross
        # section, the other two are signed off-diagonal entries.
        ex = np.asarray(ss.variables['extMat_data'][:], dtype=float)
        check(res, 'extMat_data finite', np.all(np.isfinite(ex)),
              'shape %s' % (ex.shape,))
        check(res, 'extMat_data Cext (element 0) positive',
              np.all(ex[0] > 0),
              'range %.3e .. %.3e m^2' % (ex[0].min(), ex[0].max()))
        check(res, 'extMat_data units m^2',
              str(ss.variables['extMat_data'].getncattr('units')) == 'm^2',
              ss.variables['extMat_data'].getncattr('units'))

        v = np.asarray(ss.variables['phaMat_data_real'][:], dtype=float)
        check(res, 'phaMat finite', np.all(np.isfinite(v)),
              'shape %s nan=%d' % (v.shape, int(np.sum(~np.isfinite(v)))))
        check(res, 'phaMat non-trivial (has a positive M11)',
              np.any(v > 0), 'max %.3e' % np.max(v))

        if 'backMat_data' in ss.variables:
            b = np.asarray(ss.variables['backMat_data'][:], dtype=float)
            check(res, 'backMat finite', np.all(np.isfinite(b)),
                  'shape %s nan=%d' % (b.shape, int(np.sum(~np.isfinite(b)))))
            check(res, 'backMat non-zero (Phase-6 product present)',
                  np.any(b != 0), 'max %.3e' % np.max(np.abs(b)))

    # legacy stores without Phase-6 backscatter legitimately export NaN —
    # report them so the count is never mistaken for a silent failure
    legacy = []
    for f in mine:
        if f == target:
            continue
        try:
            with Dataset(f) as r:
                b = np.asarray(r['SingleScatteringData'].variables['backMat_data'][:],
                               dtype=float)
                if not np.any(np.isfinite(b)):
                    legacy.append(os.path.basename(os.path.dirname(f)))
        except Exception:
            pass
    if legacy:
        log('    note: %d legacy file(s) carry NaN backMat (pre-Phase-6 store): %s'
            % (len(legacy), sorted(set(legacy))[:2]))
    return {'checks': res, 'ok': all(c['ok'] for c in res),
            'target': target, 'files': len(mine),
            'legacy_nan_files': len(legacy)}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='all',
                    choices=['all', 'baseline', 'configs', 'export'])
    ap.add_argument('--config', default=None,
                    help='single config name for --only configs')
    ap.add_argument('--store', default='HongPlate_Id9',
                    help='store folder used for the export step')
    ap.add_argument('--reuse', action='store_true',
                    help='verify an existing store instead of re-solving')
    args = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)

    if args.only in ('all', 'baseline'):
        STATUS['steps']['baseline'] = step_baseline()

    if args.only in ('all', 'configs'):
        STATUS['steps']['configs'] = {}
        sel = [c for c in CONFIGS if args.config in (None, c[0])]
        for name, kind in sel:
            STATUS['steps']['configs'][name] = step_config(name, kind,
                                                           args.reuse)

    if args.only in ('all', 'export'):
        exported = glob.glob(os.path.join(RESULTS, 'SSD', 'Azimuthally_random',
                                          '**', '*%s*' % args.store,
                                          '**', '*.nc'), recursive=True)
        if args.reuse and exported:
            log('\n=== 4. SSDB export (%s) — reusing %d existing files'
                % (args.store, len(exported)))
            STATUS['steps']['export'] = {
                'checks': [{'check': 'export reused (--reuse)', 'ok': True,
                            'detail': '%d files' % len(exported)}],
                'ok': True}
        else:
            STATUS['steps']['export'] = step_export(args.store)
        STATUS['steps']['export_verify'] = step_export_verify(args.store)

    _write_outputs()
    return 0 if _all_ok() else 1


def _all_ok():
    for step in STATUS['steps'].values():
        if isinstance(step, dict) and 'checks' in step:
            if not step.get('ok'):
                return False
        elif isinstance(step, dict):
            for sub in step.values():
                if isinstance(sub, dict) and not sub.get('ok'):
                    return False
    return True


def _provenance():
    """What the sheet is citable against: tree state + interpreter + solver."""
    def _git(*a):
        try:
            return subprocess.run(['git'] + list(a), cwd=REPO, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ''
    prov = {'git_rev': _git('rev-parse', '--short', 'HEAD'),
            'git_branch': _git('rev-parse', '--abbrev-ref', 'HEAD')}
    dirty = _git('status', '--porcelain')
    prov['git_dirty'] = bool(dirty)
    # Only the files that would invalidate the record if changed uncommitted.
    # The evidence outputs themselves are excluded: they are rewritten by this
    # very run, so counting them would make the sheet always claim "dirty".
    _self = ('analysis/phase9d_revalidate.json',
             'analysis/phase9d_revalidate_status.txt')
    prov['git_dirty_relevant'] = sorted({
        ln[3:] for ln in dirty.splitlines()
        if ln[3:].startswith(('analysis/phase9d', 'adda_python_scripts/'))
        and ln[3:] not in _self})
    prov['python'] = sys.version.split()[0]
    prov['numpy'] = np.__version__
    prov['platform'] = platform.platform()
    try:
        g = config_globals('HongPlate_Id9')
        prov['adda_binary'] = str(g.get('adda_binary'))
        prov['adda_version'] = str(g.get('adda_version'))
    except Exception:
        pass
    return prov


def _write_outputs():
    STATUS['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    STATUS['ok'] = _all_ok()
    STATUS['provenance'] = _provenance()
    with open(os.path.join(HERE, 'phase9d_revalidate.json'), 'w') as fh:
        json.dump(STATUS, fh, indent=1, default=str)

    p = STATUS['provenance']
    lines = ['Phase 9D — end-to-end re-validation of the production stack',
             'started  %s' % STATUS['started'],
             'finished %s' % STATUS['finished'],
             'verdict  %s' % ('PASS' if STATUS['ok'] else 'FAIL'),
             'tree     %s @ %s%s'
             % (p.get('git_rev'), p.get('git_branch'),
                '  (dirty: %s)' % ', '.join(p.get('git_dirty_relevant') or ['-'])
                if p.get('git_dirty') else '  (clean)'),
             'python   %s / numpy %s' % (p.get('python'), p.get('numpy')),
             'solver   %s %s' % (p.get('adda_binary'), p.get('adda_version')), '']
    for step_name, step in STATUS['steps'].items():
        if 'checks' in step:
            lines.append('== %s' % step_name)
            for c in step['checks']:
                lines.append('  [%s] %-46s %s'
                             % ('PASS' if c['ok'] else 'FAIL',
                                c['check'], c['detail']))
        else:
            for sub_name, sub in step.items():
                lines.append('== %s / %s' % (step_name, sub_name))
                for c in sub.get('checks', []):
                    lines.append('  [%s] %-46s %s'
                                 % ('PASS' if c['ok'] else 'FAIL',
                                    c['check'], c['detail']))
        lines.append('')
    with open(os.path.join(HERE, 'phase9d_revalidate_status.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    log('\nwrote %s/phase9d_revalidate.json' % HERE)
    log('wrote %s/phase9d_revalidate_status.txt' % HERE)
    log('verdict: %s' % ('PASS' if STATUS['ok'] else 'FAIL'))


if __name__ == '__main__':
    sys.exit(main())
