#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analytic test shape: oblate spheroid (ADDA '-shape ellipsoid 1.0 0.5',
axial ratio 2), single frequency / temperature / size, full ARO route
(adda_sub_control_spharmonics.py -> orientation sampling on the icosphere
-> spherical-harmonic expansion -> *_overview_data.mat + *_mueller_data.nc).

NOT a production habit config — analytic shape, no shape files needed.

REPAIRED 2026-12-12 (the file could not even be imported since the Phase-3
config contract was introduced; `import adda_config_ellipsoid_oblate` died with
NameError: adda_prefix). Changes:

  1. The "ADDA checkout, provenance and binary" block was moved ABOVE the
     path block, because scat_param_path/alldir_param_path interpolate
     adda_prefix (that was the NameError).
  2. -dpl is now part of static_clo. It was defined (dpl_input/dpl_str) but
     never passed, so ADDA silently used its DEFAULT dpl = 3.65 — three and a
     half dipoles per wavelength, i.e. the run meant nothing.
  3. The size grid is reduced to a single self-consistent case, x=0.3.
     The old grid was x=[0.1, 1, 5] with dpl_str='1000', which can never run
     as one config: static_clo (and thus dpl) is global for the whole job
     series, dpl=1000 at x=5 means ~1.7e10 dipoles, while the same dpl is
     what is needed at x=0.1 (lambda*x/(2*pi*dpl) < 4 voxels otherwise —
     see the adda_config_phase6_gate2.py header). A multi-size cross-section
     reference for this shape (x=0.1/1/5) already exists in baselines/
     (cases ellipsoid_oblate_x0.1_f183GHz_T253 ... _x5_...); the live
     pipeline-level analytic probes are adda_config_phase3_test(_sym).py and
     adda_config_phase6_gate2*.py.
  4. Mirror-symmetry flags switched to True. The spheroid is generated from a
     quadratic form in (x, y, z), so all three lattice mirrors close exactly;
     the same choice is gate-verified for this shape by
     adda_config_phase3_test_sym.py vs the asymmetric twin
     (analysis/phase4_subcontrol_gate.log: ext 1.2e-15, mueller 1.1e-11).
     Effect: 642 icosphere vertices need 93 ADDA solves instead of 642.
  5. Removed the stray `ncores=32` that sat BELOW the host-detection branch
     and overwrote the per-cluster values (local 4 / mistral 36). ncores only
     feeds the Slurm wrappers, but the override was unintended.
  6. main_path: dropped the doubled slash (prefix_data already ends with one).
  7. size_parameter_limit added (was missing; the control script then silently
     used np.inf).
  8. local branch now points at the PRODUCTION solver (ADDA 1.4.0, Phase-3
     decision) exactly like adda_config_HongPlate_Id9.py; the cluster branch
     keeps the historic 1.2 MPI default (see manual §3.6). Env overrides still
     win: ADDA_BINARY=<exe> ADDA_VERSION=<ver>.

VERIFIED RUN 2026-12-12 (ADDAbuild 1.4.0 seq, local no-queue):
    exit 0, 481 s wall, 93 ADDA solves + 549 mirror fills = 642 icosphere
    vertices (6.9x fewer solves than the old all-False flags). ADDA reports
    'Dipoles/lambda: 207.695' - it rounds the requested 200 up to fit the
    integer lattice, which also proves -dpl actually reaches the command line
    (default would have been 3.65). box 25x25x13, 4085 occupied dipoles, i.e.
    ~10 dipoles across the volume-equivalent radius = the same voxel-density
    class as a production habit cell (HongPlate_Id9 10um @228 GHz: 15x13x7).
    Cext 1.047e-10 .. 1.416e-10 m^2, median Cext/Cext(Mie, volume-equiv.
    sphere) = 1.113, max SH-expansion relerror 9.5e-4 (eps_sphexp 5e-3).

Usage (DDA env, from adda_python_scripts/):

    echo <index> | python adda_main_control.py          # menu-driven
    python adda_sub_control_spharmonics.py 0 0 0 adda_config_ellipsoid_oblate
"""

#==============================================================================
# import modules
#==============================================================================

import numpy as np
import socket
import os
import sys


#==============================================================================
# Names/paths — host detection first, everything below depends on it
#==============================================================================

#where am I?
hereiam=socket.gethostname()

if hereiam[0:6]=='mlogin' or hereiam[0:7]=='mistral' or hereiam[0:2]=='m2': #we are on mistral

    prefix='/work/um0878/users/mbrath/'
    prefix_data='/work/um0878/user_data/mbrath/'

    calc_type='mistral'

    ncores=36
    Partition='compute2'

elif sys.platform.startswith('darwin'):

    # local (no-queue) mode (Phase 3): paths relative to this repo
    _here=os.path.dirname(os.path.abspath(__file__))+'/'
    _repo=os.path.dirname(_here[:-1])+'/'
    prefix=_here
    prefix_data=_repo
    calc_type='local'
    Partition='n/a'
    #number of cores
    ncores=4

else:
    prefix='/scratch/uni/u237/users/mbrath/'
    prefix_data='/scratch/uni/u237/user_data/mbrath/'

    calc_type='thunder'

    #number of cores
    ncores=32


#==============================================================================
# ADDA checkout, provenance and binary (Phase 3 - configurable binary)
# NOTE: must stay ABOVE the path block below - scat_param_path and
# alldir_param_path interpolate adda_prefix (the historic NameError).
#==============================================================================

#path of the adda checkout (cluster: <prefix>/adda; local: this repo root)
if calc_type=='local':
    adda_prefix=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
else:
    adda_prefix=prefix+'adda/'

#provenance strings for the SSDB CalculationData group
if calc_type=='mistral':
    cluster_name='DKRZ: mistral-compute2'
elif calc_type=='local':
    cluster_name='local: '+hereiam
else:
    cluster_name='TCUB: thunder'

#ADDA executable and launcher (consumed by the adda_sub_control_*.py scripts;
#they fall back to the historic 1.2 defaults if a config defines neither).
#Env overrides enable cross-version runs without editing configs:
#  ADDA_BINARY=<exe> ADDA_VERSION=<ver> python adda_main_control.py ...
if calc_type=='local':
    #production binary (Phase-3 decision)
    adda_version='1.4.0'
    adda_binary=adda_prefix+'adda_1.4/src/seq/adda'
    adda_launcher=[]
elif calc_type=='mistral':
    adda_version='1.2'
    adda_binary=adda_prefix+'adda_1.2/src/mpi/adda_mpi'
    adda_launcher=['srun','-n',str(ncores)]
else:
    adda_version='1.2'
    adda_binary='adda_mpi'
    adda_launcher=['mpiexec','-n',str(ncores)]

adda_version=os.environ.get('ADDA_VERSION',adda_version)
adda_binary=os.environ.get('ADDA_BINARY',adda_binary)

#ramdrive
if calc_type=='mistral':
    ramdrive="/dev/shm/"
elif calc_type=='local':
    ramdrive=None      # system temp dir
else:
    ramdrive="/dev/shm/u242031/"


#==============================================================================
#  constants
#==============================================================================

#Speed of light
c0=299792458 #[m/s]


#==============================================================================
# Paths
#==============================================================================

#scat_params_path (static 181x361 theta/phi output grid)
scat_param_path=adda_prefix+'adda_python_scripts/scat_params.dat'

#alldir_params_path (unused: -Csca/-alldir_inp dropped in Phase 3)
alldir_param_path=adda_prefix+'adda_python_scripts/alldir_params.dat'

#main path
main_path=prefix_data+'adda_results/'

#subfolder
subpath='ellipsoid_spehere_ansatz/rawdata/'

#this is a test config: always recompute
force_new=True


#==============================================================================
#  Input parameters
#==============================================================================

#frequencies
frequencies=np.array([183.])*1e9 #[Hz]

#wavelenghts
lamb=c0/frequencies

#Temperature
temperatures=np.array([253.])

#size parameter (single self-consistent case, see the header note 3)
x=np.array([0.3])

#particle aspect ratio (oblate)
part_ar=2

#particle size in volume equivalent diameter [um]
part_size=lamb*x/np.pi*1e6

#particle(grid) size
Sizes=part_size
Dmax=Sizes*(part_ar)**(1/3)

#Number of particle tilt orientations (Euler angle beta)
number_of_betas=5

#Incidence angles
incidence_angles=np.linspace(0.,180.,num=10)

#Limits and break criteria
delta=0.01

#limit refinement for spherical approach
limit_sph=4

#precision of adda
eps=3

#precision of spherical harmonics expansion
eps_sphexp=0.005

#size parameter limit (x > limit -> job skipped by adda_main_control.py)
size_parameter_limit=10

#save all adda output
ZIPPING=False

#change the basic orientation
alpha_0=0
beta_0=0
gamma_0=0


#==============================================================================
# Particle definition (analytic - no shape files)
#==============================================================================

#shape string: non-empty shape_str tells adda_sub_control_spharmonics.py that
#the shape is analytic (with an empty shape_str it would prepend -shape read)
shape='ellipsoid'
shape_str=['-shape',shape,'1.0',str(1/part_ar)]
shape_name=(shape+'_'+shape_str[2]+'_'+shape_str[3]+'_'+
            str(alpha_0)+'-'+str(beta_0)+'-'+str(gamma_0))

#n-time rotational symmetry of particle around its own Z-axis
#(not used by the pipeline - sym_Zobj rotation reduction is not exactly
# available at model level, report §4.6)
sym_Zobj=np.inf

#mirror symmetry of particle relative to the X-Y-plane of its own coordinate system
sym_XYobj=True

#mirror symmetry of particle relative to the X-Z-plane of its own coordinate system
sym_XZobj=True

#mirror symmetry of particle relative to the Y-Z-plane of its own coordinate system
sym_YZobj=True

#Half azimuthal averaging, use mirror symmetry (unused by the pipeline)
sym_Zlab=False


#==============================================================================
# Adda inputs
#==============================================================================

#scat-output option
scat_output='-store_scat_grid'
scat_input='-scat_grid_inp'
scat_mat='-scat_matr'
scat_mat_type='both'
dpl_input='-dpl'
#dpl for the single x=0.3 case (ADDA rounds it to 207.7 -> ~10 dipoles across
#the volume-equivalent radius, 4085 occupied dipoles; voxel density of a
#production habit cell). MUST stay in static_clo - without it ADDA falls
#back to its default dpl=3.65.
dpl_str='200'

#Scattering output...
# -Csca / -alldir_inp dropped (Phase 3): CrossSec*/Csca/mueller_alldir are
# never parsed by this pipeline (ARO extinction comes from the forward
# ampl_scatgrid column); skipping them saves the all-direction integration
# and avoids the 1.4/1.5 flag-combination validation traps (report §1.3)
scatoutput_str=[scat_output,scat_input,scat_param_path,scat_mat,scat_mat_type,
                dpl_input,dpl_str]

#Adda's static command line options
static_clo=shape_str+scatoutput_str
