"""Plot the lensing reconstruction of a parameter file against the input simulation.

    Usage:
        python3 plot_result.py cmbs4wide_idealized.py -k p_p -idx 0 -o result.png

    Left: lensing power recovered, i.e. the cross-spectrum of the estimate with the input,
          against the input power, for the QE and the MAP iterations.
    Right: correlation coefficient with the input per L.
"""
import os, argparse, runpy
import numpy as np
import matplotlib.pyplot as plt

from delensalot.core.iterator.statics import rec
from delensalot.utility.utils_hp import alm_copy, alm2cl

parser = argparse.ArgumentParser(description='plot a parameter-file lensing reconstruction against its input')
parser.add_argument('parfile', type=str, help='parameter file, e.g. cmbs4wide_idealized.py')
parser.add_argument('-k', dest='k', type=str, default='p_p', help='rec. type')
parser.add_argument('-idx', dest='idx', type=int, default=0, help='simulation index')
parser.add_argument('-v', dest='v', type=str, default='', help='iterator version')
parser.add_argument('-o', dest='o', type=str, default=None, help='output figure (default: show)')
args = parser.parse_args()

par = runpy.run_path(args.parfile, run_name='parfile')  # loads the setup, runs nothing
lib_dir = par['libdir_iterators'](args.k, args.idx, args.v)
itmax = rec.maxiterdone(lib_dir)
assert itmax >= 0, 'no iteration found in ' + lib_dir
Lmax = par['lmax_qlm']

L = np.arange(Lmax + 1)
k2 = (0.5 * L * (L + 1.)) ** 2  # C^phiphi -> C^kappakappa
p_in = alm_copy(par['sims_len'].get_sim_plm(args.idx), None, Lmax, Lmax)
cl_in = alm2cl(p_in, p_in, Lmax, Lmax, Lmax)
cl_fid = par['cls_unl']['pp'][:Lmax + 1]

edges = np.unique(np.round(np.geomspace(8, Lmax, 22)).astype(int))
Lb = 0.5 * (edges[1:] + edges[:-1])
binned = lambda cl: np.array([cl[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])

its = sorted({0, 1, itmax} & set(range(itmax + 1)))
colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(its)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
ax[0].loglog(L[2:], (k2 * cl_fid)[2:], color='0.6', lw=1, label='fiducial')
ax[0].loglog(Lb, binned(k2 * cl_in) / np.diff(edges), 'k-', lw=1.5, label='input')
for it, c in zip(its, colors):
    p = alm_copy(rec.load_plms(lib_dir, [it])[0], None, Lmax, Lmax)
    cl_x = alm2cl(p, p_in, Lmax, Lmax, Lmax)
    cl_p = alm2cl(p, p, Lmax, Lmax, Lmax)
    lab = 'QE' if it == 0 else f'MAP it {it}'
    ax[0].loglog(Lb, binned(k2 * cl_x) / np.diff(edges), '-', color=c, lw=2, label=f'{lab} × input')
    ax[1].semilogx(Lb, binned(cl_x) / np.sqrt(binned(cl_p) * binned(cl_in)), '-', color=c, lw=2, label=lab)

ax[0].set(xlabel=r'$L$', ylabel=r'$C_L^{\kappa\kappa}$', title='lensing power recovered', xlim=(8, Lmax), ylim=(1e-9, 3e-7))
ax[1].set(xlabel=r'$L$', ylabel=r'$\rho_L$', title='correlation with the input', xlim=(8, Lmax), ylim=(0, 1))
for a in ax:
    a.grid(alpha=0.3, which='both')
    a.legend(frameon=False, fontsize=9)
fig.suptitle(f'{os.path.basename(args.parfile)}, {args.k}, simulation {args.idx}', fontsize=11)

if args.o:
    fig.savefig(args.o, dpi=150)
    print('saved', args.o)
else:
    plt.show()
