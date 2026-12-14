"""Stage the unchanged simulation data, new paired contrasts and the reference interval calculations."""
from pathlib import Path
import shutil
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
base = here.parent / 'beam_transport'
cpu = root/'results/windows_ryzen7h260_cpu'
budget = cpu/'20261213_beam_budget_audit_v1'
limits = cpu/'20261213_beam_ceiling_64_n16_v1'
for folder in ('data','figures'):
    (here/folder).mkdir(exist_ok=True)
    for file in (base/folder).glob('*.*'):
        if file.is_file():
            shutil.copyfile(file, here/folder/file.name)
data = here / 'data'
for name in ('budget.csv','terms.csv'):
    shutil.copyfile(budget/name, data/name)
shutil.copyfile(budget/'meta.json',data/'budget_meta.json')
for name in ('bound4.csv','bound64.csv','dimensions.csv'):
    shutil.copyfile(limits/name,data/name)
d = cpu/'20261213_beam_modes_w80_i400_v2/primary'
def read(path, key='cost'):
    with np.load(path,allow_pickle=False) as f:
        return f[key]
arrays = {}
for size in [4,8,16,32,64]:
    for k in ('cost','hit','effort','peak'):
        arrays[f'neural{size}_{k}'] = np.mean([read(d/f'd{size}_s{seed}.npz',k) for seed in (113,227,331)],0)
        arrays[f'cov{size}_{k}'] = read(d/f'cov_16_lq_{size}.npz',k)
for key in ['lqr','gauss_16_lq']:
    arrays[key+'_cost'] = read(d/(key+'_64.npz'))
arrays['dual64'] = read(limits/'dual64.npz','lower_by_seed').mean(0)
cert = cpu/'20261213_lift_cert_s16_p4096_v1'
ident = 'd4_s0.36_c1.1'
arrays['grid_cost_4'] = read(cert/'tight33'/(ident+'.npz'))
arrays['dual4'] = read(cert/'tight33'/(ident+'.npz'),'dual_lower')
arrays['cov_cost_4'] = read(cert/'cov'/(ident+'.npz'))
for key in ['lqr','gauss','det']:
    arrays[key+'_cost_4'] = read(cert/'mpc'/ident/(key+'.npz'))
np.savez_compressed(data/'bounds_inputs.npz', **arrays)
