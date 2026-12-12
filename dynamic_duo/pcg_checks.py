"""Compare the CPU and CUDA linear solvers on identical recorded states."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from .fem import _kernel, FEM


def replay(run, index):
    cfg=json.loads((run/'config.json').read_text())
    with np.load(run/'static.npz') as f:
        geo=dict(f)
    with np.load(run/'frames'/f'{index:05d}.npz') as f:
        sample=dict(f)
    assert cfg['case']=='honey' and len(geo['rest'])>=1024
    def calc(cuda):
        os.environ['DUO_CUDA_PCG']=str(int(cuda))
        _kernel.cache_clear()
        shell=FEM(geo['rest'],geo['faces'],geo['pins'],density=cfg['fabric_density'],
                  stretch=cfg['stretch'],bend=cfg['bend'],damping=1.8,radius=cfg['spacing'],
                  mu=cfg['mu'],floor_z=0.)
        shell.x=sample['fem'].copy()
        shell.v=sample['fem_v'].copy()
        before=perf_counter()
        fn,ft,vb,hat,stats=shell.step(sample['x_internal'],sample['v'],cfg['spacing']**3*cfg['density'],
                                    cfg['h'],cfg['substeps'],sample['xhat'])
        return [shell.x,hat,fn,ft,vb],stats,perf_counter()-before
    a,sa,ta=calc(False)
    b,sb,tb=calc(True)
    _,_,tc=calc(True)
    diff={k:float(abs(x-y).max()) for k,x,y in zip(('fem_m','xhat_m','fn_N','ft_N','vb_mps'),a,b)}
    result=dict(sim=str(run),index=index,difference=diff,cpu=sa,gpu=sb,cpu_time=ta,
                gpu_first=tb,gpu_warm=tc)
    print(json.dumps(result,indent=2),flush=True)
    assert sa['converged'] and sb['converged'] and min(sa['contacts'],sb['contacts'])>0
    assert diff['fem_m']<cfg['h']*1e-2 and diff['xhat_m']<cfg['h']*1e-2
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('index',type=int)
    opts=parser.parse_args()
    replay(opts.run,opts.index)
