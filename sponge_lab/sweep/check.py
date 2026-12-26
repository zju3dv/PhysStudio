"""Audit solver reservoirs separately from reconstructed surfaces."""
import numpy as np, json, sys
from pathlib import Path
root=Path(sys.argv[1])
d=np.load(root/'motion.npz')
L=d['ledger']
M=d['pad']
j=d['flux']
assert np.isfinite(M).all() and np.isfinite(L).all()
assert (L[:126,3:5]==0).all()
assert M[:,:,:,0,2].min()>=-1e-5
assert np.diff(L[:,4]).min()>=0 and np.diff(L[:,1]).max()<=0
assert L[:,6].min()>0.
assert np.max(np.abs(L[:,1:5].sum(axis=1)-39.))<1e-9
assert np.max(np.abs(np.bincount(j[:,0].astype(int),weights=j[:,8],minlength=len(L))-L[:,3]))<1.e-9
assert len(L)==216
assert abs(L[-1,3])<1.e-9
clearance=np.maximum(14.-3.31-M[:,:,:,0,0].max(axis=(1,2))-.84,M[:,:,:,0,2].min(axis=(1,2))-6.85)
assert clearance.min()>=0.
out={'clearance_lower_bound_cm':float(clearance.min()),'lowest_base_cm':float(M[:,:,:,0,2].min()),'airborne_frames':np.nonzero(L[:,3]>1.e-8)[0].tolist(),'initial_mL':L[0,1],'pad_after_sweep_mL':L[96,2],'first_press_mL':L[176,4],'final_beaker_mL':L[-1,4],'retained_mL':L[-1,2],'max_reservoir_balance_error_mL':max(abs(L[:,7]))}
(root/'audit.json').write_text(json.dumps(out,indent=2))
print(out)

mins=[]
for i,jj,k in np.ndindex(2,2,2):
    slices=[slice(None),slice(i,20+i),slice(jj,16+jj),slice(k,8+k)]
    jac=[]
    for n in range(1,4):
        sel=slices.copy()
        sel[n]=slice(None)
        jac.append(np.diff(M.astype(float),axis=n)[tuple(sel)])
    determinants=np.linalg.det(np.stack(jac,axis=-1))
    mins.append(float(determinants.min()))
rmax=float(np.max(np.hypot(j[:,2]-14,j[:,3])))
assert min(mins)>0 and rmax<2.47
(root/'corners.json').write_text(json.dumps({'min_jacobian_corner_mL':mins,'max_parcel_offset_cm':rmax},indent=2))
