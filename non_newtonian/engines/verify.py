"""Replay diagnostics, independent of CUDA. Use --states for full file checks."""
import argparse
import json
from pathlib import Path
import numpy as np

def intervals(condition):
    switches=np.diff(np.r_[0,np.asarray(condition,int),0])
    return np.stack((np.flatnonzero(switches>0),np.flatnonzero(switches<0)-1),axis=1).tolist()

def pipe_audit(r,rows):
    s=dict(zip(r['columns'],rows.T))
    assert (s['boundary_hits']==0).all() and (s['speed_limits']==0).all()
    Q=s['Q_mm3_s']
    P=s['gauge_Pa']
    volume=s['volume_mm3']
    mass=s['material_volume_mm3']
    surface=s['mesh_volume_mm3']
    assert np.all(Q>=0.) and Q[-1]<.1 and np.all(np.diff(volume)>=0.)
    expected=2 if r['scene']=='ketchup' else 1
    active=intervals(Q>.02*Q.max())
    assert len(active)==expected
    R,L=r['chamber']['geometry'][-2:]
    mat=r['material']
    Y,K,n=mat['yield_Pa'],mat['K'],mat['n']
    assert np.all(Q[P<2*L*Y/R]==0.)
    # Independent antiderivative of the continuous radial outlet integral.
    wall=P*R/(2*L)
    a=np.maximum(wall-Y,0.)
    m=1./n
    exact=np.pi*R**3*(a/K)**m*a*(a*a/(3+m)+2*Y*a/(2+m)+Y*Y/(1+m))/np.maximum(wall,1.e-6)**3
    err=np.max(np.abs(Q-exact))/Q.max()
    assert err<.015
    ledger=np.max(abs(volume-mass))
    assert ledger<.505*r['volume_per_particle']
    assert s['wet_count'][-1]>0 and s['mean_plastic'][-1]>.05
    steady=mass>.1*mass[-1]
    bias=surface[steady]/mass[steady]-1.
    assert np.max(abs(bias))<.08, np.max(abs(bias))
    assert abs(bias[-1])<.04, bias[-1]
    assert s['foot_x_mm'][-1]>(13. if expected==1 else 55.)
    return dict(active_frames=active,first_bed_contact=int(np.flatnonzero(s['wet_count']>0)[0]),
                discharged_mm3=volume[-1],peak_rate_mm3_s=Q.max(),analytical_pipe_error_fraction=err,
                peak_wall_shear_per_s=s['wall_shear_per_s'].max(),mass_balance_max_error_mm3=ledger,
                apparent_viscosity_Pa_s_at_1_and_100_per_s=[Y+K,(Y+K*100**n)/100],
                reconstruction_peak_abs_bias_above_10_percent=float(max(abs(bias))),
                reconstruction_final_bias=float(bias[-1]),final_contact_extent_mm=[s['foot_x_mm'][-1],s['foot_y_mm'][-1]],
                final_mean_plastic_strain=s['mean_plastic'][-1])

def impact_audit(r,s):
    t=r['sample_time_s']
    assert len(t)==len(s) and np.all(np.diff(t)>0)
    assert abs(t[-1]-143./96.)<r['dt']
    z=s[:,:,0]
    contacts=intervals(z[:,1]>0.)
    assert len(contacts)==3
    assert all(b-a>4 and s[b,1,1]<0. for a,b in contacts)
    force=s[-1,:,3]
    depth=s[-1,:,4]
    assert force[1]>max(force[0],force[2]) and depth[1]<depth[0]<depth[2]
    assert np.all((s[:,:,7]>=0.) & (s[:,:,7]<1.001)) and s[:,2,7].max()==0.
    assert r['max_volume_error_mm3']<5.
    h=np.asarray(r['heights'])
    assert abs(h[:,:2,2]).max()<10.
    return dict(contact_frames=contacts,peak_force_N=force.tolist(),peak_depth_mm=depth.tolist(),
                max_volume_error_mm3=r['max_volume_error_mm3'],impact_peak_mm=h[:,1,0].max(),
                impact_trough_mm=h[:,1,1].min(),max_wall_elevation_mm=h[:,:2,2].max(),
                peak_network=s[:,:,7].max(axis=0).tolist())

def check_states(folder,r):
    for f in range(144):
        with np.load(folder/f'{f:04d}.npz') as d:
            assert all(np.isfinite(v).all() for v in d.values()),f
            if r['scene']=='oobleck':
                assert np.all(np.diff(d['surface_r'])>0.)
                assert d['surface_z'].shape==(3,len(d['surface_r']))
                assert np.allclose(d['state'],r['samples'][f])
                continue
            V=d['verts']
            faces=d['faces']
            assert V.shape==(len(d['dye']),3)
            assert len(d['x'])==int(r['samples'][f][5])
            assert ((d['dye']>=0.) & (d['dye']<=1.)).all()
            if len(faces):
                assert faces.min()>=0 and faces.max()<len(V)
                A,B,C=V[faces].astype(np.float64).transpose(1,0,2)
                vol=np.einsum('ij,ij->',A,np.cross(B,C))/6.
                assert np.isclose(vol,r['samples'][f][10],atol=1.e-6)
                assert V[:,2].min()>-.086

def verify(folder,full):
    r=json.loads((folder/'metrics.json').read_text())
    s=np.asarray(r['samples'])
    assert len(s)==r['frames']==144 and r['fps']==24 and np.isfinite(s).all()
    assert r['device']=='cuda:0'
    if full:
        check_states(folder,r)
    metrics=impact_audit(r,s) if r['scene']=='oobleck' else pipe_audit(r,s)
    return dict(scene=r['scene'],states_checked=full,**metrics)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--states',action='store_true')
    args=parser.parse_args()
    for folder in args.folders:
        print(json.dumps(verify(folder,args.states),indent=2))
