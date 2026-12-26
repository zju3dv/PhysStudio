"""Validate the default 240-frame shot without requiring Blender or Warp."""
import argparse
import json
import struct
import zlib
from pathlib import Path
import numpy as np
from model import (AREA, CAP, CUP_X, DX, FIELDS, HZ, STEPS, N, MAX_DROPS,
                   FPS, PLATE_Z, PLATE_HALF, EDGE, DROP_THRESHOLD, motion, column)


def png_size(path):
    """Check framing, chunk lengths and CRCs before video encoding."""
    with path.open('rb') as stream:
        if stream.read(8)!=b'\x89PNG\r\n\x1a\n':
            raise ValueError(f'Invalid PNG signature in {path}')
        size = None
        pixels = False
        while True:
            header = stream.read(8)
            if len(header)!=8:
                raise ValueError(f'Truncated PNG in {path}')
            length,kind = struct.unpack('>I4s',header)
            if length>path.stat().st_size:
                raise ValueError(f'Invalid chunk size in {path}')
            data = stream.read(length)
            if stream.read(4)!=struct.pack('>I',zlib.crc32(data,zlib.crc32(kind))):
                raise ValueError(f'Corrupt PNG chunk in {path}')
            if kind==b'IHDR':
                size = struct.unpack('>II',data[:8])
            if kind==b'IDAT' and length:
                pixels = True
            if kind==b'IEND':
                if not pixels or not size or not min(size):
                    raise ValueError(f'Invalid PNG contents in {path}')
                return size


def check(recording, check_images=False):
    run = json.loads((recording/'run.json').read_text())
    if run['frames']!=240 or run['fields']!=FIELDS:
        raise ValueError('Expected a complete 240-frame run with the current state schema')
    if (run['fps'],run['physical_hz'],run['substeps']) != (FPS,HZ,STEPS):
        raise ValueError('Incompatible sample rate')
    with np.load(recording/'mesh.npz') as m:
        tri = m['tri']
        rest = m['rest']
    states, flights, peaks, balances, gas_errors, geom_errors, dc, widths = [],[],[],[],[],[],[],[]
    # The shoulders of a long cylinder remain wide even at full compression.
    band = abs(rest[:,2]-PLATE_Z) < 1.
    center, depth, penetration = [], [], []
    if not np.all(tri[-32:,2]==len(rest)-1) or not np.all(rest[tri[-32:],2]==0):
        raise ValueError('Expected the last 32 triangles to close the port')
    flight_frames = np.zeros(MAX_DROPS,int)
    errors = []
    image_size = None
    def require(condition, message):
        if not condition:
            errors.append(message)
    for frame in range(run['frames']):
        with np.load(recording/'states'/('%04d.npz'%frame)) as cache:
            s = cache['s'].astype(float)
            drops = cache['drops'].astype(float)
            h = cache['h'].astype(float)
            x = cache['x'].astype(float)
            t = float(cache['t'])
            pose = cache['pose']
            require(np.allclose(pose,motion(frame+3/STEPS),rtol=0.,atol=1.e-5),
                    f'Unexpected tool pose at {frame}')
            require(s.shape==(len(FIELDS),) and cache['v'].shape==rest.shape
                    and cache['w'].shape==(2,N,N),f'Invalid state dimensions at {frame}')
            require(cache['frame']==frame and abs(t-(frame+4/STEPS)/HZ)<1.e-6,
                    f'Frame index/time mismatch at {frame}')
            require(x.shape==rest.shape and h.shape==(2,N,N) and drops.shape==(MAX_DROPS,6),
                    f'Invalid array dimensions at {frame}')
            for key in cache.files:
                if not np.isfinite(cache[key]).all():
                    raise ValueError(f'Nonfinite {key} at frame {frame}')
        a,b,c = x[tri].transpose(1,0,2)
        geom_errors.append(abs((a*np.cross(b,c)).sum()/6-s[0]))
        widths.append(np.ptp(x[:,0]))
        center.append(np.ptp(x[band,0]))
        depth.append(np.ptp(x[band,1]))
        offset = np.maximum(abs(x[:,2]-PLATE_Z)-PLATE_HALF,0.)
        penetration.append(max(0.,np.max(abs(x[:,0])-pose[2]-EDGE*offset**2)))
        require(np.array_equal(x[:32],rest[:32]),f'Port moved at {frame}')
        flying = (drops[:,0]>0)&(drops[:,5]<0)
        released = drops[:,0]>0
        landed = released&~flying
        flight_frames += flying
        require(int(s[9])==released.sum() and int(s[10])==landed.sum(),f'Drop count at {frame}')
        require(np.all(drops[flying,3]<0) and np.all(abs(drops[released,1]-CUP_X)<1.),
                f'Drop position or velocity at {frame}')
        require(np.all(drops[landed,5]<=t) and np.all(drops[released,4]<=t),f'Drop clock at {frame}')
        if frame:
            require(abs(s[8]-states[0][8]-drops[landed,0].sum())<0.02,
                    f'Receiver volume at {frame}')
        states.append(s)
        flights.append(drops[flying,0].sum())
        peaks.append(abs(h[1]).max())
        dc.append(abs(h.sum(axis=(1,2))).max()*DX**2)
        gas_errors.append(abs(101325.*(s[1]/(s[0]+CAP-s[2])-1.)-s[4]))
        balances.append(s[7]+s[8]+s[2]+s[5]+flights[-1])
        if check_images:
            png = recording/'frames'/('%04d.png'%frame)
            width,height = png_size(png)
            if image_size is None:
                image_size = (width,height)
            require(width==height and image_size==(width,height),f'PNG size at {frame}')
    a = np.array(states)
    v = drops[released,0]
    time_out = drops[released,4]
    time_in = drops[released,5]
    drift = np.max(abs(np.array(balances)-balances[0]))
    received = a[-1,8]-a[0,8]
    require(drift<0.02,'Global liquid balance exceeds 0.02 uL')
    require(max(dc)<0.02,'Wave height has a nonzero mean')
    require(max(gas_errors)<0.1,'Pressure-volume relation')
    require(max(geom_errors)<0.5,'Mesh and gas volumes disagree')
    gas_drift = np.ptp(a[:,1]+a[:,16])
    hold = a[83:120]
    require(gas_drift<0.02 and np.all(a[30:,11]==0.),'Gas inventory or seal')
    require(np.ptp(a[:,7]+a[:,12])<0.02,'Donor ledger')
    require(center[20]<0.75*center[0] and center[75]>0.97*center[0]
            and depth[20]>1.1*depth[0] and center[-1]<0.75*center[0],'Squeeze/rebound')
    require(max(penetration)<0.05 and a[20,13]>0 and a[100,13]==0,'Plate contact')
    require(a[:,15].min()>0.7 and a[:,14].max()<1.4,'Shell distortion')
    require(a[:,4].min()<-200 and a[:,4].max()>50,'Missing pressure reversal')
    require(300<a[:,2].max()<CAP and a[:,2].min()>=0 and a[:,5].min()>=0,'Column limits')
    require(hold[:,2].min()>300 and np.ptp(hold[:,2])<0.2 and hold[:,4].max()<-200
            and np.ptp(hold[:,4])<5 and a[:120,5].max()<1. and a[:120,9].max()==0,
            'Premature loss or pressure drift during travel')
    require(np.all(np.diff(a[:,8])>=0) and abs(received-v.sum())<0.02,'Receiver ledger')
    require(len(v)==6 and a[-1,10]==6 and received>6*DROP_THRESHOLD,'Expected six landed drops')
    if len(v)==6:
        phase = time_out*HZ-(119+18*np.arange(6))
        require(np.all((phase>=0)&(phase<18)),'Expected one release per stroke')
    require(np.all((time_in-time_out>0.035)&(time_in-time_out<0.11)),'Flight time')
    require(np.all(np.diff(time_out)>0.18) and np.all(flight_frames[released]>=2),'Drop separation')
    require(np.all((v>DROP_THRESHOLD-2.)&(v<1.45*DROP_THRESHOLD)),'Dose range')
    require(0.7<max(peaks)<5 and max(peaks[:120])<1e-4,'Impact wave response')
    # Count transitions give the actual first visible frames even for events
    # within one floating-point tick of the sample boundary.
    release_frames = np.flatnonzero(np.diff(a[:,9],prepend=0)>0)
    impact_frames = np.flatnonzero(np.diff(a[:,10],prepend=0)>0)
    require(len(release_frames)==len(impact_frames)==6,'Distinct event frames')
    for f in impact_frames:
        require(0<=f<238 and max(peaks[f:f+3])>0.45,f'Missing impact at {f}')
    report = dict(passed=not errors,errors=errors,device=run['device'],frames=len(states),
                  max_balance_error_uL=drift,peak_column_uL=a[:,2].max(),
                  donor_loss_uL=a[0,7]-a[-1,7],received_uL=received,
                  receiver_rise_mm=received/AREA,residual_column_uL=a[-1,2],pendant_uL=a[-1,5],
                  drop_volumes_uL=v.tolist(),airborne_samples=flight_frames[released].tolist(),
                  release_frames=release_frames.tolist(),
                  impact_frames=impact_frames.tolist(),
                  gauge_range_Pa=[a[:,4].min(),a[:,4].max()],max_pressure_error_Pa=max(gas_errors),
                  hold_gauge_Pa=[hold[:,4].min(),hold[:,4].max()],
                  hold_column_mm=column(hold[:,2].mean()),hold_column_uL=hold[:,2].mean(),
                  max_gas_inventory_drift_uL=gas_drift,max_penetration_mm=max(penetration),
                  grip_width_range_mm=[min(center),max(center)],max_grip_depth_mm=max(depth),
                  peak_total_contact_N=a[:,13].max()*1.e-6,
                  shell_width_range_mm=[min(widths),max(widths)],min_area_ratio=a[:,15].min(),
                  peak_stretch=a[:,14].max(),max_shell_volume_lag_uL=max(geom_errors),
                  peak_wave_mm=max(peaks),max_wave_mean_volume_uL=max(dc))
    if check_images:
        report['image_size'] = image_size
    result = json.dumps(report,indent=2)
    (recording/'validation.json').write_text(result+'\n')
    print(result)
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--images',action='store_true')
    args = p.parse_args()
    check(args.out,args.images)
