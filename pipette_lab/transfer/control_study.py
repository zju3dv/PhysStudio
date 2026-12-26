"""Keep the tool path, vary only the commanded jaw gap. Run after simulate.py."""
from pathlib import Path
import argparse, json
import numpy as np
import simulate
import warp as wp

def extract(directory):
    history=[];airborne=[]
    for file in sorted((directory/'states').glob('*.npz')):
        with np.load(file) as cache:
            history.append(cache['s'].astype(float))
            pieces=cache['drops']
            airborne.append(float(np.sum(pieces[(pieces[:,0]>0)&(pieces[:,5]<0),0])))
    a=np.array(history)
    assert len(a)==240
    total=a[:,7]+a[:,8]+a[:,2]+a[:,5]+airborne
    return dict(max_column_uL=float(max(a[:,2])),aspirated_uL=float(a[-1,12]),received_uL=float(a[-1,8]-a[0,8]),
        release_frames=(np.flatnonzero(np.diff(a[:,9])>0)+1).tolist(),landed=int(a[-1,10]),
        air_pressure_min_max_Pa=[float(min(a[:,4])),float(max(a[:,4]))],
        balance_max_uL=float(max(abs(total-total[0]))))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('recording',type=Path)
    parser.add_argument('--device', help='Default: device of the full run')
    parser.add_argument('--no-graph', action='store_true')
    args=parser.parse_args()
    dst=args.recording
    observed={'full':extract(dst)}
    device=args.device or json.loads((dst/'run.json').read_text())['device']
    command=simulate.motion
    wp.init()
    for label,end in [('open',0),('aspirate_only',112),('half_sequence',171)]:
        def modified(time):
            x,z,unused=command(time)
            return x,z,command(min(time,end))[2]
        d=dst/'controls'/label
        d.mkdir(parents=True,exist_ok=True)
        with wp.ScopedDevice(device):
            simulate.run(d,240,device,wp.get_device().is_cuda and not args.no_graph,track=modified)
        observed[label]=extract(d)
    (dst/'controls.json').write_text(json.dumps(observed,indent=2))
    print(observed)
    assert all(case['balance_max_uL'] < 0.02 for case in observed.values())
    assert observed['full']['landed']==6
    assert observed['half_sequence']['landed']==3
    assert observed['open']['max_column_uL'] < 15.
    assert observed['aspirate_only']['aspirated_uL'] > 280.
    assert observed['open']['landed']==0
    assert observed['aspirate_only']['landed']==0
    assert observed['full']['received_uL']>observed['half_sequence']['received_uL']>0
if __name__=='__main__':main()
