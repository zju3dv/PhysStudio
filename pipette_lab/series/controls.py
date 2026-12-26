"""Counterfactual runs using the unmodified production kernels."""
import os
import numpy as np
import warp as wp
from series import FRAMES, SUB, N, rack, stage
import channels
import capillary

def dosing(scale):
    controls = np.array([rack(i/SUB) for i in range((FRAMES-1)*SUB+1)],'f')
    controls[:,2:] *= scale
    cmd = wp.array(controls,dtype=float)
    s = wp.zeros((4,len(channels.FIELDS)),dtype=float)
    d = wp.zeros((4,8,5),dtype=float)
    for f in range(FRAMES-1):
        wp.launch(channels.cycle,4,[cmd,s,d,f*SUB+1,SUB])
    state = s.numpy()
    print('stroke scale',scale,'impacts',state[:,7].astype(int),'received uL',state[:,5])
    return int(state[:,7].sum()),float(state[:,5].sum())

def contact(lift,prime):
    controls = np.array([stage(i/SUB) for i in range((FRAMES-1)*SUB+1)],'f')
    controls[:,1] += lift
    controls[:,2] *= prime
    cmd = wp.array(controls,dtype=float)
    s = wp.zeros(len(capillary.FIELDS),dtype=float)
    radius = wp.zeros(N,dtype=float)
    aux = wp.zeros((N,2),dtype=float)
    for f in range(FRAMES-1):
        wp.launch(capillary.relax,1,[s,radius,aux,cmd,f*SUB+1,SUB])
    a = s.numpy()
    print('extra gap mm',lift,'stroke scale',prime,'deposits',int(a[2]),'contact',bool(a[8]))
    return int(a[2]),bool(a[8])

if __name__=='__main__':
    if os.getenv('WARP_CACHE_PATH'):
        wp.config.kernel_cache_dir = os.environ['WARP_CACHE_PATH']
    wp.init()
    with wp.ScopedDevice(os.getenv('PIPETTE_DEVICE','cuda:0').lower()):
        zero,half,full = [dosing(t) for t in (0.,.5,1.)]
        assert zero==(0,0.) and 0<half[0]<full[0]==12
        assert 0.<half[1]<full[1]
        assert contact(2.,1.)==(0,False)
        assert contact(0.,0.)==(0,False)
        assert contact(0.,.65)==(2,False)
        assert contact(0.,1.)==(2,True)
        print('Control runs passed.')
