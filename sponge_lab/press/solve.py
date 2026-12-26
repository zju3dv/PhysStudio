"""Reduced viscoelastic column solver. Units cm, s, mL and N."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter
import os
if os.getenv("WARP_CACHE_PATH"):
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
wp.init()

# Each vertical material column of closed numerical area A has two variables,
# its current thickness and strain rate. Prescribed no-slip horizontal drive.
@wp.kernel
def advance(h:wp.array(dtype=float),v:wp.array(dtype=float),X:wp.array(dtype=wp.vec2),ho:wp.array(dtype=float),vo:wp.array(dtype=float),reaction:wp.array(dtype=float),mode:int,drive:float,dt:float):
    k=wp.tid()
    p=X[k]
    H=h[k]
    u=v[k]
    strain=1.0-H/4.0
    # Relaxation, matrix stiffening in deep compression and shear coupling.
    acc=4.*(500.*strain+1020.*strain*strain*strain)-50.*u
    for j in range(4):
        b=k+1
        if j==1:
            b=k-1
        if j==2:
            b=k+25
        if j==3:
            b=k-25
        if b>=0 and b<1025:
            if wp.length(p-X[b])<0.4:
                acc+=1140.*(h[b]-H)+5.5*(v[b]-u)
    cap=drive
    if mode==1:
        x=p[0]+drive
        cap=4.0
        if wp.abs(x)<2.35:
            cap=wp.min(4.,5.78-2.*wp.sqrt(2.35*2.35-x*x))
    un=u+dt*acc
    hn=H+dt*un
    reaction[k]=0.
    if hn>cap:
        reaction[k]=(hn-cap)/(dt*dt)
        hn=cap
        un=(hn-H)/dt
    ho[k]=hn
    vo[k]=un

def smooth(t,a,b):
    w=np.clip((t-a)/(b-a),0,1)
    return w*w*(3-2*w)

def run(name,d,device='cuda:0'):
    roller=name=='roller'
    assert roller or name=='soak'
    d.mkdir(parents=True,exist_ok=False)
    wp.set_device(device)
    rng=np.random.default_rng(874)
    L,W=(13.,6.) if roller else (10.,8.)
    X,Y=np.meshgrid(np.linspace(-L/2,L/2,41),np.linspace(-W/2,W/2,25),indexing='ij')
    da=np.full_like(X,L*W/(40*24))
    da[[0,-1]]*=.5
    da[:,[0,-1]]*=.5
    coords=wp.array(np.c_[X.ravel(),Y.ravel()].astype('f'),dtype=wp.vec2)
    H=np.full_like(X,4.)
    h=[wp.array(H.astype('f').ravel(),dtype=float) for _ in range(2)]
    v=[wp.zeros_like(h[0]) for _ in range(2)]
    reaction=wp.zeros_like(h[0])
    # Press with a bonded backing plate or balanced, opposing roller contact.
    # Water is stored per column and only exchanged on the wetting interface
    # or on the outlet side of a pressure gradient.
    permeability=np.exp(.42*gaussian_filter(rng.normal(size=X.shape),1.4)*3)
    por=.79
    storage=da*por*(3.65 if roller else 0.)
    pool=8. if roller else 326.
    initial=pool+storage.sum()
    # Rounded inner rectangles.
    A,B,R,tx=(8.55,5.22,.78,-1.) if roller else (7.45,6.,1.,0.)
    area=4*A*B-(4-np.pi)*R*R
    floor=.43
    level=floor+pool/area
    jets=[]; bubbles=[]; records=[]; air=[]; impacts=[]
    states=[]; hist=[]; moist=[]; ledger=[]; log=[]
    # Release sites in front of the bottom roller and under the lifted pad.
    outlets=[(-2.12,-2.33),(-2.12,-1.4),(-2.12,-.76),(-2.12,.43),(-2.12,1.48),(-2.12,2.6)] if roller else [(-3.1,-2.57),(-1.,-3.2),(.41,-2.33),(2.34,-1.54),(-1.2,.42),(3.66,1.71)]
    retained=np.zeros(len(outlets))
    dt=1/576.
    step=3*dt
    prev=H.copy()
    for f in range(192):
        force=[]
        for j in range(24 if f else 1):
            t=(f-1+(j+1)/24)/24 if f else 0.
            top=11.08-6.65*smooth(t,.24,1.97)-3.20*smooth(t,2.,3.28)+3.20*smooth(t,3.67,5.04)+6.19*smooth(t,5.24,6.8)
            cx=-9.21+18.42*(t/8.-.067*np.sin(t*np.pi/4.)) if roller else 0.
            drive=float(cx if roller else top-floor)
            wp.launch(advance,1025,[h[0],v[0],coords,h[1],v[1],reaction,int(roller),drive,dt])
            h.reverse();v.reverse()
            if f and j%3!=2:continue
            H=h[0].numpy().reshape(X.shape).astype(float)
            force.append(np.sum(reaction.numpy().reshape(X.shape)*da)*.00063)
            # Shape in material coordinates. Small positive Poisson response.
            lower=7.25-H/2 if roller else top-H
            upper=7.25+H/2 if roller else np.full_like(X,top)
            rate=(H-prev)/step
            prev=H.copy()
            pore=por*da*np.maximum(.15,H-.18)
            if not roller:
                submerged=np.clip((level-lower)/.22,0,1)
                # Increased suction under decompression. Intake is capped by the
                # exposed water and available free pore volume.
                rate_in=permeability*(.276+1.7*np.maximum(0,rate)/np.maximum(H,.5))
                gain=np.maximum(0,pore-storage)*submerged*(-np.expm1(-step*rate_in))
                gain*=min(1.,pool/max(1.e-8,gain.sum()))
                storage+=gain
                pool-=gain.sum()
                limit=pore*(.524+.476*submerged)
                lost=np.maximum(0,storage-limit)*(-np.expm1(-step*np.where(submerged>.01,20.,2.55)*permeability))
                # Air ousted by compression, sampled as representative bubbles.
                gas=np.sum(da*np.maximum(0,-rate)*submerged*np.maximum(0,por-storage/np.maximum(.01,da*H)))
                for _ in range(rng.poisson(step*(gas*1.55+gain.sum()/step*.41))):
                    i=rng.integers(4)
                    u=rng.uniform(-1,1)
                    r=rng.uniform(.039,.151)
                    x=(5.45*(-1 if i==0 else 1)) if i<2 else u*5.
                    y=u*4. if i<2 else (4.44*(-1 if i==2 else 1))
                    bubbles.append([x,y,max(.61,lower.mean()+r),r,6+67*r,rng.uniform(0,6.28)])
                bubbles=[ [x+.023*np.cos(a+31*t),y+.016*np.sin(a+19*t),z+speed*step,r,speed,a] for x,y,z,r,speed,a in bubbles if z+speed*step<level ]
                pool+=np.sum(lost*submerged)
                drain=(lost*(1-submerged)).sum()
            else:
                # Outward Darcy-like drainage to the incoming wet face.
                lost=np.maximum(0,storage-pore)*(-np.expm1(-step*43.*permeability))
                drain=lost.sum()
            storage-=lost
            if drain>1e-10:
                weights=np.array([.48,1.53,.31,3.6,1.19,.51])*(.52+.46*np.cos(t*np.arange(9.,15.)+np.arange(6)*.75))
                if roller:
                    dy=Y[0,:,None]-np.array(outlets)[None,:,1]
                    branches=np.exp(-.8*dy*dy)
                    weights*=lost.sum(axis=0)@branches
                retained+=drain*weights/weights.sum()
            for m,(x,y) in enumerate(outlets):
                if retained[m]<.014*(1.+.57*np.sin(t*12+m)) and (drain>.00001 or retained[m]<.002):continue
                if roller:
                    # Outflow travels around the entry flank under gravity.
                    x=max(x,cx-L/2+.04)
                    x=min(x,-.04)
                    z=4.36+np.sqrt(max(0,2.35**2-x*x))+.059
                    vx=-12.-max(0,x+2.)*4.-8.7*np.sin(2.31*m+13.46*t)-5.*np.cos(21.34*t+2.7*m)
                    vz=-2.9
                else:
                    z=lower.mean()+.061
                    vx=1.47*np.cos(t*21.+m)
                    vz=-2.-min(12,drain*63.)
                jets.append([m,x,y+.044*np.sin(t*21.+m),z,vx,(3.31 if roller else 1.25)*np.sin(t*15.+m),vz,retained[m],t])
                retained[m]=0.
            inflight=[]
            for jet in jets:
                m,x,y,z,vx,vy,vz,vol,birth=jet
                if birth<t:
                    x+=step*vx; y+=step*vy
                    z+=step*(vz-.5*981.*step);vz-=981.*step
                    if roller:
                        r=np.hypot(x,z-4.36)
                        if r<2.405:
                            nx,nz=x/r,(z-4.36)/r
                            vn=min(0.,vx*nx+vz*nz)
                            vx=(vx-vn*nx)*.978
                            vz=(vz-vn*nz)*.978
                            x=nx*2.405;z=4.36+nz*2.405
                if z<=level:
                    assert abs(x-tx)<A-.3 and abs(y)<B-.4,(x,y)
                    pool+=vol; impacts.append([t,x,y,vol,abs(vz)])
                else:
                    inflight.append([m,x,y,z,vx,vy,vz,vol,birth])
            jets=inflight
            # Free-surface displacement. The moving pad excludes the water in
            # the fluid reservoir. Stored water is counted only inside the pad.
            if roller:level=floor+pool/area
            else:
                for _ in range(8):
                    level=floor+(pool+np.sum(np.clip(level-lower,0,H)*da))/area
            assert 0<H.min() and level< (1.98 if roller else 4.29)
            error=pool+storage.sum()+retained.sum()+sum(j[7] for j in jets)-initial
            assert abs(error)<1.e-7
        nodes=np.stack([X+cx,Y,lower,upper],axis=-1)
        states.append(nodes)
        hist.append([t,cx,top,level])
        moist.append(storage/(da*por*3.82))
        ledger.append([t,pool,storage.sum()+retained.sum(),sum(j[7] for j in jets),level,np.sum(da*H),H.min(),np.mean(force),error])
        air.extend([[f]+b for b in bubbles])
        records.extend([[f]+p for p in jets])
        if f%12==0:print(f,np.round(ledger[-1],4),flush=True)
    csv=np.array(ledger)
    assert csv[:,2].max() > 100
    assert (pool>140 if roller else csv[-1,2]>108)
    assert csv[:,3].max()>1 and len(jets)<5
    np.savez_compressed(d/'motion.npz',nodes=np.array(states,'f'),wet=np.array(moist,'f'),pose=hist,ledger=ledger,flux=records,air=np.array(air).reshape(-1,7),impacts=impacts,basin=[A,B,R,tx,floor],size=[L,W])
    meta=dict(case=name,frames=192,fps=24,warp=wp.__version__,device=str(wp.get_device()),substeps=24,seed=874,initial_ml=initial,final_collected_ml=pool,final_pad_ml=csv[-1,2],final_airborne_ml=csv[-1,3],peak_storage_ml=csv[:,2].max(),peak_airborne_ml=csv[:,3].max(),max_balance_error_ml=abs(csv[:,-1]).max(),min_thickness_cm=csv[:,6].min(),peak_contact_N=csv[:,7].max(),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(meta)
    (d/'check.json').write_text(json.dumps(meta,indent=2))
    np.savetxt(d/'ledger.csv',csv,delimiter=',',header='t,pool,pad,jet,level,padVolume,minThickness,force,error',comments='')

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("soak", "roller"))
    parser.add_argument("dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.case, args.dir, args.device)
