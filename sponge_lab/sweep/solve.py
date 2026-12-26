"""Forward porous pad model in centimeters, seconds and milliliters."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter
import os
if os.getenv("WARP_CACHE_PATH"):
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
wp.init()
F=24
NX,NY,NZ=21,17,9
BOX=np.array([10.,8.,4.])
BX=14.
BR=2.47
duration=9
SUB=24
DT=1/(F*SUB)
@wp.kernel
def pad(q:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),X:wp.array(dtype=wp.vec3),oi:wp.array(dtype=wp.vec3),ov:wp.array(dtype=wp.vec3),half:float,h:float,dt:float):
    a=wp.tid()
    x=q[a]
    u=v[a]
    r=X[a]
    acc=wp.vec3(0.,0.,-26.)-25.*u
    for d in range(27):
        i=d%3-1
        j=d//3%3-1
        k=d//9-1
        b=a+153*i+9*j+k
        if b>=0 and b<3213 and a!=b:
            re=wp.length(X[b]-r)
            if re<0.9:
                # Compaction of open cells reduces their stress-free length.
                rr=X[b]-r
                c=1.-half/5.
                re=wp.length(wp.vec3(rr[0]*(1.-.96*c),rr[1]*(1.+.04*c),rr[2]*(1.+.04*c)))
                e=q[b]-x
                le=wp.length(e)
                n=e/wp.max(le,0.0001)
                stiff=8500.
                if wp.length(rr)<0.55:
                    stiff=50500.
                acc=acc+n*(stiff*(le-re)+16.*wp.dot(v[b]-u,n))
    # Soft transverse confinement by the cellulose matrix.
    # Load a finite jaw patch. The overhanging edges can flare under compression.
    edge=wp.clamp((wp.abs(r[1])-2.3)/1.7,0.,1.)
    lip=wp.clamp((wp.abs(r[2]-.15)-.72)/1.36,0.,1.)
    c0=1.-half/5.
    axial=(half+(edge*edge*.53+lip*lip*.86)*c0)*r[0]/5.
    acc=acc+wp.vec3((axial-x[0])*5800.,(r[1]*(1.+.14*(1.-half/5.)*(1.-r[0]*r[0]/25.))-x[1])*5200.,(r[2]*(1.+.31*(1.-half/5.)*(1.-r[0]*r[0]/25.))-x[2])*3200.)
    un=u+dt*acc
    xn=x+dt*un
    if wp.abs(r[0])>4.95 and wp.abs(r[1])<=3. and wp.abs(r[2]-.15)<=1.1:
        xn[0]=r[0]*half/5.
        un[0]=0.
    if xn[2]<-h:
        xn[2]=-h
        un[2]=wp.max(0.,un[2])
    if xn[2]>h:
        xn[2]=h
        un[2]=wp.min(0.,un[2])
    oi[a]=xn
    ov[a]=un

def step(t,a,b):
    s=np.clip((t-a)/(b-a),0,1)
    return float(s*s*(3.-2.*s))
def pose(t):
    x=-16.+20.25*step(t,.47,3.56)+9.75*step(t,3.97,5.24)
    y=.19*np.cos((x+13)*.59)*(1-step(t,3.3,4.4))
    lift=1-step(t,0,.56)
    press=step(t,.42,.78)-step(t,3.34,3.7)
    z=2+lift*2.6-.42*press+11.7*step(t,3.45,4.71)+.46*step(t,7.8,9)
    squeeze=.245*step(t,4.96,5.68)+.443*step(t,5.24,6.91)-.127*step(t,6.96,7.24)+.24*step(t,7.24,7.94)-.801*step(t,8.03,8.94)
    return np.array([x,y,z]), 5*(1-squeeze), 1.58+(1-press)*.42+step(t,3.53,3.95)*3

def spill():
    x,y=np.meshgrid(np.arange(-12.,8.,.07),np.arange(-4.,4.,.07),indexing='ij')
    g=np.random.default_rng(92)
    field=np.full_like(x,-1.)
    for xc,yc,sx,sy in [(-6.9,.2,3.6,2.7),(-3.75,.38,3.1,2.1),(-.7,-.28,3.1,2.4),(2.9,.4,2.3,2.23)]:
        field=np.maximum(field,1-((x-xc)/sx)**2-((y-yc)/sy)**2)
    field+=.11*np.cos(2*x+2*y)*np.sin(2*y-x)+.019*np.sin(10*y-4*x)+.12*np.sin(2*x+3*y)
    for _ in range(61):
        r=g.uniform(.13,.39)
        field=np.maximum(field,r**1.8*(1-((x-g.uniform(-10.5,5.8))/r)**2-((y-g.uniform(-2.85,2.7))/r)**2))
    z=gaussian_filter(np.maximum(0,field)**.27,1.14)
    z*=39./(.07**2*z.sum())
    return x,y,z
def volume(q):
    c=np.stack([np.diff(q,axis=ax)[:20,:16,:8,:] for ax in range(3)],axis=-1)
    return np.linalg.det(c)
def run(dst,device):
    dst.mkdir(parents=True,exist_ok=False)
    wp.set_device(device)
    x,y,w=spill()
    w0=w.copy()
    ml=lambda a:float(a.sum()*.07**2)
    initial=ml(w)
    P=np.mgrid[-5.:5.:21j,-4.:4.:17j,-2.:2.:9j].transpose(1,2,3,0).astype('f')
    X=wp.array(P.reshape(-1,3),dtype=wp.vec3)
    q=[wp.clone(X),wp.clone(X)]
    v=[wp.zeros_like(X),wp.zeros_like(X)]
    bag=pool=0.
    jets=[]
    capillary=np.zeros(5)
    coords=[]
    puddles=[]
    levels=[]
    records=[]
    t=0
    emit=np.array([[-.133,-.46],[.17,.48],[.02,-.11],[.29,-1.33],[-.265,1.3]])
    for f in range(duration*F):
        for j in range(SUB if f else 1):
            t=(f-1+(j+1)/SUB)/F if f else 0.
            center,a,h=pose(t)
            wp.launch(pad,3213,[q[0],v[0],X,q[1],v[1],float(a),float(h),DT])
            q.reverse()
            v.reverse()
            if j%3!=2 and f:
                continue
            nodes=q[0].numpy().reshape(P.shape).astype(float)+center
            vols=volume(nodes)
            truevol=vols.sum()
            # Conservative clearance test, including the jaws and spout.
            if nodes[:,:,0,2].min()<6.85:
                assert nodes[:,:,0,0].max()+.84 < BX-3.31
            if t<5.25:
                assert not jets and pool==0
            dt=3*DT
            floor=nodes[:,:,0,2].min()
            if floor<1 and t<4:
                distance=np.maximum(np.abs(x-center[0])-a+.12,np.abs(y-center[1])-3.9)
                contact=np.clip(1-distance/.15,0,1)*np.clip((w-floor+.03)/.03,0,1)
                dw=w*(1-np.exp(-21*dt*contact))
                bag+=ml(dw)
                w-=dw
            # Compressive drainage. Bound water remains in the open-cell foam.
            retained=3.0+initial*np.clip((truevol/320.-.355)/.443,0,1)
            released=max(0.,bag-retained-capillary.sum())*(1.-np.exp(-dt*16.))
            bag-=released
            if released>1.e-9:
                # Flux-driven primary rivulet, competing branches and capillary drip sites.
                weights=np.array([.18,.17,.44,.08,.07])*np.array([max(0.,.66+np.cos(17*t)),max(0.,.67+np.cos(19*t+2)),1.+.42*np.sin(31*t),max(0.,np.cos(31*t)),max(0.,np.sin(32*t))])
                weights=weights/weights.sum()
                for m,(u,b) in enumerate(emit):
                    z=nodes[round((u+1)*10),round(b*2)+8,0,2]+.12
                    capillary[m]+=released*weights[m]
                    if m>=3 and capillary[m]<.039+.016*np.sin(t*32+m):
                        continue
                    if m<3 and capillary[m]<.007:
                        continue
                    dl=capillary[m]
                    capillary[m]=0.
                    jets.append([m,center[0]+u*a+.105*np.sin(t*23+m),center[1]+b+.12*np.cos(t*19+m),z,3.25*np.cos(t*26+m)-4*u,2.2*np.sin(18*t+m*4)-4*b,-5.-.40*released/dt-3.*np.sin(32*t+m),dl,t])
                bag+=released
                bag-=sum(p[7] for p in jets if p[8]==t)
            else:
                bag+=released
            nextjets=[]
            for p in jets:
                if p[8]<t:
                    p[1]+=dt*p[4]
                    p[2]+=dt*p[5]
                    p[3]+=dt*(p[6]-.5*dt*981)
                    p[6]-=dt*981
                if p[3] <= .36+pool/(np.pi*BR**2):
                    assert np.hypot(p[1]-BX,p[2])<BR
                    pool+=p[7]
                else:
                    nextjets.append(p)
            jets=nextjets
        flying=sum(p[7] for p in jets)
        total=ml(w)+bag+pool+flying
        assert abs(total-initial)<1.e-6
        assert vols.min()>0,(f,vols.min(),vols.max())
        coords.append(nodes)
        puddles.append(w.copy() if ml(w)>.0001 else np.zeros_like(w))
        levels.append([t,ml(w),bag,flying,pool,truevol,vols.min(),total-initial])
        records.extend([[f]+p for p in jets])
        if f%36==0:print(f,levels[-1],flush=True)
    np.savez_compressed(dst/'motion.npz',pad=np.array(coords,'f'),film=np.array(puddles,'f'),x=x,y=y,flux=records,ledger=levels)
    meta=dict(seed=92,frames=len(coords),units='cm,s,mL',fps=F,substeps=SUB,device=device,warp=wp.__version__,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),max_error_ml=np.max(np.abs(np.array(levels)[:,-1])),minimum_element_ml=np.min(np.array(levels)[:,6]),maximum_height_cm=w0.max(),initial_ml=initial,collected_ml=pool,retained_ml=bag,table_ml=ml(w))
    print(meta)
    (dst/'check.json').write_text(json.dumps(meta,indent=2))
    np.savetxt(dst/'ledger.csv',levels,delimiter=',',header='t,table,pad,jet,beaker,padVolume,minCell,error')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dir',type=Path)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    run(args.dir,args.device)
