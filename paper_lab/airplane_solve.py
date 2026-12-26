"""Constrained dart folding. All masses and generalized dynamics use SI units."""
import numpy as np
from pathlib import Path
import json, argparse
import os
import warp as wp
wp.init()
wp.config.enable_backward=False
wp.set_device(os.environ.get('PHYSSTUDIO_DEVICE','cuda:0'))

# Measured outwards from the nose-tail axis. Reserve a small seam at the centre.
A,B,W=np.radians([45.7,23.8,7.7])
FPS=24
N=360
SUB=40
GSM=80
limits=np.radians([180,180,180,180,84,74,74])
starts=[.38,1.92,3.57,5.28,7.06,9.34,11.02]
durations=[1.59,1.59,1.78,1.78,1.87,1.68,1.68]

def sheet():
    # Split each wedge exactly at all reflected creases and both tail corners.
    phi=sorted([W,np.arctan2(105,297),B,2*B-W,A,2*A-2*B+W,2*A-B,2*A-W,np.pi/2])
    rays=np.r_[-np.array(phi[::-1]),0.,phi]
    radius=np.minimum(105/np.maximum(1e-12,np.abs(np.sin(rays))),297/np.maximum(1.e-12,np.cos(rays)))
    uv=np.vstack(([0.,148.5],np.c_[radius*np.sin(rays),148.5-radius*np.cos(rays)]))
    tri=np.array([[0,i,i+1] for i in range(1,len(uv)-1)],dtype=np.int32)
    return uv,tri

def moments(uv,tri):
    x,y=uv.T
    t=148.5-y
    r=np.hypot(x,t)*.001
    phi=np.arctan2(abs(x),t)
    f=A-abs(A-phi)
    b=B-abs(B-f)
    s=[np.maximum(0,r*np.sin(phi-A)),np.maximum(0,r*np.sin(f-B)),r*np.sin(b),np.maximum(0,r*np.sin(b-W))]
    p,q,h=uv[tri].transpose(1,0,2)*.001
    mass=abs(np.cross(q-p,h-p))*.5*GSM*.001
    inertia=[]; gravity=[]
    for i,k in enumerate([0,0,1,1,2,3,3]):
        active=(np.sign(uv[tri,0].mean(1))==(-1 if i%2==0 else 1)) if i!=4 else np.ones(len(tri),bool)
        d=s[k][tri]
        # Exact first and second moments on each constant-density triangle.
        inertia.append(np.sum(mass*active*((d**2).sum(1)+d.sum(1)**2)/12.))
        gravity.append(9.81*np.sum(mass*active*d.mean(1)))
    return np.array(inertia),np.array(gravity)

@wp.kernel
def advance(program:wp.array2d(dtype=float),states:wp.array3d(dtype=float),sub:int,frames:int,dt:float,strength:float):
    j=wp.tid()
    t0=program[j,0]
    duration=program[j,1]
    cap=program[j,2]
    inertia=program[j,3]
    weight=program[j,4]
    q=float(0.)
    v=float(0.)
    impulse=float(0.)
    torque=float(0.)
    for n in range(frames):
        states[n,j,0]=q
        states[n,j,1]=v
        states[n,j,2]=torque
        states[n,j,3]=impulse
        for m in range(sub):
            t=float(n*sub+m)*dt
            u=(t-t0)/duration
            if u>0.:
                load=wp.smoothstep(0.,1.,u)
                # The invisible folding tool loads a damped torsion spring.
                # Its applied torque is distinct from the spring reaction.
                k=260.
                c=30.
                gravity=-weight*wp.cos(q)
                pre=0.13
                if j>=5:
                    gravity=weight*(0.20699*wp.cos(q)+0.96953*wp.sin(q))
                    pre=0.083
                if j==4:
                    pre=0.095
                motor=inertia*k*(cap+pre)*load*strength
                # Partial weight compensation while the tool holds the sheet.
                compensate=-gravity*0.90
                # Release the press into a lower bias once the spine and
                # wings have yielded. Paper remains clamped at the keel.
                if j>=4:
                    release=wp.smoothstep(1.02,1.28,u)
                    bias=1.362
                    if j>=5:
                        bias=1.095
                    motor=motor*(1.-release)+inertia*k*bias*release*strength
                torque=motor+compensate
                v+=dt*((torque+gravity)/inertia-c*v-k*q)
                q+=dt*v
                if q>cap:
                    impulse+=inertia*wp.max(v,0.)
                    q=cap
                    v=0.
                if q<0.:
                    q=0.
                    v=0.

@wp.func
def bend(v:wp.vec3,a:float,theta:float):
    ax=wp.vec3(wp.sin(a),-wp.cos(a),0.)
    return wp.cos(theta)*v+wp.sin(theta)*wp.cross(ax,v)+(1.-wp.cos(theta))*wp.dot(ax,v)*ax

@wp.kernel
def fold(material:wp.array(dtype=wp.vec2),q:wp.array3d(dtype=float),a:float,b:float,w:float,xyz:wp.array2d(dtype=wp.vec3)):
    i,j=wp.tid()
    x=material[j][0]
    side=int(0)
    sign=float(-1.)
    if x>0.:
        side=1
        sign=1.
    v=wp.vec3(wp.abs(x),material[j][1]-148.5,0.)
    # The first two stations remain clamped in hard contact for the next fold.
    if v[0]*wp.cos(a)+v[1]*wp.sin(a)>0.:
        v=bend(v,a,q[i,side,0])
    if v[0]*wp.cos(b)+v[1]*wp.sin(b)>0.:
        v=bend(v,b,q[i,2+side,0])
    if v[0]*wp.cos(w)+v[1]*wp.sin(w)>0.:
        v=bend(v,w,-q[i,5+side,0])
    v=bend(v,0.,q[i,4,0])
    xyz[i,j]=wp.vec3(sign*v[0],148.5+v[1],v[2])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('run')
    args=p.parse_args()
    out=Path(args.run)
    out.mkdir(exist_ok=False,parents=True)
    uv,tri=sheet()
    inertia,weight=moments(uv,tri)
    program=wp.array(np.array([starts,durations,limits,inertia,weight]).T.copy(),dtype=float)
    def sim(sub,scale):
        buffer=wp.empty((N,7,4),dtype=float)
        wp.launch(advance,7,inputs=[program,buffer,sub,N,1./(FPS*sub),scale])
        return buffer
    sol=sim(SUB,1.)
    st=sol.numpy()
    xyz=wp.empty((N,len(uv)),dtype=wp.vec3)
    wp.launch(fold,(N,len(uv)),inputs=[wp.array(uv,dtype=wp.vec2),sol,A,B,W,xyz])
    x=xyz.numpy()
    np.savez_compressed(out/'states.npz',xyz=x,tri=tri,uv=uv,angle=st[:,:,0],velocity=st[:,:,1],torque=st[:,:,2],
                        reaction_impulse=st[:,:,3],fps=FPS,starts=starts,durations=durations,limits=limits,
                        creases=[A,B,W],inertia=inertia,gravity_scale=weight)
    refined=sim(SUB*2,1.).numpy()
    weak=sim(SUB,.65).numpy()
    def area(p):
        a,b,c=p[:,tri].transpose(2,0,1,3).astype(float)
        return np.linalg.norm(np.cross(b-a,c-a),axis=-1)*.5
    report=dict(gpu=wp.get_device().name,warp=wp.__version__,fps=FPS,frames=N,substeps=SUB,density_g_m2=GSM,
                mass_g=GSM*210*297*1.e-6,final_degrees=np.degrees(st[-1,:,0]).tolist(),peak_degrees=np.degrees(st[:,:,0].max(0)).tolist(),
                peak_speed_rad_s=float(np.max(abs(st[:,:,1]))),min_z_mm=float(x[:,:,2].min()),
                max_area_error_mm2=float(abs(area(x).sum(1)-210*297).max()),
                max_substep_change_rad=float(abs(refined[:,:,0]-st[:,:,0]).max()),
                weak_press_65pct_peak_degrees=np.degrees(weak[:,:,0].max(0)).tolist(),
                inertia_kg_m2=inertia.tolist(),weight_N_m=weight.tolist())
    print(json.dumps(report,indent=2))
    (out/'physics.json').write_text(json.dumps(report,indent=2))
    assert report['max_area_error_mm2']<.1 and report['min_z_mm']>-.01
    assert (st[:-1,:4,0].max(0)>3.14158).all()
    assert report['max_substep_change_rad']<.01
if __name__=='__main__':main()
