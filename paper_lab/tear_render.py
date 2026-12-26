"""Deterministic area-light ray tracer and mm-scale paper materials."""
import numpy as np
from pathlib import Path
import os, sys, time
import warp as wp
from PIL import Image
from scipy.ndimage import zoom,gaussian_filter1d
wp.init()
wp.set_device(os.environ.get('PHYSSTUDIO_DEVICE','cuda:0'))
wp.config.enable_backward=False

@wp.func
def sat(a:float):
    return wp.clamp(a,0.,1.)

@wp.func
def sqr(a:float):
    return a*a

@wp.func
def cell(a:float,b:float):
    return a-b*wp.floor(a/b+0.5)

@wp.func
def emboss(x:float,y:float):
    # Diamond quilting with small oval indentations, floral two-line border.
    d=118.-wp.max(wp.abs(x),wp.abs(y))
    u=cell(0.707107*(x+y),4.8)
    v=cell(0.707107*(x-y),4.8)
    q=sqr(u)*1.1+sqr(v)*2.3
    h=-0.25*wp.exp(-1.35*q)+0.085*wp.cos(1.31*u)*wp.cos(1.31*v)
    if d<21.:
        l=wp.min(wp.abs(x),wp.abs(y))
        z=cell(l,13.2)
        r=d-11.5
        flower=wp.sqrt(z*z+r*r)-3.25-1.35*wp.cos(wp.atan2(z,r)*5.)
        border=wp.abs(wp.abs(r)-7.1)
        h=0.34*wp.exp(-1.45*flower*flower)-0.27*wp.exp(-1.4*(z*z+r*r))+0.28*wp.exp(-1.55*border*border)
        h-=0.21*wp.exp(-1.6*(sqr(cell(l,2.2))+sqr(wp.abs(r)-8.8)))
    return h

@wp.func
def hit(mesh:wp.uint64,o:wp.vec3,d:wp.vec3,dist:float):
    t=float(0.);u=float(0.);v=float(0.)
    sign=float(0.);norm=wp.vec3(0.);idx=int(0)
    if wp.mesh_query_ray(mesh,o,d,dist,t,u,v,sign,norm,idx):
        return t
    return float(-1.)

@wp.func
def fetch(image:wp.array2d(dtype=wp.vec3),x:float,y:float):
    w=image.shape[1]
    h=image.shape[0]
    X=(x-wp.floor(x))*float(w)
    Y=(y-wp.floor(y))*float(h)
    u=int(X)%w
    v=int(Y)%h
    a=X-wp.floor(X)
    b=Y-wp.floor(Y)
    r=(u+1)%w
    l=(v+1)%h
    return ((1.-a)*image[v,u]+a*image[v,r])*(1.-b)+((1.-a)*image[l,u]+a*image[l,r])*b

@wp.func
def sample_surface(mesh:wp.uint64,ns:wp.array(dtype=wp.vec3),uv:wp.array(dtype=wp.vec3),
                o:wp.vec3,d:wp.vec3,style:int,plastic:float,seed:wp.uint32,rays:int,wood:wp.array2d(dtype=wp.vec3),wn:wp.array2d(dtype=wp.vec3),pn:wp.array2d(dtype=wp.vec3)):
    t=float(0.);u=float(0.);v=float(0.)
    sign=float(0.);norm=wp.vec3(0.);idx=int(0)
    floor_t=(-0.245-o[2])/d[2]
    p=o+floor_t*d
    n=wp.vec3(0.,0.,1.)
    grain=wp.randf(seed)-0.5
    paper=wp.mesh_query_ray(mesh,o,d,floor_t,t,u,v,sign,norm,idx)
    albedo=wp.vec3(0.)
    gloss=float(0.)
    shine=float(0.)
    material=int(0)
    if paper:
        p=o+t*d
        i=wp.mesh_get_index(mesh,idx*3)
        j=wp.mesh_get_index(mesh,idx*3+1)
        k=wp.mesh_get_index(mesh,idx*3+2)
        n=wp.normalize(u*ns[i]+v*ns[j]+(1.-u-v)*ns[k])
        if wp.dot(n,d)>0.:
            n=-n
        coords=u*uv[i]+v*uv[j]+(1.-u-v)*uv[k]
        x=coords[0]; y=coords[1]
        albedo=wp.vec3(0.843,0.823,0.784)
        tex=fetch(pn,x*0.004+0.5,y*0.00682+0.5)
        relief=0.32
        if style==2:
            relief=0.66
        n=wp.normalize(n+wp.vec3(tex[0],tex[1],0.)*relief)
        if coords[2]>4.:
            material=int(coords[2]+0.5)

        if style==1:
            albedo=wp.vec3(0.812,0.837,0.867)
            # Printed millimetre grid on drafting stock with a narrow unprinted margin.
            if wp.abs(x)<95. and wp.abs(y)<137.:
                minor=wp.min(wp.abs(cell(x,5.)),wp.abs(cell(y,5.)))
                major=wp.min(wp.abs(cell(x,25.)),wp.abs(cell(y,25.)))
                ink=0.41*wp.exp(-sqr(minor/0.080))+0.46*wp.exp(-sqr(major/0.137))
                albedo-=wp.vec3(0.62,0.32,0.13)*ink
            if wp.abs(x)>94. and wp.abs(x)<99. and wp.abs(y)<137.:
                if wp.abs(cell(y,5.))<0.083 and wp.abs(x)<96.8:
                    albedo*=0.29
        fuzz=0.013
        if style==0:
            crease=coords[2]*wp.exp(-wp.abs(wp.abs(x)-76.5)*1.45)
            albedo*=1.-0.26*crease
            xt=wp.abs(x)-137.
            yt=wp.abs(y)-94.
            if wp.max(wp.abs(xt),wp.abs(yt))<3.5 and wp.min(wp.abs(xt),wp.abs(yt))<0.12:
                albedo*=0.22
            if wp.abs(wp.sqrt(sqr(xt)+sqr(yt))-1.65)<0.10:
                albedo*=0.32
        if style==2:
            fuzz=0.045
            dx=(emboss(x+0.15,y)-emboss(x-0.15,y))*2.02
            dy=(emboss(x,y+0.15)-emboss(x,y-0.15))*2.02
            albedo=wp.vec3(0.927,0.836,0.724)*(1.+0.34*emboss(x,y))
            n=wp.normalize(n+wp.vec3(-dx,-dy,0.))
        mat=wp.noise(wp.uint32(473),wp.vec2(x*1.74,y*1.89))+0.52*wp.noise(wp.uint32(171),wp.vec2(x*0.53,y*0.87))
        albedo*=1.+fuzz*(grain+mat)+tex[2]*relief*0.125
        if style!=0:
            albedo+=wp.vec3(0.18)*coords[2]
        if material>0:
            albedo=wp.vec3(0.78,0.737,0.66)
            if material==9:
                albedo=wp.vec3(0.93,0.9,0.85)
            if material==10:
                albedo=wp.vec3(0.020,0.112,0.074)
                gloss=0.18
                shine=72.
                if wp.abs(y-126.)<0.6 or wp.abs(y-128.)<0.33:
                    albedo=wp.vec3(0.72,0.48,0.17)
            if material==11:
                albedo=wp.vec3(0.66,0.401,0.202)*(1.+0.19*wp.noise(wp.uint32(81),wp.vec2(x*9.,y*0.53)))
            if material==12:
                albedo=wp.vec3(0.029,0.028,0.034)
                gloss=0.34
                shine=40.
            if material==13:
                albedo=wp.vec3(0.48,0.31,0.105)*(0.84+0.16*wp.cos(y*7.8))
                gloss=1.45
                shine=48.
            if material==14:
                albedo=wp.vec3(0.38,0.09,0.051)
            if material==20:
                albedo=wp.vec3(0.73,0.68,0.58)
                if wp.abs(y-3.2)<0.25:
                    albedo=wp.vec3(0.16,0.26,0.25)
                gloss=0.63
                shine=148.
            if material==21:
                n=wp.vec3(0.,0.,1.)
                dist=wp.sqrt(sqr(p[0]+163.)+sqr(p[1]-192.))
                edge=wp.smoothstep(26.,35.,dist)
                glint=wp.exp(-sqr((p[1]-210.)/7.))*wp.exp(-sqr((p[0]+176.)/16.))
                albedo=wp.vec3(0.063,0.019,0.006)+wp.vec3(0.189,0.084,0.017)*edge+wp.vec3(0.34,0.367,0.42)*glint

                gloss=0.46
                shine=72.
    else:
        x=(0.45+0.086*float(style))+(p[0]*0.24+p[1]*0.97)/965.
        y=0.56+(p[0]*0.97-p[1]*0.24)/965.
        col=fetch(wood,x,y)
        woodb=fetch(wn,x,y)
        n=wp.normalize(wp.vec3(woodb[1],woodb[0],1.))
        albedo=col
        gloss=0.14+woodb[2]*0.035
        shine=4.5+woodb[2]*9.
    light=wp.normalize(wp.vec3(-0.78,0.91,0.666))
    direct=float(0.0)
    env=float(0.)
    offset=wp.randf(seed)*6.283185
    # Stratified broad key and ambient occlusion over a cosine-weighted hemisphere.
    org=p+0.037*n
    for s in range(rays):
        phi=offset+float(s)*2.39996
        r=wp.sqrt((float(s)+0.5)/float(rays))
        a=r*wp.sin(phi)
        b=r*wp.cos(phi)
        L=wp.normalize(light+wp.vec3(0.32*a,0.28*b,0.22*a))
        shadow=hit(mesh,org,L,550.)
        if shadow<0.:
            direct+=wp.max(0.,wp.dot(n,L))
        elif paper:
            direct+=0.127*wp.max(0.,wp.dot(n,L))
        if s%2==0:
            V=wp.normalize(n+wp.vec3(2.*a*wp.sqrt(1.-r*r),2.*b*wp.sqrt(1.-r*r),1.-2.*r*r))
            occ=hit(mesh,org,V,65.)
            if occ>0.:
                env+=2.*sqr(1.-occ/65.)
    # A warm rectangular window and cooler room bounce. The broad mullion
    # penumbras project into world space and track the lifted paper.
    shadow_v=p[1]+0.377*p[0]+0.7*p[2]
    shadow_u=p[0]-0.32*p[1]-1.48*p[2]
    window=0.83+0.14*wp.tanh(0.009*(p[1]-0.8*p[0]))
    window-=0.34*wp.smoothstep(68.,192.,-shadow_v)+0.22*wp.exp(-sqr((shadow_u-137.)/32.))
    window+=0.115*wp.exp(-sqr((shadow_v-91.)/52.))
    ambient=(0.245+0.075*n[2])*(1.-0.82*env/float(rays))
    diff=1.56*window*direct/float(rays)
    tint=wp.vec3(1.02,1.,0.966)*diff+wp.vec3(0.91,0.99,1.095)*ambient
    radiance=wp.cw_mul(albedo,tint)
    if gloss>0.:
        reflected=wp.normalize(light-d)
        sheen=gloss*wp.pow(wp.max(0.,wp.dot(reflected,n)),shine)
        radiance+=wp.vec3(1.02,1.,0.965)*diff*sheen
    return radiance

@wp.kernel
def camera(mesh:wp.uint64, ns:wp.array(dtype=wp.vec3),uv:wp.array(dtype=wp.vec3),o:wp.vec3,look:wp.vec3,right:wp.vec3,up:wp.vec3,
           style:int,plastic:float,width:int,spp:int,rays:int,pixels:wp.array3d(dtype=wp.uint8),wood:wp.array2d(dtype=wp.vec3),wn:wp.array2d(dtype=wp.vec3),pn:wp.array2d(dtype=wp.vec3),aperture:float):
    y,x=wp.tid()
    col=wp.vec3(0.)
    for s in range(spp):
        state=wp.rand_init(y*width+x,s)
        a=(float(s)+wp.randf(state))/float(spp)
        b=(float((s*5+1)%spp)+wp.randf(state))/float(spp)
        phi=wp.randf(state)*6.283185
        lens=(wp.cos(phi)*wp.normalize(right)+wp.sin(phi)*wp.normalize(up))*aperture*wp.sqrt(wp.randf(state))
        d=wp.normalize(look+right*((float(x)+a)/float(width)-0.5)-up*((float(y)+b)/float(width)-0.5)-lens)
        col+=sample_surface(mesh,ns,uv,o+lens,d,style,plastic,state,rays,wood,wn,pn)
    vignette=1.-0.42*(sqr(float(y)/float(width)-0.5)+sqr(float(x)/float(width)-0.5))
    for i in range(3):
        c=col[i]*vignette/float(spp)
        c=c/(1.+0.421*c)*1.24
        pixels[y,x,i]=wp.uint8(wp.clamp(255.*wp.pow(c,0.454545),0.,255.))

def normalize(x):return x/np.maximum(1.e-10,np.linalg.norm(x,axis=-1,keepdims=True))
def grid(x,uv,start):
    m,n=x.shape[:2]
    ind=np.arange(m*n).reshape(m,n)+start
    a=ind[:-1,:-1].ravel()
    tris=np.stack([a,a+1,a+n,a+1,a+n+1,a+n],axis=1).reshape(-1,3)
    ns=normalize(np.cross(np.gradient(x,axis=1),np.gradient(x,axis=0)))
    uv=np.broadcast_to(uv,x.shape)
    return x.reshape(-1,3),ns.reshape(-1,3),uv.reshape(-1,3),tris

def scene(data,i,style):
    raw=data['xyz'][i]
    tiles=[];start=0
    def add(pts,coords):
        nonlocal start
        k=grid(pts,coords,start)
        tiles.append(k)
        start+=len(k[0])
    def rim(path):
        # Paper is near zero thickness relative to the patch diameter.
        thick=0.228 if style==2 else 0.123
        wall=np.stack([path,path-np.array([0.,0.,thick])],1)
        add(wall,np.array([0.,0.,7.]))
    if style==0:
        rim(raw[0]);rim(raw[-1]);rim(raw[:,0]);rim(raw[:,-1])
        n=(raw.shape[1]-2)//2
        for sl in (slice(0,n+1),slice(n,n+2),slice(n+1,None)):
            a=raw[:,sl]
            uv=raw.copy()
            uv[:,:,0]=data["xyz"][0,:,:,0]
            uv[:,:n+1,2]=data["plastic"][i,0,:,None]/.53
            uv[:,n+1:,2]=data["plastic"][i,1,:,None]/.53
            q=grid(a,uv[:,sl],start)
            tiles.append(q); start+=len(q[0])
    else:
        nap=style==2
        for side in range(2):
            rng=np.random.default_rng(119+side)
            fibers=np.random.default_rng(814+side)
            p=raw[side].copy()
            uv=data['rest'][side].copy()
            rim(p[0]);rim(p[-1]);rim(p[:,-1])
            m,n=p.shape[:2]
            count=46 if nap else 28
            act=data['opened'][i]
            # The seam strip is subdivided separately to retain torn fibers at submillimetre scale.
            def interp(a):
                r=np.linspace(0,m-1,(m-1)*count+1)
                j=np.minimum(m-2,r.astype(int))
                t=(r-j).reshape(-1,*([1]*(a.ndim-1)))
                return a[j]+(a[j+1]-a[j])*t
            edge=interp(p[:,:2])
            tex=interp(uv[:,:2])
            tangent=normalize(edge[:,1]-edge[:,0])
            normal=normalize(np.cross(tangent,np.gradient(edge[:,0],axis=0)))
            r=interp(act)
            b=rng.normal(size=len(r))
            amount=(b*0.18+gaussian_filter1d(b,4.)*2.15)*(0.84 if nap else 0.41)
            amount-=np.minimum(4.,rng.exponential(0.26 if nap else 0.145,size=len(r)))
            amount=np.clip(amount,-5.,2.75)
            edge[:,0]+=r[:,None]*(amount[:,None]*tangent+normal*rng.normal(0.,0.105 if nap else 0.055,(len(r),1)))
            edge[:,0,2]=np.maximum(0.,edge[:,0,2])
            tex[:,0,0]+=amount*r*(2.*side-1.)
            tex[:,0,2]=r
            rim(edge[:,0])
            # Generate fine torn pulp filaments from the newly separated edge.
            j=np.arange(len(r))[::1 if nap else 2]
            hf=len(j)
            anchor=edge[j,0]
            axis=normalize(np.gradient(edge[:,0],axis=0))[j]
            span=(0.23+fibers.exponential(0.79 if nap else 0.42,hf)).clip(0.,3.4)*r[j]
            fiber=(-tangent[j]+axis*fibers.normal(0.,0.69,(hf,1)))
            tips=anchor+span[:,None]*(fiber+normal[j]*fibers.normal(0.,0.42,(hf,1)))
            tips[:,2]=np.maximum(0.,tips[:,2])
            mid=(anchor+tips)*0.5+axis*span[:,None]*fibers.normal(0.,0.112,(hf,1))
            radius=(0.041 if nap else 0.032)*axis
            xyz=np.stack([anchor-radius,anchor+radius,mid-radius*.64,mid+radius*.64,tips],axis=1).reshape(-1,3)
            idx=np.array([[0,1,2],[1,3,2],[2,3,4]])[None]+5*np.arange(hf)[:,None,None]+start
            norm=np.repeat(normal[j],5,axis=0)
            tiles.append((xyz,norm,np.broadcast_to([0.,0.,9.],xyz.shape),idx.reshape(-1,3)))
            start+=len(xyz)
            # Preserve neighboring normals at the weld, add a narrow bright fracture lip.
            l=grid(p[:,1:],uv[:,1:],start)
            tiles.append(l);start+=len(l[0])
            weight=np.array([0.,.082 if nap else .054,1.])[None,:,None]
            pts=(1.-weight)*edge[:,0:1]+weight*edge[:,1:2]
            uv2=(1.-weight)*tex[:,0:1]+weight*tex[:,1:2]
            uv2[:,1,2]=r*0.28
            # Do not allow subpixel strand corrugation to turn into long geometric shadow streaks.
            # Smooth the transition to the shell over a separate narrow row.
            weight_mid=np.minimum(.21,.45/np.maximum(np.linalg.norm(edge[:,1]-edge[:,0],axis=-1),1.))
            e1=interp(p[:,:2])[:,0]
            weight_mid=np.maximum(weight_mid,(np.maximum(amount*r,0.)+0.22)/np.maximum(np.linalg.norm(edge[:,1]-e1,axis=-1),2.))
            pts[:,1]=(1.-weight_mid[:,None])*e1+weight_mid[:,None]*edge[:,1]
            uv2[:,1,:2]=(1.-weight_mid[:,None])*interp(uv[:,:2])[:,0,:2]+weight_mid[:,None]*tex[:,1,:2]
            k=grid(pts,uv2,start)
            ns=k[1].reshape(-1,3,3)
            sm=interp(l[1].reshape(m,-1,3)[:,0])
            ns[:,1:]=sm[:,None]
            ns[:,0]=normalize(0.45*ns[:,0]+0.55*sm)
            ns[:,0]=normalize((1.-r[:,None])*sm+r[:,None]*ns[:,0])
            tiles.append(k);start+=len(k[0])
    # A sharpened green drawing pencil, or a ceramic espresso cup and saucer.
    def lathe(ring,material,steps=64):
        phi=np.linspace(0.,2*np.pi,steps+1)
        xyz=np.zeros((len(ring),len(phi),3))
        uv=xyz.copy()
        for row,(z,r) in enumerate(ring):
            if material<20:
                a=np.deg2rad(9. if style==0 else 82.)
                x,y=(-69.,126.) if style==0 else (175.,-24.)
                xyz[row,:,0]=x+z*np.cos(a)-r*np.sin(a)*np.sin(phi)
                xyz[row,:,1]=y+z*np.sin(a)+r*np.cos(a)*np.sin(phi)
                xyz[row,:,2]=3.75+np.cos(phi)*r
            else:
                xyz[row,:,0]=-163.+r*np.cos(phi)
                xyz[row,:,1]=192.+r*np.sin(phi)
                xyz[row,:,2]=z
            uv[row,:,0]=phi
            uv[row,:,1]=z
            uv[row,:,2]=material
        add(xyz,uv)
    if style<2:
        lathe([(0.,.04),(2.8,.87),(4.1,1.)],12,16)
        lathe([(4.,1.),(19.,3.98)],11,12)
        lathe([(19.,3.95),(148.,3.95)],10,12)
        lathe([(148.,4.),(148.5,4.13),(149.,3.95),(162.,3.95),(162.4,4.05),(163.,3.8)],13,32)
        lathe([(162.9,3.62),(168.,3.6),(169.,3.24),(169.1,0.1)],14,32)
    else:
        lathe([(-.2,29.),(.5,34.),(3.,43.),(7.,57.),(8.,58.),(9.,57.),(8.9,54.),(6.,44.),(3.,30.),(2.5,.01)],20,128)
        lathe([(2.45,21.),(4.,22.),(7.,21.),(11.,25.),(19.,31.),(31.,35.),(51.,37.),(53.,36.5),(53.5,35.7),(52.,34.9),(35.,33.9)],20,128)
        lathe([(45.,35.5),(44.5,34.),(44.,0.01)],21,128)
        # A curved porcelain handle, joined below the rim.
        v,t=np.meshgrid(np.linspace(-1.71,1.71,41),np.linspace(0.,2*np.pi,21),indexing='ij')
        p=np.stack([-163.-(31.+(21.+3.6*np.cos(t))*np.cos(v)+2.*np.sin(v)),192.+3.6*np.sin(t),30.+(13.8+3.6*np.cos(t))*np.sin(v)],-1)
        add(p,np.array([0.,32.,20.]))
    return [np.concatenate(a) for a in zip(*tiles)]

def camera_path(u,style):
    if style==0:
        yaw=np.deg2rad(-27.+47.*u)
        rise=np.deg2rad(48.-15.*np.sin(np.pi*u)**2+6.*u)
        middle=np.exp(-((u-.467)/.213)**2)
        center=np.array([17.*np.sin(6.28*u),0.,9.+5.*middle])
        size=430.-158.*middle-28.*u+34.*np.exp(-((u-.30)/.115)**2)
    else:
        yaw=np.deg2rad(10.-21.*u)
        rise=np.deg2rad(62.-15.*np.sin(np.pi*u)**2)
        center=np.array([0.,9.+8.*np.sin(np.pi*u),8.])
        size=(381. if style==1 else 350.)+121.*u*u-43.*np.sin(np.pi*u)**2
        # A second, lower camera follows the tearing lips before the wide reveal.
        if 34<=round(u*167)<86:
            v=(u*167-34.)/51.
            yaw=np.deg2rad(-29.+39.*v)
            rise=np.deg2rad(37.+8.*v)
            center=np.array([-4.+8.*v,(122. if style==1 else 106.)-(103. if style==1 else 85.)*v,16.*(1.-v)+4.])
            size=(125. if style==1 else 106.)+44.*v
    front=np.array([np.sin(yaw)*np.cos(rise),-np.cos(yaw)*np.cos(rise),np.sin(rise)])
    right=np.array([np.cos(yaw),np.sin(yaw),0.])
    up=np.cross(front,right)
    return [wp.vec3(*p) for p in (center+front*size*1.85,-front*size*1.85,right*size,up*size)]

def main():
    run, dest, width, count, samples, rays = sys.argv[1:]
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=False)
    with np.load(Path(run) / "states.npz") as cache:
        data = dict(cache)
    style = 1
    w = int(width)
    frames = len(data['xyz'])
    frameset = range(int(count))
    folder=Path(__file__).parent/'surface'
    def read(name):
        return np.array(Image.open(folder/name),dtype='f')/255.
    def upload(img):
        return wp.array(np.ascontiguousarray(img),dtype=wp.vec3)
    rgb=read('wood_table_001_diff_4k.jpg')
    red=rgb[:,:,0]
    tabletop=np.stack([0.037+0.65*red**1.46+0.32*rgb[:,:,1],0.019+0.386*red**1.55+0.31*rgb[:,:,1],0.013+0.199*red**1.65+0.47*rgb[:,:,2]],-1)
    wood=upload(tabletop)
    wn=read('wood_nor.jpg')*2.-1.
    wn[:,:,2]=read('wood_rough.jpg')[:,:,0]
    pn=read('Paper001_2K-JPG_NormalGL.jpg')*2.-1.
    pn[:,:,2]=(read('Paper001_2K-JPG_Displacement.jpg')-0.596)*4.2
    wn=upload(wn)
    pn=upload(pn)
    pix=wp.empty((w,w,3),dtype=wp.uint8)
    start=time.time()
    for i in frameset:
        xyz,ns,uv,tri=scene(data,i,style)
        plastic=float(data['plastic'][i].mean()/0.53) if style==0 else 0.
        mesh=wp.Mesh(points=wp.array(xyz,dtype=wp.vec3),indices=wp.array(tri.ravel(),dtype=wp.int32))
        normals=wp.array(ns,dtype=wp.vec3)
        coords=wp.array(uv,dtype=wp.vec3)
        aperture=2.6 if style==0 else 2.0
        wp.launch(camera,(w,w),inputs=[mesh.id,normals,coords,*camera_path(i/(frames-1),style),style,plastic,w,int(samples),int(rays),pix,wood,wn,pn,aperture])
        Image.fromarray(pix.numpy()).save(out / f"{i:04d}.png", compress_level=2)
        if i % 12 == 0:
            print(i, round(time.time()-start, 2), flush=True)


if __name__ == "__main__":
    main()
