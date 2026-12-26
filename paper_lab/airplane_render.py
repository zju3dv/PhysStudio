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

        relief=0.42
        n=wp.normalize(n+wp.vec3(tex[0],tex[1],0.)*relief)
        edge=105.-wp.abs(x)
        if coords[2]>4.:
            material=int(coords[2]+0.5)
        # Airmail stripes printed through on both margins of the A4.
        if edge>2.4 and edge<4.9:
            albedo=wp.vec3(0.019,0.065,0.128)
        if edge>6.1 and edge<7.3:
            albedo=wp.vec3(0.596,0.053,0.016)
        fuzz=0.022
        mat=wp.noise(wp.uint32(473),wp.vec2(x*1.74,y*1.89))+0.52*wp.noise(wp.uint32(171),wp.vec2(x*0.53,y*0.87))
        albedo*=1.+fuzz*(grain+mat)+tex[2]*relief*0.125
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
    org=p+0.023*n
    for s in range(rays):
        phi=offset+float(s)*2.39996
        r=wp.sqrt((float(s)+0.5)/float(rays))
        a=r*wp.sin(phi)
        b=r*wp.cos(phi)
        L=wp.normalize(light+wp.vec3(0.235*a,0.22*b,0.175*a))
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
    ambient=(0.219+0.078*n[2])*(1.-0.82*env/float(rays))
    diff=1.64*window*direct/float(rays)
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

    # Layer offsets are optical thickness for a zero-thickness rigid folding model.
    # At each doubled fold, the layer order reverses on the rotating packet.
    # Use one envelope that fades to zero at the keel and each closing crease.
    A,B,W=data['creases']
    q=data['angle'][i]
    flat=data['uv']
    for j,k,l in data['tri']:
        side=int(flat[[k,l],0].sum()>0)
        sign=2*side-1
        r=np.linspace(0,1,25)[:,None,None]
        t=.5-.5*np.cos(np.linspace(0,np.pi,29))[None,:,None]
        def patch(points):
            return (1.-r)*points[j]+r*((1.-t)*points[k]+t*points[l])
        p=patch(raw.astype(float))
        tex=patch(flat)
        x=abs(tex[:,:,0])
        y=148.5-tex[:,:,1]
        rho=np.hypot(x,y)
        alpha=np.arctan2(x,y)
        f=A-abs(alpha-A)
        b=B-abs(f-B)
        d1=rho*np.sin(alpha-A)
        d2=rho*np.sin(f-B)
        d3=rho*np.sin(b-W)
        # Surface thickness reduces at the convergent nose.
        top=np.clip(d1/3.,0.,1.)*.285*np.sin(q[side]/2.)**2
        second=np.sin(q[2+side]/2.)**2
        top*=1.-second*np.clip(1.-abs(d2)/2.,0.,1.)
        dz=top*(1.-2.*second*np.clip(d2/2.,0.,1.))+.86*second*np.clip(d2/2.,0.,1.)
        dz*=np.clip(.005*rho,0.,1.)
        wing=q[5+side]*np.clip(.5+.25*d3,0.,1.)
        nx,ny,nz=np.cos(W)*np.sin(wing),np.sin(W)*np.sin(wing),np.cos(wing)
        n=np.stack([sign*(np.cos(q[4])*nx-np.sin(q[4])*nz),ny,np.cos(q[4])*nz+np.sin(q[4])*nx],-1)
        p+=dz[:,:,None]*n
        add(p,np.dstack((tex,np.zeros_like(x))))
        # A triangular fan duplicates the tip along its first grid row.
        # Use neighbouring geometric normals at the tip and for the cut edge.
        ns=tiles[-1][1].reshape(p.shape)
        ns[0]=ns[1]
        edge=p[-1]
        rim=np.stack([edge-.07*ns[-1],edge+.07*ns[-1]],1)
        add(rim,np.array([0.,0.,7.]))
    # A sharpened green drawing pencil, or a ceramic espresso cup and saucer.
    def lathe(ring,material,steps=64):
        phi=np.linspace(0.,2*np.pi,steps+1)
        xyz=np.zeros((len(ring),len(phi),3))
        uv=xyz.copy()

        for row,(z,r) in enumerate(ring):
            a=np.deg2rad(78.)
            xyz[row,:,0]=134.+z*np.cos(a)-r*np.sin(a)*np.sin(phi)
            xyz[row,:,1]=-61.+z*np.sin(a)+r*np.cos(a)*np.sin(phi)
            xyz[row,:,2]=3.75+np.cos(phi)*r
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

    return [np.concatenate(a) for a in zip(*tiles)]

def pose(index):
    from scipy.interpolate import PchipInterpolator
    # yaw, elevation, view width, centre x/y/z. The final orbit reveals the keel.
    poses=np.array([
        [0, -16,63,383,0,-3,2],
        [48,-4,57,350,0,5,5],
        [88,11,60,357,0,6,5],
        [126,15,56,343,0,7,6],
        [169,5,55,321,0,5,8],
        [198,-12,49,290,0,1,25],
        [223,-37,40,269,0,-3,32],
        [253,-31,38,251,-4,-10,28],
        [284,-9,42,247,-6,-9,28],
        [315,16,39,256,0,-10,25],
        [340,34,44,284,5,-15,23],
        [359,46,41,322,9,-19,21]
    ],float)
    yaw,rise,size,cx,cy,cz=PchipInterpolator(poses[:,0],poses[:,1:])(index)
    yaw,rise=np.radians([yaw,rise])
    center=np.array([cx,cy,cz])
    front=np.array([np.sin(yaw)*np.cos(rise),-np.cos(yaw)*np.cos(rise),np.sin(rise)])
    right=np.array([np.cos(yaw),np.sin(yaw),0.])
    up=np.cross(front,right)
    return center,front,right,up,size

def frame_cameras(data):
    cameras=[]
    for i,points in enumerate(data['xyz']):
        c,f,r,u,size=pose(i)
        M=np.stack([r,u])
        for step in range(4):
            xy=(points-c)@M.T/(size-(points-c)@f/1.85)[:,None]
            shift=(xy.max(0)+xy.min(0))*.5
            c+=shift@M*size
        cameras.append([*c,size])
    locked=gaussian_filter1d(np.array(cameras),10.,axis=0,mode='nearest')
    result=[]
    margin=[]
    for i,points in enumerate(data['xyz']):
        c,f,r,u,size=pose(i)
        c=locked[i,:3]
        size=locked[i,3]
        xy=(points-c)@np.stack([r,u]).T/(size-(points-c)@f/1.85)[:,None]
        margin.append(.5-abs(xy).max())
        result.append((c,f,r,u,size))
    print("Minimum frame margin",min(margin))
    assert min(margin)>.036
    return result

def camera_path(camera):
    center,front,right,up,size=camera
    return [wp.vec3(*v) for v in (center+front*size*1.85,-front*size*1.85,right*size,up*size)]

def main():
    run, dest, width, count, samples, rays = sys.argv[1:]
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=False)
    with np.load(Path(run) / "states.npz") as cache:
        data = dict(cache)
    style = 0
    w = int(width)
    frames = len(data['xyz'])
    frameset = range(int(count))
    cameras = frame_cameras(data)
    folder=Path(__file__).parent/'surface'
    def read(name):
        return np.array(Image.open(folder/name),dtype='f')/255.
    def upload(img):
        return wp.array(np.ascontiguousarray(img),dtype=wp.vec3)
    rgb=read('wood_table_001_diff_4k.jpg')
    red=rgb[:,:,0]
    tabletop=np.stack([0.031+0.64*red**1.46+0.32*rgb[:,:,1],0.015+0.383*red**1.55+0.31*rgb[:,:,1],0.012+0.192*red**1.65+0.47*rgb[:,:,2]],-1)
    wood=upload(tabletop)
    wn=read('wood_nor.jpg')*2.-1.
    wn[:,:,2]=read('wood_rough.jpg')[:,:,0]
    pn=read('Paper001_2K-JPG_NormalGL.jpg')*2.-1.
    pn[:,:,2]=(read('Paper001_2K-JPG_Displacement.jpg')-0.596)*4.2
    wn[:,:,:2]*=.56
    wn=upload(wn)
    pn=upload(pn)
    pix=wp.empty((w,w,3),dtype=wp.uint8)
    start=time.time()
    for i in frameset:
        xyz,ns,uv,tri=scene(data,i,style)
        plastic=0.
        mesh=wp.Mesh(points=wp.array(xyz,dtype=wp.vec3),indices=wp.array(tri.ravel(),dtype=wp.int32))
        normals=wp.array(ns,dtype=wp.vec3)
        coords=wp.array(uv,dtype=wp.vec3)
        aperture=1.85
        wp.launch(camera,(w,w),inputs=[mesh.id,normals,coords,*camera_path(cameras[i]),style,plastic,w,int(samples),int(rays),pix,wood,wn,pn,aperture])
        Image.fromarray(pix.numpy()).save(out / f"{i:04d}.png", compress_level=2)
        if i % 12 == 0:
            print(i, round(time.time()-start, 2), flush=True)


if __name__ == "__main__":
    main()
