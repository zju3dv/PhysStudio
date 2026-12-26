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
    d=98.-wp.max(wp.abs(x),wp.abs(y))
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
    floor_t=float(6000.)
    if d[2]<-0.0001:
        floor_t=wp.min(6000.,(-0.245-o[2])/d[2])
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
        material=int(coords[2]+0.5)
        if material<4:
            material=1
            dx=(emboss(x+0.15,y)-emboss(x-0.15,y))*1.6
            dy=(emboss(x,y+0.15)-emboss(x,y-0.15))*1.6
            # The sheet hangs vertically. Evaluate the normal in its material frame.
            T=wp.normalize(wp.cross(wp.vec3(0.,0.,1.),n))
            B=wp.normalize(wp.cross(n,T))
            if T[0]<0.:
                T=-T
            n=wp.normalize(n+(tex[0]*.57-dx)*T+(tex[1]*.57-dy)*B)
            mat=wp.noise(wp.uint32(473),wp.vec2(x*1.74,y*1.89))+0.52*wp.noise(wp.uint32(171),wp.vec2(x*0.53,y*0.87))
            albedo=wp.vec3(0.945,0.924,0.868)*(1.+0.33*emboss(x,y)+0.065*(grain+mat)+tex[2]*0.081)
            albedo+=wp.vec3(0.20)*coords[2]
        else:
            albedo=wp.vec3(0.78,0.737,0.66)
            if material==9:
                albedo=wp.vec3(0.99,0.95,0.89)
            if material==30 or material==31:
                # Two inks and metallic foil over textured dyed stock.
                cx=p[0]
                cy=p[1]
                z=p[2]
                u0=cx+cy*0.34
                h=wp.sqrt(sqr(wp.max(wp.abs(cx)-65.,0.))+sqr(cy))
                albedo=wp.vec3(0.036,0.138,0.130)
                if material==31:
                    albedo=wp.vec3(0.065,0.194,0.183)
                    if wp.abs(h-15.3)<.18 or wp.abs(h-16.1)<.062:
                        albedo=wp.vec3(.78,.48,.19)
                        gloss=0.65
                        shine=25.
                else:
                    u0+=20.
                    m=wp.sqrt(sqr(u0-48.)+sqr(z-51.5))
                    if m<14.:
                        albedo=wp.vec3(.8,.42,.135)
                        gloss=.28
                        shine=18.
                    if wp.abs(m-15.8)<.17:
                        albedo=wp.vec3(.67,.48,.28)
                    for band in range(5):
                        w0=float(band)
                        wave=wp.sin(u0*.031+w0*.68)+.54*wp.sin(u0*.057+w0*.78)+.32*wp.sin(u0*.097+w0*1.7)
                        q=z-(46.-8.95*w0+9.1*wave)
                        if q<0.:
                            albedo=wp.vec3(.094,.282,.233)*(1.15-.201*w0)
                            gloss=0.
                            if wp.abs(cell(q,1.62))<.105:
                                albedo+=wp.vec3(.042,.061,.057)
                        if wp.abs(q)<.155 and band%2==0:
                            albedo=wp.vec3(.763,.55,.27)
                            gloss=.48
                            shine=32.
                    if wp.abs(cx)>111.85:
                        edge=wp.min(wp.abs(z-45.),wp.abs(wp.abs(cy)-15.-wp.abs(z-45.)))
                        albedo*=.71+.29*wp.smoothstep(.06,.55,edge)
                    if wp.abs(z-86.7)<.17:
                        albedo*=.62
                tx=fetch(pn,(u0+cy)*.006,(cy+z)*.007)
                albedo*=1.+.12*tx[2]+.045*grain
                n=wp.normalize(n+wp.vec3(tx[0],tx[1],tx[0])*.44)
            if material==32:
                albedo=wp.vec3(.42,.35,.24)*(1.+.1*grain)
            if material==33:
                albedo=wp.vec3(.28,.24,.19)
            if material==34:
                albedo=wp.vec3(.036,.085,.053)*(1.+.47*x)
                if wp.abs(x)<.022:
                    albedo*=1.74
                gloss=.29
                shine=29.
            if material==35:
                albedo=wp.vec3(.435,.405,.363)
                if p[2]<69.:
                    albedo=wp.vec3(.716,.694,.625)*(.88+.12*wp.cos(p[2]*10.))
            if material==36:
                albedo=wp.vec3(.046,.048,.047)*(1.+.06*grain)
                gloss=.15
                shine=24.
            if material==37 or material==38:
                # Brushed nickel and black oxide. Long soft-box reflections.
                r0=d-2.*wp.dot(d,n)*n
                coat=.32+.62*wp.exp(-sqr((r0[0]+.64)*4.))+.44*wp.exp(-sqr((r0[0]-.82)*4.))
                albedo=wp.vec3(.448,.465,.481)*coat*(1.+.05*grain)
                if material==38:
                    albedo=wp.vec3(.036,.039,.037)*coat
                gloss=.48
                shine=43.
            if material==39:
                albedo=wp.vec3(.387,.209,.115)*(1.+.17*wp.noise(wp.uint32(911),wp.vec2(x*5.,y*1.43)))
                if y>71.:
                    albedo=wp.vec3(.49,.266,.149)
            if material==20:
                albedo=wp.vec3(0.73,0.68,0.58)
                if wp.abs(y-3.2)<0.25:
                    albedo=wp.vec3(0.16,0.26,0.25)
                gloss=0.63
                shine=148.
            if material==21:
                n=wp.vec3(0.,0.,1.)
                dist=wp.sqrt(sqr(p[0]+205.)+sqr(p[1]-122.))
                edge=wp.smoothstep(26.,35.,dist)
                glint=wp.exp(-sqr((p[1]-210.)/7.))*wp.exp(-sqr((p[0]+176.)/16.))
                albedo=wp.vec3(0.063,0.019,0.006)+wp.vec3(0.189,0.084,0.017)*edge+wp.vec3(0.34,0.367,0.42)*glint

                gloss=0.46
                shine=72.
    else:
        if p[1]>675.:
            # An out-of-focus warm plaster reveal behind the oak table.
            wall=o+(675.-o[1])/d[1]*d
            value=wp.vec3(.167,.146,.116)*(.83+.35*wp.tanh((wall[2]-80.)*.008))
            value*=1.+.032*wp.noise(wp.uint32(175),wp.vec2(.011*wall[0],.018*wall[2]))
            value+=wp.vec3(.31,.248,.154)*wp.smoothstep(62.,191.,-wall[0]+wall[2]*.36)
            value*=.72+.15*wp.tanh(.06*(wp.abs(wall[0]-wall[2]*.36+270.)-18.))
            value*=.72+.28*wp.smoothstep(0.,45.,wall[2])
            return value
        x=.64+(p[0]*0.35+p[1]*0.94)/965.
        y=.53+(p[0]*0.94-p[1]*0.35)/965.
        col=fetch(wood,x,y)
        woodb=fetch(wn,x,y)
        n=wp.normalize(wp.vec3(woodb[1],woodb[0],1.))
        albedo=col*.77
        gloss=0.14+woodb[2]*0.035
        shine=4.5+woodb[2]*9.
    light=wp.normalize(wp.vec3(-1.06,-.485,.865))
    direct=float(0.0)
    env=float(0.)
    offset=wp.randf(seed)*6.283185
    # Stratified broad key and ambient occlusion over a cosine-weighted hemisphere.
    org=p+0.082*n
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
        if material==1:
            direct+=.32*wp.max(0.,-wp.dot(n,L))
        if s%2==0:
            V=wp.normalize(n+wp.vec3(2.*a*wp.sqrt(1.-r*r),2.*b*wp.sqrt(1.-r*r),1.-2.*r*r))
            occ=hit(mesh,org,V,65.)
            if occ>0.:
                env+=2.*sqr(1.-occ/65.)
    # A warm rectangular window and cooler room bounce. The broad mullion
    # penumbras project into world space and track the lifted paper.
    shadow_v=p[1]-.54*p[0]+.2*p[2]
    shadow_u=p[0]-0.32*p[1]+1.2*p[2]
    window=0.83+0.14*wp.tanh(0.009*(p[1]-0.8*p[0]))
    window-=0.34*wp.smoothstep(68.,122.,-shadow_v)+0.22*wp.exp(-sqr((shadow_u-107.)/28.))
    window+=0.115*wp.exp(-sqr((shadow_v-91.)/52.))
    if material!=1 and material!=9:
        window*=.88+.22*wp.tanh(.028*(shadow_v+14.))
        window*=1.-.27*wp.exp(-sqr((p[1]+.66*p[0]+.28*p[2]-64.)/28.))
    ambient=(0.179+0.068*n[2]+0.030*n[0])*(1.-0.82*env/float(rays))
    diff=1.56*window*direct/float(rays)
    tint=wp.vec3(1.02,1.,0.966)*diff+wp.vec3(0.91,0.99,1.095)*ambient
    radiance=wp.cw_mul(albedo,tint)
    if material==1:
        # Broad return from the window on the far side of the tissue.
        radiance+=wp.vec3(.098,.094,.082)*(1.-.81*env/float(rays))*(.9+.35*n[2])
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
    vignette=1.-0.56*(sqr(float(y)/float(width)-0.5)+sqr(float(x)/float(width)-0.5))
    for i in range(3):
        c=col[i]*vignette/float(spp)
        c=c/(1.+0.541*c)*1.278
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
    if style==2:
        for side in range(2):
            rng=np.random.default_rng(119+side)
            fibers=np.random.default_rng(814+side)
            p=raw[side].copy()
            uv=data['rest'][side].copy()

            m,n=p.shape[:2]
            count=46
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
            amount=(b*0.18+gaussian_filter1d(b,4.)*2.15)*(0.80)
            amount-=np.minimum(4.,rng.exponential(0.25,size=len(r)))
            amount=np.clip(amount,-5.,2.75)
            edge[:,0]+=r[:,None]*(amount[:,None]*tangent+normal*rng.normal(0.,0.105,(len(r),1)))
            edge[:,0,2]=np.maximum(0.,edge[:,0,2])
            tex[:,0,0]+=amount*r*(2.*side-1.)
            tex[:,0,2]=r

            # Generate fine torn pulp filaments from the newly separated edge.
            j=np.arange(len(r))
            hf=len(j)
            anchor=edge[j,0]
            axis=normalize(np.gradient(edge[:,0],axis=0))[j]
            span=(0.23+fibers.exponential(0.76,hf)).clip(0.,3.4)*r[j]
            fiber=(-tangent[j]+axis*fibers.normal(0.,0.69,(hf,1)))
            tips=anchor+span[:,None]*(fiber+normal[j]*fibers.normal(0.,0.42,(hf,1)))
            tips[:,2]=np.maximum(0.,tips[:,2])
            mid=(anchor+tips)*0.5+axis*span[:,None]*fibers.normal(0.,0.112,(hf,1))
            radius=(0.04)*axis
            xyz=np.stack([anchor-radius,anchor+radius,mid-radius*.64,mid+radius*.64,tips],axis=1).reshape(-1,3)
            idx=np.array([[0,1,2],[1,3,2],[2,3,4]])[None]+5*np.arange(hf)[:,None,None]+start
            norm=np.repeat(normal[j],5,axis=0)
            tiles.append((xyz,norm,np.broadcast_to([0.,0.,9.],xyz.shape),idx.reshape(-1,3)))
            start+=len(xyz)
            # Preserve neighboring normals at the weld, add a narrow bright fracture lip.
            l=grid(p[:,1:],uv[:,1:],start)
            tiles.append(l);start+=len(l[0])
            weight=np.array([0.,.082,1.])[None,:,None]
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
            seam=normalize(np.cross(raw[1,:,2]-raw[0,:,2],np.gradient(raw[side,:,0],axis=0)))
            adjacent=normalize(interp(seam))*(2.*side-1.)
            ns[:,0]=normalize((1.-r[:,None])*adjacent+r[:,None]*ns[:,0])
            ns[:,1]=normalize((1.-r[:,None])*(adjacent*.82+sm*.18)+r[:,None]*ns[:,1])
            tiles.append(k);start+=len(k[0])
    # Pack, rim and die-cut lid.
    def contour(a,b,r,z):
        corners=[]
        for k,(sx,sy) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
            t=np.linspace(k*np.pi/2,(k+1)*np.pi/2,29)
            corners.extend(zip(sx*(a-r)+r*np.cos(t),sy*(b-r)+r*np.sin(t)))
        xy=np.array(corners+[corners[0]])
        return np.c_[xy,np.full(len(xy),z)]
    def section(profiles,mat):
        add(np.array([contour(*a) for a in profiles]),np.array([0.,0.,float(mat)]))
    section([(110.,58.,1.,-.2),(111.4,59.4,1.5,.3),(112.,60.,1.7,1.35),(112.,60.,1.7,86.8),(111.8,59.8,1.65,88.),(110.4,58.4,1.3,89.)],30)
    section([(110.4,58.4,1.3,89.),(107.,55.,1.5,89.),(78.5,13.5,13.498,89.)],31)
    section([(78.5,13.5,13.498,89.),(78.,13.,12.998,88.51),(78.,13.,12.998,87.),(110.,58.,1.5,87.)],32)
    section([(110.,58.,1.,6.),(.1,.1,.05,6.)],33)
    section([(110.85,58.85,1.,6.),(110.85,58.85,1.,86.98)],35)
    def grip(side):
        # Fit the two jaws to the actual pinched patch in each frame.
        pp=raw[side,:2,7:12].copy()
        if not side:pp=pp[:,::-1]
        up=normalize(np.mean(pp[0]-pp[1],0))
        axis=normalize(np.mean(pp[:,-1]-pp[:,0],0))
        view=normalize(np.cross(axis,up))
        axis=normalize(np.cross(up,view))
        center=np.mean(pp[0],0)
        def local(a,b,c):
            return center+np.asarray(a)[...,None]*axis+np.asarray(b)[...,None]*view+np.asarray(c)[...,None]*up
        def insert(p,mat):
            add(p,np.array([0.,0.,float(mat)]))
        def tool(seq,m):
            a=np.array([contour(*k[:4])+np.array([0.,k[4],0.]) for k in seq])
            insert(local(*np.moveaxis(a,-1,0)),m)
        def pivot(u0,v0,r):
            phi=np.linspace(0.,np.pi*2,38)
            a=np.array([local(u0+rad*np.cos(phi),dep,v0+rad*np.sin(phi)) for dep,rad in [(4.4,r),(4.86,r),(4.99,r-.18),(5.,.04)]])
            insert(a,38)
        for sign in [-1.,1.]:
            # A compliant rubber insert follows the tissue's puckered top edge.
            rows=[]
            for dx,dy in [(-4.,.09),(-4.65,.38),(-4.78,1.12),(-4.,2.5),(1.,2.58),(1.5,.68),(1.,.09),(-4.,.09)]:
                rows.append(pp[0]+up*dx+sign*view*dy)
            insert(np.stack(rows),36)
            for j in (0,-1):
                q=np.stack(rows)[:,j]
                insert(np.stack([q,q*.001+q.mean(0)*.999],1),36)
            tool([(8.4,.19,.16,-3.66,sign*2.88),(8.95,1.1,.86,-3.59,sign*3.24),
                  (9.1,1.46,1.32,-3.03,sign*3.3),(9.1,1.46,1.32,5.,sign*3.3),
                  (8.9,1.5,1.35,7.,sign*3.28),(7.,1.7,1.56,13.,sign*3.12),
                  (6.85,1.74,1.58,18.,sign*2.9),(5.4,1.88,1.72,29.,sign*2.2)],37)
        tool([(5.5,4.15,2.15,23.,0.),(5.9,4.42,2.62,23.55,0.),(5.9,4.42,2.62,39.,0.),(5.2,3.84,2.43,40.,0.),(.01,.01,.006,40.,0.)],38)
        tool([(3.85,3.85,3.82,40.,0.),(3.85,3.85,3.82,350.,0.)],37)
        pivot(-5.4,3.1,1.27)
        pivot(5.4,3.1,1.27)
    grip(0)
    grip(1)
    # Indoor foliage behind the set, deliberately beyond the focus plane.
    rnd=np.random.default_rng(44)
    for k in range(25):
        root=np.array([238.,302.,60.])
        ang=rnd.uniform(-1.55,1.2)
        end=root+np.array([-np.cos(ang)*rnd.uniform(35.,180.),np.sin(ang)*128.,rnd.uniform(105.,409.)])
        side=np.array([np.sin(ang),np.cos(ang),rnd.uniform(-.65,.65)])
        t,v=np.meshgrid(np.linspace(0.,1.,30),np.linspace(-1.,1.,9),indexing='ij')
        curve=root+(end-root)*t[...,None]+np.sin(t*np.pi)[...,None]*np.array([30.,0.,72.])
        w0=1.1+np.sin(np.pi*np.clip((t-rnd.uniform(.31,.63))/.55,0.,1.))**.77*rnd.uniform(11.,35.)
        leaf=curve+(v*w0)[...,None]*side-(np.abs(v)*w0*.46)[...,None]*np.array([0.,0.,1.])
        add(leaf,np.stack([v,t,0.*t+34.],-1))
    def lathe(ring,material,steps=64):
        phi=np.linspace(0.,2*np.pi,steps+1)
        xyz=np.zeros((len(ring),len(phi),3))
        uv=xyz.copy()
        for row,(z,r) in enumerate(ring):
            xyz[row,:,0]=-205.+r*np.cos(phi)
            xyz[row,:,1]=122.+r*np.sin(phi)
            xyz[row,:,2]=z
            if material==39:
                xyz[row,:,0]=238.+r*np.cos(phi)
                xyz[row,:,1]=302.+r*np.sin(phi)
            uv[row,:,0]=phi
            uv[row,:,1]=z
            uv[row,:,2]=material
        add(xyz,uv)
    lathe([(-.23,37.),(1.,38.),(71.,50.),(72.,54.),(80.,54.),(82.,52.),(82.,49.),(76.,47.),(72.,.01)],39,84)
    if style==2:
        lathe([(-.2,29.),(.5,34.),(3.,43.),(7.,57.),(8.,58.),(9.,57.),(8.9,54.),(6.,44.),(3.,30.),(2.5,.01)],20,128)
        lathe([(2.45,21.),(4.,22.),(7.,21.),(11.,25.),(19.,31.),(31.,35.),(51.,37.),(53.,36.5),(53.5,35.7),(52.,34.9),(35.,33.9)],20,128)
        lathe([(45.,35.5),(44.5,34.),(44.,0.01)],21,128)
        # A curved porcelain handle, joined below the rim.
        v,t=np.meshgrid(np.linspace(-1.71,1.71,41),np.linspace(0.,2*np.pi,21),indexing='ij')
        p=np.stack([-205.-(31.+(21.+3.6*np.cos(t))*np.cos(v)+2.*np.sin(v)),122.+3.6*np.sin(t),30.+(13.8+3.6*np.cos(t))*np.sin(v)],-1)
        add(p,np.array([0.,32.,20.]))
    return [np.concatenate(a) for a in zip(*tiles)]

def camera_path(u,style):
    f=u*287.
    def sm(a,b):
        v=np.clip((f-a)/(b-a),0.,1.)
        return v*v*(3.-2.*v)
    lift=sm(4.,90.)
    near=sm(52.,127.)
    pull=sm(153.,274.)
    yaw=np.deg2rad(23.-33.*sm(0.,131.)+24.*sm(127.,305.))
    rise=np.deg2rad(27.-14.*lift-4.*near+5.*pull)
    center=np.array([0.,0.,81.+100.*lift+48.*near-15.*pull])
    size=302.+58.*lift-94.*near+107.*pull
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
    style = 2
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
        plastic=0.
        mesh=wp.Mesh(points=wp.array(xyz,dtype=wp.vec3),indices=wp.array(tri.ravel(),dtype=wp.int32))
        normals=wp.array(ns,dtype=wp.vec3)
        coords=wp.array(uv,dtype=wp.vec3)
        aperture=7.1
        wp.launch(camera,(w,w),inputs=[mesh.id,normals,coords,*camera_path(i/(frames-1),style),style,plastic,w,int(samples),int(rays),pix,wood,wn,pn,aperture])
        Image.fromarray(pix.numpy()).save(out / f"{i:04d}.png", compress_level=2)
        if i % 12 == 0:
            print(i, round(time.time()-start, 2), flush=True)


if __name__ == "__main__":
    main()
