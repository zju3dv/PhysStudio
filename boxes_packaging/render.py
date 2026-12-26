"""Cycles tabletop photography of cached simulations. Model dimensions are in mm."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
import hashlib
import json
from math import cos, sin, pi, atan2, sqrt
import numpy as np
import bpy
from mathutils import Vector

S = .01
X = (0, pi/2, 0)
Y = (pi/2, 0, 0)
rng = np.random.default_rng(731)
rand = rng.uniform


def vec(p):
    return Vector(p)*S


def obj(name, p=(0, 0, 0), par=None, rot=(0, 0, 0), data=None):
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o)
    o.parent = par
    o.location = vec(p)
    o.rotation_euler = rot
    return o


def mat(name, rgb, rough=.45, metal=0., grain=0., variation=.25, depth=.04,
        colors=None, scale=(1., 1., 1.), coat=0.):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    bs = tree.nodes.get('Principled BSDF')
    for key, value in [('Base Color', (*rgb, 1)), ('Roughness', rough),
                       ('Metallic', metal), ('Coat Weight', coat), ('Coat Roughness', .18)]:
        bs.inputs[key].default_value = value
    if grain:
        new, link = tree.nodes.new, tree.links.new
        coord = new('ShaderNodeTexCoord').outputs['Object']
        mul = new('ShaderNodeVectorMath')
        mul.operation = 'MULTIPLY'
        link(coord, mul.inputs[0])
        mul.inputs[1].default_value = scale
        noise = new('ShaderNodeTexNoise')
        link(mul.outputs[0], noise.inputs['Vector'])
        for key, value in [('Scale', 100/grain), ('Detail', 3.5), ('Roughness', .62)]:
            noise.inputs[key].default_value = value
        gradient = new('ShaderNodeValToRGB')
        ramp = gradient.color_ramp
        ramp.elements.remove(ramp.elements[1])
        palette = colors or [(.25, np.array(rgb)*(1-variation)), (.75, np.array(rgb)*(1+variation))]
        for i, (k, c) in enumerate(palette):
            e = ramp.elements.new(k) if i else ramp.elements[0]
            e.position, e.color = k, (*c, 1.)
        link(noise.outputs['Fac'], gradient.inputs[0])
        link(gradient.outputs[0], bs.inputs['Base Color'])
        bump = new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = .49
        bump.inputs['Distance'].default_value = depth*S
        link(noise.outputs['Fac'], bump.inputs['Height'])
        link(bump.outputs[0], bs.inputs['Normal'])
    return m


def mesh(name, vertices, faces, material, p=(0,0,0), par=None, rot=(0,0,0), b=0., smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata((np.asarray(vertices)*S).tolist(), [], faces)
    data.update()
    data.materials.append(material)
    o = obj(name, p, par, rot, data)
    if smooth:
        data.polygons.foreach_set('use_smooth', np.ones(len(faces), dtype=bool))
    if b:
        bevel = o.modifiers.new('Radiused edges', 'BEVEL')
        bevel.width, bevel.segments, bevel.harden_normals = S*b, 3, True
        o.modifiers.new('Weighted faces', 'WEIGHTED_NORMAL')
    return o


def prism(p, outline, h, m, b=0., par=None, rot=(0,0,0)):
    n = len(outline)
    verts = [(x,y,z) for z in [-h/2, h/2] for x,y in outline]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2*n))]
    faces.extend((j,(j+1)%n,n+(j+1)%n,n+j) for j in range(n))
    return mesh(m.name, verts, faces, m, p, par, rot, b)


def box(p, dims, m, b=0., par=None, rot=(0,0,0), radius=0.):
    a, l, h = np.array(dims)*.5
    outline = []
    for i,(x,y) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        if radius:
            for angle in np.linspace(i*pi/2, (i+1)*pi/2, 9):
                outline.append((x*(a-radius)+radius*cos(angle), y*(l-radius)+radius*sin(angle)))
        else:
            outline.append((a*x, l*y))
    return prism(p, outline, h*2, m, b, par, rot)


def cyl(p, r, h, m, b=0., par=None, rot=(0,0,0), n=48):
    return prism(p, [(r*cos(i*2*pi/n),r*sin(i*2*pi/n)) for i in range(n)],h,m,b,par,rot)


def path(points, r, m, par=None, loop=False, res=2):
    data = bpy.data.curves.new(m.name, 'CURVE')
    data.dimensions = '3D'
    data.bevel_depth, data.bevel_resolution = r*S, res
    spline = data.splines.new('POLY')
    spline.points.add(len(points)-1)
    for pt, co in zip(spline.points, points):
        pt.co = (*vec(co), 1.)
    spline.use_cyclic_u = loop
    data.materials.append(m)
    return obj(m.name, par=par, data=data)


def ring(p,r,t,m,par=None,n=80):
    return path([(p[0]+r*cos(a),p[1]+r*sin(a),p[2]) for a in np.arange(n)*2*pi/n],
                t,m,par,True)


def grid(name, coords, material, par=None, wrap=False, smooth=True):
    n,k = coords.shape[:2]
    faces = [(i*k+j, ((i+1)%n)*k+j, ((i+1)%n)*k+j+1, i*k+j+1)
             for i in range(n if wrap else n-1) for j in range(k-1)]
    return mesh(name,coords.reshape(-1,3),faces,material,par=par,smooth=smooth)


def oval(p, dims, m, par=None, rot=(0,0,0), n=24):
    a,b = np.meshgrid(np.arange(n)*2*pi/n,np.linspace(-1.569,1.569,n//2+1),indexing='ij')
    o = grid(m.name,np.stack([dims[0]*np.cos(a)*np.cos(b),dims[1]*np.sin(a)*np.cos(b),
                              dims[2]*np.sin(b)],-1),m,par,True)
    o.location, o.rotation_euler = vec(p),rot
    return o


def board(p,w,l,h,par=None,top=None,under=None,cut=1.):
    # Two liner papers, recessed shadow core and an actual waved medium.
    x,y = w/2,l/2
    c = min(x*.55,y*.55,cut)
    profile = [(-x+c,-y),(x-c,-y),(x,-y+c),(x,y-c),(x-c,y),(-x+c,y),(-x,y-c),(-x,-y+c)]
    group = obj('Die cut',p,par)
    for sign,m in [(1,top or kraft),(-1,under or kraft)]:
        prism((0,0,sign*(h/2-.14)),profile,.28,m,.064,group)
    inset = min(1.22, min(w,l)*.09)
    prism((0,0,0),[(a*(1-inset/x),b*(1-inset/y)) for a,b in profile],h-.5,core,0.,group)
    verts,faces = [],[]
    for start,end in zip(profile,profile[1:]+profile[:1]):
        direction = np.subtract(end,start)
        length = np.linalg.norm(direction)
        normal = np.array([-direction[1],direction[0]])/length
        count = max(10, int(length/(1.96*h))*12)
        for j in range(count+1):
            z = (h/2-.26)*sin(2*pi*j/12)
            u = np.add(start,direction*j/count)
            ix = len(verts)
            verts.extend([(*u,z),(*(u+normal*(inset+.08)),z)])
            if j:
                faces.append((ix-2,ix,ix+1,ix-1))
    medium = mesh('Corrugation',verts,faces,flute,par=group)
    medium.modifiers.new('Medium caliper','SOLIDIFY').thickness = S*.147
    return group


def lamp(p,target,width,height,power,color):
    light = bpy.data.lights.new('Softbox',type='AREA')
    light.shape,light.size,light.size_y = 'RECTANGLE',width*S,height*S
    light.energy,light.color = power,color
    o = obj('Softbox',p,data=light)
    o.rotation_euler = (vec(target)-o.location).to_track_quat('-Z','Y').to_euler()


def view(target,azimuth,elevation,width,lens=62.,aperture=3.6):
    a,e = azimuth,elevation
    cam.data.lens = lens
    dist = width*lens/36
    direction = Vector((sin(a)*cos(e),-cos(a)*cos(e),sin(e)))
    cam.location = vec(target)+direction*(dist*S)
    cam.rotation_euler = (-direction).to_track_quat('-Z','Y').to_euler()
    cam.data.dof.focus_distance = dist*S
    cam.data.dof.aperture_fstop = aperture


def ramp(t,a,b):
    u = max(0.,min(1.,(t-a)/(b-a)))
    return u*u*(3-2*u)


def bolt(p, par=None, size=3.4):
    cyl(p,size,1.26,steel,.23,par)
    cyl((p[0],p[1],p[2]+.64),size*.49,.08,black,.02,par,n=6)


def carton(cache):
    deck = mat('Brushed aluminum',(.26,.31,.34),.42,.8,.73,.14,.019,scale=(.038,1,1))
    tool = mat('Petrol anodized',(.022,.122,.155),.29,.67,1.3,.12,.014)
    copper = mat('Oxide orange',(.79,.151,.03),.31,.51)
    bed = mat('Cast iron',(.045,.055,.065),.42,.65,2.,.2,.08)
    box((0,0,-36),(1900,1600,40),bed,4)
    for k in range(-5,6):
        box((0,k*88,-14),(1500,83,8),deck,1.1)
        for i in range(-4,5):
            if abs(i)>=2 or abs(k)>2:
                cyl((98*i,88*k,-10),6.7,.2,black)
                bolt((98*i,88*k,-9.92),size=5.4)
    for s in (-1,1):
        for side in (-1,1):
            box((s*325,side*270,-4),(95,52,12),bed,2.)
            box((s*325,side*270,3),(60,48,5),tool,1.)
            for dx in (-20,20):
                bolt((s*325+dx,side*270,6))
        box((s*343,0,-3),(13,980,12),steel,2.)
        box((s*361,0,-6),(4,980,5),copper,1.)
    box((0,0,-6),(234,166,9),bed,1.7)
    board((0,0,0),235,167,3.)
    moving = []
    guides = []
    for i,(az,half,w,h,l) in enumerate([(-pi/2,118,164,85,61),(pi/2,118,164,85,61),
                                          (0,84,237,88,83),(pi,84,237,88,83)]):
        axis = obj('Fold axis',(-half*sin(az),half*cos(az),0),rot=(0,0,az))
        wall = obj('Web',par=axis)
        flap = obj('Wing',(0,h,0),wall)
        board((0,h/2,0),w,h-1.8,3.,wall,cut=1.7)
        board((0,l/2,0),w-2,l-1.1,3.,flap,cut=6 if i<2 else 2.8)
        cyl((0,0,0),1.19,w-2,kraft,par=axis,rot=X)
        cyl((0,h,0),1.18,w-4,kraft,par=wall,rot=X)
        base = obj('Rotary die',par=axis)
        tip = obj('Tuck die',(0,h,0),base)
        moving.append((wall,flap,base,tip,i//2))
        for parent,length in [(base,h),(tip,l-6)]:
            box((0,length/2,-5.62),(47,length-6,5.5),tool,1.3,parent,radius=6)
            for side in (-1,1):
                x = side*16
                box((x,length/2,-2.19),(8,length-7,1.41),black,.56,parent)
                for yp in [10,length-10]:
                    cyl((x,yp,-8.5),3.5,.88,steel,.22,parent)
                    cyl((x,yp,-8.99),1.78,.11,black,par=parent,n=6)
            box((0,length/2,-8.45),(14,length-19,.4),bed,.18,parent,radius=5.)
            box((0,length/2,-8.7),(5,length-26,.38),copper,.14,parent,radius=2)
            cyl((0,0,-5.6),3.82,52,steel,.34,parent,X)
            for xx in (-20,0,20):
                cyl((xx,0,-5.6),4.01,10,tool,.22,parent,X)
        # Forks carry the upper arbor on the outside of the crease.
        for s in (-1,1):
            x = s*21
            box((x,h-4.4,-5.6),(4.1,9.5,5.8),tool,.81,base)
            cyl((x,h,-5.6),3.8,5.4,steel,.3,base,X)
            # A telescoping curved guide spans the exposed sector only.
            guide = path([(x,h,-5.6)]*11,1.92,tool,base,res=3)
            guides.append((guide,x,h,i//2))
        for x in (-29,29):
            box((x,0,-6),(7,18,8),bed,1.1,axis)
            bolt((x,5,-2),axis,2.6)
    lamp((-355,-245,590),(0,0,0),480,320,610,(1,.85,.69))
    lamp((260,400,380),(0,0,70),620,105,550,(.63,.84,1))
    lamp((540,-250,225),(0,0,60),180,440,260,(1,.95,.88))
    def update(f):
        q = cache['q'][f]
        for wall,flap,base,tip,i in moving:
            for j,o in enumerate((wall,flap,base,tip)):
                o.rotation_euler.x = q[2*j+i]
        for guide,x,h,i in guides:
            for j,pt in enumerate(guide.data.splines[0].points):
                a = max(.002,float(q[6+i]))*j/10
                pt.co = (*vec((x,h+5.6*sin(a),-5.6*cos(a))),1.)
        t = f/24
        u = ramp(t,.7,3.96)
        view((0,0,8+60*u-23*ramp(t,4.1,5.76)),.51+.2*u,1.07-.33*u,726-312*u,65)
    return update


def leaf(p,size,angle,green,vein,par=None):
    base = obj('Sweet basil',p,par,(0,0,angle))
    u,v = np.meshgrid(np.linspace(0,1,19),np.linspace(-1,1,13),indexing='ij')
    width = .329*size*np.sin(pi*u)**.77*(1+.05*np.sin(17*u+v))
    coords = np.stack((u*size,v*width,size*(.136*np.sin(pi*u)+.045*v**2+.028*np.sin(5*u)*v)),-1)
    grid('Sweet basil',coords,green,base)
    path(coords[:,6]+[0,0,.14],size*.006,vein,base)
    for i in (4,7,10):
        for sign in (1,-1):
            path([coords[i+j,6+sign*j]+[0,0,.1] for j in range(5)],.084,vein,base)


def bake():
    # Displaced cornicione, sauce, mozzarella, bubbled salami and fresh herbs.
    crust = mat('Wood fired dough',(.78,.38,.088),.59,grain=12,depth=1.8,
                colors=[(.25,(.96,.67,.32)),(.42,(.78,.346,.082)),(.55,(.51,.156,.028)),
                        (.64,(.185,.043,.008)),(.69,(.028,.009,.005))])
    sauce = mat('Passata',(.63,.032,.006),.33,grain=5,variation=.74,depth=.65)
    cheese = mat('Blistered fior di latte',(.98,.64,.3),.32,grain=12,depth=1.53,
                 colors=[(.32,(1,.87,.59)),(.49,(1,.72,.33)),(.56,(.93,.44,.084)),
                         (.61,(.59,.132,.015)),(.69,(.26,.036,.004))],coat=.09)
    red = mat('Crisped salami',(.56,.036,.008),.31,grain=3.1,depth=.45,
              colors=[(.26,(.15,.007,.002)),(.48,(.49,.028,.006)),(.6,(.71,.065,.008)),
                      (.67,(.98,.39,.17)),(.77,(1,.67,.37))],coat=.23)
    rim = mat('Roasted edge',(.24,.015,.003),.38,grain=2.7,variation=.8,depth=.34)
    green = mat('Basil',(.048,.227,.012),.36,grain=3.6,variation=.52,depth=.4)
    vein = mat('Leaf veins',(.209,.42,.044),.42)
    cyl((0,0,6.7),137,10,crust,3,n=144)
    a,t = np.meshgrid(np.linspace(0,2*pi,336,endpoint=False),np.linspace(pi*1.49,-.51*pi,52),indexing='ij')
    def wobble(a):
        return 2.1*np.sin(7*a)+1.25*np.cos(13*a+1.6)+.84*np.sin(31*a)
    noise = .89*np.sin(21*a+3*t)+.62*np.sin(39*a-5*t)+.46*np.sin(66*a+t)
    r = 131+wobble(a)+(13+noise+1.7*np.sin(12*a))*np.cos(t)
    z = 14+(11.6+noise+1.6*np.cos(9*a)+2*np.sin(17*a))*np.sin(t)
    skin = np.stack((r*np.cos(a),r*np.sin(a),z),-1)
    grid('Leavened rim',skin,crust,wrap=True)
    char = mat('Charred flour',(.053,.014,.004),.67,grain=1.7,variation=.83,depth=.25)
    # Place small oven spots directly on the displaced dough.
    for index in range(90):
        row = rng.integers(0,len(skin))
        col = rng.integers(20,34)
        size = .58+rand()**3*2.25
        oval(skin[row,col],(size,size*.89,.55*size),char,rot=(0,0,rand()*pi),n=10)
    cyl((0,0,13.6),125,5,sauce,1.9,n=144)
    a,t = np.meshgrid(np.linspace(0,2*pi,240,endpoint=False),np.linspace(1,0,95),indexing='ij')
    r = (116+1.4*wobble(a)+2.3*np.sin(18*a))*t
    x,y = r*np.cos(a),r*np.sin(a)
    z = 17+1.4*np.cos(x*.18+y*.11)*np.sin(y*.23)+.79*np.sin(.54*x)*np.cos(.68*y)+.35*np.sin(.84*y)
    grid('Melted cheese',np.stack((x,y,z),-1),cheese,wrap=True)
    for i in range(94):
        angle,rad = rand(0,2*pi),sqrt(rand())*114
        oval((rad*cos(angle),rad*sin(angle),16.85),(rand(4,15),rand(4,11),rand(1,4)),
             cheese if i%6 else sauce,rot=(0,0,angle),n=16)
    a,t = np.meshgrid(np.linspace(0,2*pi,52,endpoint=False),np.linspace(1,.001,12),indexing='ij')
    for count,rad,offset in [(1,0,0),(6,45,.2),(12,93,.4)]:
        for index in range(count):
            angle = offset+2*pi*index/count+rand(-.065,.065)
            cx,cy = rad*cos(angle)+rand(-4,4),rad*sin(angle)+rand(-4,4)
            radius = rand(15,19)
            phase = rand(0,6)
            r = radius*t*(1+.033*np.cos(5*a+phase))
            z = 20+(.4+rand(.6,2.9))*t**4+t**2*(1.4*np.cos(3*a+phase)+.65*np.sin(6*a))
            coords = np.stack((cx+r*np.cos(a),cy+r*np.sin(a),z),-1)
            meat = grid('Pepperoni',coords,red,wrap=True)
            meat.modifiers.new('Slice','SOLIDIFY').thickness = 1.65*S
            path(coords[:,0],.52,rim,loop=True)
    for a,r in [(.3,58),(2.1,73),(3.8,58),(5.48,78),(.9,17)]:
        for k in range(2):
            leaf((r*cos(a),r*sin(a),23.8+k*.47),rand(22,34),a-.67+1.46*k,green,vein)
    cherry = mat('Cherry tomato',(.57,.021,.009),.32,grain=8,variation=.22,depth=.12,coat=.16)
    for i in range(3):
        oval((-210+16*i,105+32*i,17),(20,20,18),cherry)
        leaf((-210+16*i,105+32*i,34),17,i*1.47,green,vein)
    for i in range(4):
        leaf((205,30,-1.3),rand(35,52),i*1.85,green,vein)


    for i in range(10):
        a = rand(0,2*pi)
        r = rand(4,23)
        oval((-215+r*cos(a),-98+r*sin(a),26),(1.37,.56,.21),green,rot=(0,0,a*1.3),n=8)
    return sauce


def pizza(cache):
    maple = mat('Walnut block',(.42,.207,.084),.47,grain=12,variation=.56,depth=.34,scale=(.043,1,.8))
    for i in range(-16,17):
        box((rand(-120,120),i*86,-26.28),(2450,85.55,50),maple,.49)
    napkin = mat('Woven linen',(.79,.71,.58),.89,grain=.83,variation=.3,depth=.21)
    printred = mat('Tomato ink',(.644,.029,.012),.54,grain=1.15,variation=.14,depth=.072)
    cream = mat('Ivory ink',(.97,.79,.491),.58,grain=1.,variation=.1)
    flour = mat('Unbleached board',(.82,.626,.386),.69,grain=1.2,variation=.15,depth=.082)
    cloth = obj('Tea towel',(272,25,0),rot=(0,0,-.24))
    def fold(x,y):
        return 1.7+1.2*np.sin(x*.195+y*.021)+.56*np.cos(.37*x-.03*y)+.72*np.sin(x*.073+y*.034)
    x,y = np.meshgrid(np.linspace(-62,62,82),np.linspace(-253,253,105),indexing='ij')
    cloth_surface = grid('Linen folds',np.stack((x,y,fold(x,y)),-1),napkin,cloth)
    cloth_surface.modifiers.new('Hem','SOLIDIFY').thickness = S*1.16
    for xx in (-52,-46,-43,44,47,53):
        x,y = np.meshgrid([xx-.95,xx+.95],np.linspace(-253,253,105),indexing='ij')
        grid('Woven stripe',np.stack((x,y,fold(x,y)+.12),-1),printred,cloth)
    sauce = bake()
    bowl = obj('Ceramic bowl',(-215,-98,0))
    cyl((0,0,12),35,25,cream,7,bowl)
    cyl((0,0,24.8),31,2,sauce,.54,bowl)
    ring((0,0,25),33,2.2,cream,bowl)
    board((0,0,0),310,310,2.5,top=flour,cut=6)
    for sign in (-1,1):
        side = obj('Folded rail',(sign*154,0,24),rot=(0,pi/2,0))
        board((0,0,0),46,307,2.5,side,printred if sign>0 else flour,flour if sign>0 else printred)
        box((sign*150,0,46),(10,306,2.6),flour,.47)
        for y in (-124,-107,105,122):
            cyl((sign*155.32,y,28),4.2,.19,core,par=None,rot=X)
    for s in (-1,1):
        rail = obj('Apron',(0,s*154,24),rot=(pi/2,0,0))
        board((0,0,0),305,46,2.5,rail,printred,flour)
    # Front rolled keeper. Open mortise between two rails with an angled lip.
    for sign in (-1,1):
        board((sign*94,-162,36),114,16,2.4,top=printred)
    box((0,-157.35,36),(75,5.2,2.4),kraft,.36)
    box((0,-168,36),(75,5.9,2.4),printred,.45)
    box((0,-169.24,39.5),(74,2.4,10.6),printred,.55,rot=(.77,0,0))
    for x in (-92,92):
        for i in range(9):
            box((x+(i-4)*10,-155.36,13+(i%2)*10),(10,.12,10),cream,.04)
    lid = obj('Scored lid',(0,155,49))
    board((0,-158.5,0),312,317,2.5,lid,printred,flour,8)
    cyl((0,155,49),1.32,303,kraft,rot=X)
    tongue = obj('Locking tab',(0,-317,0),lid)
    prism((0,0,0),[(-26,-38),(26,-38),(37.7,-15),(33,-15),(33,0),(-33,0),(-33,-15),(-37.7,-15)],
          2.24,printred,.49,tongue)
    cyl((0,0,0),1.19,66,kraft,par=tongue,rot=X)
    # A pair of short parallel compression marks across the hinge.
    for y in (-3.1,-5.9):
        box((0,y,-1.28),(294,.78,.16),kraft,.07,lid)
    for sign in [-1,1]:
        for x in (-119,-106,-93):
            box((sign*x,-18,-1.31),(7,2.8,.19),core,.084,lid,radius=1.28)
    # Two-color food packaging print, flush on the outer liner.
    for i in range(27):
        for j in range(2):
            for s in (-1,1):
                if (i+j)%2:
                    box((s*(144-10*j),-158+(i-13)*10,1.291),(10,10,.071),cream,par=lid)
                    if i not in [0,26]:
                        box(((i-13)*10,-158+s*(144-10*j),1.291),(10,10,.071),cream,par=lid)
    for radius,thick in [(102,1.5),(97,.63),(85,2)]:
        ink = ring((0,-158,0.),radius,thick,cream,lid,144)
        ink.scale.z = .04
        ink.location.z = S*1.32
    for i in range(12):
        a = 2*pi*i/12
        oval((91*cos(a),-158+91*sin(a),1.36),(2.3,2.3,.09),cream,lid)
    # A die printed tomato with a star calyx.
    for sign in (-1,1):
        oval((sign*17,-168,1.37),(39,47,.09),cream,lid,n=72)
    star = [(r*cos(i*pi/5+.34),-135+r*sin(i*pi/5+.34)) for i in range(10) for r in [33 if i%2==0 else 10]]
    prism((0,0,1.53),star,.07,printred,par=lid)
    stem = path([(0,-141,0),(0,-122,0),(10,-107,0),(26,-99,0)],3.4,cream,lid)
    stem.scale.z = .04
    stem.location.z = S*1.71
    head = obj('Vacuum follower')
    for z,r,h,m in [(1,19,2,black),(4,15,4,black),(7,17,3,black),(11,12,6,steel),
                    (17,9,6,black),(22,11,5,steel)]:
        cyl((0,0,z),r,h,m,.69,head)
    rod = obj('Swivel')
    oval((0,0,0),(8,8,8),steel,rod)
    cyl((0,0,340),5.7,680,steel,.5,rod)
    cyl((0,0,119),10,120,black,.92,rod)
    lamp((-385,-240,560),(0,0,22),295,420,526,(1,.84,.673))
    lamp((296,345,417),(0,0,10),230,390,423,(1,.886,.74))
    lamp((120,-450,166),(0,0,28),370,210,80,(.86,.93,1))
    def update(f):
        q,flex,arm,lift = cache['q'][f,:4]
        lid.rotation_euler.x = -q
        tongue.rotation_euler.x = pi/2-flex
        head.rotation_euler.x = -q
        def on_head(z):
            return vec((-99,155-210*cos(q)+z*sin(q),49+210*sin(q)+z*cos(q)+315*lift))
        head.location = on_head(1.25)
        rod.location = on_head(26)
        t = f/24
        u = ramp(t,.8,3.86)
        v = ramp(t,3.35,5.01)
        back = ramp(t,5.05,5.96)
        view((-14*back,5-57*u-52*v+89*back,104-66*u),.32-.11*u,
             .86-.23*u-.18*v+.28*back,628-178*u-180*v+182*back,59)
    return update


def camera_kit():
    leather = mat('Embossed leather',(.012,.015,.015),.54,grain=2.9,variation=.87,depth=.73)
    alloy = mat('Satin chrome',(.55,.54,.47),.29,.89,.57,.09,.013,scale=(.15,1,1))
    ebony = mat('Lens barrel',(.022,.024,.026),.29,.59,1.3,.12,.021)
    glass = mat('Coated optics',(.012,.036,.049),.125,.74,coat=.61)
    brass = mat('Champagne',(.675,.418,.14),.26,.81)
    bead = mat('Alignment enamel',(.74,.046,.007),.34)
    foam = mat('Charcoal foam',(.031,.039,.044),.92,grain=1.35,variation=.65,depth=.26)
    box((0,0,27),(262,174,49),foam,2.6)
    for sign in [-1,1]:
        box((0,sign*68,63),(262,38,25),foam,2.1)
        box((sign*113,0,63),(36,99,25),foam,2.1)
        box((sign*76,0,73),(6,60,15),leather,2.)
    body = obj('Rangefinder',(0,0,51))
    box((0,0,19),(177,92,38),leather,3.1,body,radius=7)
    box((0,36,20),(178,22,40),alloy,1.6,body,radius=5)
    box((0,-42,20),(178,11,40),alloy,1.5,body,radius=4)
    for y in [-36,24]:
        box((0,y,38.1),(171,1.4,1.6),ebony,.4,body)
    box((-63,-4,39),(31,55,12),leather,4.,body,radius=8)
    for x,w in [(63,28),(35,13)]:
        box((x,36,40.51),(w,14,2),ebony,.83,body,radius=2)
        box((x,36,41.71),(w-4,10,.72),glass,.31,body,radius=1.3)
    for x in [-70,-42]:
        cyl((x,48,22),10,6,alloy,.68,body,Y)
        cyl((x,52,22),7,2,ebony,.33,body,Y)
        cyl((x,53,22),4,2,alloy,.3,body,Y)
    for x in [-79,80]:
        for y in [-42,36]:
            bolt((x,y,40),body,1.63)
    lens = obj('Prime',(7,-4,38),body)
    for z,r,h,m in [(1.2,39,3,alloy),(4,37,3.6,ebony),(6,36.5,1.82,brass),
                    (10,36,7,ebony),(14,34,1.4,alloy),(17.4,34.7,6,ebony),
                    (21,33,2.1,ebony),(22,27,1,black),(22.6,21,1,glass)]:
        cyl((0,0,z),r,h,m,.43,lens,n=108)
    for r in [31.8,30.8,29.8,28.8,27.8,25,23,21]:
        ring((0,0,22.7),r,.42,ebony,lens,112)
    oval((0,0,22.9),(20.8,20.8,3.4),glass,lens,n=72)
    for j in range(104):
        a = j*pi/52
        box((36*cos(a),36*sin(a),10),(.87,.87,5.76),ebony,.18,lens,(0,0,a))
        if j%4==0:
            box((26*cos(a),26*sin(a),22.94),(1.28,.49,.21),alloy,.06,lens,(0,0,a))
    ring((0,0,22.94),31.2,.39,alloy,lens,128)
    ring((0,0,23.22),21.2,.44,brass,lens,112)
    for j in range(16):
        a = 2*pi*j/16
        box((27*cos(a),27*sin(a),23.13),(3.1,.83,.23),alloy,.094,lens,(0,0,a))
    cyl((0,41,1.08),2.19,1.76,bead,.44,lens)
    cyl((-37,15,39),3.45,2.73,alloy,.42,body)
    cyl((-37,15,40.4),2.34,.74,bead,.28,body)
    box((-46,36,40.3),(39,8,1.53),ebony,.67,body,radius=2)
    for j in range(15):
        box((-63+2.4*j,36,41.3),(.93,7,.83),alloy,.22,body)
    for y in (-26,-16,-6,4,14):
        box((-63,y,44.91),(26,1.21,1.14),leather,.47,body)
    for s in (-1,1):
        path([(s*88,11,77),(s*91,11,77),(s*93,10,77),(s*93,3,77),(s*88,3,77)],1.1,alloy)


def unbox(cache):
    slate = mat('Limestone',(.12,.119,.112),.66,grain=36,variation=.28,depth=.79)
    teal = mat('Evergreen lining',(.021,.146,.133),.64,grain=1.4,variation=.23,depth=.087)
    shell = mat('Fine kraft',(.537,.301,.133),.69,grain=1.64,variation=.18,depth=.096)
    tape = mat('Packing tape',(.495,.164,.025),.29,grain=1.9,variation=.09,depth=.036,
               scale=(.1,1,1),coat=.23)
    box((0,0,-21.5),(1950,1950,40),slate,2)
    board((0,0,0),269,179,3.)
    camera_kit()
    pivots = []
    for i,(a,offset,span,h,l) in enumerate([(0,90,265,119,89),(pi,90,265,119,89),
                                              (-pi/2,134,176,116,51),(pi/2,134,176,116,51)]):
        axis = obj('Lip',(offset*sin(a),-offset*cos(a),h),rot=(0,0,a))
        wall = obj('Case',(0,0,0),axis,(-pi/2,0,0))
        board((0,h/2,0),span,h-1.,3.,wall,teal,shell)
        for low,weight in [(16.,2.7),(20.,.81)]:
            box((0,h-low,-1.56),(span-.55,weight,.1),teal,.034,wall)
        pivot = obj('Opening flap',par=axis)
        board((0,l/2,0),span-.52,l-.88,3.,pivot,shell,teal if i<2 else kraft,cut=3.1)
        cyl((0,0,0),1.39,span,shell,par=axis,rot=X)
        pivots.append(pivot)
    clamp = obj('Pull head')
    for side in [-1,1]:
        box((0,0,side*2.4),(14,47,4),black,.88,clamp)
        box((-3,0,side*6.1),(20,48,5.5),steel,1.23,clamp)
    box((-11.5,0,0),(5,48,17),steel,1.17,clamp)
    spindle = obj('Lift')
    oval((0,0,0),(9,9,9),steel,spindle)
    cyl((0,0,350),5,700,steel,.57,spindle)
    cyl((0,0,119),9.4,156,black,1.,spindle)
    for z in [45,50,53]:
        cyl((0,0,z),9.71,1.61,steel,.22,spindle)
    # Longitudinal centerline from the solver. Transverse samples carry the
    # actual tape width and a slight scallop from cutting the release tab.
    def ribbon(f):
        data = cache['tape'][f]
        xyz = np.zeros((65,17,3))
        xyz[:,:,0] = data[:,0,None]
        xyz[:,:,1] = np.linspace(-21,21,17)
        xyz[:,:,2] = 120.71+data[:,1,None]
        xyz[-1,1::2,0] += .53
        return xyz
    film = grid('Peel strip',ribbon(0),tape)
    film.modifiers.new('Backing','SOLIDIFY').thickness = .22*S
    lamp((-376,-113,532),(0,0,64),250,475,527,(1,.871,.706))
    lamp((126,354,483),(0,0,84),442,91,415,(.774,.893,1))
    lamp((480,-280,260),(0,0,50),197,395,164,(1,.904,.795))
    def update(f):
        q = cache['q'][f]
        for i,o in enumerate(pivots):
            o.rotation_euler.x = q[i//2]
        xyz = ribbon(f)
        film.data.vertices.foreach_set('co',(xyz*S).astype('f').ravel())
        film.data.update()
        edge = xyz[1,8]-xyz[0,8]
        clamp.location = vec(xyz[0,8])
        angle = atan2(-edge[2],edge[0])
        clamp.rotation_euler.y = angle
        spindle.location = clamp.location+vec((-11*cos(angle),0,11*sin(angle)))
        t = f/24
        u = ramp(t,1.8,4.85)
        v = ramp(t,4.39,5.95)
        view((-21+21*ramp(t,0,3.6),0,80+22*u),.47-.28*u, .79+.47*u,
             432+80*ramp(t,1.2,4.28)-50*v,67)
    return update


def configure(width,samples):
    global cam,steel,black,kraft,core,flute
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    settings = bpy.context.preferences.addons['cycles'].preferences
    settings.compute_device_type = 'OPTIX'
    settings.get_devices()
    devices = []
    for d in settings.devices:
        d.use = d.type=='OPTIX'
        if d.use:
            devices.append(d.name)
    if not devices:
        raise RuntimeError('No OptiX adapter')
    c = scene.cycles
    c.device = 'GPU'
    c.samples = samples
    c.seed = 731
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 3
    c.use_denoising = True
    c.denoiser = 'OPTIX'
    c.sample_clamp_indirect = 4.5
    c.caustics_reflective = False
    c.caustics_refractive = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x = scene.render.resolution_y = width
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    image = scene.render.image_settings
    image.file_format, image.color_mode, image.color_depth, image.compression = 'PNG','RGB','8',10
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure = .16
    scene.world = bpy.data.worlds.new('Bounce')
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (.574,.667,.804,1.)
    bg.inputs['Strength'].default_value = .38
    cam = obj('Tabletop',data=bpy.data.cameras.new('Prime'))
    cam.data.sensor_width = 36
    cam.data.dof.use_dof = True
    scene.camera = cam
    steel = mat('Stainless',(.52,.58,.61),.24,.87,.62,.097,.012)
    black = mat('Elastomer',(.015,.019,.022),.46,grain=.81,variation=.23)
    kraft = mat('Kraft liner',(.53,.312,.144),.73,grain=1.62,variation=.236,depth=.09,scale=(.65,1,1))
    core = mat('Recesses',(.091,.039,.011),.85)
    flute = mat('Flute',(.54,.34,.156),.81)
    return scene, devices


def main():
    scene_id,directory,a,b,width,samples = sys.argv[sys.argv.index('--')+1:]
    width,samples = int(width),int(samples)
    out = Path(directory)
    frames = out/'frames'
    frames.mkdir(exist_ok=True)
    stills = os.environ.get('STILLS','').strip()
    indices = [int(x) for x in stills.split(',') if x.strip()] if stills else list(range(int(a),int(b)))
    assert all(0<=f<144 for f in indices)
    with np.load(out/'state.npz',allow_pickle=False) as raw:
        cache = dict(raw)
    assert cache['q'].shape == (144,11) and all(np.isfinite(a).all() for a in cache.values())
    scene,devices = configure(width,samples)
    update = {'carton':carton,'pizza':pizza,'unbox':unbox}[scene_id](cache)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta = dict(scene=scene_id,render_sha256=digest,sha256=digest,width=width,
                resolution=[width,width],samples=samples,devices=devices,seed=731,
                blender=bpy.app.version_string,engine='Cycles OptiX',denoising='OptiX')
    (out/'render_meta.json').write_text(json.dumps(meta,indent=2))
    for f in indices:
        update(f)
        bpy.context.view_layer.update()
        scene.render.filepath = str(frames/f'{f:04d}.png')
        bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    main()
