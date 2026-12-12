"""Original, seamless printed cottons for Dynamic Duo. No texture downloads."""
from pathlib import Path
from argparse import ArgumentParser
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image, ImageDraw, ImageFilter


def cotton(im, seed):
    size = 1536
    rgb = np.array(im.resize((size, size), Image.Resampling.LANCZOS), dtype='f')
    rng = np.random.default_rng(seed)
    x = np.arange(size) * np.pi / 4
    # A small random offset in the bundles and alternating over-under weave.
    yarn = rng.normal(0, .05, (2, size//4)).repeat(4, axis=1)
    warp = np.cos(x[:, None] + yarn[0])
    weft = np.cos(x + yarn[1,:,None])
    height = .40 * (warp**2 + weft**2) + .20 * np.cos(x[:,None])*np.cos(x)
    noise = rng.normal(0, .026, (size, size))
    gain = (1 + .09*(height-.35) + noise + .29*(yarn[0]+yarn[1,:,None]))
    return Image.fromarray(np.clip(rgb*gain[...,None], 0, 255).astype('uint8'))


def chintz():
    # Coordinates on a periodic 600-unit block print. The brush works in
    # complex coordinates, making a whole sprig easy to turn on its stem.
    size, s = 600, 5
    cream, ink, gold = '#fff2da', '#43252e', '#d79760'
    leaf, leaf2, rose, coral = '#535f46', '#35403f', '#982f41', '#d76960'
    blue, blue2, pale = '#475367', '#79939d', '#f7bc9b'
    im = Image.new('RGB', (size*s, size*s), cream)
    draw = ImageDraw.Draw(im)
    polar = lambda t: complex(math.cos(t), math.sin(t))
    rng = np.random.default_rng(212)
    def paint(z, color, width=0):
        x = np.array([[v.real, v.imag] for v in z])
        lo, hi = x.min(0)-width, x.max(0)+width
        for i in range(math.floor(lo[0]/size), math.floor(hi[0]/size)+1):
            for j in range(math.floor(lo[1]/size), math.floor(hi[1]/size)+1):
                p = list(((x-[i*size,j*size])*s).reshape(-1))
                if width:
                    draw.line(p, color, max(1,round(s*width)), joint='curve')
                else:
                    draw.polygon(p, color)
    def dot(c,r,col):
        paint([c + r*polar(i*math.pi/8) for i in range(16)], col)
    def bez(a,b,c):
        return [a*(1-t)**2 + 2*b*t*(1-t) + c*t**2 for t in np.linspace(0,1,15)]
    def petal(c,d,w,col,bend=0,vein=True,trim=True):
        a = c + d
        mid = c + d*(.52+1j*bend)
        path = bez(c,mid+d*1j*w,a) + bez(a,mid-d*1j*w,c)
        paint(path, col)
        if trim:
            paint(path, ink, .75)
        if vein:
            paint(bez(c,mid,a-.08*d), cream,.8)
    def blossom(c,r,kind):
        angle = rng.uniform(-.5,.5)
        if kind == 2:
            for j in range(7):
                t = j*math.tau/7 + angle
                d = polar(t)*r
                petal(c, d*1.26, .47, blue2, .12, False)
                petal(c, d, .44, rose, .12, False, False)
                petal(c, d*.78, .32, pale, .12, False, False)
                petal(c, d*.68, .24, leaf, .1)
                petal(c, d*.86*polar(.45), .44, coral, 0)
        else:
            for j in range(10):
                t = math.tau*j/10 + angle
                d = r*polar(t)*rng.uniform(.90,1.06)
                petal(c,d,.37,[rose,blue,leaf,coral][kind], .05,False)
                dot(c + d*.76,.108*r,[coral,blue2,cream,gold][kind])
                petal(c,d*.68*polar(.24),.53,[coral,rose,ink,rose][kind],-.09,True,False)
        dot(c,r*.36,ink)
        dot(c,r*.30,gold if kind!=0 else rose)
        for t in range(8):
            dot(c+r*.24*polar(t*math.pi/4),r*.045,cream)
        dot(c,r*.13,ink)
        dot(c,r*.08,cream)
    def bud(c,d,col):
        petal(c,d,.53,col,0,False)
        for side in (1,-1):
            petal(c,d*(.95+.23j*side),.34,coral,.13*side,True)
            petal(c,d*(.58+.36j*side),.24,leaf2,-.12*side,False)
        petal(c,d*.33,.55,blue,0,False)
    for i in range(4):
        pos=lambda y: 65+150*i + 34*math.sin((y+i*75)*math.pi/150) + 1j*y
        paint([pos(y) for y in range(-10,611,2)],leaf2,1.3)
        for j in range(8):
            y = j*75 - 75*i
            side = (-1)**j
            c = pos(y)
            d = side*rng.uniform(43,62) + 1j*rng.uniform(40,62)
            # Long curving stem and alternating leaves.
            branch = bez(c,c+d*(.28+.29j*side),c+d)
            paint(branch,leaf2,1.35)
            for k,loc in enumerate((2,5,7,9)):
                t = side*(-1)**k
                base = branch[loc]
                v = d*rng.uniform(.37,.56)*polar(t*rng.uniform(.55,1.04))
                petal(base,v,.39,leaf2 if k%3 else leaf,t*.3)
            if (i+j)%3 == 1:
                bud(c+d,d*polar(-.1*side)*.44,rose)
            else:
                blossom(c+d, rng.uniform(16,24), (i+j+2*(j//2))%4)
            c = pos(y+35)
            d = -side*43 + 45j
            branch = bez(c,c+d*(.75-.26j*side),c+d)
            paint(branch,leaf,1)
            for k in range(4):
                base = branch[4+3*k]
                for t in (-1,1):
                    v = d*rng.uniform(.16,.28)*polar(side*t*.83)
                    petal(base,v,.43,leaf if t==1 else rose,0,False,False)
            if (i+j)%2:
                blossom(c+d, 10, (i+j//2)%2)
            else:
                for k in range(-2,3):
                    p = c+d+d*.24*polar(k*.56)
                    paint([c+d,p],leaf,1.)
                    dot(p,2.6,rose if k%2 else gold)
    # Secondary miniature buds and curving stems in the wider spaces.
    # Use periodic distances so the repeat remains continuous on all sides.
    for k in range(30):
        thumb=np.array(im.resize((200,200), Image.Resampling.BOX))
        margin,nearest=distance_transform_edt(np.tile(thumb[:,:,1]>176,(3,3)),return_indices=True)
        center=margin[200:400,200:400]
        y,x=np.unravel_index(center.argmax(),center.shape)
        radius=center[y,x]*3
        if radius<19:
            break
        c=(x+.5)*3+1j*(y+.5)*3
        ey,ex=nearest[:,y+200,x+200]-200
        a=(ex+.5)*3+1j*(ey+.5)*3
        d=c-a
        side=(-1)**k
        mid=a+d*(.68+.45j*side)
        path=bez(a,mid,c)
        paint(path,leaf2,1.3)
        for j in [4,7,10]:
            for t in [-1,1]:
                v=path[j]
                direction=(c-a)*polar(.83*t+.28*side)
                petal(v,direction*.43,.36,leaf if t==1 else leaf2,.25*side,True,False)
        if k%4==0:
            bud(c-.15*d,d*.74,blue2)
        else:
            blossom(c,min(26,.48*radius),[0,1,2,0,3][k%5])
    return cotton(im.filter(ImageFilter.GaussianBlur(.91)), 172)


def silk():
    # Raised warp and weft yarns with alternating intersections. The height
    # repeat is separate from the pigments, so ink does not emboss a pattern.
    rng=np.random.default_rng(5474)
    n=1024
    wav=(np.arange(n,dtype='f')+.5)*(np.pi/8.)
    x=wav[None,:]+.025*np.sin(2*wav[:,None])
    y=wav[:,None]+.026*np.cos(2*wav[None,:])
    mask=np.cos(x)*np.cos(y)
    warp=np.sqrt(.1+.9*np.cos(x)**2)+.30*mask
    weft=np.sqrt(.1+.9*np.cos(y)**2)-.30*mask
    yarn=np.maximum(warp,weft)
    yarn+=rng.normal(0,.025,(n,n))
    return Image.fromarray(np.clip(255*(yarn-.3),0,255).astype('uint8'))



def tartan():
    size = 1536
    t = np.arange(size)%768
    colors = np.array([[35,59,46],[72,84,70],[196,192,164],[26,32,44],[152,91,66]])
    bands = np.zeros(size, int)
    r = np.abs(t-384)
    for edge,idx in [(315,3),(273,1),(234,3),(211,2),(97,3),(79,2),(34,3),(9,4)]:
        bands[r<edge]=idx
    bands[r>376]=2
    a=colors[bands].astype('f')
    # Twill diagonal and the two opposing stripe sets.
    w = np.where(((t[:,None]+t)//3)%2,.28,.72)
    rgb = w[:,:,None]*a + (1-w[:,:,None])*a[:,None]
    return cotton(Image.fromarray(rgb.astype('uint8')), 171)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    chintz().save(args.out/'chintz.png',compress_level=1)
    silk().save(args.out/'silk.png',compress_level=2)
    tartan().save(args.out/'tartan.png',compress_level=1)
