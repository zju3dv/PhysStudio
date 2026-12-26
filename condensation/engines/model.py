"""Shared chart and rigid contact poses. Coordinates in mm, times in seconds."""
import math
FPS, FRAMES = 24, 144
N = 576
SCENES = ('cola','mirror','wiper')
LENGTH = (2*math.pi*32,160.,360.)
# Height above base, outer radius
PROFILE = [(0,24),(2,29),(6,31),(13,31.5),(26,31),(46,28),(63,27),
           (84,29),(103,32),(132,32),(145,31),(155,28),(167,22),
           (180,15),(190,13),(207,12.3),(209,14),(213,14),(215,13)]
def radius(z):
    for i in range(len(PROFILE)-1):
        a,r=PROFILE[i]
        b,s=PROFILE[i+1]
        if z<=b:
            t=max(0,(z-a)/(b-a))
            g,h=PROFILE[max(0,i-1)]
            j,k=PROFILE[min(i+2,len(PROFILE)-1)]
            return r+(s-r)*t*t*(3-2*t)+(b-a)*t*(1-t)*((1-t)*(s-h)/(b-g)-t*(k-r)/(j-a))
    return PROFILE[-1][1]

def ease(t):
    t=min(1,max(0,t))
    return t*t*(3-2*t)

def pose(scene,t):
    # (centre x, centre z, indentation radius or blade angle, lift)
    if scene=='mirror':
        u=ease((t-1.68)/3.55)
        d=ease((t-1.36)/.43)*ease((5.48-t)/.42)
        lift=105*(1-ease((t-.73)/.85))+115*ease((t-5.25)/.7)
        return (-55+110*u+lift*.62, 30-60*u+19*math.sin(u*2*math.pi)-lift*.65,9.6*math.sqrt(d),lift)
    if scene=='wiper':
        return (0.,-285.,-1.04+2.08*(ease((t-.85)/1.91)-ease((t-3.18)/2.03)),0.)
    return (0.,0.,0.,0.)
