"""Geometry and actuator commands. Lengths in millimeters."""
import math

FPS = 24
FRAMES = 192
HZ = 120
SUB = 80
DT = 1. / (HZ * SUB)
PI = math.pi

# Parallel pipette.
TIP = 0.62
TAPER = 0.079
PITCH = 9.
SOURCE = 30.
DONOR_R = 3.91
WELL_R = 3.06
DA = PI * DONOR_R**2
WA = PI * WELL_R**2
DONOR = 9.25
FLOOR = 0.8
INITIAL = 1.12
DOSES = [48., 69., 76., 102.]
# Capillary stage.
LIP = 0.475
GAMMA = 52.
N = 33
SEP = 3.58
ANGLE = 44.
COS = math.cos(math.radians(ANGLE))
GRID = 121
DX = 0.08

def smooth(a, b, f):
    u = max(0., min(1., (f-a)/(b-a)))
    return u*u*u*(10.+u*(-15.+6.*u))

def rack(f):
    y = SOURCE*(1.-smooth(62,94,f))
    z = 15.2-9.7*smooth(0,19,f)+13.1*smooth(51,70,f)-5.4*smooth(86,101,f)+8*smooth(164,189,f)
    strokes = [v*(smooth(19,49,f)-smooth(96+6*i,137+8*i,f)) for i,v in enumerate(DOSES)]
    return [y,z,*strokes]

def stage(f):
    x = SEP*(smooth(66,88,f)-0.5)
    z = 5.3-4.02*smooth(3,36,f)+4.6*smooth(40,70,f)-4.6*smooth(83,116,f)+5.3*smooth(120,153,f)
    piston = 4.55*smooth(2,39,f)+4.4*smooth(82,119,f)
    return [x,z,piston]

def column(v):
    return ((TIP**3+3.*TAPER*max(v,0.)/PI)**(1/3)-TIP)/TAPER

def cap_height(v,r):
    m = 3*v/PI
    return 2*r*math.sinh(math.asinh(m/r**3)/3)
