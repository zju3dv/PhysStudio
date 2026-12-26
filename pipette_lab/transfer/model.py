"""Shared instrument dimensions in millimetres and actuator tracks."""
import math

FPS = 30
HZ = 60   # sampled physical time, 2x slow motion on playback
STEPS = 384
DT = 1.0 / (HZ * STEPS)
N = 65
DX = 0.525
R = 16.1
CUP_X = 20.5
BOTTOM = 2.1
AREA = math.pi * R ** 2
LEVELS = (23.0, 17.3)
BULB_Z = 84.0
TIP = 1.0
BORE = 2.58
# Inner bore is a conical frustum followed by a uniform tube.
TAPER = 39.
TIP_OUT = 1.28
BORE_OUT = 2.95
BULB_R = 6.25
BULB_BASE_R = 2.8
BULB_WALL = 0.35  # nominal, for mass and optional render thickness
DOME_Z = 31.
PLATE_Z = 18.5
PLATE_HALF = 8.
PLATE_WIDTH = 20.  # suggested full Y coverage, solver assumes infinite width
EDGE = 0.32  # parabolic setback, 1/mm
WET_ANGLE = 75.0  # effective column contact angle through liquid, degrees
SIGMA = 65.0  # mN/m
SUPPORT_FACTOR = 0.81
DROP_THRESHOLD = 2.0*math.pi*TIP_OUT*SIGMA*SUPPORT_FACTOR/9.81
PRIME_GAP = 4.04
TRAVEL = (6.65, 5.26, 4.97, 4.72, 4.50, 4.30, 4.11)
CONE = math.pi * TAPER * (TIP**2 + TIP*BORE + BORE**2) / 3.
CAP = CONE + (BULB_Z - TAPER) * math.pi * BORE**2
MAX_DROPS = 16
FIELDS = ('bulb_mm3 air_atm_mm3 tube_mm3 q_mm3_s gauge_pa pendant_mm3 neck '
          'source_mm3 target_mm3 released landed air_mode aspirated_mm3 '
          'contact_uN peak_stretch min_area_ratio vented_mm3').split()

def smooth(a, b, f):
    u = max(0., min(1., (f-a)/(b-a)))
    return u*u*u*(10.+u*(-15.+6.*u))

def motion(f):
    traverse = smooth(88, 120, f)
    x = CUP_X * (2*traverse-1)
    z = 40.0 - 22.5*smooth(16, 36, f) + 32.5*smooth(71, 93, f) - 4*smooth(110, 124, f)
    squeeze = smooth(1, 19, f) - smooth(37, 69, f)
    gap = TRAVEL[0] - (TRAVEL[0]-PRIME_GAP)*squeeze
    # Meter the plate travel progressively as the contact patch grows.
    for i in range(6):
        gap -= (TRAVEL[i]-TRAVEL[i+1])*smooth(119+18*i, 132+18*i, f)
    return x, z, gap

def column(v):
    if v >= CONE:
        return TAPER + (v-CONE)/(math.pi*BORE**2)
    slope = (BORE-TIP)/TAPER
    return ((TIP**3 + 3*slope*max(v,0.)/math.pi)**(1./3.)-TIP)/slope
