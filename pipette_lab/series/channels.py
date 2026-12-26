"""Four independent pneumatic circuits and axisymmetric capillary modes."""
import warp as wp
from series import PI, DT, TIP, TAPER, DA, WA, DONOR, FLOOR, INITIAL, SOURCE, GAMMA
AREA = PI*TIP*TIP
HOLD = 2.*PI*.79*GAMMA*.78/9.81
FIELDS = 'tube q pendant damage drawn received count impacts pressure h1 v1 h2 v2 source_h source_v'.split()

@wp.kernel
def cycle(control: wp.array2d(dtype=float), s: wp.array2d(dtype=float),
          drops: wp.array3d(dtype=float), start: int, steps: int):
    i = wp.tid()
    for step in range(steps):
        k = start+step
        y = control[k,0]
        z = control[k,1]
        stroke = control[k,i+2]
        v = s[i,0]
        h = DONOR-s[i,4]/DA+s[i,13]-z
        wet = y > SOURCE-3.0 and h > 0.0
        # Inertia and Poiseuille losses for a tapered liquid slug + short tip.
        b = wp.pow(TIP*TIP*TIP+3.0*TAPER*v/PI,1.0/3.0)
        length = (b-TIP)/TAPER
        inert = 0.001*(1.1/AREA+length/(PI*TIP*b))
        visc = 8.0*0.009/PI*(1.1/wp.pow(TIP,4.0)+length*(TIP*TIP+TIP*b+b*b)/(3.0*wp.pow(TIP*b,3.0)))
        gas = 265.0+stroke-v
        p = 101325.0*(v-stroke)/gas
        dp = -p-9.81*length+0.95*GAMMA/b
        if wet:
            dp += 9.81*h
        else:
            dp += 2.0*GAMMA/wp.max(TIP,wp.pow(0.2387324*s[i,2],1.0/3.0))
        q = s[i,1]
        q = (inert*q+DT*dp)/(inert+DT*(visc+0.0006*wp.abs(q)/(AREA*AREA)+DT*101325.0*265.0/(gas*gas)))
        if not wet:
            q = wp.min(q,0.0)
        dv = wp.max(q*DT,-v)
        s[i,0] = v+dv
        s[i,1] = dv/DT
        s[i,8] = p
        if wet:
            s[i,4] += dv
            displacement = 3.1*(control[k-1,1]-z)-dv
            s[i,13] += 1.25*displacement/DA
        else:
            s[i,2] -= dv

        # Tate balance with inertial pinch delay and retained tip film.
        if s[i,2] > HOLD:
            s[i,3] += DT*wp.sqrt((s[i,2]/HOLD-1.0)*GAMMA/(0.001*0.79*0.79*0.79))
        if s[i,3] >= 1.0 and s[i,6] < 8.0:
            j = int(s[i,6])
            mass = s[i,2]-0.85
            radius = wp.pow(mass*0.2387324,1.0/3.0)
            drops[i,j,0] = mass
            drops[i,j,1] = z-1.45*radius
            drops[i,j,2] = 0.49*s[i,1]/AREA
            drops[i,j,3] = float(k)*DT
            drops[i,j,4] = -1.0
            s[i,2] = 0.85
            s[i,3] = 0.0
            s[i,6] += 1.0
        for j in range(int(s[i,6])):
            if drops[i,j,4] < 0.0:
                drops[i,j,2] -= 9810.0*DT
                drops[i,j,1] += DT*drops[i,j,2]
                r = wp.pow(drops[i,j,0]*0.2387324,1.0/3.0)
                level = FLOOR+INITIAL+s[i,5]/WA+s[i,9]+s[i,11]
                if drops[i,j,1]-r <= level and y < 1.0:
                    drops[i,j,4] = float(k)*DT
                    s[i,5] += drops[i,j,0]
                    s[i,7] += 1.0
                    impulse = drops[i,j,2]*drops[i,j,0]/(WA*(level-FLOOR))
                    s[i,10] += 1.5*impulse
                    s[i,12] += 1.3*impulse
        # First two Neumann modes on the well and first on the donor.
        for m in range(3):
            w = 1.25219
            depth = INITIAL+s[i,5]/WA
            if m == 1:
                w = 2.29268
            if m == 2:
                w = 0.97998
                depth = DONOR-s[i,4]/DA-FLOOR
            omega2 = (9810.0*w+52000.0*w*w*w)*wp.tanh(w*depth)
            a = 9+2*m
            s[i,a+1] = (s[i,a+1]-DT*omega2*s[i,a])/(1.0+DT*(16.0+29.0*w*w))
            s[i,a] += DT*s[i,a+1]
