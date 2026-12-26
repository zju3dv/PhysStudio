"""Fast independent numerical checks. Run python -m unittest -v test_physics."""
import unittest
from collections import Counter

import numpy as np
import warp as wp

import physics
from model import (BORE, CAP, CONE, DX, FIELDS, TAPER, TIP, column, BULB_Z,
                   BORE_OUT, TIP_OUT, N, MAX_DROPS, CUP_X, DROP_THRESHOLD,
                   PLATE_Z, TRAVEL, PRIME_GAP, motion)
from simulate import shell, sources


def potential(x, tri, ref):
    a,b,c = x[tri].transpose(1,0,2)
    u = (b-a)*ref[:,0:1]
    v = (b-a)*ref[:,1:2]+(c-a)*ref[:,2:3]
    jac_sq = np.sum(np.cross(u,v)**2,axis=1)
    density = 0.5*physics.MU_H*(np.sum(u*u+v*v,axis=1)+1/jac_sq-3.)
    energy = np.dot(density,ref[:,3])
    volume = np.sum(a*np.cross(b,c))/6.
    return np.array([energy,volume])


class NumericalTests(unittest.TestCase):
    def test_shell_is_closed(self):
        rest,tri,ref,_,inv_mass = shell()
        edges = Counter((int(t[j]),int(t[(j+1)%3])) for t in tri for j in range(3))
        self.assertTrue(all(n==1 and edges[b,a]==1 for (a,b),n in edges.items()))
        self.assertEqual(len(rest)-len(edges)//2+len(tri),2)
        self.assertTrue(np.all(inv_mass[rest[:,2]<=1.]==0))
        energy,vol = potential(rest.astype(float),tri,ref.astype(float))
        # Dimensionless rest energy accounts for float32 reference rounding.
        self.assertLess(abs(energy)/(physics.MU_H*ref[:,3].sum()),1.e-12)
        self.assertTrue(3960.<vol<3975.)
        np.testing.assert_array_equal(tri[-32:,2],len(rest)-1)
        np.testing.assert_array_equal(tri[-32:,1],np.arange(32))
        np.testing.assert_array_equal(tri[-32:,0],(np.arange(32)+1)%32)
        self.assertTrue(np.all(ref[:-32,3]>0) and np.all(ref[-32:,3]==0))

    def test_instrument_dimensions(self):
        rest = shell()[0].astype(float)
        z = rest[:,2]
        r = np.linalg.norm(rest[:,:2],axis=1)
        np.testing.assert_allclose(r[:32],2.8,atol=1.e-6)
        np.testing.assert_allclose(r[(z>=6)&(z<=31)],6.25,atol=1.e-6)
        np.testing.assert_allclose(np.hypot(r[z>=31],z[z>=31]-31),6.25,atol=3.e-6)
        self.assertEqual(BULB_Z+max(z),121.25)
        self.assertEqual((TIP,TIP_OUT,BORE,BORE_OUT,TAPER),(1.,1.28,2.58,2.95,39.))
        self.assertAlmostEqual(column(CAP),BULB_Z)
        self.assertAlmostEqual(physics.AT,np.pi*TIP**2)
        self.assertAlmostEqual(physics.AB,np.pi*BORE**2)

    def test_actuator_track(self):
        np.testing.assert_allclose(motion(36),(-20.5,17.5,PRIME_GAP))
        np.testing.assert_allclose(motion(69),(-20.5,17.5,TRAVEL[0]))
        np.testing.assert_allclose(motion(239),(20.5,46.,TRAVEL[-1]))
        for i in range(6):
            self.assertAlmostEqual(motion(119+18*i)[2],TRAVEL[i])
            self.assertAlmostEqual(motion(132+18*i)[2],TRAVEL[i+1])

    def test_hydraulic_feedback(self):
        # Fix gas inventory. Squeezing the sealed cavity must discharge liquid
        # and drive the wall outward. Expansion must pull the wall inward.
        wp.init()
        def step(delta, pendant):
            state = np.zeros(len(FIELDS),dtype='f')
            state[0] = 3960.+delta
            state[1] = 3960.+CAP-100.
            state[2] = 100.
            state[5] = pendant
            s = wp.array(state,dtype=float)
            ctrl = wp.array(np.array([[CUP_X,46.,6.65]]*2,'f'),dtype=wp.vec3)
            tick = wp.array(np.array([1],np.int32),dtype=int)
            drops = wp.zeros((MAX_DROPS,6),dtype=float)
            h = wp.zeros((2,N,N),dtype=float)
            imp = wp.zeros(3,dtype=float)
            wp.launch(physics.hydraulic,1,[s,ctrl,tick,drops,h,imp])
            x = wp.array(np.array([[6.,0.,PLATE_Z]],'f'),dtype=wp.vec3)
            dv = wp.array(np.array([[1.,0.,0.]],'f'),dtype=wp.vec3)
            v = wp.zeros(1,dtype=wp.vec3)
            f = wp.zeros(1,dtype=wp.vec3)
            inv = wp.array(np.array([1.],'f'),dtype=float)
            wp.launch(physics.advance,1,[x,v,inv,f,dv,s,ctrl,tick])
            result = s.numpy().copy()
            self.assertAlmostEqual(float(result[2]+result[5]),100.+pendant,delta=2.e-5)
            self.assertAlmostEqual(float(result[4]),physics.P0*(result[1]/
                                   (result[0]+CAP-result[2])-1.),delta=0.05)
            return result,float(v.numpy()[0,0])
        with wp.ScopedDevice('cpu'):
            compressed,v1 = step(-50.,DROP_THRESHOLD-1.)
            expanded,v2 = step(50.,DROP_THRESHOLD+1.)
        self.assertTrue(compressed[3]<0. and compressed[4]>0. and v1>0.)
        self.assertTrue(expanded[3]==0. and expanded[4]<0. and v2<0.)
        self.assertEqual(compressed[6],0.)
        self.assertGreater(expanded[6],0.)

    def test_virtual_work(self):
        # Compare Warp's full assembled pressure gradient and membrane forces
        # against a separate double-precision energy and volume calculation.
        wp.init()
        rest,t,ref,_,_ = shell()
        state = rest.copy()
        state[:,0] *= 0.88
        state[:,1] *= 1.045
        state[:,2] += 0.04*state[:,0]
        with wp.ScopedDevice('cpu'):
            x = wp.array(state,dtype=wp.vec3)
            tri = wp.array(t,dtype=wp.vec3i)
            mat = wp.array(ref,dtype=wp.vec4)
            f,dv = [wp.zeros(len(x),dtype=wp.vec3) for _ in range(2)]
            s = wp.zeros(len(FIELDS),dtype=float)
            wp.launch(physics.clear,1,[s])
            wp.launch(physics.membrane,len(t),[x,tri,mat,f,dv,s])
            force = f.numpy().astype(float)
            grad = dv.numpy().astype(float)
        eps = 1.e-6
        state = state.astype(float)
        ref = ref.astype(float)
        rng = np.random.default_rng(871)
        for direction in [state,*rng.normal(size=(3,*state.shape))]:
            p = potential(state+eps*direction,t,ref)
            m = potential(state-eps*direction,t,ref)
            actual = np.array([-np.sum(force*direction),np.sum(grad*direction)])
            np.testing.assert_allclose(actual,(p-m)/(2*eps),rtol=3.e-5,atol=1.e-4)

    def test_column_round_trip(self):
        for vol in [0.,1.,CONE-1.e-6,CONE,CONE+1.e-6,360.,CAP]:
            h = column(vol)
            r = TIP+(BORE-TIP)*min(1.,h/TAPER)
            test = np.pi*min(h,TAPER)*(TIP*TIP+TIP*r+r*r)/3.
            test += max(0.,h-TAPER)*np.pi*BORE*BORE
            self.assertAlmostEqual(test,vol,places=8)

    def test_wave_sources_have_zero_mean(self):
        shape = sources()[:2].astype(float)
        self.assertTrue(np.all(shape.max(axis=(1,2))>0))
        np.testing.assert_allclose(shape.sum(axis=(1,2))*DX**2,0.,atol=1.e-7)


if __name__=='__main__':
    unittest.main()
