"""Cross-solver tests for the Dynamic Duo split.

Use a single material point to isolate the contact law from internal stress.
The inclined belt follows the friction experiment in Fig. 3. It is a local
test, with no elasto-plastic block or inter-particle shear.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from .fem import FEM
from .mpm import MPM


def belt(mu, device, steps=240, n=40):
    h = .002
    theta = np.arctan(.6)
    normal = np.array([np.sin(theta), 0, np.cos(theta)])
    down = np.array([np.cos(theta), 0, -np.sin(theta)])
    center = np.array([0., 0., .2])
    speed = .06
    tangent = np.array([0., 1., 0.])
    rest = center + np.outer([-.4, .65, -.4], down) + np.outer([-.45, 0., .45], tangent)
    m = MPM('water', 1, .006, [-.16,-.05,.0], [.4,.05,.35], device=device)
    f = FEM(rest, [[0, 1, 2]], [0,1,2], radius=m.radius, mu=mu, tol=2.e-5,
            max_iter=240, epsv=.0001)
    hat = (center + normal * (f.radius + f.dhat))[None, :]
    m.add(hat)
    rows = []
    for k in range(1,steps+1):
        p, v = m.x.numpy(), m.v.numpy()
        fn, ft, vb, hat, info = f.step(p, v, m.mass, h, n, hat,
                                      targets=rest - down * (k*h*speed))
        assert info['converged'] and info['force_balance'] < 1.e-9
        m.set_contact(fn, ft, vb)
        m.advance(h, n)
        pos = m.x.numpy()[0]
        rows.append([h*k, m.v.numpy()[0] @ down, (pos-center) @ normal - f.radius,
                     fn[0] @ normal, -ft[0] @ down])
    t, v, gap, pressure, friction = np.array(rows).T
    predicted = 9.81 * (np.sin(theta) - mu * np.cos(theta))
    fit = (t > .09) & (t < .33)
    actual = float(np.polyfit(t[fit], v[fit], 1)[0])
    return dict(mu=mu, sliding_acceleration_mps2=predicted, measured_mps2=actual,
                final_mps=v[-1], min_internal_gap_m=gap.min(),
                mean_applied_force_ratio=friction[fit].mean()/pressure[fit].mean(),
                max_late_relative_speed_mps=float(abs(v[t>.32]+speed).max()))


def impact(n, scale, device):
    h = .002
    rest = np.array([[-.2,-.2,.04],[.2,-.2,.04],[0.,.3,.04]])
    m = MPM('water', 1, .006, [-.05,-.05,.0], [.05,.05,.1], device=device, gravity=(0.,)*3)
    f = FEM(rest, [[0,1,2]], [0,1,2], radius=m.radius, mu=0., tol=1.e-6,
            gravity=(0.,)*3, max_iter=240, kappa=.4*m.mass/h**2)
    m.add([[0.,0.,.04+m.radius+.001]], [0.,0.,-1.])
    p, v = m.x.numpy(), m.v.numpy()
    fn, ft, vb, hat, info = f.step(p, v, m.mass if scale else m.mass*(n+1)/(2*n), h, n)
    assert info['converged'] and info['force_balance'] < 1.e-10
    m.set_contact(fn, ft, vb)
    m.advance(h, n)
    raw = m.x.numpy().copy()
    view = f.external(raw, hat)
    np.testing.assert_equal(raw, m.x.numpy())
    predicted = p + h*v + ((n+1)/(2*n))*h*h*fn/m.mass
    np.testing.assert_allclose(raw, predicted, atol=2.e-7, rtol=0.)
    assert view[0,2] >= .04+m.radius-1.e-8
    return dict(n=n, mass_scaling=scale, internal_gap_m=raw[0,2]-.04-m.radius,
                feasible_gap_m=hat[0,2]-.04-m.radius, external_gap_m=view[0,2]-.04-m.radius,
                position_discrepancy_m=np.linalg.norm(hat-raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    wp.init()
    observations = {}
    for n in [40,100,200]:
        pair = [impact(n, mode, args.device) for mode in [False, True]]
        assert pair[1]['position_discrepancy_m'] < 2.e-7 < pair[0]['position_discrepancy_m']
        observations[str(n)] = pair
    trials = [belt(mu, args.device) for mu in [.4,.5,.6,.7]]
    result = dict(impact=observations, belt=trials)
    print(json.dumps(result,indent=2))
    with args.out.open('x') as out:
        json.dump(result, out, indent=2)
    for t in trials[:3]:
        assert abs(t['sliding_acceleration_mps2']-t['measured_mps2']) < .04
    assert trials[3]['max_late_relative_speed_mps'] < .002


if __name__ == '__main__':
    main()
