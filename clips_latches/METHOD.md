# Clips and Latches models

The three fixtures share one contact model. The solver records a nominal run, four comparison runs and a sweep over 27 stiffness values.

## Physics

The models use mm, N and s. Mass coefficients are in N s²/mm. Each has one travel coordinate and one elastic coordinate per active arm. The travel coordinate has inertia, viscous damping and a compliant actuator. Each arm has a tip-referred mass, linear restoring stiffness and damping. A cubic displacement field deforms its solid mesh between the root and the rigid contact head. The GPU integrates velocities and then coordinates by symplectic Euler at 49,152 Hz. The host launches one 2,048-step kernel per output frame. Simulation and control cases execute together on CUDA. The solver makes no latch-state transitions by time or switches based on desired output.

Contact uses signed clearances. A negative gap produces a compressive spring-damper force at 110 N/mm with a zero lower bound. Gap derivatives transfer the reaction to both the arm and moving body. Friction opposes slip and ramps linearly up to its Coulomb cap at 6 mm/s. The release tool also uses compliant unilateral contact with a friction coefficient of 0.10. The seating surface uses a separate one-sided spring. At a cam corner the most separating plane supplies the contact normal. Normal forces can unload suddenly once a shoulder clears. The arm's restoring force then drives recovery.

| Scene | Travel coordinate | Arm stiffness in N/mm | Drive stiffness in N/mm | Lip friction |
|---|---|---:|---:|---:|
| cableclip | Height of cable center | 0.78 each | 1.10 plus cubic term | 0.24 |
| buckle | Plug position relative to seat | 0.93 each | 1.80 | 0.18 |
| battery | Negative free-edge arc length | 1.36 | 1.55 | 0.19 |

* **Cable clip.** The two clamping sleeves prescribe equal end heights. The central section of a 6.30 mm jacket responds through two guided spans with combined force `1.10 d + 0.035 d³`, where d is the end height minus the center height. Cubic Hermite spans reconstruct the cable between the grips and contact zone. The jacket uses crossing helical yarns and cross sections aligned to the local tangent. Each 1.15 mm hook radius contacts the round cable. The return pull partially reopens the jaws. The last stroke removes tension while leaving the cable captured.
* **Backpack buckle.** The plug travels axially under a spring load applied through its webbing end. A wedge on each fork passes the socket bridge, then the flat rear shoulders carry the reverse load. Two independently contacting punches enter through the windows to retract the forks. The textile ends and pins follow their respective rigid anchors. The strap and backpack fabric have no simulated cloth degrees of freedom.
* **Battery hatch.** The lid rotates about seated toes on a 53 mm radius. The actuator imposes a compliant angular drive, expressed at the free edge. A small gravity term acts toward closure. Transforming the fixed rim corners into the rotating lid frame gives the ramp, side and retaining gaps. A return spring tongue retracts under the rim and snaps back. A follower depresses the raised release pad along the lid plane under opening load. The pickup bellows changes length with drive compliance. Its attachment is ideal.

### Controls and stored outputs

Edit `boundary` in solve.py to vary only actuator strokes. The first returned coordinate commands the remote spring anchor. The second is the release punch displacement measured inward from the unloaded tip. A negative punch displacement gives clearance. Re-solve after changing physics. The renderer reads cached samples without integrating or interpolating states.

The NPZ file contains `states` of shape (144, 11), column names in `fields`, scene ID and fps. Columns are travel, two individual tip bends, spring anchor, punch motion, signed spring traction, summed lip normal force, summed tool normal force, travel speed, maximum penetration and peak lip force. The last two measure the whole following frame interval. Other quantities are sampled at the frame start. Positive bend means opening for the clip and retraction for the buckle and hatch. The battery uses only the first bend. Divide negative hatch travel by 53 to get radians.

The other arrays hold the same columns for control cases. `lip_removed` disables the retaining contact. `control` omits the cable pull or the latch release punch. `frictionless` sets lip friction to zero. `unloaded` leaves the drives at their initial positions. `stiffness_sweep` contains 27 equally spaced arm stiffness factors from 0.85 through 1.15. The sweep uses no random sampling.

`metrics.json` records the solver SHA256, device, timing, checks, three traces and control summaries. The standard-library verifier reads that report and the adjacent solve.py for provenance. It checks finite sample counts, units, entry and snap, retention, load removal, friction contrast, release and agreement with summary values. It needs neither the large cache nor Blender. A failure returns a nonzero exit status.

### Scope

These are reduced-order guided tests of three-dimensional parts. The contact surfaces represent the working sections of the CAD geometry. Small bevels, surface grain, individual yarns, grip hardware and off-axis contacts are excluded from collision detection. Penalty compliance allows small overlap, especially in the deliberately overloaded no-release controls. The friction model allows slow creep. The effective coefficients are illustrative and have no experimental calibration. The models omit plasticity, fatigue, full continuum stress, cable torsion, shell vibration, vacuum leakage and strap stretch. The visuals use a uniform macro scale, fixed cameras, area lights, AgX and four Cycles bounces.
