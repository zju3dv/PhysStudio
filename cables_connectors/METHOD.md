# Cables and Connectors models

The insertion axis is +X, connector width is along Y and Z points up. Lengths are in millimetres. The renderer uses 0.01 Blender units per millimetre.

## Dynamics

`commands()` is the place to edit motor travel, alignment, remote feed-guide motion and the lock-tool stroke. Its time argument is in frames. Only drive targets follow these curves. A guided tool carriage translates on a damped spring mount. Two bearings suppress plug rotation. The compliant lead starts at the back of the grip. Its first link has a fixed tangent. Subsequent sections transmit length and curvature corrections back to the low-mobility carriage node. The motor's axial position minus actual tip position measures mount travel. Positive values mean compression along +X. The drive head slides on rails relative to the solved clamp, making the difference visible even at a hard stop.

CUDA advances two lanes together. Both start from the same initial curve and settle for twelve frames. Each saved frame takes 32 substeps of 1/768 s for round cords and 48 substeps of 1/1152 s for the ribbon, each with 14 position-based projection sweeps. Three independent colors solve consecutive second differences. Two colors project adjacent segment lengths. Contacts include a flared inlet, separate lateral and vertical guide limits, hard depth stop, and a support plane with tangential slip limited by normal correction. Velocity recovery uses the corrected positions. The three setups share the implementation but use different tooling, lengths, flexural weights and clearances.

| Scene | Mechanism | Control comparison |
| --- | --- | --- |
| usbc | A 60 mm braided lead stiffens near the boot. The sleeve enters the guide and seats at 6.45 mm. A displacement-limited retaining clip resists the proof pull. | Remove the clip and compare tip depth at frame 109. |
| ethernet | A 60 mm lead follows a modular plug. The inclined shoulder loads a damped latch mode. Passing 11.6 mm releases the cam load. A recovered shoulder catches on reversal. The shoe depresses the long end to unlock it. | Disable the catch while retaining the cam and compare depth at frame 83. |
| ribbon | A 39.6 mm strip with a 10 mm reinforced end has edgewise and out-of-plane projection weights 0.94 and 0.19. Both guides translate together laterally. The fixed-width frame resists lateral shear between sections. End shortening creates slack. A one-sided roller moves a bistable hinge over center. A closed bar limits withdrawal of the seated end. | Omit the closing roller in the second lane and compare final hinge angles and retained tip depth during a short proof pull at frames 122–143. |

## Files and checks

`state.npz` is the complete render input. Its arrays have time as the first axis. `lead` is 144 × 25 × 3, `tip` is 144 × 3, and `motor` is 144 × 3 × 3 with rows for carriage target, distal guide and lock tool. The first component of the third row is shoe height in mm or fork angle in radians. `lock` holds displacement or angle, rate and capture indicator. The first component is zero for USB-C, latch deflection in mm for Ethernet and radians for the ribbon. `control_tip` and `control_lock` archive the comparison. Blender samples these caches directly and uses cubic spatial interpolation for cross sections. The USB braid has two counterwound sets of raised yarns. The FFC film and its conductors share the same moving section frames.

The solver writes a SHA-256 source digest, control difference, checks, maximum relative link error and three full-length traces to `metrics.json`. Failed physical checks produce a nonzero exit. The standard-library verifier reads the report alone and compares the solver digest when `solve.py` is alongside it. It checks trace units and length, finite values, depth limits, axial load, control separation and event order. It does not certify images or independently replay the solve.

## Scope and visual inspection

This is an effective discrete mechanical model. Projection weights and damping depend on step size and iteration count. The guide contact model assumes an aligned fixture and the specified approach path. Clip breakaway and latch compliance are reduced coordinates. The strip has a fixed roll guide. Cross-section crushing, strand interaction, conductor yield, cable self-contact, individual socket springs and electrical continuity are outside the model. The distal guide lies off-camera. Small assembly details are render geometry. The clear plug uses a thin-sheet Fresnel model with straight transmission. The tinted latch has a separate partially transmissive material. No material constants are calibrated for load prediction.

Inspect shell-to-tongue clearance and braid curvature at USB frames 48, 81 and 143. Ethernet frames 48, 59, 83 and 98 separate cam loading, recovery, catch and release. Ribbon frames 54, 81, 106, 121 and 143 show the last approach, full depth, over-center action, closure and tool retraction.
