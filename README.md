<div align="center">

<img src="media/physstudio-wordmark-v3.svg" alt="PhysStudio" width="640">

**An open-source world simulator for recreating and exploring physics-based animation.**

<a href="media/overview.mp4"><img src="media/overview.webp" width="960" alt="Watch the 30-second PhysStudio overview with six animated grids of physics simulations"></a>

[**▶ Watch overview (0:30)**](media/overview.mp4) &nbsp; · &nbsp; [**Deformation Transfer ↗**](https://zju3dv.github.io/PhysStudio/deformation_transfer/index.html) &nbsp; · &nbsp; [**Online simulator ↗**](https://zju3dv.github.io/PhysStudio/simulator/index.html)<br>
[**▶ PhysSkin × NeDO**](media/physskin/nedo.mp4) &nbsp; · &nbsp; [Get started](INSTALL.md) &nbsp; · &nbsp; [Assets](ASSETS.md)

</div>

**PhysStudio** turns physical models from computer graphics papers into simulations you can run and extend.

Explore 39 new scenes in [Manipulation](#manipulation) and [Material Response](#material-response). Start with a pair of fingertips turning a cube, a latch snapping shut or a needle puncturing a balloon.

In [Everyday Physics](#everyday-physics), a pipette draws up a column of liquid, a brush dislodges dust and a pair of trousers settles over a rail. This collection includes 18 scenes.

Our growing collection explores how [materials](#materials) deform and fracture, how [fluids](#fluids) mix, and how [heat](#heat) drives phase changes. It also covers [weather](#weather) systems, character and robot [motion](#motion), magnetic and gravitational [fields](#fields), and plant growth in [nature](#nature).

We used **GPT Astra** to help implement numerical solvers in **NVIDIA Warp**. The code and scene configurations reveal how choices such as spatial discretization and contact handling shape the resulting motion. [Launch post on X ↗](https://x.com/huahuo359/status/2132716907946221631)

[**PhysSkin**](#physskin) &nbsp; · &nbsp; [**NeuralCut**](#neuralcut) &nbsp; · &nbsp; [**Agent∇Sim**](#agentsim) &nbsp; · &nbsp; [**MeGAS**](#megas) &nbsp; · &nbsp; [**DiffWind**](#diffwind) &nbsp; · &nbsp; [Browse all demos](#demos) &nbsp; · &nbsp; [Contributors](#contributors) &nbsp; · &nbsp; [Cite](#citation)

<a id="our-papers"></a>

## Featured research

<a id="deformation-transfer"></a>

### <img src="media/physskin/superskin.webp" width="106" align="absmiddle" alt="SuperSkin"> Deformation Transfer

Pull LuLu up by the head and watch Chibi Spider-Man stretch and spring back. The [**interactive demo**](https://zju3dv.github.io/PhysStudio/deformation_transfer/index.html) simulates LuLu and transfers its deformation to Spider-Man in real time. Try different pairs from seven models, swap their roles, or adjust how strongly the target responds.

<p align="center">
  <a href="https://zju3dv.github.io/PhysStudio/deformation_transfer/index.html"><img src="media/physskin/transfer.webp" width="864" alt="LuLu stretches, leans to one side and springs back. Chibi Spider-Man follows the same motion."></a><br>
  <a href="https://zju3dv.github.io/PhysStudio/deformation_transfer/index.html"><b>Try it live ↗</b></a> &nbsp; · &nbsp; <a href="https://zju3dv.github.io/PhysStudio/site/transfer.mp4">▶ Watch demo</a>
</p>

### <img src="media/physskin/superskin.webp" width="106" align="absmiddle" alt="SuperSkin"> PhysSkin × NeDO

The [**online simulator**](https://zju3dv.github.io/PhysStudio/simulator/index.html) brings seven interactive scenes to your browser. Pull the dinosaur’s snout and let go, drop LuLu from different heights, or change the wind direction and watch the poppies bend in real time.

<p align="center">
  <a href="https://zju3dv.github.io/PhysStudio/simulator/index.html"><img src="media/physskin/simulator.webp" width="864" alt="Try the PhysSkin × NeDO simulator. A dinosaur stretches, LuLu bounces back after a fall, and poppies sway in the wind."></a><br>
  <a href="https://zju3dv.github.io/PhysStudio/simulator/index.html"><b>Try it live ↗</b></a> &nbsp; · &nbsp; <a href="https://zju3dv.github.io/PhysStudio/site/simulator.mp4">▶ Watch demo</a>
</p>

<a id="physskin"></a>

### <img src="media/project-icons/physskin.svg" width="32" height="32" align="absmiddle" alt=""> PhysSkin

**CVPR 2026 Highlight** · [Paper](https://arxiv.org/abs/2603.23194) · [Project](https://zju3dv.github.io/PhysSkin/) · [PhysSkin++](https://zju3dv.github.io/PhysSkin_plus/) · [Code](https://github.com/zju3dv/PhysSkin)

PhysSkin learns a continuous skinning field from a static 3D shape and uses it to simulate deformation in real time.

<a id="physskin-nedo"></a>

<table>
  <tr>
    <td align="center" width="50%"><a href="media/physskin/nedo.mp4"><img src="media/physskin/nedo-full.webp" width="480" alt="PhysSkin × NeDO, from individual object comparisons to multi-object simulation"></a><br><a href="media/physskin/nedo.mp4"><b>▶ PhysSkin × NeDO</b> · Full video</a></td>
    <td align="center" width="50%"><a href="https://x.com/huahuo359/status/2133021324213997801/video/1"><img src="media/physskin/the-tide-room.webp" width="480" alt="The Tide Room, a seaside study with a butterfly and starfish"></a><br><a href="https://x.com/huahuo359/status/2133021324213997801/video/1"><b>▶ The Tide Room</b> · Watch on X ↗</a></td>
  </tr>
</table>

**PhysSkin × NeDO** combines learned skinning fields with NeDO-style optimization. PhysSkin predicts the fields from static geometry to define a low-dimensional deformation subspace. A lightweight solver then simulates motion directly in that subspace. [Read the announcement on X ↗](https://x.com/huahuo359/status/2132720538992947387)

<a id="neuralcut"></a>

### <img src="media/project-icons/neuralcut.svg" width="32" height="32" align="absmiddle" alt=""> NeuralCut

**ICLR 2027** · [Paper](https://openreview.net/forum?id=45wFFQOeSK) · [Project](https://zju3dv.github.io/NeuralCut/) · [Code](https://github.com/zju3dv/NeuralCut)

NeuralCut uses PhysSkin-style reduced-order simulation for real-time cutting of deformable objects. It adjusts neural skinning weights based on the geometry of each cut, allowing the two sides to move apart while the uncut material stays connected.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/NeuralCut/videos/video_fruit_cut2.mp4"><img src="media/paper-previews/neuralcut-fruit_cut2.webp" width="360" alt="A blade slices several pieces of fruit in midair"></a><br><b>Multi-object cutting</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/NeuralCut/videos/video_character_cut.mp4"><img src="media/paper-previews/neuralcut-character_cut.webp" width="360" alt="Soft characters recoil as a blade cuts through them"></a><br><b>Character cutting</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/NeuralCut/videos/video_curved_cut.mp4"><img src="media/paper-previews/neuralcut-curved_cut.webp" width="360" alt="A robot guides a blade along a curved path through fruit"></a><br><b>Curved cutting</b></td>
  </tr>
</table>

<a id="agentsim"></a>

### <img src="media/project-icons/agentsim.svg" width="32" height="32" align="absmiddle" alt=""> Agent∇Sim

[Paper](https://cdn.jsdelivr.net/gh/fightingff/assets@61e278189d14d54a67a04911f01d663f4890aeeb/agentsim/AgentSim.pdf) · [Project](https://zju3dv.github.io/AgentDiffSim/)

Agent∇Sim uses simulation feedback and optimization history to coordinate physical modeling, numerical exploration, and gradient-based refinement, recovering executable physical systems from observed motion.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://raw.githubusercontent.com/huahuo359/open_access_assets/eb7ab82c5dc3ca3f13d7ba1f153bc1e140cdf83a/AgentDiffSim/videos/teaser-motion.mp4"><img src="media/paper-previews/agentsim-teaser.webp" width="360" alt="Teaser in Agent∇Sim"></a><br><b>Teaser</b></td>
    <td align="center" valign="top" width="33%"><a href="https://raw.githubusercontent.com/huahuo359/open_access_assets/eb7ab82c5dc3ca3f13d7ba1f153bc1e140cdf83a/AgentDiffSim/videos/pulley-load.mp4"><img src="media/paper-previews/agentsim-pulley.webp" width="360" alt="Pulley intervention in Agent∇Sim"></a><br><b>Pulley intervention</b></td>
    <td align="center" valign="top" width="33%"><a href="https://raw.githubusercontent.com/huahuo359/open_access_assets/eb7ab82c5dc3ca3f13d7ba1f153bc1e140cdf83a/AgentDiffSim/videos/real-world-airflow.mp4"><img src="media/paper-previews/agentsim-wind.webp" width="360" alt="Wind-driven reconstruction in Agent∇Sim"></a><br><b>Wind-driven reconstruction</b></td>
  </tr>
</table>

<a id="megas"></a>

### <img src="media/project-icons/megas.svg" width="32" height="32" align="absmiddle" alt=""> MeGAS

**ECCV 2026** · [Paper](https://arxiv.org/abs/2606.23455) · [Project](https://zju3dv.github.io/MeGAS/) · [Code](https://github.com/zju3dv/MeGAS)

MeGAS simulates how a moving heat source melts and refreezes objects in a 3D Gaussian scene.

<p align="center">
  <a href="media/megas/bidirectional_phase.mp4"><img src="media/megas/bidirectional_phase.gif" width="820" alt="Bidirectional phase-change editing in MeGAS"></a>
</p>

<a id="diffwind"></a>

### <img src="media/project-icons/diffwind.svg" width="32" height="32" align="absmiddle" alt=""> DiffWind

**ICLR 2026** · [Paper](https://arxiv.org/abs/2603.09668) · [Project](https://zju3dv.github.io/DiffWind/) · [Code](https://github.com/zju3dv/DiffWind)

DiffWind couples airflow and deformable objects in a differentiable simulator to reconstruct wind-driven motion from video.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/zju3dv/DiffWind/blob/main/media/results/potted_plant_view0.mp4"><img src="https://raw.githubusercontent.com/zju3dv/DiffWind/main/media/results/potted_plant_view0.gif" width="360" alt="DiffWind Potted Plant demo"></a><br><b>Potted Plant</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/zju3dv/DiffWind/blob/main/media/results/sweater_view0.mp4"><img src="https://raw.githubusercontent.com/zju3dv/DiffWind/main/media/results/sweater_view0.gif" width="360" alt="DiffWind Sweater demo"></a><br><b>Sweater</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/zju3dv/DiffWind/blob/main/media/results/flag_view0.mp4"><img src="https://raw.githubusercontent.com/zju3dv/DiffWind/main/media/results/flag_view0.gif" width="360" alt="DiffWind Flag demo"></a><br><b>Flag</b></td>
  </tr>
</table>

---

<a id="demos"></a>

## Demo index

| Topic | Projects |
| :--- | :--- |
| Manipulation | [Cube Manipulation](#cube-manipulation) · [Cables and Connectors](#cables-connectors) · [Boxes and Packaging](#boxes-packaging) · [Clips and Latches](#clips-latches) · [Elastic Fitting](#elastic-fitting) · [Bags, Pouches and Fasteners](#bag-fasteners) · [Office Supplies](#office-supplies) |
| Material Response | [Adhesion and Peeling](#adhesion-peeling) · [Suction Cups](#vacuum-suction) · [Baking and Cooking](#baking) · [Inflation and Deflation](#pneumatic-membranes) · [Condensation](#condensation) · [Non-Newtonian Fluids](#non-newtonian) |
| Everyday Physics | [Pipetting](#pipette-lab) · [Computer Cleaning](#computer-cleaning) · [Sponge and Water](#sponge-lab) · [Folding and Tearing Paper](#paper-lab) · [Fitting Pillowcases](#nedo-pillow) · [Garment Handling](#nedo-garments) |
| Materials | [Hydraulic Press](#hydraulic-press) · [AnisoMPM](#anisompm) · [Dynamic Duo](#dynamic-duo) · [Power Plastics](#power-plastics) · [Water + Sand](#water-sand) |
| Fluids | [Thin-Film Bubbles](#thin-film-bubbles) · [Multi-fluid](#multi-fluid) · [Capillary Contact](#capillary-contact) · [Smoke Splats](#smoke-splats) · [Gaussian Splashing](#gaussian-splashing) |
| Heat | [MeGAS](#demo-megas) · [Ice Melting](#ice-melting) · [Ice Solidification](#ice-solidification) · [LavaGS](#lavags) · [Fire-X GS](#fire-x-gs) |
| Weather | [DiffWind](#demo-diffwind) · [ThunderGS](#thundergs) · [StormGS](#stormgs) · [SnowyGS](#snowygs) · [RainyGS](#rainygs) |
| Motion | [PhysSkin](#demo-physskin) · [NeuralCut](#demo-neuralcut) · [Agent∇Sim](#demo-agentsim) · [Robot Pouring](#robot-pouring) · [EnliveningGS](#enliveninggs) |
| Fields | [Black Holes](#black-holes) · [Magnetic Rigid Bodies](#magnetic-rigid-bodies) · [Magnetic MPM](#magnetic-mpm) |
| Nature | [Anthesis](#anthesis) · [Tree & Root Growth](#rhizomorph) · [Windy Trees](#windy-trees) · [Plant Wilting](#plant-wilting) |

## Manipulation

Explore contact, friction and elastic recovery in 21 manipulation scenes. Select a preview to play the full recording. [Setup instructions](INSTALL.md#manipulation-and-material-response)

<a id="cube-manipulation"></a>

### <img src="media/project-icons/cube-manipulation.svg" width="32" height="32" align="absmiddle" alt=""> Cube Manipulation

Compare paired finger contacts on fixed-wrist Sharpa Wave hands with a six-axis mechanism. Each reverses a known scramble on a supported cube.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/cube_manipulation/solo.mp4"><img src="media/cube_manipulation/solo.webp" width="360" alt="Single-Hand Turns"></a><br><b>Single-Hand Turns</b></td>
  <td align="center" valign="top" width="33%"><a href="media/cube_manipulation/duo.mp4"><img src="media/cube_manipulation/duo.webp" width="360" alt="Two-Hand Relay"></a><br><b>Two-Hand Relay</b></td>
  <td align="center" valign="top" width="33%"><a href="media/cube_manipulation/robot.mp4"><img src="media/cube_manipulation/robot.webp" width="360" alt="Six-Axis Solver"></a><br><b>Six-Axis Solver</b></td>
</tr></table>

[**Code & run guide →**](cube_manipulation/README.md) · [Model](cube_manipulation/METHOD.md) · [Validation](cube_manipulation/VALIDATION.md)

<a id="cables-connectors"></a>

### <img src="media/project-icons/cables-connectors.svg" width="32" height="32" align="absmiddle" alt=""> Cables and Connectors

Guide a flexible lead into a phone, release an Ethernet latch and slide a flat ribbon into a laptop connector.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/cables_connectors/usbc.mp4"><img src="media/cables_connectors/usbc.webp" width="360" alt="USB-C Charging"></a><br><b>USB-C Charging</b></td>
  <td align="center" valign="top" width="33%"><a href="media/cables_connectors/ethernet.mp4"><img src="media/cables_connectors/ethernet.webp" width="360" alt="Ethernet Latch"></a><br><b>Ethernet Latch</b></td>
  <td align="center" valign="top" width="33%"><a href="media/cables_connectors/ribbon.mp4"><img src="media/cables_connectors/ribbon.webp" width="360" alt="Laptop Ribbon Cable"></a><br><b>Laptop Ribbon Cable</b></td>
</tr></table>

[**Code & run guide →**](cables_connectors/README.md) · [Model](cables_connectors/METHOD.md) · [Validation](cables_connectors/VALIDATION.md)

<a id="boxes-packaging"></a>

### <img src="media/project-icons/boxes-packaging.svg" width="32" height="32" align="absmiddle" alt=""> Boxes and Packaging

Fold a carton along scored lines, tuck in a pizza box lid and peel the tape from a parcel.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/boxes_packaging/carton.mp4"><img src="media/boxes_packaging/carton.webp" width="360" alt="Carton Assembly"></a><br><b>Carton Assembly</b></td>
  <td align="center" valign="top" width="33%"><a href="media/boxes_packaging/pizza.mp4"><img src="media/boxes_packaging/pizza.webp" width="360" alt="Pizza Box"></a><br><b>Pizza Box</b></td>
  <td align="center" valign="top" width="33%"><a href="media/boxes_packaging/unbox.mp4"><img src="media/boxes_packaging/unbox.webp" width="360" alt="Parcel Opening"></a><br><b>Parcel Opening</b></td>
</tr></table>

[**Code & run guide →**](boxes_packaging/README.md) · [Model](boxes_packaging/METHOD.md) · [Validation](boxes_packaging/VALIDATION.md)

<a id="clips-latches"></a>

### <img src="media/project-icons/clips-latches.svg" width="32" height="32" align="absmiddle" alt=""> Clips and Latches

Watch a clip spread around a cable, a pair of buckle arms snap into place and a battery cover flex at its catch.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/clips_latches/cableclip.mp4"><img src="media/clips_latches/cableclip.webp" width="360" alt="Cable Clip"></a><br><b>Cable Clip</b></td>
  <td align="center" valign="top" width="33%"><a href="media/clips_latches/buckle.mp4"><img src="media/clips_latches/buckle.webp" width="360" alt="Backpack Buckle"></a><br><b>Backpack Buckle</b></td>
  <td align="center" valign="top" width="33%"><a href="media/clips_latches/battery.mp4"><img src="media/clips_latches/battery.webp" width="360" alt="Battery Cover"></a><br><b>Battery Cover</b></td>
</tr></table>

[**Code & run guide →**](clips_latches/README.md) · [Model](clips_latches/METHOD.md) · [Validation](clips_latches/VALIDATION.md)

<a id="elastic-fitting"></a>

### <img src="media/project-icons/elastic-fitting.svg" width="32" height="32" align="absmiddle" alt=""> Elastic Fitting

Stretch a silicone case over a phone, fit an earbud tip and seat an O-ring in a groove.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/elastic_fitting/casefit.mp4"><img src="media/elastic_fitting/casefit.webp" width="360" alt="Phone Case"></a><br><b>Phone Case</b></td>
  <td align="center" valign="top" width="33%"><a href="media/elastic_fitting/earbud.mp4"><img src="media/elastic_fitting/earbud.webp" width="360" alt="Earbud Tip"></a><br><b>Earbud Tip</b></td>
  <td align="center" valign="top" width="33%"><a href="media/elastic_fitting/oring.mp4"><img src="media/elastic_fitting/oring.webp" width="360" alt="O-Ring Installation"></a><br><b>O-Ring Installation</b></td>
</tr></table>

[**Code & run guide →**](elastic_fitting/README.md) · [Model](elastic_fitting/METHOD.md) · [Validation](elastic_fitting/VALIDATION.md)

<a id="bag-fasteners"></a>

### <img src="media/project-icons/bag-fasteners.svg" width="32" height="32" align="absmiddle" alt=""> Bags, Pouches and Fasteners

Follow the moving contact front along a press seal and zipper, then see a tear propagate from a notch in a pouch.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/bag_fasteners/ziplock.mp4"><img src="media/bag_fasteners/ziplock.webp" width="360" alt="Press Seal"></a><br><b>Press Seal</b></td>
  <td align="center" valign="top" width="33%"><a href="media/bag_fasteners/zipper.mp4"><img src="media/bag_fasteners/zipper.webp" width="360" alt="Zipper Slider"></a><br><b>Zipper Slider</b></td>
  <td align="center" valign="top" width="33%"><a href="media/bag_fasteners/snack.mp4"><img src="media/bag_fasteners/snack.webp" width="360" alt="Snack Pouch"></a><br><b>Snack Pouch</b></td>
</tr></table>

[**Code & run guide →**](bag_fasteners/README.md) · [Model](bag_fasteners/METHOD.md) · [Validation](bag_fasteners/VALIDATION.md)

<a id="office-supplies"></a>

### <img src="media/project-icons/office-supplies.svg" width="32" height="32" align="absmiddle" alt=""> Office Supplies

Bend a staple through paper, slip a wire clip over a stack and press ink onto a sheet.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/office_supplies/stapler.mp4"><img src="media/office_supplies/stapler.webp" width="360" alt="Stapler"></a><br><b>Stapler</b></td>
  <td align="center" valign="top" width="33%"><a href="media/office_supplies/paperclip.mp4"><img src="media/office_supplies/paperclip.webp" width="360" alt="Paper Clip"></a><br><b>Paper Clip</b></td>
  <td align="center" valign="top" width="33%"><a href="media/office_supplies/stamp.mp4"><img src="media/office_supplies/stamp.webp" width="360" alt="Rubber Stamp"></a><br><b>Rubber Stamp</b></td>
</tr></table>

[**Code & run guide →**](office_supplies/README.md) · [Model](office_supplies/METHOD.md) · [Validation](office_supplies/VALIDATION.md)

## Material Response

Explore how adhesion, pressure, heat and flow change everyday materials in 18 scenes. Select a preview to play the full recording. [Setup instructions](INSTALL.md#manipulation-and-material-response)

<a id="adhesion-peeling"></a>

### <img src="media/project-icons/adhesion-peeling.svg" width="32" height="32" align="absmiddle" alt=""> Adhesion and Peeling

Peel a protective film from a screen, unroll tape onto a carton and press a label around a bottle.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/adhesion_peeling/protector.mp4"><img src="media/adhesion_peeling/protector.webp" width="360" alt="Screen Protector"></a><br><b>Screen Protector</b></td>
  <td align="center" valign="top" width="33%"><a href="media/adhesion_peeling/tape.mp4"><img src="media/adhesion_peeling/tape.webp" width="360" alt="Packing Tape"></a><br><b>Packing Tape</b></td>
  <td align="center" valign="top" width="33%"><a href="media/adhesion_peeling/label.mp4"><img src="media/adhesion_peeling/label.webp" width="360" alt="Bottle Label"></a><br><b>Bottle Label</b></td>
</tr></table>

[**Code & run guide →**](adhesion_peeling/README.md) · [Model](adhesion_peeling/METHOD.md) · [Validation](adhesion_peeling/VALIDATION.md)

<a id="vacuum-suction"></a>

### <img src="media/project-icons/vacuum-suction.svg" width="32" height="32" align="absmiddle" alt=""> Suction Cups

Compare a sealed lift with a leaking cup as a gripper transports glass, lifts a phone screen and holds a load against a wall.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/vacuum_suction/glass.mp4"><img src="media/vacuum_suction/glass.webp" width="360" alt="Glass Handling"></a><br><b>Glass Handling</b></td>
  <td align="center" valign="top" width="33%"><a href="media/vacuum_suction/repair.mp4"><img src="media/vacuum_suction/repair.webp" width="360" alt="Screen Lift"></a><br><b>Screen Lift</b></td>
  <td align="center" valign="top" width="33%"><a href="media/vacuum_suction/hook.mp4"><img src="media/vacuum_suction/hook.webp" width="360" alt="Loaded Hook"></a><br><b>Loaded Hook</b></td>
</tr></table>

[**Code & run guide →**](vacuum_suction/README.md) · [Model](vacuum_suction/METHOD.md) · [Validation](vacuum_suction/VALIDATION.md)

<a id="baking"></a>

### <img src="media/project-icons/baking.svg" width="32" height="32" align="absmiddle" alt=""> Baking and Cooking

Heat travels through dough and batter as bread rises, a cookie spreads and a pancake sets around bubbles.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/baking/bread.mp4"><img src="media/baking/bread.webp" width="360" alt="Bread Rise"></a><br><b>Bread Rise</b></td>
  <td align="center" valign="top" width="33%"><a href="media/baking/cookie.mp4"><img src="media/baking/cookie.webp" width="360" alt="Cookie Spread"></a><br><b>Cookie Spread</b></td>
  <td align="center" valign="top" width="33%"><a href="media/baking/pancake.mp4"><img src="media/baking/pancake.webp" width="360" alt="Pancake Bubbles"></a><br><b>Pancake Bubbles</b></td>
</tr></table>

[**Code & run guide →**](baking/README.md) · [Model](baking/METHOD.md) · [Validation](baking/VALIDATION.md)

<a id="pneumatic-membranes"></a>

### <img src="media/project-icons/pneumatic-membranes.svg" width="32" height="32" align="absmiddle" alt=""> Inflation and Deflation

Evacuate a sealed bag, puncture a balloon with a needle and compress an air cushion under a load.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/pneumatic_membranes/pack.mp4"><img src="media/pneumatic_membranes/pack.webp" width="360" alt="Vacuum Packing"></a><br><b>Vacuum Packing</b></td>
  <td align="center" valign="top" width="33%"><a href="media/pneumatic_membranes/balloon.mp4"><img src="media/pneumatic_membranes/balloon.webp" width="360" alt="Needle Puncture"></a><br><b>Needle Puncture</b></td>
  <td align="center" valign="top" width="33%"><a href="media/pneumatic_membranes/cushion.mp4"><img src="media/pneumatic_membranes/cushion.webp" width="360" alt="Air Cushion"></a><br><b>Air Cushion</b></td>
</tr></table>

[**Code & run guide →**](pneumatic_membranes/README.md) · [Model](pneumatic_membranes/METHOD.md) · [Validation](pneumatic_membranes/VALIDATION.md)

<a id="condensation"></a>

### <img src="media/project-icons/condensation.svg" width="32" height="32" align="absmiddle" alt=""> Condensation

Follow droplets on a chilled bottle, a trace through a fogged mirror and the film left by a windshield wiper.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/condensation/cola.mp4"><img src="media/condensation/cola.webp" width="360" alt="Chilled Bottle"></a><br><b>Chilled Bottle</b></td>
  <td align="center" valign="top" width="33%"><a href="media/condensation/mirror.mp4"><img src="media/condensation/mirror.webp" width="360" alt="Fogged Mirror"></a><br><b>Fogged Mirror</b></td>
  <td align="center" valign="top" width="33%"><a href="media/condensation/wiper.mp4"><img src="media/condensation/wiper.webp" width="360" alt="Windshield Wiper"></a><br><b>Windshield Wiper</b></td>
</tr></table>

[**Code & run guide →**](condensation/README.md) · [Model](condensation/METHOD.md) · [Validation](condensation/VALIDATION.md)

<a id="non-newtonian"></a>

### <img src="media/project-icons/non-newtonian.svg" width="32" height="32" align="absmiddle" alt=""> Non-Newtonian Fluids

Compare how toothpaste holds a ridge, ketchup flows under pressure and a starch suspension resists a fast impact.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/non_newtonian/paste.mp4"><img src="media/non_newtonian/paste.webp" width="360" alt="Toothpaste"></a><br><b>Toothpaste</b></td>
  <td align="center" valign="top" width="33%"><a href="media/non_newtonian/ketchup.mp4"><img src="media/non_newtonian/ketchup.webp" width="360" alt="Ketchup"></a><br><b>Ketchup</b></td>
  <td align="center" valign="top" width="33%"><a href="media/non_newtonian/oobleck.mp4"><img src="media/non_newtonian/oobleck.webp" width="360" alt="Oobleck Impact"></a><br><b>Oobleck Impact</b></td>
</tr></table>

[**Code & run guide →**](non_newtonian/README.md) · [Model](non_newtonian/METHOD.md) · [Validation](non_newtonian/VALIDATION.md)

## Everyday Physics

The first four projects use NVIDIA Warp. The two cloth projects run with [NeDO Standalone](https://zhoujingyu.com/nedo/). Select a preview to open its full video. Each guide describes the inputs, what the solver computes and how to reproduce the scene.

<a id="pipette-lab"></a>

### <img src="media/project-icons/pipette-lab.svg" width="32" height="32" align="absmiddle" alt=""> Pipetting

Squeeze a flexible bulb to draw up liquid, meter drops into wells and watch a liquid bridge form.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/pipette_lab/transfer.mp4"><img src="media/pipette_lab/transfer.webp" width="360" alt="Transfer Pipette"></a><br><b>Transfer Pipette</b></td>
  <td align="center" valign="top" width="33%"><a href="media/pipette_lab/wells.mp4"><img src="media/pipette_lab/wells.webp" width="360" alt="Four-Channel Dispensing"></a><br><b>Four-Channel Dispensing</b></td>
  <td align="center" valign="top" width="33%"><a href="media/pipette_lab/bridge.mp4"><img src="media/pipette_lab/bridge.webp" width="360" alt="Capillary Bridges"></a><br><b>Capillary Bridges</b></td>
</tr></table>

[**Code & run guide →**](pipette_lab/README.md) · [Model](pipette_lab/METHOD.md) · [Validation](pipette_lab/VALIDATION.md)

<a id="computer-cleaning"></a>

### <img src="media/project-icons/computer-cleaning.svg" width="32" height="32" align="absmiddle" alt=""> Computer Cleaning

An air bulb lifts dust from the keys, bristles sweep it away and suction clears a cooling assembly.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/computer_cleaning/blower.mp4"><img src="media/computer_cleaning/blower.webp" width="360" alt="Bulb Blower"></a><br><b>Bulb Blower</b></td>
  <td align="center" valign="top" width="33%"><a href="media/computer_cleaning/brush.mp4"><img src="media/computer_cleaning/brush.webp" width="360" alt="Bristle Brush"></a><br><b>Bristle Brush</b></td>
  <td align="center" valign="top" width="33%"><a href="media/computer_cleaning/vacuum.mp4"><img src="media/computer_cleaning/vacuum.webp" width="360" alt="Fan and Heatsink"></a><br><b>Fan and Heatsink</b></td>
</tr></table>

[**Code & run guide →**](computer_cleaning/README.md) · [Model](computer_cleaning/METHOD.md) · [Validation](computer_cleaning/VALIDATION.md)

<a id="sponge-lab"></a>

### <img src="media/project-icons/sponge-lab.svg" width="32" height="32" align="absmiddle" alt=""> Sponge and Water

A porous sponge takes up water as it expands and releases it under a squeeze or a rolling press.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/sponge_lab/sponge.mp4"><img src="media/sponge_lab/sponge.webp" width="360" alt="Wipe and Wring"></a><br><b>Wipe and Wring</b></td>
  <td align="center" valign="top" width="33%"><a href="media/sponge_lab/soak.mp4"><img src="media/sponge_lab/soak.webp" width="360" alt="Immersion and Recovery"></a><br><b>Immersion and Recovery</b></td>
  <td align="center" valign="top" width="33%"><a href="media/sponge_lab/roller.mp4"><img src="media/sponge_lab/roller.webp" width="360" alt="Roller Press"></a><br><b>Roller Press</b></td>
</tr></table>

[**Code & run guide →**](sponge_lab/README.md) · [Model](sponge_lab/METHOD.md) · [Validation](sponge_lab/VALIDATION.md)

<a id="paper-lab"></a>

### <img src="media/project-icons/paper-lab.svg" width="32" height="32" align="absmiddle" alt=""> Folding and Tearing Paper

Fold an A4 sheet into a plane, pull a tear through paper and draw a tissue from its box before tearing it.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/paper_lab/airplane.mp4"><img src="media/paper_lab/airplane.webp" width="360" alt="Paper Airplane"></a><br><b>Paper Airplane</b></td>
  <td align="center" valign="top" width="33%"><a href="media/paper_lab/tear.mp4"><img src="media/paper_lab/tear.webp" width="360" alt="Tearing A4"></a><br><b>Tearing A4</b></td>
  <td align="center" valign="top" width="33%"><a href="media/paper_lab/tissue.mp4"><img src="media/paper_lab/tissue.webp" width="360" alt="Tissue Pull and Tear"></a><br><b>Tissue Pull and Tear</b></td>
</tr></table>

[**Code & run guide →**](paper_lab/README.md) · [Model](paper_lab/METHOD.md) · [Validation](paper_lab/VALIDATION.md)

<a id="nedo-pillow"></a>

### <img src="media/project-icons/nedo-pillow.svg" width="32" height="32" align="absmiddle" alt=""> Fitting Pillowcases

Grippers pull fabric over three pillow shapes. The corners and rounded ends leave different folds in the cover. [NeDO ↗](https://zhoujingyu.com/nedo/)

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/nedo_pillow/sleeve.mp4"><img src="media/nedo_pillow/sleeve.webp" width="360" alt="Bed Pillow"></a><br><b>Bed Pillow</b></td>
  <td align="center" valign="top" width="33%"><a href="media/nedo_pillow/cushion.mp4"><img src="media/nedo_pillow/cushion.webp" width="360" alt="Square Cushion"></a><br><b>Square Cushion</b></td>
  <td align="center" valign="top" width="33%"><a href="media/nedo_pillow/bolster.mp4"><img src="media/nedo_pillow/bolster.webp" width="360" alt="Round Bolster"></a><br><b>Round Bolster</b></td>
</tr></table>

[**Code & run guide →**](nedo_pillow/README.md) · [Model](nedo_pillow/METHOD.md) · [Validation](nedo_pillow/VALIDATION.md)

<a id="nedo-garments"></a>

### <img src="media/project-icons/nedo-garments.svg" width="32" height="32" align="absmiddle" alt=""> Garment Handling

Fold a T-shirt, lift a shirt on a hanger and release the cuffs and waistband of trousers in turn over a fixed rail. [NeDO ↗](https://zhoujingyu.com/nedo/)

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/nedo_garments/fold.mp4"><img src="media/nedo_garments/fold.webp" width="360" alt="T-shirt Fold"></a><br><b>T-shirt Fold</b></td>
  <td align="center" valign="top" width="33%"><a href="media/nedo_garments/hanger.mp4"><img src="media/nedo_garments/hanger.webp" width="360" alt="Shirt on a Hanger"></a><br><b>Shirt on a Hanger</b></td>
  <td align="center" valign="top" width="33%"><a href="media/nedo_garments/trousers.mp4"><img src="media/nedo_garments/trousers.webp" width="360" alt="Trousers on a Rail"></a><br><b>Trousers on a Rail</b></td>
</tr></table>

[**Code & run guide →**](nedo_garments/README.md) · [Model](nedo_garments/METHOD.md) · [Validation](nedo_garments/VALIDATION.md)

## Materials

<a id="hydraulic-press"></a>

### <img src="media/project-icons/hydraulic-press.svg" width="32" height="32" align="absmiddle" alt=""> Hydraulic Press

A hydraulic press folds an aluminium can, collapses copper honeycomb cells and shatters a porcelain vase. [Original post on X ↗](https://x.com/saturnddd/status/2134388371980226741)

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/hydraulic_press/can.mp4"><img src="media/hydraulic_press/can.gif" width="360" alt="Aluminium Can"></a><br><b>Aluminium Can</b></td>
  <td align="center" valign="top" width="33%"><a href="media/hydraulic_press/copper.mp4"><img src="media/hydraulic_press/copper.gif" width="360" alt="Copper Honeycomb"></a><br><b>Copper Honeycomb</b></td>
  <td align="center" valign="top" width="33%"><a href="media/hydraulic_press/porcelain.mp4"><img src="media/hydraulic_press/porcelain.gif" width="360" alt="Porcelain Vase"></a><br><b>Porcelain Vase</b></td>
</tr></table>

[**Code & run guide →**](hydraulic_press/README.md)

<a id="anisompm"></a>

### <img src="media/project-icons/anisompm.svg" width="32" height="32" align="absmiddle" alt=""> AnisoMPM

[AnisoMPM](https://joshuahwolper.com/anisompm) shows how fibers guide a tear as chopsticks lift a layer of pork belly, a press pulls beef apart and two forks split an orange slice.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/anisompm/pork.mp4"><img src="media/anisompm/pork.gif" width="360" alt="Dongpo Pork"></a><br><b>Dongpo Pork</b></td>
  <td align="center" valign="top" width="33%"><a href="media/anisompm/meat.mp4"><img src="media/anisompm/meat.gif" width="360" alt="Beef"></a><br><b>Beef</b></td>
  <td align="center" valign="top" width="33%"><a href="media/anisompm/orange.mp4"><img src="media/anisompm/orange.gif" width="360" alt="Orange Slice"></a><br><b>Orange Slice</b></td>
</tr></table>

[**Code & run guide →**](anisompm/README.md)

<a id="dynamic-duo"></a>

### <img src="media/project-icons/dynamic-duo.svg" width="32" height="32" align="absmiddle" alt=""> Dynamic Duo

[A Dynamic Duo of Finite Elements and Material Points](https://doi.org/10.1145/3641519.3657449) couples solids and flowing materials as honey folds onto fabric, sand pours through a lifted cloth, and a spinning propeller drives a boat through water.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/dynamic_duo/honey.mp4"><img src="media/dynamic_duo/honey.gif" width="360" alt="Honey on Chintz"></a><br><b>Honey on Chintz</b></td>
  <td align="center" valign="top" width="33%"><a href="media/dynamic_duo/sand.mp4"><img src="media/dynamic_duo/sand.gif" width="360" alt="Colored Sand"></a><br><b>Colored Sand</b></td>
  <td align="center" valign="top" width="33%"><a href="media/dynamic_duo/boat.mp4"><img src="media/dynamic_duo/boat.gif" width="360" alt="Bronze Launch"></a><br><b>Bronze Launch</b></td>
</tr></table>

[**Code & run guide →**](dynamic_duo/README.md)

<a id="power-plastics"></a>

### <img src="media/project-icons/power-plastics.svg" width="32" height="32" align="absmiddle" alt=""> Power Plastics

[Power Plastics](https://doi.org/10.1145/3618344) models how individual bubbles share films as foam folds over a hand, settles in a glass, and spills over the rim of a bowl.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/power_plastics/letters.mp4"><img src="media/power_plastics/letters.gif" width="360" alt="Bubble Letters"></a><br><b>Bubble Letters</b></td>
  <td align="center" valign="top" width="33%"><a href="media/power_plastics/flush.mp4"><img src="media/power_plastics/flush.gif" width="360" alt="Water and Foam"></a><br><b>Water and Foam</b></td>
  <td align="center" valign="top" width="33%"><a href="media/power_plastics/palm.mp4"><img src="media/power_plastics/palm.gif" width="360" alt="Dropping Bubbles"></a><br><b>Dropping Bubbles</b></td>
</tr></table>

[**Code & run guide →**](power_plastics/README.md)

<a id="water-sand"></a>

### <img src="media/project-icons/water-sand.svg" width="32" height="32" align="absmiddle" alt=""> Water + Sand

Water + Sand combines [Volume-Preserving LBM-MPM Coupling for Air-Water-Sand Mixtures](https://lwkobe.github.io/papers/XWYDL2026/) with Gaussian rendering for 3D sandcastle erosion, sedimentation, and dam overtopping.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/water_sand/breach.mp4"><img src="media/water_sand/breach.gif" width="360" alt="Sand dam overtopping demo"></a><br><b>Sand dam</b></td>
    <td align="center" valign="top" width="33%"><a href="media/water_sand/sediment.mp4"><img src="media/water_sand/sediment.gif" width="360" alt="Colored sand sedimentation demo"></a><br><b>Sedimentation</b></td>
    <td align="center" valign="top" width="33%"><a href="media/water_sand/castle.mp4"><img src="media/water_sand/castle.gif" width="360" alt="Sandcastle erosion demo"></a><br><b>Sandcastle</b></td>
  </tr>
</table>

[**Code & run guide →**](water_sand/README.md)

---

## Fluids

<a id="thin-film-bubbles"></a>

### <img src="media/project-icons/thin-film-bubbles.svg" width="32" height="32" align="absmiddle" alt=""> Thin-Film Bubbles

[A Moving Eulerian-Lagrangian Particle Method for Thin Film and Foam Simulation](https://yitongdeng.github.io/MELP_Project.github.io/) separates surface geometry from material flow to animate capillary recoil, pressure-driven deformation, and bubble collisions with thin-film iridescence.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/melp_thin_film/giant_recoil.mp4"><img src="media/melp_thin_film/giant_recoil.gif" width="360" alt="Giant Bubble Recoil"></a><br><b>Giant Bubble Recoil</b></td>
  <td align="center" valign="top" width="33%"><a href="media/melp_thin_film/driven_bubble.mp4"><img src="media/melp_thin_film/driven_bubble.gif" width="360" alt="Breathing Bubble"></a><br><b>Breathing Bubble</b></td>
  <td align="center" valign="top" width="33%"><a href="media/melp_thin_film/bubble_collision.mp4"><img src="media/melp_thin_film/bubble_collision.gif" width="360" alt="Bubble Collision"></a><br><b>Bubble Collision</b></td>
</tr></table>

[**Code & run guide →**](melp_thin_film/README.md)

<a id="multi-fluid"></a>

### <img src="media/project-icons/multi-fluid.svg" width="32" height="32" align="absmiddle" alt=""> Multi-fluid

[An Implicitly Stable Mixture Model for Dynamic Multi-fluid Simulations](https://doi.org/10.1145/3610548.3618215) couples phase motion, diffusion, and incompressibility for tea brewing, density inversion, and colliding liquids.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/implicit_mixture/tea_brewing.mp4"><img src="media/implicit_mixture/tea_brewing.gif" width="360" alt="Tea brewing multi-fluid demo"></a><br><b>Tea brewing</b></td>
    <td align="center" valign="top" width="33%"><a href="media/implicit_mixture/density_inversion.mp4"><img src="media/implicit_mixture/density_inversion.gif" width="360" alt="Density inversion multi-fluid demo"></a><br><b>Density inversion</b></td>
    <td align="center" valign="top" width="33%"><a href="media/implicit_mixture/chromatic_collision.mp4"><img src="media/implicit_mixture/chromatic_collision.gif" width="360" alt="Chromatic collision multi-fluid demo"></a><br><b>Chromatic collision</b></td>
  </tr>
</table>

[**Code & run guide →**](implicit_mixture/README.md)

<a id="capillary-contact"></a>

### <img src="media/project-icons/capillary-contact.svg" width="32" height="32" align="absmiddle" alt=""> Capillary Contact

[Solid-Fluid Interaction with Surface-Tension-Dominant Contact](https://arxiv.org/abs/2105.08471) couples surface tension and solid contact to support floating objects and produce capillary clustering.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/surface_tension/orchard.mp4"><img src="media/surface_tension/orchard.gif" width="360" alt="Miniature scanned apples on a liquid surface"></a><br><b>Miniature orchard</b></td>
    <td align="center" valign="top" width="33%"><a href="media/surface_tension/capillary_cluster.mp4"><img src="media/surface_tension/capillary_cluster.gif" width="360" alt="A moving stirrer interacts with a cluster of floating colored pins"></a><br><b>Capillary cluster</b></td>
    <td align="center" valign="top" width="33%"><a href="media/surface_tension/paperclips.mp4"><img src="media/surface_tension/paperclips.gif" width="360" alt="A steel stirrer moves floating paperclips through capillary waves"></a><br><b>Paperclips</b></td>
  </tr>
</table>

[**Code & run guide →**](surface_tension/README.md)

<a id="smoke-splats"></a>

### <img src="media/project-icons/smoke-splats.svg" width="32" height="32" align="absmiddle" alt=""> Smoke Splats

A forward simulation uses the moving Gaussians of [LagrangianSplats](https://taoningxiao.github.io/lagrangiansplats/) to trace a puff curling past Suzanne’s ears, a plume splitting around a sphere, and two colliding smoke jets.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/smoke_splats/suzanne.mp4"><img src="media/smoke_splats/suzanne.gif" width="360" alt="Suzanne"></a><br><b>Suzanne</b></td>
  <td align="center" valign="top" width="33%"><a href="media/smoke_splats/sphere.mp4"><img src="media/smoke_splats/sphere.gif" width="360" alt="Sphere"></a><br><b>Sphere</b></td>
  <td align="center" valign="top" width="33%"><a href="media/smoke_splats/biplume.mp4"><img src="media/smoke_splats/biplume.gif" width="360" alt="Biplume"></a><br><b>Biplume</b></td>
</tr></table>

[**Code & run guide →**](smoke_splats/README.md)

<a id="gaussian-splashing"></a>

### <img src="media/project-icons/gaussian-splashing.svg" width="32" height="32" align="absmiddle" alt=""> Gaussian Splashing

[Gaussian Splashing](https://gaussiansplashing.github.io/) unifies particles for fluid and solid motion synthesis and Gaussian rendering.

<table>
  <tr>
    <td align="center" width="33%"><a href="media/gaussian_splashing/liquify.mp4"><img src="media/gaussian_splashing/liquify.gif" width="360" alt="Liquefy moving-camera demo"></a><br><b>Liquefy</b></td>
    <td align="center" width="33%"><a href="media/gaussian_splashing/wave.mp4"><img src="media/gaussian_splashing/wave.gif" width="360" alt="Wave moving-camera demo"></a><br><b>Wave</b></td>
    <td align="center" width="33%"><a href="media/gaussian_splashing/plunge.mp4"><img src="media/gaussian_splashing/plunge.gif" width="360" alt="Plunge moving-camera demo"></a><br><b>Plunge</b></td>
  </tr>
</table>

[**Code & run guide →**](gaussian_splashing/README.md)

---

## Heat

<a id="demo-megas"></a>

### <img src="media/project-icons/megas.svg" width="32" height="32" align="absmiddle" alt=""> MeGAS

[MeGAS: Thermomechanical Dynamic Gaussian Splatting for Thermophysical Scene Editing](https://arxiv.org/abs/2606.23455) models heat transfer and phase changes so that objects can melt and solidify in reconstructed scenes.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://zju3dv.github.io/MeGAS/sources/videos/Exp/Object-Melting/Icecream.mp4"><img src="media/paper-previews/Icecream.webp" width="360" alt="Ice cream"></a><br><b>Ice cream</b></td>
    <td align="center" valign="top" width="33%"><a href="https://zju3dv.github.io/MeGAS/sources/videos/Exp/Scene-Melting/Truck.mp4"><img src="media/paper-previews/Truck.webp" width="360" alt="Truck"></a><br><b>Truck</b></td>
    <td align="center" valign="top" width="33%"><a href="https://zju3dv.github.io/MeGAS/sources/videos/Exp/Scene-Demo/Kitchen.mp4"><img src="media/paper-previews/Kitchen.webp" width="360" alt="Kitchen"></a><br><b>Kitchen</b></td>
  </tr>
</table>

[**Code & run guide →**](https://github.com/zju3dv/MeGAS)

<a id="ice-melting"></a>

### <img src="media/project-icons/ice-melting.svg" width="32" height="32" align="absmiddle" alt=""> Ice Melting

[Fast Particle-based Visual Simulation of Ice Melting](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1467-8659.2010.01810.x) and [Ice Melting Simulation with Water Flow Handling](https://people.cs.nycu.edu.tw/~cswingo/research/papers/Ice%20Melting%20Simulation_Lii_Wong.pdf) explore particle heat transfer, melting ice, and flowing water.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/ice_melting/cubes.mp4"><img src="media/ice_melting/cubes.gif" width="360" alt="Ice cubes drifting and melting in warm water"></a><br><b>Ice cubes</b></td>
    <td align="center" valign="top" width="33%"><a href="media/ice_melting/arch.mp4"><img src="media/ice_melting/arch.gif" width="360" alt="An ice arch melting under local heating"></a><br><b>Thawing arch</b></td>
    <td align="center" valign="top" width="33%"><a href="media/ice_melting/bunny.mp4"><img src="media/ice_melting/bunny.gif" width="360" alt="An ice bunny melting into a continuous pool"></a><br><b>Bunny</b></td>
  </tr>
</table>

[**Code & run guide →**](ice_melting/README.md)

<a id="ice-solidification"></a>

### <img src="media/project-icons/ice-solidification.svg" width="32" height="32" align="absmiddle" alt=""> Ice Solidification

[Solidification using smoothed particle hydrodynamics](https://doi.org/10.1016/j.jcp.2004.11.039) models heat transfer and latent heat for growing ice and coupled liquid motion.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/ice_solidification/ice_cast.mp4"><img src="media/ice_solidification/ice_cast.gif" width="360" alt="A continuous freezing front growing in a transparent star mold"></a><br><b>Frozen star</b></td>
    <td align="center" valign="top" width="33%"><a href="media/ice_solidification/cascade.mp4"><img src="media/ice_solidification/cascade.gif" width="360" alt="Water flowing down chilled steps and gradually freezing"></a><br><b>Frozen cascade</b></td>
    <td align="center" valign="top" width="33%"><a href="media/ice_solidification/cold_finger.mp4"><img src="media/ice_solidification/cold_finger.gif" width="360" alt="Ice growing around a cooled copper rod"></a><br><b>Cryogenic bloom</b></td>
  </tr>
</table>

[**Code & run guide →**](ice_solidification/README.md)

<a id="lavags"></a>

### <img src="media/project-icons/lavags.svg" width="32" height="32" align="absmiddle" alt=""> LavaGS

LavaGS combines [Augmented MPM for Phase-Change and Varied Materials](https://www.cs.ucr.edu/~craigs/papers/2014-melting/paper.pdf) with Gaussian scenes for lava flow, crust formation, rock contact, and thermal emission.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/lava_gs/zohar.mp4"><img src="media/lava_gs/zohar.gif" width="360" alt="Zohar canyon demo"></a><br><b>Zohar canyon</b></td>
    <td align="center" valign="top" width="33%"><a href="media/lava_gs/lands_end.mp4"><img src="media/lava_gs/lands_end.gif" width="360" alt="Land's End cliff demo"></a><br><b>Land's End cliff</b></td>
    <td align="center" valign="top" width="33%"><a href="media/lava_gs/calico.mp4"><img src="media/lava_gs/calico.gif" width="360" alt="Calico demo"></a><br><b>Calico</b></td>
  </tr>
</table>

[**Code & run guide →**](lava_gs/README.md)

<a id="fire-x-gs"></a>

### <img src="media/project-icons/fire-x-gs.svg" width="32" height="32" align="absmiddle" alt=""> Fire-X GS

[Fire-X: Extinguishing Fire with Stoichiometric Heat Release](https://helgewrede.github.io/firex/) and [FieryGS](https://pku-vcl-geometry.github.io/FieryGS/) bring fire, water-driven cooling, and persistent carbonization to Gaussian scenes.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/firex_gs/firewoods.mp4"><img src="media/firex_gs/firewoods.gif" width="360" alt="Firewoods burning and cooling under an overhead spray"></a><br><b>Firewoods</b></td>
    <td align="center" valign="top" width="33%"><a href="media/firex_gs/playground.mp4"><img src="media/firex_gs/playground.gif" width="360" alt="Water suppressing a fire in wooden playground towers"></a><br><b>Playground</b></td>
    <td align="center" valign="top" width="33%"><a href="media/firex_gs/bonsai.mp4"><img src="media/firex_gs/bonsai.gif" width="360" alt="A diagonal spray cooling the burning Bonsai ornament"></a><br><b>Bonsai</b></td>
  </tr>
</table>

[**Code & run guide →**](firex_gs/README.md)

---

## Weather

<a id="demo-diffwind"></a>

### <img src="media/project-icons/diffwind.svg" width="32" height="32" align="absmiddle" alt=""> DiffWind

[DiffWind: Physics-Informed Differentiable Modeling of Wind-Driven Object Dynamics](https://arxiv.org/abs/2603.09668) couples airflow with deformable objects to simulate how wind bends leaves and moves fabric.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/zju3dv/DiffWind/blob/main/media/results/ficus_view0.mp4"><img src="https://raw.githubusercontent.com/zju3dv/DiffWind/main/media/results/ficus_view0.gif" width="360" alt="Ficus"></a><br><b>Ficus</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/zju3dv/DiffWind/blob/main/media/results/dress_view0.mp4"><img src="https://raw.githubusercontent.com/zju3dv/DiffWind/main/media/results/dress_view0.gif" width="360" alt="Dress"></a><br><b>Dress</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/zju3dv/DiffWind/blob/main/media/results/pants_view0.mp4"><img src="https://raw.githubusercontent.com/zju3dv/DiffWind/main/media/results/pants_view0.gif" width="360" alt="Pants"></a><br><b>Pants</b></td>
  </tr>
</table>

[**Code & run guide →**](https://github.com/zju3dv/DiffWind)

<a id="thundergs"></a>

### <img src="media/project-icons/thundergs.svg" width="32" height="32" align="absmiddle" alt=""> ThunderGS

[Thunderstruck: Visually Simulating Electrical Storms](https://jonathank.de/research/paper/Herrera2025_thunderstruck.pdf) brings electric-field-driven lightning branches, ground attachment, and flash illumination to Gaussian scenes.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/thunder_gs/firewoods.mp4"><img src="media/thunder_gs/firewoods.gif" width="360" alt="Firewoods lightning demo"></a><br><b>Firewoods</b></td>
    <td align="center" valign="top" width="33%"><a href="media/thunder_gs/zohar.mp4"><img src="media/thunder_gs/zohar.gif" width="360" alt="Zohar lightning demo"></a><br><b>Zohar</b></td>
    <td align="center" valign="top" width="33%"><a href="media/thunder_gs/train.mp4"><img src="media/thunder_gs/train.gif" width="360" alt="Train lightning demo"></a><br><b>Train</b></td>
  </tr>
</table>

[**Code & run guide →**](thunder_gs/README.md)

<a id="stormgs"></a>

### <img src="media/project-icons/stormgs.svg" width="32" height="32" align="absmiddle" alt=""> StormGS

[Cyclogenesis: Simulating Hurricanes and Tornadoes](https://computationalsciences.org/publications/amador-herrera-2024-cyclogenesis.html) brings rotating clouds, rain, sea spray, and terrain-driven dust to Gaussian scenes.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/storm_gs/playground.mp4"><img src="media/storm_gs/playground.gif" width="360" alt="Playground tornado demo"></a><br><b>Playground</b></td>
    <td align="center" valign="top" width="33%"><a href="media/storm_gs/lands_end.mp4"><img src="media/storm_gs/lands_end.gif" width="360" alt="Land's End waterspout demo"></a><br><b>Land's End</b></td>
    <td align="center" valign="top" width="33%"><a href="media/storm_gs/calico.mp4"><img src="media/storm_gs/calico.gif" width="360" alt="Calico dust devil demo"></a><br><b>Calico</b></td>
  </tr>
</table>

[**Code & run guide →**](storm_gs/README.md)

<a id="snowygs"></a>

### <img src="media/project-icons/snowygs.svg" width="32" height="32" align="absmiddle" alt=""> SnowyGS

SnowyGS combines [A Material Point Method for Snow Simulation](https://alexey.stomakhin.com/research/snow.html) with Gaussian scenes for wind-driven snowfall and accumulated snow.

<table>
  <tr>
    <td align="center" width="33%"><a href="media/snowy_gs/playground.mp4"><img src="media/snowy_gs/playground.gif" width="360" alt="Playground moving-camera demo"></a><br><b>Playground</b></td>
    <td align="center" width="33%"><a href="media/snowy_gs/firewoods.mp4"><img src="media/snowy_gs/firewoods.gif" width="360" alt="Firewoods moving-camera demo"></a><br><b>Firewoods</b></td>
    <td align="center" width="33%"><a href="media/snowy_gs/train.mp4"><img src="media/snowy_gs/train.gif" width="360" alt="Train moving-camera demo"></a><br><b>Train</b></td>
  </tr>
</table>

[**Code & run guide →**](snowy_gs/README.md)

<a id="rainygs"></a>

### <img src="media/project-icons/rainygs.svg" width="32" height="32" align="absmiddle" alt=""> RainyGS

[RainyGS](https://pku-vcl-geometry.github.io/RainyGS/) synthesizes rain, splashes, and water effects in Gaussian scenes.

<table>
  <tr>
    <td align="center" width="33%"><a href="media/rainy_gs/playground.mp4"><img src="media/rainy_gs/playground.gif" width="360" alt="Playground moving-camera demo"></a><br><b>Playground</b></td>
    <td align="center" width="33%"><a href="media/rainy_gs/firewoods.mp4"><img src="media/rainy_gs/firewoods.gif" width="360" alt="Firewoods moving-camera demo"></a><br><b>Firewoods</b></td>
    <td align="center" width="33%"><a href="media/rainy_gs/train.mp4"><img src="media/rainy_gs/train.gif" width="360" alt="Train moving-camera demo"></a><br><b>Train</b></td>
  </tr>
</table>

[**Code & run guide →**](rainy_gs/README.md)

---

## Motion

<a id="demo-physskin"></a>

### <img src="media/project-icons/physskin.svg" width="32" height="32" align="absmiddle" alt=""> PhysSkin

[PhysSkin: Real-Time and Generalizable Physics-Based Animation via Self-Supervised Neural Skinning](https://arxiv.org/abs/2603.23194) predicts skinning fields from static shapes to simulate their motion in a compact deformation space.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/PhysSkin-CVPR2026/animation.mp4"><img src="media/paper-previews/animation.webp" width="360" alt="Real-time animation"></a><br><b>Real-time animation</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/PhysSkin_plus/rig_anim/demo9.mp4"><img src="media/paper-previews/rig-complementary.webp" width="360" alt="PhysSkin++ adds elastic deformation to a rigged Minecraft character"></a><br><b>PhysSkin++ · Rig-Complementary Animation</b></td>
    <td align="center" valign="top" width="33%"><a href="media/physskin/nedo.mp4"><img src="media/physskin/nedo.gif" width="360" alt="PhysSkin × NeDO"></a><br><b>PhysSkin × NeDO</b></td>
  </tr>
</table>

[**Code & run guide →**](https://github.com/zju3dv/PhysSkin)

<a id="demo-neuralcut"></a>

### <img src="media/project-icons/neuralcut.svg" width="32" height="32" align="absmiddle" alt=""> NeuralCut

[NeuralCut: Data-Free Learning of Neural Reduced-Order Cut Simulation](https://openreview.net/forum?id=45wFFQOeSK) learns how a cut changes the way a 3D object deforms, without training on simulation trajectories.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/NeuralCut/videos/video_fruit_cut2.mp4"><img src="media/paper-previews/neuralcut-fruit_cut2.webp" width="360" alt="A blade slices several pieces of fruit in midair"></a><br><b>Multi-object cutting</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/NeuralCut/videos/video_character_cut.mp4"><img src="media/paper-previews/neuralcut-character_cut.webp" width="360" alt="Soft characters recoil as a blade cuts through them"></a><br><b>Character cutting</b></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/huahuo359/open_access_assets/blob/main/NeuralCut/videos/video_curved_cut.mp4"><img src="media/paper-previews/neuralcut-curved_cut.webp" width="360" alt="A robot guides a blade along a curved path through fruit"></a><br><b>Curved cutting</b></td>
  </tr>
</table>

[**Code →**](https://github.com/zju3dv/NeuralCut) · [**Project →**](https://zju3dv.github.io/NeuralCut/)

<a id="demo-agentsim"></a>

### <img src="media/project-icons/agentsim.svg" width="32" height="32" align="absmiddle" alt=""> Agent∇Sim

[Paper](https://cdn.jsdelivr.net/gh/fightingff/assets@61e278189d14d54a67a04911f01d663f4890aeeb/agentsim/AgentSim.pdf) · [Project](https://zju3dv.github.io/AgentDiffSim/)

Agent∇Sim uses simulation feedback and optimization history to coordinate physical modeling, numerical exploration, and gradient-based refinement, recovering executable physical systems from observed motion.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://raw.githubusercontent.com/huahuo359/open_access_assets/eb7ab82c5dc3ca3f13d7ba1f153bc1e140cdf83a/AgentDiffSim/videos/teaser-motion.mp4"><img src="media/paper-previews/agentsim-teaser.webp" width="360" alt="Teaser in Agent∇Sim"></a><br><b>Teaser</b></td>
    <td align="center" valign="top" width="33%"><a href="https://raw.githubusercontent.com/huahuo359/open_access_assets/eb7ab82c5dc3ca3f13d7ba1f153bc1e140cdf83a/AgentDiffSim/videos/pulley-load.mp4"><img src="media/paper-previews/agentsim-pulley.webp" width="360" alt="Pulley intervention in Agent∇Sim"></a><br><b>Pulley intervention</b></td>
    <td align="center" valign="top" width="33%"><a href="https://raw.githubusercontent.com/huahuo359/open_access_assets/eb7ab82c5dc3ca3f13d7ba1f153bc1e140cdf83a/AgentDiffSim/videos/real-world-airflow.mp4"><img src="media/paper-previews/agentsim-wind.webp" width="360" alt="Wind-driven reconstruction in Agent∇Sim"></a><br><b>Wind-driven reconstruction</b></td>
  </tr>
</table>

<a id="robot-pouring"></a>

### <img src="media/project-icons/robot-pouring.svg" width="32" height="32" align="absmiddle" alt=""> Robot Pouring

[MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html) and a Warp liquid solver power batched reinforcement-learning environments for a Franka Panda, from basin transfers and narrow-vessel pouring to controlled plant watering.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/robot_pouring/flower.mp4"><img src="media/robot_pouring/flower.gif" width="360" alt="Gentle Watering"></a><br><b>Gentle Watering</b></td>
  <td align="center" valign="top" width="33%"><a href="media/robot_pouring/basin.mp4"><img src="media/robot_pouring/basin.gif" width="360" alt="Basin Transfer"></a><br><b>Basin Transfer</b></td>
  <td align="center" valign="top" width="33%"><a href="media/robot_pouring/precision.mp4"><img src="media/robot_pouring/precision.gif" width="360" alt="Precision Pour"></a><br><b>Precision Pour</b></td>
</tr></table>

[**Code & run guide →**](robot_pouring/README.md)

<a id="enliveninggs"></a>

### <img src="media/project-icons/enliveninggs.svg" width="32" height="32" align="absmiddle" alt=""> EnliveningGS

[EnliveningGS](https://gapszju.github.io/EnliveningGS/) gives 3D Gaussian objects active locomotion through muscle-driven deformation and contact.

<table>
  <tr>
    <td align="center" width="33%"><a href="media/enlivening_gs/bread.mp4"><img src="media/enlivening_gs/bread.gif" width="360" alt="Hopping bread moving-camera demo"></a><br><b>Hopping bread</b></td>
    <td align="center" width="33%"><a href="media/enlivening_gs/wolf.mp4"><img src="media/enlivening_gs/wolf.gif" width="360" alt="Turning wolf moving-camera demo"></a><br><b>Turning wolf</b></td>
    <td align="center" width="33%"><a href="media/enlivening_gs/vasedeck.mp4"><img src="media/enlivening_gs/vasedeck.gif" width="360" alt="Dancing vase moving-camera demo"></a><br><b>Dancing vase</b></td>
  </tr>
</table>

[**Code & run guide →**](enlivening_gs/README.md)

---

## Fields

<a id="black-holes"></a>

### <img src="media/project-icons/black-holes.svg" width="32" height="32" align="absmiddle" alt=""> Black Holes

[Gravitational lensing](https://ebruneton.github.io/black_hole_shader/paper.pdf) bends the far side of a glowing disk into view, stretches a galaxy into an Einstein ring and turns one disk into multiple arcs as two black holes orbit.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/black_holes/corona.mp4"><img src="media/black_holes/corona.gif" width="360" alt="The Last Orbit"></a><br><b>The Last Orbit</b></td>
  <td align="center" valign="top" width="33%"><a href="media/black_holes/caustic.mp4"><img src="media/black_holes/caustic.gif" width="360" alt="Einstein Crossing"></a><br><b>Einstein Crossing</b></td>
  <td align="center" valign="top" width="33%"><a href="media/black_holes/binary.mp4"><img src="media/black_holes/binary.gif" width="360" alt="Mutual Eclipse"></a><br><b>Mutual Eclipse</b></td>
</tr></table>

[**Code & run guide →**](black_holes/README.md)

<a id="magnetic-rigid-bodies"></a>

### <img src="media/project-icons/magnetic-rigid-bodies.svg" width="32" height="32" align="absmiddle" alt=""> Magnetic Rigid Bodies

[Strongly Coupled Simulation of Magnetic Rigid Bodies](https://doi.org/10.1111/cgf.15185) couples magnetic forces, induced magnetization, and rigid contact for compass alignment, electromagnetic transport, and magnetic assembly.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/magnetic_rigid/compass_garden.mp4"><img src="media/magnetic_rigid/compass_garden.gif" width="360" alt="Field of Needles"></a><br><b>Field of Needles</b></td>
  <td align="center" valign="top" width="33%"><a href="media/magnetic_rigid/magnetic_globe.mp4"><img src="media/magnetic_rigid/magnetic_globe.gif" width="360" alt="Magnetic Cabinet"></a><br><b>Magnetic Cabinet</b></td>
  <td align="center" valign="top" width="33%"><a href="media/magnetic_rigid/magnetic_crane.mp4"><img src="media/magnetic_rigid/magnetic_crane.gif" width="360" alt="Electromagnetic Foundry"></a><br><b>Electromagnetic Foundry</b></td>
</tr></table>

[**Code & run guide →**](magnetic_rigid/README.md)

<a id="magnetic-mpm"></a>

### <img src="media/project-icons/magnetic-mpm.svg" width="32" height="32" align="absmiddle" alt=""> Magnetic MPM

[A Material Point Method for Nonlinearly Magnetized Materials](https://binwangbfa.github.io/publication/siga21_mpm/) couples nonlinear magnetic fields with deformable solids and viscous fluids.

<table>
  <tr>
    <td align="center" width="33%"><a href="media/magnetic_mpm/ferrofluid.mp4"><img src="media/magnetic_mpm/ferrofluid.gif" width="360" alt="Ferrofluid moving-camera demo"></a><br><b>Ferrofluid</b></td>
    <td align="center" width="33%"><a href="media/magnetic_mpm/magnetic_bread.mp4"><img src="media/magnetic_mpm/magnetic_bread.gif" width="360" alt="Magnetic bread moving-camera demo"></a><br><b>Magnetic bread</b></td>
    <td align="center" width="33%"><a href="media/magnetic_mpm/magnetic_wolf.mp4"><img src="media/magnetic_mpm/magnetic_wolf.gif" width="360" alt="Magnetic wolf moving-camera demo"></a><br><b>Magnetic wolf</b></td>
  </tr>
</table>

[**Code & run guide →**](magnetic_mpm/README.md)

---

## Nature

<a id="anthesis"></a>

### <img src="media/project-icons/anthesis.svg" width="32" height="32" align="absmiddle" alt=""> Anthesis

Anthesis revisits three flowers from [Predictive 4D Generation with Latent State Machines](https://yuegao.me/lsm/) with a Warp simulator that couples water transport, petal growth and elastic bending.

<table><tr>
  <td align="center" valign="top" width="33%"><a href="media/anthesis/lily.mp4"><img src="media/anthesis/lily.gif" width="360" alt="Stargazer Lily"></a><br><b>Stargazer Lily</b></td>
  <td align="center" valign="top" width="33%"><a href="media/anthesis/rose.mp4"><img src="media/anthesis/rose.gif" width="360" alt="Coral Rose"></a><br><b>Coral Rose</b></td>
  <td align="center" valign="top" width="33%"><a href="media/anthesis/dahlia.mp4"><img src="media/anthesis/dahlia.gif" width="360" alt="Sunset Dahlia"></a><br><b>Sunset Dahlia</b></td>
</tr></table>

[**Code & run guide →**](anthesis/README.md)

<a id="rhizomorph"></a>

### <img src="media/project-icons/rhizomorph.svg" width="32" height="32" align="absmiddle" alt=""> Tree & Root Growth

[Rhizomorph: The Coordinated Function of Shoots and Roots](https://storage.googleapis.com/pirk.io/projects/rhizomorph/index.html) couples soil resources and plant signals to grow branching roots and leafy crowns together.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/rhizomorph/oak_taproot.mp4"><img src="media/rhizomorph/oak_taproot.gif" width="360" alt="Oak crown and roots growing in a soil cutaway"></a><br><b>Oak</b></td>
    <td align="center" valign="top" width="33%"><a href="media/rhizomorph/maple_heart.mp4"><img src="media/rhizomorph/maple_heart.gif" width="360" alt="Maple crown and roots growing in a soil cutaway"></a><br><b>Maple</b></td>
    <td align="center" valign="top" width="33%"><a href="media/rhizomorph/birch_lateral.mp4"><img src="media/rhizomorph/birch_lateral.gif" width="360" alt="Birch crown and roots growing in a soil cutaway"></a><br><b>Birch</b></td>
  </tr>
</table>

[**Code & run guide →**](rhizomorph/README.md)

<a id="windy-trees"></a>

### <img src="media/project-icons/windy-trees.svg" width="32" height="32" align="absmiddle" alt=""> Windy Trees

[Windy Trees: Computing Stress Response for Developmental Tree Models](https://storage.googleapis.com/pirk.io/projects/windy_trees/index.html) couples turbulent wind and elastic tree motion, with fine air-particle paths revealing the flow around each crown.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/windy_trees/oak_taproot.mp4"><img src="media/windy_trees/oak_taproot.gif" width="360" alt="Oak branches bending in passing gusts with visible wind trajectories"></a><br><b>Oak</b></td>
    <td align="center" valign="top" width="33%"><a href="media/windy_trees/maple_heart.mp4"><img src="media/windy_trees/maple_heart.gif" width="360" alt="Turning wind flowing around a dense maple crown"></a><br><b>Maple</b></td>
    <td align="center" valign="top" width="33%"><a href="media/windy_trees/birch_lateral.mp4"><img src="media/windy_trees/birch_lateral.gif" width="360" alt="Birch branches and leaves responding to turbulent wind"></a><br><b>Birch</b></td>
  </tr>
</table>

[**Code & run guide →**](windy_trees/README.md)

<a id="plant-wilting"></a>

### <img src="media/project-icons/plant-wilting.svg" width="32" height="32" align="absmiddle" alt=""> Plant Wilting

[A Physically-inspired Approach to the Simulation of Plant Wilting](https://dl.acm.org/doi/10.1145/3610548.3618218) couples water transport and material softening to animate drying plants, rendered here with 3D Gaussians.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="media/plant_wilting/potted_plant.mp4"><img src="media/plant_wilting/potted_plant.gif" width="360" alt="Potted Plant wilting and water-content changes"></a><br><b>Potted Plant</b></td>
    <td align="center" valign="top" width="33%"><a href="media/plant_wilting/ficus.mp4"><img src="media/plant_wilting/ficus.gif" width="360" alt="Ficus wilting and water-content changes"></a><br><b>Ficus</b></td>
    <td align="center" valign="top" width="33%"><a href="media/plant_wilting/alocasia.mp4"><img src="media/plant_wilting/alocasia.gif" width="360" alt="Alocasia wilting and water-content changes"></a><br><b>Alocasia</b></td>
  </tr>
</table>

[**Code & run guide →**](plant_wilting/README.md)

---

## Run a demo

See [installation](INSTALL.md) for the CUDA environment, then:

```bash
python -m physstudio fetch bread
python -m physstudio run enlivening bread --gpu 0
```

Inspect the launch command before installing dependencies for [Manipulation and Material Response](INSTALL.md#manipulation-and-material-response) or [Everyday Physics](INSTALL.md#everyday-physics).

```bash
python -m physstudio run cube_manipulation duo --gpu 0 --dry-run
python -m physstudio run pneumatic_membranes balloon --gpu 0 --dry-run
python -m physstudio run pipette_lab transfer --gpu 0 --dry-run
python -m physstudio run nedo_garments trousers --gpu 0 --dry-run
```

Use `--frames 12 --width 640` for a quick preview and `--output` for a custom
run directory. Use `--dry-run` to print the launcher's exact commands.
Pretrained models are downloaded separately; [asset links](ASSETS.md) and
[project credits](THIRD_PARTY.md) are collected in the repository.

<details>
<summary><b>Repository map</b></summary>

```text
cube_manipulation/    Cube Manipulation
cables_connectors/    Cables and Connectors
boxes_packaging/      Boxes and Packaging
clips_latches/        Clips and Latches
elastic_fitting/      Elastic Fitting
bag_fasteners/        Bags, Pouches and Fasteners
office_supplies/      Office Supplies
adhesion_peeling/     Adhesion and Peeling
vacuum_suction/       Suction Cups
baking/               Baking and Cooking
pneumatic_membranes/  Inflation and Deflation
condensation/         Condensation
non_newtonian/        Non-Newtonian Fluids
pipette_lab/          Bulb-driven transfer, dosing and capillary bridges
computer_cleaning/    Air jets, bristle contact and suction
sponge_lab/           Wet contact, absorption and compression
paper_lab/            Folding, tearing and tissue extraction
nedo_pillow/          Covers on three rigid pillow forms
nedo_garments/        Folding, hanging and draping garments
thunder_gs/           Electric discharge, grounded terrain, and flash lighting
storm_gs/             Moist vortices, rain, sea spray, and transported dust
lava_gs/              Thermoviscoplastic lava, rock contact, and thermal emission
snowy_gs/             Elastoplastic snow, airborne flakes, and accumulation
rainy_gs/             Rain, shallow water, ripples, and reflections
plant_wilting/        Water transport, Newton rods, and Gaussian plant motion
gaussian_splashing/   Position-based fluids and Gaussian liquid rendering
water_sand/           Air–water LBM, granular MPM, and Gaussian grains
enlivening_gs/        Muscle-driven FEM and Gaussian deformation
magnetic_mpm/        Nonlinear magnetic fields coupled to MLS-MPM
surface_tension/      Capillary contact, stirring, surface currents, and Cycles rendering
ice_melting/          Heat transport, phase change, rigid ice, and meltwater
firex_gs/             Thermochemical fire, water suppression, and Gaussian carbonization
implicit_mixture/     Implicit multi-fluid SPH, phase transport, and liquid surfaces
ice_solidification/   Implicit heat transfer, growing ice, and liquid motion
rhizomorph/           Coupled soil resources, root growth, and branching crowns
windy_trees/          Two-way SPH wind, elastic branches, and air-particle paths
magnetic_rigid/       Coupled rigid contact, dipole fields, and induced magnetization
melp_thin_film/       Moving thin films, capillary recoil, and bubble contact
robot_pouring/       Batched Panda manipulation, Warp liquids, and RL interfaces
power_plastics/       Volume-constrained foam cells, plastic flow, and liquid coupling
dynamic_duo/          Coupled FEM and MPM for honey, sand, fabric, and a propeller boat
anthesis/             Water transport, elastic petals, and flower opening
black_holes/          Curved light paths, rotating disks and gravitational lensing
hydraulic_press/      Thin-shell buckling, honeycomb collapse and brittle fracture
anisompm/             Fiber-guided fracture and evolving crack surfaces
smoke_splats/         Forward smoke simulation and 3D Gaussian rendering
physstudio/           Shared launcher, paths, and download utilities
index.html            Project page and searchable video gallery
media/                Demo videos, animated previews, and video metadata
```

</details>

<a id="contributors"></a>

## Contributors

🤝 Thanks go to these wonderful people:

[Yuanhang Lei](https://github.com/huahuo359) · [Zesong Yang](https://yzszy.github.io/) · [Baofei Liu](https://github.com/LaBaFan) · [Zixuan Wang](https://github.com/wzxtsl) · [Minghao Feng](https://github.com/fightingff) · [Tao Cheng](https://tao-cheng.cc) · [Xingxuan Li](https://github.com/Leo11-strive) · Weiran Shi

We are grateful to our advisors, [Prof. Ruizhen Hu](https://csse.szu.edu.cn/staff/ruizhenhu/), [Prof. Peter Yichen Chen](https://peterchencyc.com/), [Dr. Siyuan Huang](https://siyuanhuang.com/), [Prof. Hujun Bao](https://person.zju.edu.cn/en/0093140), and [Prof. Zhaopeng Cui](https://zhpcui.github.io/), for their guidance and support.

This project follows the [all-contributors](https://allcontributors.org/) specification. Contributions of any kind are welcome!

## Citation

If you find our code, demos, or documentation helpful in your research, please consider citing PhysStudio.

```bibtex
@misc{Lei2026PhysStudio,
  author = {Lei, Yuanhang and Yang, Zesong and Liu, Baofei and
            Wang, Zixuan and Feng, Minghao and Cheng, Tao and
            Li, Xingxuan and Shi, Weiran and Hu, Ruizhen and
            Chen, Peter Yichen and Huang, Siyuan and Bao, Hujun and
            Cui, Zhaopeng},
  title  = {{PhysStudio}: An Open-Source World Simulator for
            Physics-Based Animation},
  year   = {2026},
  url    = {https://github.com/zju3dv/PhysStudio}
}
```

[Download BibTeX](https://raw.githubusercontent.com/zju3dv/PhysStudio/main/PhysStudio.bib) · [Project page](https://zju3dv.github.io/PhysStudio/#citation)

## License

Original PhysStudio code is licensed under [Apache 2.0](LICENSE).
Third-party components and their derived code retain their respective licenses;
see [THIRD_PARTY.md](THIRD_PARTY.md). External assets and official showcase
media retain their upstream terms; see [ASSETS.md](ASSETS.md) and the credits.

## Acknowledgements

We thank the authors of the research papers that inspired PhysStudio for their contributions to physics-based animation and simulation. Their ideas and methods provide the foundation for the implementations explored in this project. We also thank the developers and maintainers of the open-source libraries, tools, and resources that make this work possible.
