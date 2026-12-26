"""Render one recorded GPU simulation in the corresponding optical setup."""
from pathlib import Path
import hashlib, sys, json, runpy
import bpy
name, folder, first, stop, px, spp=sys.argv[sys.argv.index('--')+1:]
assert name in ('ketchup','paste','oobleck')
d=Path(__file__).resolve().parent
s=d/('render_'+name+'.py')
runpy.run_path(str(s),run_name='__main__')
root=Path(folder)
record=dict(scene=name,blender=bpy.app.version_string,width=int(px),samples=int(spp),
            engine='Cycles OptiX',sha256=hashlib.sha256(s.read_bytes()).hexdigest(),
            renderer=s.name)
(root/'render_settings.json').write_text(json.dumps(record,indent=2))
