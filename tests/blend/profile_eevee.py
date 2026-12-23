"""Where does EEVEE's time go? One change at a time."""
import bpy, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import rendering as RR, scene as S
sc=bpy.context.scene; shots=sorted(bpy.data.collections["Shots"].objects,key=lambda o:o.name)
import tempfile,os; f=os.path.join(tempfile.gettempdir(),"rt_prof.png")
def t(tag,n=8):
    sc.eevee.taa_render_samples=n; RR.still(sc,f); a=time.time(); RR.still(sc,f); b=time.time()-a; sc.eevee.taa_render_samples=1; a=time.time(); RR.still(sc,f); c=time.time()-a
    print("PROF %-46s %.2f s for %d, %.2f s for 1 -> %.0f ms/sample"%(tag,b,n,c,1000*(b-c)/(n-1)),flush=True)
RR.goto(sc,shots[0],1280); RR.settings(sc,"EEVEE",8); e=sc.eevee
t("as is")
e.use_raytracing=False; e.use_fast_gi=False; t("no raytracing, no GI")
e.shadow_ray_count=1; e.shadow_step_count=1; t("+ shadow rays 1x1")
e.use_shadows=False; t("+ no shadows"); e.use_shadows=True
for m in bpy.data.materials: m.use_transparent_shadow=False
t("+ no transparent shadows")
for m in bpy.data.materials:
    x=m.node_tree.nodes.get("rt_cull")
    if x: o=next(n for n in m.node_tree.nodes if n.type=="OUTPUT_MATERIAL"); m.node_tree.links.new(x.inputs[1].links[0].from_socket,o.inputs[0])
t("+ walls opaque (no camera see-through)")
sk=[m for m in bpy.data.materials if '"skin"' in m.get("rt_spec","")]
for m in sk: next(n for n in m.node_tree.nodes if n.type=="BSDF_PRINCIPLED").inputs["Subsurface Weight"].default_value=0
t("+ no subsurface")
bpy.context.view_layer.material_override=bpy.data.materials.new("plain"); t("+ every material plain grey")
sc.camera.data.dof.use_dof=False; t("+ no depth of field")
bpy.context.view_layer.material_override=None; t("materials back, no DoF")
