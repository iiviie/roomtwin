#!/usr/bin/env bash
# Which way of shipping the panel works when Blender's "Auto Run Python Scripts" is off (the default)?
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; here=$(cd "$(dirname "$0")" && pwd); d=$(mktemp -d); export BLENDER_USER_RESOURCES=$d/user; mkdir -p "$d/user"
$B -b --factory-startup --python-expr "
import bpy; t=bpy.data.texts.new('panel.py'); t.use_module=True
t.write('import bpy\nclass T_PT_x(bpy.types.Panel):\n    bl_label=\"x\"; bl_space_type=\"VIEW_3D\"; bl_region_type=\"UI\"\n    def draw(self, c): pass\ndef register(): bpy.utils.register_class(T_PT_x)\nif __name__==\"__main__\" or True: register()\n')
o=bpy.data.objects['Cube']; f=o.driver_add('location',0).driver; f.expression='frame*0.5'; g=o.driver_add('location',1).driver; g.expression='bpy.context.scene.frame_current'
bpy.ops.wm.save_as_mainfile(filepath='$d/t.blend')" >/dev/null 2>&1
P="import bpy; bpy.context.scene.frame_set(4); print('SEC', 'panel registered:', hasattr(bpy.types,'T_PT_x'), '| blocked:', bpy.app.autoexec_fail, bpy.app.autoexec_fail_message, '| simple driver:', round(bpy.data.objects['Cube'].matrix_world.translation.x,2), '| python driver:', round(bpy.data.objects['Cube'].matrix_world.translation.y,2))"
echo "1. script inside the .blend, defaults";            $B -b "$d/t.blend" --python-expr "$P" 2>&1 | grep SEC
echo "2. script inside the .blend, -y / Allow Execution"; $B -b -y "$d/t.blend" --python-expr "$P" 2>&1 | grep SEC
echo "3. .blend + --python roomtwin_panel/__init__.py";   $B -b "$1" --python "$here/../../addon/roomtwin_panel/__init__.py" --python-expr "import bpy; print('SEC panel registered:', hasattr(bpy.types,'ROOM_PT_shots'), '| auto-run:', bpy.context.preferences.filepaths.use_scripts_auto_execute)" 2>&1 | grep -E "SEC|Error"
echo "4. installed extension, plain open";                OUT=$d "$here/../../addon/build_extension.sh" --install >/dev/null 2>&1; $B -b "$1" --python-expr "import bpy; print('SEC panel registered:', hasattr(bpy.types,'ROOM_PT_shots'), '| auto-run:', bpy.context.preferences.filepaths.use_scripts_auto_execute)" 2>&1 | grep -E "SEC|Error"
rm -rf "$d"
