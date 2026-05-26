import bpy
import random
import os
import math
import gc

# -------------------------------
# Paths
# -------------------------------
stl_file = r"/mnt/DATA/EE24M308/EE24M3081/BTP/dataset_models_2/test/b3/starfish.stl"
save_directory_path = r"/mnt/DATA/EE24M308/EE24M3081/BTP/Images/reflection_complete/single/metallic"
non_metallic_directory_path = r"/mnt/DATA/EE24M308/EE24M3081/BTP/Images/reflection_complete/single/non_metallic"

# Create a separate folder for the clean depth maps
depth_directory_path = os.path.join(os.path.dirname(save_directory_path), "depth")

def ensure_directory_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

ensure_directory_exists(save_directory_path)
ensure_directory_exists(non_metallic_directory_path)
ensure_directory_exists(depth_directory_path)

# -------------------------------
# Render helper functions
# -------------------------------
def depth_capture(path, save_dir):
    bpy.context.scene.node_tree.links.new(
        bpy.context.scene.node_tree.nodes['Render Layers'].outputs['Depth'],
        bpy.context.scene.node_tree.nodes['Composite.001'].inputs['Image']
    )
    bpy.context.scene.render.image_settings.file_format = 'OPEN_EXR'
    image_path = os.path.join(save_dir, "depth" + path + ".exr")
    bpy.context.scene.render.filepath = image_path
    bpy.ops.render.render(write_still=True)

def def_capture(path, save_dir):
    bpy.context.scene.node_tree.links.new(
        bpy.context.scene.node_tree.nodes['Gamma'].outputs['Image'],
        bpy.context.scene.node_tree.nodes['Composite.001'].inputs['Image']
    )
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.data.lights["Lamp"].node_tree.nodes["Value.001"].outputs[0].default_value = 24.4

    for x in range(4):
        bpy.data.lights["Lamp"].node_tree.nodes["Value.004"].outputs[0].default_value = x
        image_path = os.path.join(save_dir, f"deformed{path}_{45 * x}.png")
        bpy.context.scene.render.filepath = image_path
        bpy.ops.render.render(write_still=True)

def ref_capture(path_prefix, save_dir):
    bpy.context.scene.node_tree.links.new(
        bpy.context.scene.node_tree.nodes['Gamma'].outputs['Image'],
        bpy.context.scene.node_tree.nodes['Composite.001'].inputs['Image']
    )
    for obj in bpy.context.scene.objects:
        if obj.type == 'MESH': obj.select_set(True)
    bpy.ops.object.delete()

    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.data.lights["Lamp"].node_tree.nodes["Value.001"].outputs[0].default_value = 24.4

    for x in range(4):
        bpy.data.lights["Lamp"].node_tree.nodes["Value.004"].outputs[0].default_value = x
        image_path = os.path.join(save_dir, f"reference{path_prefix}_{45 * x}.png")
        bpy.context.scene.render.filepath = image_path
        bpy.ops.render.render(write_still=True)

# -------------------------------
# Main Process for ONE STL
# -------------------------------
metallic_ranges = [(0, 0.5), (0.5, 1)]

# <<<--- MODIFIED: Import model, scaling from millimeters (0.001) to Blender's meters ---
bpy.ops.import_mesh.stl(filepath=stl_file, global_scale=0.001)

model = bpy.context.active_object
bpy.ops.object.origin_set(type='GEOMETRY_ORIGIN', center='MEDIAN')

# <<<--- REMOVED: The block that reassigned model.dimensions is gone ---

bpy.ops.object.mode_set(mode="OBJECT")

# --- Combined loops for efficiency and clear naming ---
for axis in ['Z', 'X', 'Y']:
    for j in range(10):
        bpy.ops.transform.rotate(value=math.pi / 5, orient_axis=axis)
        base_name = f"_{axis}_{36 * j}"
        depth_capture(base_name, depth_directory_path)
        if model.data.materials: model.data.materials.clear()
        def_capture(f"_nonmetallic{base_name}", non_metallic_directory_path)

mat = bpy.data.materials.new(name="Material_single")
mat.use_nodes = True
model.data.materials.append(mat)
principled_bsdf = mat.node_tree.nodes.get("Principled BSDF")

for axis in ['Z', 'X', 'Y']:
    for j in range(10):
        bpy.ops.transform.rotate(value=math.pi / 5, orient_axis=axis)
        base_name = f"_{axis}_{36 * j}"
        for i, metallic_range in enumerate(metallic_ranges):
            if principled_bsdf:
                principled_bsdf.inputs['Metallic'].default_value = random.uniform(*metallic_range)
            def_capture(f"_metallic{base_name}_{i}", save_directory_path)

# -------------------------------
# Cleanup and Reference
# -------------------------------
print("Capturing reference images...")
bpy.ops.import_mesh.stl(filepath=stl_file, global_scale=0.001) # Use scale here too
ref_capture("_nonmetallic", non_metallic_directory_path)

bpy.ops.import_mesh.stl(filepath=stl_file, global_scale=0.001) # And here
ref_capture("_metallic", save_directory_path)

bpy.ops.wm.read_homefile(use_empty=True)
gc.collect()

print("Processing complete!")
