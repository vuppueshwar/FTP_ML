import bpy
import random
import os
import math
import gc

read_directory_path = r"/mnt/DATA/EE21B040/BTP/dataset_models/train"
save_directory_path = r"/mnt/DATA/EE21B040/BTP/Images/reflection_complete/train/train"
non_metallic_directory_path = r"/mnt/DATA/EE21B040/BTP/Images/reflection_complete/train/target"

def ensure_directory_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

ensure_directory_exists(save_directory_path)
ensure_directory_exists(non_metallic_directory_path)

def depth_capture(path, save_dir):
    bpy.context.scene.node_tree.links.new(
        bpy.context.scene.node_tree.nodes['Render Layers'].outputs['Depth'],
        bpy.context.scene.node_tree.nodes['Composite.001'].inputs['Image']
    )
    bpy.context.scene.render.image_settings.file_format = 'OPEN_EXR'
    image_path = os.path.join(save_dir, "depth" + path + "depth" + ".exr")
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
        image_path = os.path.join(save_dir, "deformed" + path + "/" + str(45 * x) + ".png")
        bpy.context.scene.render.filepath = image_path
        bpy.ops.render.render(write_still=True)

def ref_capture(save_dir):
    bpy.context.scene.node_tree.links.new(
        bpy.context.scene.node_tree.nodes['Gamma'].outputs['Image'],
        bpy.context.scene.node_tree.nodes['Composite.001'].inputs['Image']
    )
    bpy.ops.object.delete()
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.data.lights["Lamp"].node_tree.nodes["Value.001"].outputs[0].default_value = 24.4
    for x in range(4):
        bpy.data.lights["Lamp"].node_tree.nodes["Value.004"].outputs[0].default_value = x
        image_path = os.path.join(save_dir, "reference" + "/" + str(45 * x) + ".png")
        bpy.context.scene.render.filepath = image_path
        bpy.ops.render.render(write_still=True)

# Define metallic ranges
metallic_ranges = [(0, 0.5), (0.5, 1)]#, (0.5, 0.75), (0.75, 1)]

# Process each STL file
model_files = [f for f in os.listdir(read_directory_path) if os.path.isfile(os.path.join(read_directory_path, f))]
batch_size = 2
i = 0

for batch_start in range(0, len(model_files), batch_size):
    batch_files = model_files[batch_start:batch_start + batch_size]

    for file in batch_files:
        model_path = os.path.join(read_directory_path, file)
        bpy.ops.import_mesh.stl(filepath=model_path)

        model = bpy.context.active_object
        bpy.ops.object.origin_set(type='GEOMETRY_ORIGIN', center='MEDIAN')
        model.dimensions = (0.45, 0.45, 0.35)
        #model.show_shadow = False
        bpy.ops.object.mode_set(mode="OBJECT")

        # Capture without metallic property
        for axis in ['Z', 'X', 'Y']:
            for j in range(10):
                bpy.ops.transform.rotate(value=math.pi / 5, orient_axis=axis)
                path = f"/Image{i}{axis}_{36 * j}"
                depth_capture(path, non_metallic_directory_path)
                def_capture(path, non_metallic_directory_path)

        # Create a new material and apply metallic values from each range
        mat = bpy.data.materials.new(name=f"Material_{i}")
        mat.use_nodes = True
        model.data.materials.append(mat)
        nodes = mat.node_tree.nodes
        principled_bsdf = nodes.get("Principled BSDF")

        for metallic_range in metallic_ranges:
            # Set metallic property within the range
            for axis in ['Z', 'X', 'Y']:
                for j in range(10):
                    bpy.ops.transform.rotate(value=math.pi / 5, orient_axis=axis)
                    path = f"/Image{i}{axis}_{36 * j}_metallic_{metallic_range[0]}_{metallic_range[1]}"
                    if principled_bsdf:
                        metallic_value = random.uniform(*metallic_range)
                        principled_bsdf.inputs['Metallic'].default_value = metallic_value
                    depth_capture(path, save_directory_path)
                    def_capture(path, save_directory_path)

        i += 1
        bpy.ops.object.delete()

    # Clear memory and run garbage collection
    bpy.ops.wm.read_homefile(use_empty=True)
    gc.collect()

ref_capture(save_directory_path)
ref_capture(non_metallic_directory_path)