# Minimal single-STL, single-fringe(60 Hz), single-depth capture.
# Keeps GPU setup, origin-to-bottom, lift-to-plane, and compositor/light wiring intact.
# Saves two files to a hardcoded directory with the STL's base name.

import bpy
import os
import math
from mathutils import Vector

# ---------- PATHS ----------
single_stl_path = r"/mnt/DATA/TIH/Desktop/FPP/IIT_TP/blendIT/cad_models/train/Bishop_train_E.stl"
OUTPUT_DIR      = r"/mnt/DATA/TIH/Desktop/FPP/IIT_TP/blendIT/out"
GPU_INDEX_TO_USE = 0  # CUDA device index
FREQUENCY = 60.0

# ---------- UTILS ----------
def ensure_directory_exists(path):
    os.makedirs(path, exist_ok=True)

def get_object_name(filepath):
    return os.path.splitext(os.path.basename(filepath))[0]

def set_gpu_render_device(device_index):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    try:
        prefs.get_devices()
    except Exception as e:
        print(f"Error getting devices: {e}")
        return False
    gpus = [d for d in prefs.devices if d.type != 'CPU']
    if not gpus or device_index >= len(gpus):
        print("GPU not found or index out of range. Using CPU.")
        return False
    for d in prefs.devices:
        d.use = False
    gpus[device_index].use = True
    bpy.context.scene.cycles.device = 'GPU'
    print(f"Using GPU {device_index}: {gpus[device_index].name}")
    return True

def set_origin_to_bottom(obj):
    if obj.type != 'MESH':
        return
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    bbox = [Vector(c) for c in obj.bound_box]
    min_z = min(v.z for v in bbox)
    cx = sum(v.x for v in bbox) / 8.0
    cy = sum(v.y for v in bbox) / 8.0
    offset_vector = -Vector((cx, cy, min_z))
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.transform.translate(value=offset_vector, orient_type='LOCAL')
    bpy.ops.object.mode_set(mode='OBJECT')
    print(f"Origin set to base for '{obj.name}'.")

def lift_object_to_plane(obj, floor_z=0.0):
    bpy.context.view_layer.update()
    world_bbox = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    min_z_world = min(v.z for v in world_bbox)
    if min_z_world < floor_z:
        obj.location.z += (floor_z - min_z_world)

def link_to_composite(input_node_name, input_socket='Image'):
    nt = bpy.context.scene.node_tree
    # Remove existing links into Composite.001 Image
    comp = nt.nodes.get('Composite.001')
    if not comp:
        raise RuntimeError("Composite.001 node not found")
    # Clear incoming links to target socket
    sock = comp.inputs.get(input_socket)
    for l in list(sock.links):
        nt.links.remove(l)
    # Create link from given node's output to Composite.001 Image
    src_node = nt.nodes.get(input_node_name)
    if not src_node:
        raise RuntimeError(f"Node '{input_node_name}' not found in scene node tree")
    nt.links.new(src_node.outputs.get('Image'), sock)

# ---------- RENDER HELPERS ----------
def capture_depth(out_path_exr):
    # Link Z from Render Layers to Composite.001
    nt = bpy.context.scene.node_tree
    rl = nt.nodes.get('Render Layers')
    comp = nt.nodes.get('Composite.001')
    if not rl or not comp:
        raise RuntimeError("Required nodes: 'Render Layers' and 'Composite.001'")
    # Clear existing links into Composite.001 Image
    sock = comp.inputs.get('Image')
    for l in list(sock.links):
        nt.links.remove(l)
    # Link Depth -> Composite.001 Image
    nt.links.new(rl.outputs.get('Depth'), sock)
    bpy.context.scene.render.image_settings.file_format = 'OPEN_EXR'
    bpy.context.scene.render.filepath = out_path_exr
    bpy.ops.render.render(write_still=True)

def capture_fringe(out_path_png, frequency=60.0, phase_index=0):
    # Assumes light "Lamp" node tree with Value.001 (frequency) and Value.004 (phase)
    lamp = bpy.data.lights.get("Lamp")
    if not lamp or not lamp.node_tree:
        raise RuntimeError('Light "Lamp" with a node_tree is required')
    nodes = lamp.node_tree.nodes
    if "Value.001" not in nodes or "Value.004" not in nodes:
        raise RuntimeError('Lamp node tree must contain "Value.001" (freq) and "Value.004" (phase)')
    nodes["Value.001"].outputs[0].default_value = frequency
    nodes["Value.004"].outputs[0].default_value = phase_index  # 0 phase

    # Link Gamma -> Composite.001 Image (as in your original setup)
    nt = bpy.context.scene.node_tree
    if "Gamma" not in nt.nodes or "Composite.001" not in nt.nodes:
        raise RuntimeError('Scene node tree must contain "Gamma" and "Composite.001"')
    # Clear and link
    comp = nt.nodes["Composite.001"]
    sock = comp.inputs.get('Image')
    for l in list(sock.links):
        nt.links.remove(l)
    nt.links.new(nt.nodes["Gamma"].outputs['Image'], sock)

    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.context.scene.render.filepath = out_path_png
    bpy.ops.render.render(write_still=True)

# ---------- MAIN ----------
def main():
    ensure_directory_exists(OUTPUT_DIR)
    set_gpu_render_device(GPU_INDEX_TO_USE)

    # Clean scene (keep camera, lights, plane)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.data.objects:
        if obj.type not in ['CAMERA', 'LIGHT'] and obj.name != 'Plane':
            obj.select_set(True)
    if bpy.context.selected_objects:
        bpy.ops.object.delete()

    if not os.path.exists(single_stl_path):
        print(f"STL not found: {single_stl_path}")
        return

    bpy.ops.import_mesh.stl(filepath=single_stl_path, global_scale=0.001)
    model = bpy.context.active_object
    if model is None:
        print("Failed to import STL.")
        return

    # Keep current loaded rotation. Do not reset.
    # Apply scale only for correctness.
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Set origin to base and place at world origin, then lift above plane.
    set_origin_to_bottom(model)
    model.location = (0, 0, 0)
    lift_object_to_plane(model)

    name = get_object_name(single_stl_path)
    depth_path  = os.path.join(OUTPUT_DIR, f"{name}_depth.exr")
    fringe_path = os.path.join(OUTPUT_DIR, f"{name}_fringe.png")

    # Depth (EXR) and one fringe (PNG) at 60 Hz, phase 0
    capture_depth(depth_path)
    capture_fringe(fringe_path, frequency=FREQUENCY, phase_index=0)

    # Optional cleanup
    bpy.ops.object.select_all(action='DESELECT')
    model.select_set(True)
    bpy.ops.object.delete()
    print("Done.")

if __name__ == "__main__":
    main()
 