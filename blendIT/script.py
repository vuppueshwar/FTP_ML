import bpy
import random
import os
import math
from mathutils import Vector

# ---------------------------------------------------------------------------------------------
#                                    Paths and Settings
# ---------------------------------------------------------------------------------------------

# --- IMPORTANT: UPDATE THESE PATHS ---
# 1. Set the full path to the single STL file you want to process.
single_stl_path = r"/mnt/DATA/TIH/Desktop/FPP/IIT_TP/blendIT/cad_models/test/amogus.stl"

# 2. Set the base directory where the output folders will be created.
base_dir = r"/mnt/DATA/TIH/Desktop/FPP/IIT_TP/blendIT/out"
# ---

# --- GPU SETTINGS ---
# Set this to the index of the GPU you want to use (e.g., 0 for the first GPU).
GPU_INDEX_TO_USE = 0
# ---

# --- RENDERING PARAMETERS ---
frequencies = [60]
metallic_ranges = [(0.0, 0.5), (0.5, 1.0)]

# ---------------------------------------------------------------------------------------------
#                                     Helper Functions
# ---------------------------------------------------------------------------------------------

def get_object_name(filepath):
    """Extracts the object name from the file path, without the extension."""
    return os.path.splitext(os.path.basename(filepath))[0]

def ensure_directory_exists(path):
    """Creates a directory if it doesn't already exist."""
    os.makedirs(path, exist_ok=True)

def set_origin_to_bottom(obj):
    """
    Moves the origin of a given object to the bottom-center of its bounding box.
    This modifies the mesh data and the object's location.
    """
    if obj.type != 'MESH':
        return

    # Ensure the object's transformations are applied to its geometry
    # (Important for correct bounding box calculations in local space)
    bpy.ops.object.mode_set(mode='OBJECT') # Ensure in object mode
    bpy.context.view_layer.update()

    # Get the bounding box corners in local space
    bbox_corners_local = [Vector(corner) for corner in obj.bound_box]
    
    # Find the lowest Z value among the local bounding box corners
    min_z_local = min(corner.z for corner in bbox_corners_local)
    
    # Calculate the center of the bounding box on the X and Y axes in local space
    center_x_local = sum(corner.x for corner in bbox_corners_local) / 8
    center_y_local = sum(corner.y for corner in bbox_corners_local) / 8
    
    # This is our target point for the new origin in the object's local space
    target_origin_local = Vector((center_x_local, center_y_local, min_z_local))

    # Calculate the vector from the object's current origin (0,0,0 in local) to the target origin
    offset_vector = -target_origin_local # We want to shift the mesh so target_origin_local becomes (0,0,0)

    # Move the mesh data in the opposite direction of the target local origin
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.transform.translate(value=offset_vector, constraint_axis=(False, False, False), orient_type='LOCAL')
    bpy.ops.object.mode_set(mode='OBJECT')
    
    # The origin (orange dot) is now at (0,0,0) of the *modified* mesh,
    # which corresponds to the original bottom-center.
    
    print(f"✅ Origin for '{obj.name}' has been automatically set to its base.")


def lift_object_to_plane(obj, floor_z=0.0):
    """
    Ensures the absolute lowest point of the object (in world coordinates) is at or above floor_z.
    """
    # Force Blender to update with the latest object transformations
    bpy.context.view_layer.update()
    
    # Get the 8 corners of the bounding box in their final world positions
    world_bbox_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    
    # Find the minimum Z value (the lowest point of the object)
    min_z_world = min(corner.z for corner in world_bbox_corners)
    
    # If the lowest point is below the plane (Z=0), move the entire object up
    current_location = obj.location.copy()
    if min_z_world < floor_z:
        obj.location.z += (floor_z - min_z_world)
    
    # Only print if the object was actually moved
    if obj.location.z != current_location.z:
        print(f"  Adjusted Z-position of '{obj.name}' to ensure it stays above the plane.")


# ---------------------------------------------------------------------------------------------
#                                     Main Processing Logic
# ---------------------------------------------------------------------------------------------

def process_single_stl(stl_path):
    """
    Imports, prepares, and renders a single STL file with its origin set to its base.
    """
    # --- Self-contained helper functions for rendering ---
    def set_gpu_render_device(device_index):
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        try:
            prefs.get_devices()
        except Exception as e:
            print(f"Error getting devices: {e}")
            return False
        available_gpus = [d for d in prefs.devices if d.type != 'CPU']
        if not available_gpus or device_index >= len(available_gpus):
            print("⚠️ WARNING: GPU not found or index out of range. Falling back to CPU.")
            return False
        for device in prefs.devices:
            device.use = False
        target_gpu = available_gpus[device_index]
        target_gpu.use = True
        bpy.context.scene.cycles.device = 'GPU'
        print(f"✅ Renderer assigned to GPU {device_index}: {target_gpu.name}")
        return True

    def get_object_dimensions(obj):
        bpy.context.view_layer.update() # Ensure latest transformations are applied for bbox
        bbox_corners = [obj.matrix_world @ v.co for v in obj.data.vertices]
        min_x, max_x = min(c.x for c in bbox_corners), max(c.x for c in bbox_corners)
        min_y, max_y = min(c.y for c in bbox_corners), max(c.y for c in bbox_corners)
        min_z, max_z = min(c.z for c in bbox_corners), max(c.z for c in bbox_corners)
        return (max_x - min_x), (max_y - min_y), (max_z - min_z)

    def capture_depth_map(object_name, angle_name, save_dir):
        print(f"  Capturing depth map for angle: {angle_name}...")
        bpy.context.scene.node_tree.links.new(
            bpy.context.scene.node_tree.nodes['Render Layers'].outputs['Depth'],
            bpy.context.scene.node_tree.nodes['Composite.001'].inputs['Image']
        )
        bpy.context.scene.render.image_settings.file_format = 'OPEN_EXR'
        filename = f"{object_name}_{angle_name}_depth.exr"
        bpy.context.scene.render.filepath = os.path.join(save_dir, filename)
        bpy.ops.render.render(write_still=True)

    def capture_deformed_patterns(object_name, angle_name, metallic_value, frequency, save_dir):
        print(f"  Capturing deformed patterns for angle: {angle_name}, metallic: {metallic_value:.2f}...")
        bpy.context.scene.node_tree.links.new(
            bpy.context.scene.node_tree.nodes['Gamma'].outputs['Image'],
            bpy.context.scene.node_tree.nodes['Composite.001'].inputs['Image']
        )
        bpy.context.scene.render.image_settings.file_format = 'PNG'
        bpy.data.lights["Lamp"].node_tree.nodes["Value.001"].outputs[0].default_value = frequency
        for x in range(4):
            bpy.data.lights["Lamp"].node_tree.nodes["Value.004"].outputs[0].default_value = x
            filename = f"{object_name}_{angle_name}_m{metallic_value:.2f}_f{frequency:.1f}_p{90*x}_deformed.png"
            bpy.context.scene.render.filepath = os.path.join(save_dir, filename)
            bpy.ops.render.render(write_still=True)

    # --- Main execution starts here ---
    print(f"--- Processing {os.path.basename(stl_path)} ---")
    set_gpu_render_device(GPU_INDEX_TO_USE)
    
    # --- Import and Prepare Object ---
    # Clear existing objects if any (except camera, light, plane) to ensure a clean scene
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.data.objects:
        if obj.type not in ['CAMERA', 'LIGHT'] and obj.name != 'Plane':
            obj.select_set(True)
    if bpy.context.selected_objects:
        bpy.ops.object.delete()

    bpy.ops.import_mesh.stl(filepath=stl_path, global_scale=0.001)
    model = bpy.context.active_object
    
    if model is None:
        print(f"❌ ERROR: Failed to import STL file: {stl_path}")
        return

    # --- Step 1: Reset model rotation, apply scale, then set origin to base ---
    model.rotation_euler = (0, 0, 0) # Reset rotation so base is correctly calculated
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True) # Apply transformations
    
    set_origin_to_bottom(model) # Now set origin to the bottom of the (reset) model
    model.location = (0, 0, 0) # Place the object's new origin at the world center
    
    # --- Step 2: Initial lift to ensure it's on the plane right after setup ---
    lift_object_to_plane(model)
    
    w, h, d = get_object_dimensions(model)
    print(f"Object dimensions (m): Width={w:.3f}, Height={h:.3f}, Depth={d:.3f}")

    if h > 0.22 or w > 0.22 or d > 0.22:
        print(f"⚠️ SKIPPING {model.name}: Dimensions exceed 0.22m threshold.")
    else:
        mat = bpy.data.materials.new(name="Material_single")
        mat.use_nodes = True
        model.data.materials.append(mat)
        principled_bsdf = mat.node_tree.nodes.get("Principled BSDF")
        
        object_name = get_object_name(stl_path)
        object_base_dir = os.path.join(base_dir, object_name)
        ensure_directory_exists(object_base_dir)

        # --- Rendering Loop ---
        for axis in ['Z', 'X', 'Y']:
            for j in range(30):
                # 1. Rotate the object
                bpy.ops.transform.rotate(value=math.radians(12), orient_axis=axis)
                
                # 2. **CRITICAL**: After rotation, lift the object to ensure it stays above the plane
                lift_object_to_plane(model)
                
                # 3. Proceed with rendering
                angle = 12 * (j + 1)
                angle_name = f"{axis}_{angle}"
                angle_dir = os.path.join(object_base_dir, angle_name)
                ensure_directory_exists(angle_dir)
                
                capture_depth_map(object_name, angle_name, angle_dir)
                
                if principled_bsdf: principled_bsdf.inputs['Metallic'].default_value = 0.0
                for freq in frequencies:
                    capture_deformed_patterns(object_name, angle_name, 0.0, freq, angle_dir)

                for metallic_range in metallic_ranges:
                    metallic_val = random.uniform(*metallic_range)
                    if principled_bsdf: principled_bsdf.inputs['Metallic'].default_value = metallic_val
                    for freq in frequencies:
                        capture_deformed_patterns(object_name, angle_name, metallic_val, freq, angle_dir)
    
    # --- Cleanup ---
    bpy.ops.object.select_all(action='DESELECT')
    model.select_set(True)
    bpy.ops.object.delete()
    print(f"--- Completed: {model.name} ---")


# ---------------------------------------------------------------------------------------------
#                                      Run the Script
# ---------------------------------------------------------------------------------------------
if __name__ == "__main__":
    if os.path.exists(single_stl_path):
        process_single_stl(single_stl_path)
    else:
        print(f"❌ ERROR: STL file not found. Please check the path:\n{single_stl_path}")
