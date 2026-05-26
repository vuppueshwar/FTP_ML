import bpy
import os
import math
import mathutils
import importlib

# Clear everything
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False, confirm=False)

# Set scene units to centimeters
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 0.01  # 1 Blender unit = 1 cm
scene.unit_settings.length_unit = 'CENTIMETERS'

# Setup
STL_PATH = "/mnt/DATA/TIH/aE2EfppDL/IIT_TP/blendIT/cad_models/train/bullet.stl"
OUTPUT_DIR = "/mnt/DATA/TIH/aE2EfppDL/IIT_TP/blendIT/cad_models/train/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Import STL and set pivot to origin
try:
    bpy.ops.wm.stl_import(filepath=STL_PATH)
    model = bpy.context.selected_objects[0]
    # Set origin to geometry first
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    # Then move to origin
    model.location = (0, 0, 0)
    # Scale down
    model.scale = (0.1, 0.1, 0.1)
    bpy.ops.object.transform_apply(scale=True)
except Exception:
    bpy.ops.mesh.primitive_monkey_add(location=(0, 0, 0))
    model = bpy.context.active_object
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    model.location = (0, 0, 0)

# Add a WHITE background screen
bpy.ops.mesh.primitive_plane_add(size=200.0, location=(0, 0, -10))
background = bpy.context.active_object
background.name = "Background"

# Make background WHITE
bg_mat = bpy.data.materials.new("WhiteBackground")
bg_mat.use_nodes = True
bg_nodes = bg_mat.node_tree.nodes
bg_nodes.clear()
bg_output = bg_nodes.new(type='ShaderNodeOutputMaterial')
bg_bsdf = bg_nodes.new(type='ShaderNodeBsdfDiffuse')
bg_bsdf.inputs['Color'].default_value = (1, 1, 1, 1)  # Pure WHITE
bg_mat.node_tree.links.new(bg_bsdf.outputs['BSDF'], bg_output.inputs['Surface'])
background.data.materials.append(bg_mat)

# Both at same distance from XY plane
distance_from_plane = 50  # 50cm

# =========================
# Create SINUSOIDAL FRINGE PATTERN (image)
# =========================
W = 1024
H = 1024
fringe_name = "SinusoidalFringe"
if fringe_name in bpy.data.images:
    bpy.data.images.remove(bpy.data.images[fringe_name])
bpy.ops.image.new(name=fringe_name, width=W, height=H, color=(0, 0, 0, 1))
fringe_image = bpy.data.images[fringe_name]

pixels = [0.0] * (W * H * 4)
fringe_frequency = 20  # cycles across image
for y in range(H):
    for x in range(W):
        nx = x / float(W)
        intensity = 0.5 + 0.5 * math.sin(2 * math.pi * fringe_frequency * nx)
        i = (y * W + x) * 4
        pixels[i] = pixels[i + 1] = pixels[i + 2] = intensity
        pixels[i + 3] = 1.0
fringe_image.pixels = pixels
fringe_image.update()

# =========================
# Create projector via add-on and assign fringe image
# =========================
# create projector with add-on operator
bpy.ops.projector.create()

# use operator-created camera from context
proj_cam = bpy.context.object
if proj_cam is None or proj_cam.type != 'CAMERA':
    # try fallback lookup
    proj_cam = next((o for o in bpy.data.objects if o.type == 'CAMERA' and o.name.startswith("Projector")), None)
assert proj_cam and proj_cam.type == 'CAMERA', "Projector camera not found"

# find spotlight child
spot = next((c for c in proj_cam.children if c.type == 'LIGHT'), None)
assert spot is not None, "Projector spotlight child not found"

# position projector (same place as original plane)
proj_cam.location = (0, 0, distance_from_plane)
proj_cam.rotation_euler = (math.radians(180), 0, 0)  # point down
# ensure child aimed
spot.rotation_euler = proj_cam.rotation_euler

# try to call add-on initializer if available to ensure node wiring
try:
    import projector as projmod
    importlib.reload(projmod)
    if hasattr(projmod, "init_projector"):
        projmod.init_projector(proj_cam.proj_settings, bpy.context)
except Exception:
    pass  # not critical; property changes below will trigger updates

# assign fringe image into add-on Image Texture node
root_tree = spot.data.node_tree
# add-on expects a node named 'Image Texture' in the spotlight root tree
if 'Image Texture' in root_tree.nodes:
    img_node = root_tree.nodes['Image Texture']
else:
    # fallback: first TEX_IMAGE node
    img_node = next((n for n in root_tree.nodes if n.type == 'TEX_IMAGE'), None)
assert img_node is not None, "Image Texture node not found in projector spotlight"

img_node.image = fringe_image
if hasattr(img_node, 'interpolation'):
    img_node.interpolation = 'Closest'

# configure projector settings
ps = proj_cam.proj_settings
ps.use_custom_texture_res = True
ps.projected_texture = 'custom_texture'
ps.power = 10000.0
ps.throw_ratio = 0.8
# nudge updates
ps.h_shift = ps.h_shift
ps.v_shift = ps.v_shift

# =========================
# Remove other lights but keep projector spotlight
# =========================
for obj in list(bpy.context.scene.objects):
    if obj.type == 'LIGHT' and obj != spot:
        bpy.data.objects.remove(obj, do_unlink=True)

# Camera - same height as projector but with small inclination (15 degrees)
camera_distance = 50  # 50cm from origin
camera_height = distance_from_plane + camera_distance * math.sin(math.radians(15))
camera_depth = camera_distance * math.cos(math.radians(15))

bpy.ops.object.camera_add(location=(0, -camera_depth, camera_height))
camera = bpy.context.active_object
# Point camera at origin
direction = mathutils.Vector((0, 0, 0)) - mathutils.Vector(camera.location)
camera.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

scene.camera = camera

# Set render settings for better visibility
scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080

# Render test
scene.render.filepath = os.path.join(OUTPUT_DIR, "sinusoidal_fringes.png")
bpy.ops.render.render(write_still=True)

print(f"Test render saved to: {OUTPUT_DIR}")
print(f"Object pivot at: {model.location}")
print(f"Projector camera at: {proj_cam.location}")
print(f"Capture Camera at: {camera.location}")
print(f"Background screen: WHITE")
print(f"Pattern: Sinusoidal black & white fringes")
print(f"Fringe frequency: {fringe_frequency} cycles across pattern")
print("Projector: add-on projector with fringe image assigned")
