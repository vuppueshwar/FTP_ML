import bpy
import os
import math
import mathutils

# -----------------------
# Configuration (edit here)
# -----------------------
STL_PATH = "/mnt/DATA/TIH/aE2EfppDL/IIT_TP/blendIT/cad_models/train/Lord_Ganesh_Statue.stl"
OUTPUT_DIR = "/mnt/DATA/TIH/aE2EfppDL/IIT_TP/blendIT/cad_models/train/"

# scene / units
DISTANCE_FROM_PLANE = 50.0   # cm (background position -10 in original script is world Z for plane)
PROJ_POS = (0.0, 0.0, 50.0)   # projector camera location (x,y,z) in cm
PROJ_ROT = (math.radians(180), 0.0, 0.0)  # projector rotation (radians)

# fringe image
W = 1024
H = 1024
FRINGE_FREQUENCY = 36        # cycles across image
FRINGE_BRIGHTNESS_SCALE = 1  # multiplier applied to base intensity then clamped [0,1]

# projector settings
PROJ_POWER = 300.0
PROJ_THROW_RATIO = 0.8

# capture camera
CAMERA_DISTANCE = 50.0  # cm
CAMERA_ANGLE_DEG = 15.0

# render
SAMPLES = 64
RES_X = 1920
RES_Y = 1080

# safety
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------
# Clean scene
# -----------------------
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False, confirm=False)

scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 0.01  # 1 Blender unit = 1 cm
scene.unit_settings.length_unit = 'CENTIMETERS'

# -----------------------
# Import model
# -----------------------
try:
    bpy.ops.wm.stl_import(filepath=STL_PATH)
    model = bpy.context.selected_objects[0]
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    model.location = (0.0, 0.0, 0.0)
    model.scale = (0.1, 0.1, 0.1)
    # model.scale = (100,100,100)
    bpy.ops.object.transform_apply(scale=True)
except Exception:
    bpy.ops.mesh.primitive_monkey_add(location=(0.0, 0.0, 0.0))
    model = bpy.context.active_object
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    model.location = (0.0, 0.0, 0.0)

# -----------------------
# Background plane (white)
# -----------------------
bpy.ops.mesh.primitive_plane_add(size=200.0, location=(0.0, 0.0, -0.1))
background = bpy.context.active_object
background.name = "Background"

bg_mat = bpy.data.materials.new("WhiteBackground")
bg_mat.use_nodes = True
nodes = bg_mat.node_tree.nodes
links = bg_mat.node_tree.links
nodes.clear()
out = nodes.new(type='ShaderNodeOutputMaterial')
diff = nodes.new(type='ShaderNodeBsdfDiffuse')
diff.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
links.new(diff.outputs['BSDF'], out.inputs['Surface'])
background.data.materials.append(bg_mat)

# -----------------------
# Create fringe image
# -----------------------
fringe_name = "SinusoidalFringe"
if fringe_name in bpy.data.images:
    bpy.data.images.remove(bpy.data.images[fringe_name])
bpy.ops.image.new(name=fringe_name, width=W, height=H, color=(0.0, 0.0, 0.0, 1.0))
fringe_image = bpy.data.images[fringe_name]

pixels = [0.0] * (W * H * 4)
for y in range(H):
    for x in range(W):
        nx = x / float(W)
        base = 0.5 + 0.5 * math.sin(2.0 * math.pi * FRINGE_FREQUENCY * nx)
        val = base * FRINGE_BRIGHTNESS_SCALE
        if val > 1.0:
            val = 1.0
        if val < 0.0:
            val = 0.0
        i = (y * W + x) * 4
        pixels[i] = pixels[i + 1] = pixels[i + 2] = val
        pixels[i + 3] = 1.0
fringe_image.pixels = pixels
fringe_image.update()

# -----------------------
# Create add-on projector and assign fringe
# -----------------------
bpy.ops.projector.create()

# use the operator-created camera from context if available, fallback to lookup
proj_cam = bpy.context.object if (bpy.context.object and bpy.context.object.type == 'CAMERA' and bpy.context.object.name.startswith("Projector")) else \
           next((o for o in bpy.data.objects if o.type == 'CAMERA' and o.name.startswith("Projector")), None)
assert proj_cam and proj_cam.type == 'CAMERA', "Projector camera not found"

spot = next((c for c in proj_cam.children if c.type == 'LIGHT'), None)
assert spot is not None, "Projector spotlight child not found"

proj_cam.location = PROJ_POS
proj_cam.rotation_euler = PROJ_ROT
spot.rotation_euler = proj_cam.rotation_euler

root_tree = spot.data.node_tree
img_node = root_tree.nodes.get('Image Texture') or next((n for n in root_tree.nodes if n.type == 'TEX_IMAGE'), None)
assert img_node is not None, "Image Texture node not found in projector spotlight"

img_node.image = fringe_image
if hasattr(img_node, 'interpolation'):
    img_node.interpolation = 'Closest'

ps = proj_cam.proj_settings
ps.use_custom_texture_res = True
ps.projected_texture = 'custom_texture'
ps.power = PROJ_POWER
ps.throw_ratio = PROJ_THROW_RATIO
ps.h_shift = ps.h_shift
ps.v_shift = ps.v_shift

# ensure Emission -> Light Output link exists and emission strength is adequate
rt = spot.data.node_tree
em_node = rt.nodes.get('Emission') or next((n for n in rt.nodes if n.type == 'EMISSION'), None)
out_node = rt.nodes.get('Light Output') or next((n for n in rt.nodes if n.type in ('OUTPUT_LIGHT','OUTPUT')), None)
if em_node and out_node:
    if not any((l.from_node == em_node and l.to_node == out_node) for l in rt.links):
        try:
            rt.links.new(em_node.outputs[0], out_node.inputs[0])
        except Exception:
            pass
    try:
        if 'Strength' in em_node.inputs:
            em_node.inputs['Strength'].default_value = max(em_node.inputs['Strength'].default_value, ps.get('power', 1000.0))
    except Exception:
        pass

# -----------------------
# Keep projector spotlight and remove other lights if any (optional)
# -----------------------
for obj in list(bpy.context.scene.objects):
    if obj.type == 'LIGHT' and obj != spot:
        bpy.data.objects.remove(obj, do_unlink=True)

# -----------------------
# Capture camera
# -----------------------
camera_distance = CAMERA_DISTANCE
camera_angle = CAMERA_ANGLE_DEG
camera_height = DISTANCE_FROM_PLANE + camera_distance * math.sin(math.radians(camera_angle))
camera_depth = camera_distance * math.cos(math.radians(camera_angle))

bpy.ops.object.camera_add(location=(0.0, -camera_depth, camera_height))
camera = bpy.context.active_object
direction = mathutils.Vector((0.0, 0.0, 0.0)) - mathutils.Vector(camera.location)
camera.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
scene.camera = camera

# -----------------------
# Render settings and render
# -----------------------
scene.render.engine = 'CYCLES'
scene.cycles.samples = SAMPLES
scene.render.resolution_x = RES_X
scene.render.resolution_y = RES_Y
scene.render.filepath = os.path.join(OUTPUT_DIR, "sinusoidal_fringes.png")
bpy.ops.render.render(write_still=True)

print("Test render saved to:", scene.render.filepath)
