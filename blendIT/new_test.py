import bpy
import os
import math
import mathutils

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
except:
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

# Create PROJECTOR PLANE with fringe pattern (instead of spotlight)
bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0, 0, distance_from_plane))
projector = bpy.context.active_object
projector.name = "Projector"

# Point projector downward
projector.rotation_euler = (math.radians(180), 0, 0)  # Point down

# Create SINUSOIDAL FRINGE PATTERN
bpy.ops.image.new(name="SinusoidalFringe", width=1024, height=1024, color=(0,0,0,1))
fringe_image = bpy.data.images["SinusoidalFringe"]

# Generate sinusoidal black and white fringes
pixels = []
fringe_frequency = 20  # Number of fringe cycles across the image

for y in range(1024):
    for x in range(1024):
        # Calculate sinusoidal intensity: 0.5 + 0.5*sin(2πfx) gives range 0-1
        normalized_x = x / 1024.0
        intensity = 0.5 + 0.5 * math.sin(2 * math.pi * fringe_frequency * normalized_x)
        
        # Convert to RGB (grayscale - black and white)
        pixels.extend([intensity, intensity, intensity, 1.0])

fringe_image.pixels = pixels
fringe_image.update()

# Create EMISSIVE material for projector plane
projector_mat = bpy.data.materials.new("ProjectorMaterial")
projector_mat.use_nodes = True
nodes = projector_mat.node_tree.nodes
links = projector_mat.node_tree.links
nodes.clear()

# Create nodes for emissive material with fringe pattern
tex_image = nodes.new(type='ShaderNodeTexImage')
tex_image.image = fringe_image
emission = nodes.new(type='ShaderNodeEmission')
emission.inputs['Strength'].default_value = 50.0  # High emission strength
output = nodes.new(type='ShaderNodeOutputMaterial')

links.new(tex_image.outputs['Color'], emission.inputs['Color'])
links.new(emission.outputs['Emission'], output.inputs['Surface'])

projector.data.materials.append(projector_mat)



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

# Remove default lights (we only want the projector plane to emit light)
bpy.ops.object.select_all(action='DESELECT')
for obj in bpy.context.scene.objects:
    if obj.type == 'LIGHT':
        obj.select_set(True)
bpy.ops.object.delete()

# Render test
scene.render.filepath = os.path.join(OUTPUT_DIR, "sinusoidal_fringes.png")
bpy.ops.render.render(write_still=True)

print(f"Test render saved to: {OUTPUT_DIR}")
print(f"Object pivot at: {model.location}")
print(f"Projector plane at: {projector.location}")
print(f"Camera at: {camera.location}")
print(f"Background screen: WHITE")
print(f"Pattern: Sinusoidal black & white fringes")
print(f"Fringe frequency: {fringe_frequency} cycles across pattern")
print(f"Projector: Emissive plane with fringe texture")