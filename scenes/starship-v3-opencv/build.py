import bpy
import bmesh
import math
import random

from mathutils import Vector, Matrix, noise
from bpy_extras.object_utils import world_to_camera_view
from math import (
    sin, cos, tan, asin, atan, atan2, acos, sqrt, pi,
    radians, degrees, exp, floor
)

# ============================================================================
# ROUND 3 | BLENDER 5.2 SAFE RGBA MIX SOCKET ADAPTER
# ============================================================================

class _R3SocketMap:
    __slots__ = ("_sockets", "_indices", "_names")

    def __init__(self, sockets, indices, names):
        self._sockets = sockets
        self._indices = indices
        self._names = names

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self._names:
                return self._sockets[self._names[key]]
            return self._sockets[key]
        return self._sockets[self._indices[key]]

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError, TypeError):
            return default

    def __iter__(self):
        return iter([self._sockets[i] for i in self._indices])

    def __len__(self):
        return len(self._indices)


class _R3RGBAMix:
    __slots__ = ("_actual_node", "inputs", "outputs")

    def __init__(self, actual_node):
        assert actual_node.bl_idname == "ShaderNodeMix"
        actual_node.data_type = "RGBA"
        actual_node.clamp_factor = True

        object.__setattr__(self, "_actual_node", actual_node)

        object.__setattr__(
            self,
            "inputs",
            _R3SocketMap(
                actual_node.inputs,
                (0, 6, 7),
                {
                    "Fac": 0,
                    "Factor": 0,
                    "Color1": 6,
                    "Color2": 7,
                    "A": 6,
                    "B": 7,
                },
            ),
        )

        object.__setattr__(
            self,
            "outputs",
            _R3SocketMap(
                actual_node.outputs,
                (2,),
                {"Color": 2, "Result": 2},
            ),
        )

    def __getattr__(self, name):
        if name == "use_clamp":
            return self._actual_node.clamp_result
        return getattr(self._actual_node, name)

    def __setattr__(self, name, value):
        if name in self.__slots__:
            object.__setattr__(self, name, value)
        elif name == "use_clamp":
            self._actual_node.clamp_result = value
        else:
            setattr(self._actual_node, name, value)


bpy.ops.wm.read_factory_settings(use_empty=True)

# ============================================================================
# STARSHIP V3 / SUPER HEAVY 23
# Parametric three-dimensional launch reconstruction
# Blender 5.2 / Cycles
# ============================================================================

SEED = 230316
rng = random.Random(SEED)

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.render.resolution_x = 1536
scene.render.resolution_y = 1024
scene.render.resolution_percentage = 100
scene.render.pixel_aspect_x = 1.0
scene.render.pixel_aspect_y = 1.0
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.image_settings.color_depth = '16'
scene.render.film_transparent = False

scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 1.0

scene.cycles.device = 'GPU'
scene.cycles.samples = 48
scene.cycles.preview_samples = 16
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.045
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 3
scene.cycles.transmission_bounces = 2
scene.cycles.transparent_max_bounces = 8
scene.cycles.volume_bounces = 1
scene.cycles.sample_clamp_indirect = 8.0

if hasattr(scene.cycles, 'volume_step_rate'):
    scene.cycles.volume_step_rate = 1.75
if hasattr(scene.cycles, 'volume_step_rate_render'):
    scene.cycles.volume_step_rate_render = 1.75
if hasattr(scene.cycles, 'volume_max_steps'):
    scene.cycles.volume_max_steps = 128
if hasattr(scene.cycles, 'use_light_tree'):
    scene.cycles.use_light_tree = True

if hasattr(scene.cycles, 'adaptive_min_samples'):
    scene.cycles.adaptive_min_samples = 6

if hasattr(scene.cycles, 'use_preview_denoising'):
    scene.cycles.use_preview_denoising = True

if hasattr(scene.cycles, 'sampling_pattern'):
    try:
        scene.cycles.sampling_pattern = 'TABULATED_SOBOL'
    except (TypeError, ValueError):
        pass

scene.cycles.seed = 2302

scene.view_settings.view_transform = 'AgX'

for look in ('AgX - Medium High Contrast', 'AgX - High Contrast'):
    try:
        scene.view_settings.look = look
        break
    except Exception:
        pass

scene.view_settings.exposure = -0.25
scene.view_settings.gamma = 1.0

try:
    prefs = bpy.context.preferences.addons['cycles'].preferences

    for backend in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI'):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devices = [d for d in prefs.devices if d.type == backend]

            if devices:
                for device in prefs.devices:
                    device.use = device.type == backend
                break
        except Exception:
            continue
except Exception:
    pass


# ============================================================================
# COLLECTIONS
# ============================================================================

def collection(name):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


C_ROCKET = collection('01  STARSHIP V3')
C_BOOSTER = collection('02  SUPER HEAVY B23')
C_ENGINES = collection('03  RAPTOR 3  —  33 ENGINES')
C_FINS = collection('04  GRID FINS AND CONTROL SURFACES')
C_TOWER = collection('05  MECHAZILLA STRUCTURE')
C_MECH = collection('06  CARRIAGE AND CHOPSTICKS')
C_DETAIL = collection('07  INDUSTRIAL SERVICES')
C_CLOUD = collection('08  VOLUMETRIC CLOUD BANK')
C_CRYO = collection('09  CRYOGENIC CONDENSATION')
C_FIRE = collection('10  EXHAUST VOLUMES')
C_LIGHT = collection('11  PHYSICAL LIGHTING')
C_CAM = collection('12  CAMERA')


# ============================================================================
# COORDINATE SYSTEM AND ANALYTICAL CAMERA CALIBRATION
#
# H is horizontal across the launch site.
# F points away from the camera along the ground.
# Z is the true vertical launch axis.
# ============================================================================

X = Vector((1, 0, 0))
Y = Vector((0, 1, 0))
Z = Vector((0, 0, 1))

AZIMUTH = radians(12.0)

H = Vector((cos(AZIMUTH), -sin(AZIMUTH), 0.0))
F = Vector((sin(AZIMUTH), cos(AZIMUTH), 0.0))

TAU = 2.0 * pi

def P(h, f, z):
    return H * h + F * f + Z * z


def radial(a):
    return H * cos(a) + F * sin(a)


def tangent(a):
    return -H * sin(a) + F * cos(a)


def polar(r, a, z):
    return radial(a) * r + Z * z


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


WIDTH = 1536
HEIGHT = 1024

NOSE_Z = 160.4
EXIT_Z = 36.0
STACK_HEIGHT = NOSE_Z - EXIT_Z

NOSE_PIXEL = Vector((801.0, 16.0))
EXIT_PIXEL = Vector((865.0, 916.0))

PIXEL_SPAN = (EXIT_PIXEL - NOSE_PIXEL).length

ROLL = atan2(
    EXIT_PIXEL.x - NOSE_PIXEL.x,
    EXIT_PIXEL.y - NOSE_PIXEL.y
)

ELEVATION = radians(41.3)

# Projected widths at the lower and upper endpoints determine the
# perspective convergence independently of camera framing.

BASE_DIAMETER_PX = 140.0
TIP_EQUIVALENT_DIAMETER_PX = 68.9

DEPTH_RATIO = BASE_DIAMETER_PX / TIP_EQUIVALENT_DIAMETER_PX

BASE_DEPTH = (
    STACK_HEIGHT * sin(ELEVATION) / (DEPTH_RATIO - 1.0)
)

DISTANCE = (
    PIXEL_SPAN * 9.0 * BASE_DEPTH /
    (STACK_HEIGHT * TIP_EQUIVALENT_DIAMETER_PX)
)

CAMERA_Z = EXIT_Z - (
    BASE_DEPTH - DISTANCE * cos(ELEVATION)
) / sin(ELEVATION)

FOCAL_PIXELS = BASE_DIAMETER_PX * BASE_DEPTH / 9.0

cam_data = bpy.data.cameras.new('TARGET_CAM_Optics')
cam = bpy.data.objects.new('TARGET_CAM', cam_data)
C_CAM.objects.link(cam)

scene.camera = cam

cam_data.type = 'PERSP'
cam_data.sensor_fit = 'HORIZONTAL'
cam_data.sensor_width = 36.0
cam_data.lens = FOCAL_PIXELS * 36.0 / WIDTH
cam_data.clip_start = 0.05
cam_data.clip_end = 3000.0
cam_data.dof.use_dof = False

cam.location = -F * DISTANCE + Z * CAMERA_Z

VIEW_FORWARD = F * cos(ELEVATION) + Z * sin(ELEVATION)
VIEW_UP = Z * cos(ELEVATION) - F * sin(ELEVATION)

CAM_RIGHT = H * cos(ROLL) - VIEW_UP * sin(ROLL)
CAM_UP = H * sin(ROLL) + VIEW_UP * cos(ROLL)

cam.rotation_mode = 'QUATERNION'
cam.rotation_quaternion = Matrix(
    (CAM_RIGHT, CAM_UP, -VIEW_FORWARD)
).transposed().to_quaternion()

bpy.context.view_layer.update()


def project(point):
    uv = world_to_camera_view(scene, cam, Vector(point))
    return Vector((uv.x * WIDTH, (1.0 - uv.y) * HEIGHT))


# Solve physical lens shifts from the projection itself.

for iteration in range(3):
    bpy.context.view_layer.update()
    current = project(Z * EXIT_Z)
    error = EXIT_PIXEL - current

    cam_data.shift_x -= error.x / WIDTH
    cam_data.shift_y += error.y / WIDTH

bpy.context.view_layer.update()


def pixel_ray(u, v):
    corners = cam_data.view_frame(scene=scene)

    right = max(q.x for q in corners)
    left = min(q.x for q in corners)
    top = max(q.y for q in corners)
    bottom = min(q.y for q in corners)
    depth = sum(q.z for q in corners) / len(corners)

    q = Vector((
        left + (right - left) * u / WIDTH,
        top + (bottom - top) * v / HEIGHT,
        depth
    ))

    return (cam.matrix_world.to_quaternion() @ q).normalized()


def at_forward(u, v, f):
    d = pixel_ray(u, v)
    return cam.location + d * (
        (f - cam.location.dot(F)) / d.dot(F)
    )


def at_height(u, v, z):
    d = pixel_ray(u, v)
    return cam.location + d * (
        (z - cam.location.z) / d.z
    )


def pixel_scale(point):
    return (Vector(point) - cam.location).dot(VIEW_FORWARD) / FOCAL_PIXELS


def report_landmark(label, point):
    uv = project(point)
    print(
        '%-30s  (%8.2f, %8.2f)' %
        (label, uv.x, uv.y)
    )


print('\n========== TARGET CAMERA CALIBRATION ==========')
print('Camera location:', tuple(round(v, 4) for v in cam.location))
print('Lens:', round(cam_data.lens, 4))
print('Elevation:', degrees(ELEVATION))
print('Roll:', degrees(ROLL))

report_landmark('Nose tip', Z * NOSE_Z)
report_landmark('Raptor center', Z * EXIT_Z)

barrel_sample = at_forward(814.0, 200.0, 0.0)
report_landmark('Upper barrel left', P(-4.5, 0, barrel_sample.z))
report_landmark('Upper barrel right', P(4.5, 0, barrel_sample.z))


# ============================================================================
# MATERIAL AND PROCEDURAL SHADER UTILITIES
# ============================================================================

def new_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree.nodes, m.node_tree.links


def node(nodes, kind, x=0, y=0, label=''):
    n = nodes.new(kind)
    n.location = (x, y)
    if label:
        n.label = label
    return n


def set_input(n, name, value):
    if name in n.inputs:
        n.inputs[name].default_value = value


def connect(links, source, destination):
    if isinstance(source, (int, float)):
        destination.default_value = source
    elif isinstance(source, (tuple, list, Vector)):
        destination.default_value = source
    else:
        links.new(source, destination)


def math_node(nodes, links, operation, a, b=None, x=0, y=0):
    n = node(nodes, 'ShaderNodeMath', x, y)
    n.operation = operation
    connect(links, a, n.inputs[0])
    if b is not None:
        connect(links, b, n.inputs[1])
    return n.outputs[0]


def vec_node(nodes, links, operation, a, b=None, x=0, y=0):
    n = node(nodes, 'ShaderNodeVectorMath', x, y)
    n.operation = operation
    connect(links, a, n.inputs[0])

    if b is not None:
        if operation == 'SCALE':
            connect(links, b, n.inputs['Scale'])
        else:
            connect(links, b, n.inputs[1])

    if operation in ('LENGTH', 'DISTANCE', 'DOT_PRODUCT'):
        return n.outputs['Value']

    return n.outputs['Vector']


def ramp_node(nodes, links, fac, stops, x=0, y=0):
    n = node(nodes, 'ShaderNodeValToRGB', x, y)
    r = n.color_ramp
    r.interpolation = 'EASE'

    while len(r.elements) > 2:
        r.elements.remove(r.elements[-1])

    r.elements[0].position = stops[0][0]
    r.elements[0].color = stops[0][1]
    r.elements[1].position = stops[-1][0]
    r.elements[1].color = stops[-1][1]

    for pos, color in stops[1:-1]:
        el = r.elements.new(pos)
        el.color = color

    connect(links, fac, n.inputs['Fac'])
    return n.outputs['Color']


def noise_node(
        nodes, links, vector, scale, detail=4.0,
        roughness=0.58, distortion=0.0, x=0, y=0):

    n = node(nodes, 'ShaderNodeTexNoise', x, y)
    n.noise_dimensions = '3D'
    set_input(n, 'Scale', scale)
    set_input(n, 'Detail', detail)
    set_input(n, 'Roughness', roughness)
    set_input(n, 'Distortion', distortion)
    connect(links, vector, n.inputs['Vector'])
    return n


def surface_material(
        name, color, metal=0.0, rough=0.5,
        emission=None, strength=0.0, coat=0.0):

    m, nodes, links = new_material(name)

    out = node(nodes, 'ShaderNodeOutputMaterial', 400, 0)
    bs = node(nodes, 'ShaderNodeBsdfPrincipled', 20, 0)

    set_input(bs, 'Base Color', (*color, 1.0))
    set_input(bs, 'Metallic', metal)
    set_input(bs, 'Roughness', rough)
    set_input(bs, 'IOR', 1.48)
    set_input(bs, 'Coat Weight', coat)

    if emission is not None:
        set_input(bs, 'Emission Color', (*emission, 1.0))
        set_input(bs, 'Emission Strength', strength)

    links.new(bs.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (*color, 1.0)

    return m


def industrial_material(
        name, low, high, metallic, roughness,
        scale=2.0, bump_distance=0.003):

    m, nodes, links = new_material(name)

    out = node(nodes, 'ShaderNodeOutputMaterial', 780, 0)
    bs = node(nodes, 'ShaderNodeBsdfPrincipled', 510, 0)
    geom = node(nodes, 'ShaderNodeNewGeometry', -850, 0)

    broad = noise_node(
        nodes, links, geom.outputs['Position'],
        scale, 4.0, 0.62, 0.15, -630, 150
    )

    fine = noise_node(
        nodes, links, geom.outputs['Position'],
        76.0, 3.5, 0.63, 0.1, -630, -160
    )

    color = ramp_node(
        nodes, links, broad.outputs['Fac'],
        [
            (0.21, (*low, 1.0)),
            (0.76, (*high, 1.0))
        ], -320, 170
    )

    links.new(color, bs.inputs['Base Color'])

    rough = math_node(
        nodes, links, 'MULTIPLY',
        fine.outputs['Fac'], 0.15, -300, -20
    )
    rough = math_node(
        nodes, links, 'ADD', rough, roughness - 0.075, -80, -20
    )
    links.new(rough, bs.inputs['Roughness'])

    bump = node(nodes, 'ShaderNodeBump', 200, -220)
    set_input(bump, 'Strength', 0.19)
    set_input(bump, 'Distance', bump_distance)
    links.new(fine.outputs['Fac'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], bs.inputs['Normal'])

    set_input(bs, 'Metallic', metallic)
    set_input(bs, 'IOR', 1.46)

    links.new(bs.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (*high, 1.0)

    return m


def stainless_material(name, frosted=False):
    m, nodes, links = new_material(name)

    geom = node(nodes, 'ShaderNodeNewGeometry', -1100, 0)
    pos = geom.outputs['Position']

    stretched = vec_node(
        nodes, links, 'MULTIPLY', pos,
        (1.1, 1.1, 0.22), -910, 160
    )

    broad = noise_node(
        nodes, links, stretched,
        1.75, 5.0, 0.66, 0.21, -710, 200
    )

    micro = noise_node(
        nodes, links, pos,
        115.0, 3.0, 0.60, 0.12, -710, -240
    )

    rings = vec_node(
        nodes, links, 'MULTIPLY', pos,
        (1.0, 1.0, 45.0), -900, -50
    )

    brushed = noise_node(
        nodes, links, rings,
        2.8, 2.0, 0.52, 0.05, -710, -30
    )

    if frosted:
        stops = [
            (0.23, (0.22, 0.27, 0.31, 1)),
            (0.45, (0.40, 0.46, 0.50, 1)),
            (0.60, (0.61, 0.67, 0.71, 1)),
            (0.77, (0.79, 0.82, 0.84, 1))
        ]
    else:
        stops = [
            (0.20, (0.25, 0.29, 0.32, 1)),
            (0.44, (0.41, 0.46, 0.50, 1)),
            (0.64, (0.57, 0.62, 0.67, 1)),
            (0.80, (0.68, 0.71, 0.74, 1))
        ]

    color = ramp_node(
        nodes, links, broad.outputs['Fac'], stops, -400, 230
    )

    bs = node(nodes, 'ShaderNodeBsdfPrincipled', 520, 20)
    out = node(nodes, 'ShaderNodeOutputMaterial', 840, 20)

    links.new(color, bs.inputs['Base Color'])

    rough = math_node(
        nodes, links, 'MULTIPLY',
        brushed.outputs['Fac'], 0.23, -370, 0
    )
    rough = math_node(
        nodes, links, 'ADD', rough,
        0.24 if frosted else 0.17, -180, 0
    )
    links.new(rough, bs.inputs['Roughness'])

    if frosted:
        metal = math_node(
            nodes, links, 'MULTIPLY',
            broad.outputs['Fac'], 0.48, -180, 130
        )
        metal = math_node(
            nodes, links, 'SUBTRACT',
            0.94, metal, 20, 130
        )
        links.new(metal, bs.inputs['Metallic'])
    else:
        set_input(bs, 'Metallic', 0.88)

    combined = math_node(
        nodes, links, 'MULTIPLY',
        micro.outputs['Fac'], brushed.outputs['Fac'], -180, -220
    )

    bump = node(nodes, 'ShaderNodeBump', 210, -160)
    set_input(bump, 'Strength', 0.17)
    set_input(bump, 'Distance', 0.0025)
    links.new(combined, bump.inputs['Height'])
    links.new(bump.outputs['Normal'], bs.inputs['Normal'])

    set_input(bs, 'IOR', 1.47)
    set_input(bs, 'Coat Weight', 0.055)

    links.new(bs.outputs['BSDF'], out.inputs['Surface'])

    return m


def heatshield_material():
    m, nodes, links = new_material('TPS | Hexagonal black silica tiles')

    geom = node(nodes, 'ShaderNodeNewGeometry', -1450, 0)
    pos = geom.outputs['Position']

    h = vec_node(nodes, links, 'DOT_PRODUCT', pos, H, -1290, 220)
    f = vec_node(nodes, links, 'DOT_PRODUCT', pos, F, -1290, 50)
    z = vec_node(nodes, links, 'DOT_PRODUCT', pos, Z, -1290, -120)

    neg_h = math_node(nodes, links, 'MULTIPLY', h, -1.0)
    az = math_node(nodes, links, 'ARCTAN2', f, neg_h)

    u = math_node(nodes, links, 'MULTIPLY', az, 4.5 / 0.285)
    v = math_node(nodes, links, 'MULTIPLY', z, 1.0 / 0.285)

    def tile_distance(u_in, v_in):
        xx = math_node(nodes, links, 'PINGPONG', u_in, 0.8660254)
        yy = math_node(nodes, links, 'PINGPONG', v_in, 1.5)

        xx = math_node(nodes, links, 'SUBTRACT', xx, 0.4330127)
        yy = math_node(nodes, links, 'SUBTRACT', yy, 0.75)

        xx = math_node(nodes, links, 'ABSOLUTE', xx)
        yy = math_node(nodes, links, 'ABSOLUTE', yy)

        c1 = math_node(nodes, links, 'MULTIPLY', xx, 0.5)
        c2 = math_node(nodes, links, 'MULTIPLY', yy, 0.8660254)
        c3 = math_node(nodes, links, 'ADD', c1, c2)

        return math_node(nodes, links, 'MAXIMUM', xx, c3)

    a = tile_distance(u, v)

    u2 = math_node(nodes, links, 'ADD', u, 0.4330127)
    v2 = math_node(nodes, links, 'ADD', v, 0.75)

    b = tile_distance(u2, v2)
    d = math_node(nodes, links, 'MINIMUM', a, b)

    edge = math_node(nodes, links, 'MULTIPLY', d, 2.30)

    tiles = ramp_node(
        nodes, links, edge,
        [
            (0.70, (0.022, 0.026, 0.033, 1)),
            (0.93, (0.015, 0.018, 0.022, 1)),
            (0.99, (0.003, 0.004, 0.005, 1))
        ], -300, 180
    )

    granular = noise_node(
        nodes, links, pos,
        23.0, 3.5, 0.7, 0.0, -420, -180
    )

    variation = math_node(
        nodes, links, 'MULTIPLY',
        granular.outputs['Fac'], 0.18
    )

    height = math_node(
        nodes, links, 'ADD', edge, variation
    )

    bump = node(nodes, 'ShaderNodeBump', 160, -140)
    bump.invert = True
    set_input(bump, 'Strength', 0.24)
    set_input(bump, 'Distance', 0.006)

    links.new(height, bump.inputs['Height'])

    bs = node(nodes, 'ShaderNodeBsdfPrincipled', 420, 40)
    out = node(nodes, 'ShaderNodeOutputMaterial', 750, 40)

    links.new(tiles, bs.inputs['Base Color'])
    links.new(bump.outputs['Normal'], bs.inputs['Normal'])

    set_input(bs, 'Roughness', 0.74)
    set_input(bs, 'Metallic', 0.035)
    set_input(bs, 'Specular IOR Level', 0.19)

    links.new(bs.outputs['BSDF'], out.inputs['Surface'])

    return m


STEEL = stainless_material('304L | Rolled stainless steel')
FROST = stainless_material('304L | Condensing cryogenic tank', True)
TPS = heatshield_material()

WELD = surface_material(
    '304L | Circumferential weld',
    (0.31, 0.34, 0.36), 0.87, 0.39
)

POLISHED = surface_material(
    'Machined polished stainless',
    (0.64, 0.69, 0.72), 0.94, 0.19
)

DARK_STEEL = industrial_material(
    'Blackened structural steel',
    (0.019, 0.022, 0.027),
    (0.085, 0.095, 0.108),
    0.72, 0.48, 3.5
)

GRID_STEEL = industrial_material(
    'Grid fins | Heat-treated steel',
    (0.018, 0.019, 0.022),
    (0.074, 0.068, 0.068),
    0.77, 0.52, 6.0
)

CHARCOAL = surface_material(
    'Carbon and ablative insulation',
    (0.009, 0.011, 0.014), 0.12, 0.76
)

TOWER_PAINT = industrial_material(
    'Tower | Weathered pale grey epoxy',
    (0.365, 0.405, 0.455),
    (0.725, 0.765, 0.8),
    0.51, 0.365, 0.85
)

TOWER_RUST = industrial_material(
    'Tower | Oxidized construction steel',
    (0.115, 0.073, 0.049),
    (0.345, 0.225, 0.145),
    0.64, 0.485, 2.7
)

TOWER_DARK = industrial_material(
    'Tower | Shadowed steel',
    (0.078, 0.091, 0.115),
    (0.265, 0.295, 0.335),
    0.56, 0.435, 1.8
)

CROWN_METAL = industrial_material(
    'Tower | Corrugated stainless cladding',
    (0.315, 0.355, 0.405),
    (0.665, 0.715, 0.765),
    0.57, 0.345, 2.0
)

YELLOW = industrial_material(
    'Safety ochre',
    (0.31, 0.095, 0.008),
    (0.82, 0.37, 0.031),
    0.26, 0.52, 1.2
)

PIPE = surface_material(
    'Vacuum-jacketed pipe',
    (0.41, 0.44, 0.47), 0.79, 0.31
)

RUBBER = surface_material(
    'Hydraulic hose',
    (0.012, 0.015, 0.018), 0.06, 0.63
)

BELL = industrial_material(
    'Raptor | Heat-darkened nozzle alloy',
    (0.045, 0.035, 0.027),
    (0.21, 0.15, 0.091),
    0.81, 0.42, 4.3
)

BELL_INNER = surface_material(
    'Raptor | Incandescent nozzle interior',
    (0.62, 0.18, 0.018), 0.48, 0.34,
    (1.0, 0.25, 0.012), 2.9
)

BELL_RIM = surface_material(
    'Raptor | Heated exit lip',
    (0.88, 0.40, 0.043), 0.52, 0.29,
    (1.0, 0.39, 0.025), 3.8
)

THROAT = surface_material(
    'Raptor | White-hot chamber throat',
    (1.0, 0.69, 0.22), 0.12, 0.32,
    (1.0, 0.50, 0.073), 11.0
)

WORK_LIGHT = surface_material(
    'Industrial work light',
    (0.92, 0.75, 0.46), 0.05, 0.28,
    (1.0, 0.78, 0.43), 9.0
)

RED_LIGHT = surface_material(
    'Aviation obstruction light',
    (0.42, 0.015, 0.006), 0.1, 0.32,
    (1.0, 0.016, 0.003), 5.0
)


# ============================================================================
# FAST BATCHED MESH CONSTRUCTION
# ============================================================================

class Geometry:

    def __init__(self):
        self.verts = []
        self.faces = []
        self.indices = []
        self.smooth = []
        self.materials = []
        self.lookup = {}

    def material_index(self, mat):
        key = mat.name

        if key not in self.lookup:
            self.lookup[key] = len(self.materials)
            self.materials.append(mat)

        return self.lookup[key]

    def face(self, ids, mat, smooth=False):
        self.faces.append(tuple(ids))
        self.indices.append(self.material_index(mat))
        self.smooth.append(bool(smooth))

    def vertex(self, p):
        i = len(self.verts)
        self.verts.append(tuple(p))
        return i

    def box(self, center, u, v, w, mat):
        c = Vector(center)
        u, v, w = Vector(u), Vector(v), Vector(w)

        if u.cross(v).dot(w) < 0:
            v = -v

        start = len(self.verts)

        for a, b, d in (
            (-1, -1, -1), (1, -1, -1),
            (1, 1, -1), (-1, 1, -1),
            (-1, -1, 1), (1, -1, 1),
            (1, 1, 1), (-1, 1, 1)
        ):
            self.verts.append(tuple(c + u*a + v*b + w*d))

        for face_ids in (
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (1, 2, 6, 5),
            (2, 3, 7, 6), (3, 0, 4, 7)
        ):
            self.face([start + i for i in face_ids], mat)

    def beam(self, a, b, width, height, mat, up=Z):
        a, b = Vector(a), Vector(b)
        axis = b - a

        if axis.length < 0.00001:
            return

        d = axis.normalized()
        side = Vector(up).cross(d)

        if side.length < 0.00001:
            side = H.cross(d)

        if side.length < 0.00001:
            side = F.cross(d)

        side.normalize()
        normal = d.cross(side).normalized()

        self.box(
            (a + b) * 0.5,
            axis * 0.5,
            side * width * 0.5,
            normal * height * 0.5,
            mat
        )

    def rod(self, a, b, radius, mat, sides=10, radius2=None,
            caps=True, smooth=True):

        a, b = Vector(a), Vector(b)
        axis = b - a

        if axis.length < 0.00001:
            return

        if radius2 is None:
            radius2 = radius

        d = axis.normalized()

        u = d.cross(Z)

        if u.length < 0.0001:
            u = d.cross(H)

        u.normalize()
        v = d.cross(u).normalized()

        start = len(self.verts)

        for c, r in ((a, radius), (b, radius2)):
            for i in range(sides):
                t = TAU * i / sides
                self.vertex(c + r * (u*cos(t) + v*sin(t)))

        for i in range(sides):
            j = (i + 1) % sides

            self.face((
                start+i, start+j,
                start+sides+j, start+sides+i
            ), mat, smooth)

        if caps:
            self.face(
                [start+i for i in reversed(range(sides))], mat
            )
            self.face(
                [start+sides+i for i in range(sides)], mat
            )

    def polyline(self, points, radius, mat, sides=8):
        for a, b in zip(points[:-1], points[1:]):
            self.rod(a, b, radius, mat, sides)

    def prism(self, outline, extrusion, mat, side_mat=None):
        outline = [Vector(q) for q in outline]
        e = Vector(extrusion)

        if side_mat is None:
            side_mat = mat

        normal = Vector((0, 0, 0))

        for i in range(len(outline)):
            normal += outline[i].cross(outline[(i+1) % len(outline)])

        if normal.dot(e) < 0:
            outline.reverse()

        start = len(self.verts)
        count = len(outline)

        for p in outline:
            self.vertex(p - e * 0.5)

        for p in outline:
            self.vertex(p + e * 0.5)

        self.face(
            [start+i for i in reversed(range(count))], mat
        )
        self.face(
            [start+count+i for i in range(count)], mat
        )

        for i in range(count):
            j = (i+1) % count
            self.face((
                start+i, start+j,
                start+count+j, start+count+i
            ), side_mat)

    def lathe(
            self, profile, mat, segments=96,
            a0=0.0, a1=TAU, center=None,
            smooth=True, closed_profile=False):

        if center is None:
            center = Vector((0, 0, 0))

        center = Vector(center)
        full = abs((a1-a0) - TAU) < 0.000001
        ring_count = segments if full else segments + 1

        rings = []

        for r, z in profile:
            ring = []

            if r < 0.000001:
                pole = self.vertex(center + Z*z)
                ring = [pole] * ring_count
            else:
                for i in range(ring_count):
                    a = a0 + (a1-a0)*i/segments
                    ring.append(
                        self.vertex(center + polar(r, a, z))
                    )

            rings.append(ring)

        if closed_profile:
            rings.append(rings[0])

        for k in range(len(rings)-1):
            lower = rings[k]
            upper = rings[k+1]

            material = mat(k) if callable(mat) else mat

            for i in range(segments):
                j = (i+1) % ring_count
                ids = [lower[i], lower[j], upper[j], upper[i]]

                clean = []
                for idx in ids:
                    if not clean or clean[-1] != idx:
                        clean.append(idx)

                if len(clean) > 2 and clean[-1] == clean[0]:
                    clean.pop()

                if len(clean) >= 3:
                    self.face(clean, material, smooth)

    def torus(
            self, radius, tube, z, mat,
            center=None, segments=96, sides=6,
            a0=0.0, a1=TAU):

        profile = [
            (
                radius + tube*cos(TAU*i/sides),
                z + tube*sin(TAU*i/sides)
            )
            for i in range(sides)
        ]

        self.lathe(
            profile, mat, segments, a0, a1,
            center, True, True
        )

    def build(self, name, coll, bevel=0.0):
        if not self.verts:
            return None

        mesh = bpy.data.meshes.new(name + '_Mesh')
        mesh.from_pydata(self.verts, [], self.faces)

        for m in self.materials:
            mesh.materials.append(m)

        if self.indices:
            mesh.polygons.foreach_set('material_index', self.indices)
            mesh.polygons.foreach_set('use_smooth', self.smooth)

        mesh.update()

        obj = bpy.data.objects.new(name, mesh)
        coll.objects.link(obj)

        if bevel > 0.0:
            modifier = obj.modifiers.new('Machined edge radii', 'BEVEL')
            modifier.width = bevel
            modifier.segments = 2
            modifier.limit_method = 'ANGLE'
            modifier.angle_limit = radians(32.0)
            modifier.use_clamp_overlap = True

        return obj


# ============================================================================
# SUPER HEAVY B23
# ============================================================================

booster = Geometry()

booster.lathe(
    [
        (0.0, 37.72),
        (4.12, 37.72),
        (4.33, 37.84),
        (4.46, 38.12),
        (4.50, 38.50),
        (4.50, 42.80),
        (4.50, 67.50),
        (4.50, 84.00),
        (4.50, 100.70),
        (4.49, 105.15),
        (4.44, 105.40),
        (0.0, 105.40)
    ],
    lambda k: (
        DARK_STEEL if k <= 1 else
        STEEL if k <= 4 else
        FROST if k <= 8 else
        STEEL
    ),
    144
)

booster.build('B23 | Main pressure vessel', C_BOOSTER)

shell = Geometry()

# Rolled tank rings and vertical weld tracks.

for i in range(38):
    z = 38.60 + i * 1.787

    if z > 105.20:
        break

    shell.lathe(
        [
            (4.496, z-0.025),
            (4.511, z-0.008),
            (4.512, z+0.009),
            (4.496, z+0.024)
        ],
        WELD, 112
    )

for z, w in (
    (38.20, 0.20),
    (40.04, 0.13),
    (65.95, 0.11),
    (83.60, 0.13),
    (101.80, 0.11),
    (105.19, 0.16)
):
    shell.lathe(
        [
            (4.492, z-w),
            (4.526, z-w*0.68),
            (4.526, z+w*0.68),
            (4.492, z+w)
        ], STEEL, 128
    )

for i in range(12):
    a = TAU*i/12 + 0.12

    for j in range(4):
        z0 = 38.7 + 16.1*j
        z1 = min(105.08, z0+15.99)

        shell.rod(
            polar(4.499, a, z0),
            polar(4.499, a, z1),
            0.012, WELD, 5
        )

shell.build('B23 | Tank weldments and structural rings', C_BOOSTER)


# External systems, electrical raceways and plumbing.

services = Geometry()

for a, width, depth in (
    (radians(-63), 0.42, 0.18),
    (radians(-109), 0.21, 0.12),
    (radians(24), 0.37, 0.15),
    (radians(122), 0.32, 0.16),
    (radians(171), 0.19, 0.11)
):
    r = radial(a)
    t = tangent(a)

    services.box(
        r*(4.50+depth*0.45) + Z*70.8,
        t*width*0.5, r*depth*0.5, Z*31.95,
        STEEL
    )

    for side in (-1, 1):
        p = r*(4.5+depth) + t*width*0.42*side

        services.rod(
            p + Z*39.0, p + Z*102.1,
            0.023, POLISHED, 6
        )

    for j in range(30):
        z = 39.55 + j*2.12

        services.box(
            r*(4.5+depth+0.012) + Z*z,
            t*(width*0.55), r*0.022, Z*0.027,
            WELD
        )

for i in range(8):
    a = radians(12.0) + TAU*i/8
    r = radial(a)
    t = tangent(a)

    services.box(
        r*4.52 + Z*40.2,
        t*0.21, r*0.12, Z*1.14,
        DARK_STEEL
    )

    for j in (-1, 1):
        services.rod(
            r*4.63 + t*(0.14*j) + Z*39.1,
            r*4.63 + t*(0.14*j) + Z*41.42,
            0.034, PIPE, 7
        )

for i in range(22):
    a = rng.uniform(0, TAU)
    z = rng.choice((44.0, 65.5, 83.3, 100.5)) + rng.uniform(-0.7, 0.7)
    r = radial(a)
    t = tangent(a)

    services.box(
        r*4.529 + Z*z,
        t*rng.uniform(0.08, 0.19),
        r*0.043,
        Z*rng.uniform(0.07, 0.17),
        WELD
    )

services.build('B23 | Feed lines, raceways and telemetry', C_BOOSTER)


# ============================================================================
# OPEN HOT-STAGE ADAPTER
# ============================================================================

hot = Geometry()

for z, w in (
    (105.49, 0.16),
    (106.05, 0.085),
    (107.91, 0.12),
    (108.20, 0.13)
):
    hot.lathe(
        [
            (4.28, z-w),
            (4.48, z-w),
            (4.50, z+w),
            (4.28, z+w)
        ],
        STEEL, 128, closed_profile=True
    )

hot.lathe(
    [(3.38, 105.42), (3.35, 108.27)],
    DARK_STEEL, 96
)

for i in range(48):
    a = TAU*i/48
    b = TAU*(i+1)/48

    r = radial(a)
    t = tangent(a)

    hot.box(
        r*4.39 + Z*106.92,
        t*0.062, r*0.103, Z*1.34,
        STEEL
    )

    if i % 2 == 0:
        hot.beam(
            polar(4.35, a, 106.08),
            polar(4.35, b, 107.87),
            0.083, 0.13, WELD
        )

for i in range(6):
    a = TAU*i/6

    hot.rod(
        polar(2.24, a, 105.6),
        polar(2.24, a, 108.2),
        0.48, DARK_STEEL, 18, 0.26
    )

hot.build('B23 | Open-truss hot-stage adapter', C_BOOSTER)


# ============================================================================
# STARSHIP V3 — CYLINDRICAL TANK AND TANGENT OGIVE
# ============================================================================

SHIP_BASE = 108.3
OGIVE_BASE = 143.0
BODY_R = 4.5
OGIVE_LENGTH = NOSE_Z - OGIVE_BASE

OGIVE_RHO = (
    BODY_R*BODY_R + OGIVE_LENGTH*OGIVE_LENGTH
) / (2.0*BODY_R)


def ship_radius(z):
    if z <= OGIVE_BASE:
        return BODY_R
    dz = min(OGIVE_LENGTH, z - OGIVE_BASE)
    return max(
        0.0,
        sqrt(max(0.0, OGIVE_RHO**2 - dz**2))
        + BODY_R - OGIVE_RHO
    )


ship_profile = [
    (4.38, SHIP_BASE),
    (4.47, 108.46),
    (4.50, 108.72),
    (4.50, 125.0),
    (4.50, 138.0),
    (4.50, OGIVE_BASE)
]

for i in range(1, 61):
    t = i/60
    z = OGIVE_BASE + OGIVE_LENGTH * sin(t*pi*0.5)
    ship_profile.append((ship_radius(z), z))

ship_profile[-1] = (0.0, NOSE_Z)

# A rotated longitudinal boundary presents the black tile field along
# the left flank while retaining a true semicylindrical heatshield.

TPS_START = radians(77.0)
TPS_END = TPS_START + pi

ship = Geometry()

ship.lathe(
    ship_profile, TPS, 96,
    TPS_START, TPS_END
)

ship.lathe(
    ship_profile, STEEL, 96,
    TPS_END, TPS_START + TAU
)

ship.lathe(
    [(0.0, SHIP_BASE), (4.38, SHIP_BASE)],
    DARK_STEEL, 128
)

ship.build('S39 V3 | Stainless ogive and TPS shell', C_ROCKET)

ship_details = Geometry()

for i in range(27):
    z = 108.75 + 1.79*i

    if z >= 157.0:
        break

    rr = ship_radius(z)

    if rr > 0.12:
        ship_details.lathe(
            [
                (ship_radius(z-0.024)+0.002, z-0.024),
                (rr+0.014, z),
                (ship_radius(z+0.024)+0.002, z+0.024)
            ],
            WELD, 72, TPS_END, TPS_START+TAU
        )

for a in (TPS_START, TPS_END):
    points = []

    for i in range(80):
        z = SHIP_BASE + (NOSE_Z-SHIP_BASE)*i/80
        points.append(polar(ship_radius(z)+0.018, a, z))

    ship_details.polyline(points, 0.025, DARK_STEEL, 6)

for a, width in (
    (radians(-58), 0.17),
    (radians(-30), 0.12),
    (radians(31), 0.14)
):
    r = radial(a)
    t = tangent(a)

    ship_details.box(
        r*4.52 + Z*125.80,
        t*width, r*0.055, Z*16.84,
        STEEL
    )

    for j in range(18):
        ship_details.box(
            r*4.578 + Z*(109.70+j*1.87),
            t*width*1.06, r*0.019, Z*0.018,
            WELD
        )

for a, z, w, h in (
    (radians(-104), 133.6, 0.45, 0.65),
    (radians(-97), 143.8, 0.40, 0.35),
    (radians(-72), 151.1, 0.29, 0.26),
    (radians(-119), 153.0, 0.28, 0.23),
    (radians(1), 137.0, 0.34, 0.30),
    (radians(54), 129.3, 0.30, 0.24)
):
    r = radial(a)
    t = tangent(a)
    rr = ship_radius(z)

    ship_details.box(
        r*(rr+0.015) + Z*z,
        t*w, r*0.025, Z*h,
        DARK_STEEL
    )

for z in (108.58, 110.22, 125.44, 142.75):
    ship_details.torus(
        ship_radius(z)+0.003, 0.023, z,
        WELD, segments=128,
        a0=TPS_END, a1=TPS_START+TAU
    )

ship_details.build('S39 V3 | Surface seams, vents and raceways', C_ROCKET)


# ============================================================================
# AFT AND FORWARD CONTROL SURFACES
# ============================================================================

def make_flap(name, angle, outline, thickness, hinge0, hinge1,
              outer_material, inner_material):

    r = radial(angle)
    t = tangent(angle)
    geo = Geometry()

    poly = [r*radius + Z*z for radius, z in outline]

    geo.prism(poly, t*thickness, outer_material, DARK_STEEL)

    center = sum(poly, Vector((0, 0, 0))) / len(poly)

    inset = [
        center + (p-center)*0.925 + t*(thickness*0.515)
        for p in poly
    ]

    geo.prism(inset, t*0.018, inner_material, WELD)

    for i, a in enumerate(poly):
        b = poly[(i+1) % len(poly)]
        geo.rod(a, b, 0.066, DARK_STEEL, 8)

    hinge_points = []

    for i in range(13):
        z = hinge0 + (hinge1-hinge0)*i/12
        hinge_points.append(
            r*(ship_radius(z)+0.11) + Z*z
        )

    geo.polyline(hinge_points, 0.205, DARK_STEEL, 12)

    for i in range(6):
        z = hinge0 + (hinge1-hinge0)*(i+0.5)/6
        p = r*(ship_radius(z)+0.13) + Z*z

        geo.rod(
            p-Z*0.16, p+Z*0.16,
            0.244, WELD, 12
        )

    geo.rod(
        r*(ship_radius(hinge0)+0.16) + Z*(hinge0+0.4),
        r*(outline[1][0]-0.38) + Z*(outline[1][1]+0.55),
        0.104, DARK_STEEL, 10
    )

    return geo.build(name, C_FINS, bevel=0.025)


aft_outline = [
    (4.39, 109.20),
    (7.52, 110.05),
    (7.77, 111.05),
    (7.64, 118.90),
    (5.00, 123.90),
    (4.43, 124.42)
]

make_flap(
    'S39 | Port aft delta flap',
    radians(129),
    aft_outline, 0.36,
    109.30, 124.14,
    TPS, DARK_STEEL
)

make_flap(
    'S39 | Starboard aft delta flap',
    radians(-56),
    aft_outline, 0.36,
    109.30, 124.14,
    STEEL, TPS
)

forward_outline = [
    (4.13, 146.35),
    (6.00, 147.00),
    (6.28, 147.72),
    (6.15, 151.65),
    (3.45, 155.64),
    (2.30, 155.92),
    (3.67, 150.25)
]

make_flap(
    'S39 | Forward flap A',
    radians(-118),
    forward_outline, 0.26,
    146.30, 155.58,
    TPS, DARK_STEEL
)

make_flap(
    'S39 | Forward flap B',
    radians(35),
    forward_outline, 0.26,
    146.30, 155.58,
    STEEL, TPS
)


# ============================================================================
# THREE ASYMMETRIC OPEN WAFFLE GRID FINS
# ============================================================================

# A common transverse T-layout is rotated to expose two lattice faces
# on the left side of the calibrated view.

GRID_ANGLE = radians(-121.0)
GRID_CENTER_RADIUS = 6.85

grid_angles = (
    GRID_ANGLE,
    GRID_ANGLE - pi*0.5,
    GRID_ANGLE + pi
)

g1 = radial(grid_angles[0]) * GRID_CENTER_RADIUS
g2 = radial(grid_angles[1]) * GRID_CENTER_RADIUS

grid_z1 = at_forward(784, 336, g1.dot(F)).z
grid_z2 = at_forward(765, 396, g2.dot(F)).z

GRID_Z = 0.5*(grid_z1 + grid_z2)

def build_grid_fin(index, a, z):
    d = radial(a)
    t = tangent(a)

    geo = Geometry()

    inner = 4.70
    outer = 9.03
    half_width = 1.89

    def fp(s, q, dz=0.0):
        return d*s + t*q + Z*(
            z + dz + 0.055*(s-6.85)
        )

    outline = (
        (inner, -1.38),
        (inner+0.30, -half_width),
        (outer-0.49, -half_width),
        (outer, -1.35),
        (outer, 1.35),
        (outer-0.49, half_width),
        (inner+0.30, half_width),
        (inner, 1.38)
    )

    for i in range(len(outline)):
        a0 = outline[i]
        a1 = outline[(i+1) % len(outline)]

        geo.beam(
            fp(*a0), fp(*a1),
            0.156, 0.47, GRID_STEEL
        )

        for dz in (-0.20, 0.20):
            geo.rod(
                fp(*a0, dz), fp(*a1, dz),
                0.035, WELD, 6
            )

    for i in range(1, 12):
        s = inner+(outer-inner)*i/12
        q = half_width

        if s < inner+0.30:
            q = 1.38+(s-inner)/0.30*0.51

        if s > outer-0.49:
            q = 1.35+(outer-s)/0.49*0.54

        geo.beam(
            fp(s, -q), fp(s, q),
            0.064, 0.354, GRID_STEEL
        )

    for j in range(1, 11):
        q = -half_width + 2.0*half_width*j/11
        s0 = inner
        s1 = outer

        if abs(q) > 1.38:
            s0 += (abs(q)-1.38)/0.51*0.30

        if abs(q) > 1.35:
            s1 -= (abs(q)-1.35)/0.54*0.49

        geo.beam(
            fp(s0, q), fp(s1, q),
            0.061, 0.355, GRID_STEEL
        )

    geo.rod(
        fp(4.40, -1.65), fp(4.40, 1.65),
        0.22, DARK_STEEL, 14
    )

    for side in (-1, 1):
        geo.beam(
            fp(4.45, side*1.20, 0.10),
            fp(5.56, side*1.25, -0.12),
            0.16, 0.23, GRID_STEEL
        )

        geo.rod(
            fp(4.43, side*0.86, 2.72),
            fp(5.39, side*1.33, 0.22),
            0.087, DARK_STEEL, 9
        )

        geo.rod(
            fp(4.43, side*0.86, 2.72),
            fp(4.87, side*1.09, 1.51),
            0.124, STEEL, 10
        )

        geo.box(
            fp(4.47, side*1.25, 0.24),
            d*0.21, t*0.21, Z*0.47,
            DARK_STEEL
        )

    return geo.build(
        'B23 | Open waffle grid fin %02d' % index,
        C_FINS
    )


for i, a in enumerate(grid_angles):
    build_grid_fin(i+1, a, GRID_Z)

report_landmark('Grid fin A', g1 + Z*GRID_Z)
report_landmark('Grid fin B', g2 + Z*GRID_Z)


# ============================================================================
# 33 RAPTOR 3 ENGINES
# ============================================================================

engine_positions = []

for count, radius, phase in (
    (3, 0.842, radians(23)),
    (10, 2.158, radians(9)),
    (20, 3.755, radians(0))
):
    for i in range(count):
        a = phase + TAU*i/count
        engine_positions.append((radial(a)*radius, a, count))

assert len(engine_positions) == 33

engine_mount = Geometry()

engine_mount.lathe(
    [
        (0.0, 37.94),
        (4.02, 37.94),
        (4.14, 38.03),
        (4.22, 38.19),
        (0.0, 38.19)
    ],
    DARK_STEEL, 112
)

for r in (1.38, 2.91, 4.12):
    engine_mount.torus(
        r, 0.088, 37.96,
        WELD, segments=96, sides=8
    )

for i in range(20):
    a = TAU*i/20

    engine_mount.beam(
        polar(2.66, a, 37.90),
        polar(4.22, a, 37.90),
        0.106, 0.13, DARK_STEEL
    )

engine_mount.build('B23 | Open engine thrust structure', C_ENGINES)

for i, (center, a, count) in enumerate(engine_positions):
    engine = Geometry()

    radial_dir = radial(a)
    side = tangent(a)

    # Exterior bell contour and thermally illuminated interior.

    outer_profile = [
        (0.527, 36.000),
        (0.532, 36.045),
        (0.505, 36.160),
        (0.451, 36.350),
        (0.368, 36.570),
        (0.285, 36.764),
        (0.206, 36.887),
        (0.180, 36.965),
        (0.188, 37.035),
        (0.251, 37.174),
        (0.268, 37.350),
        (0.236, 37.530)
    ]

    engine.lathe(
        outer_profile, BELL, 32, center=center
    )

    inner_profile = [
        (0.154, 36.991),
        (0.170, 36.902),
        (0.253, 36.755),
        (0.340, 36.552),
        (0.422, 36.327),
        (0.478, 36.135),
        (0.502, 36.028),
        (0.503, 36.000)
    ]

    engine.lathe(
        inner_profile, BELL_INNER, 32,
        center=center
    )

    engine.lathe(
        [
            (0.503, 36.000),
            (0.527, 36.000),
            (0.532, 36.040),
            (0.503, 36.045)
        ],
        BELL_RIM, 32, center=center,
        closed_profile=True
    )

    engine.lathe(
        [(0.0, 36.991), (0.154, 36.991)],
        THROAT, 28, center=center
    )

    for z, r in (
        (36.135, 0.513),
        (36.535, 0.381),
        (36.860, 0.225),
        (37.110, 0.234),
        (37.380, 0.260)
    ):
        engine.torus(
            r, 0.015, z,
            BELL if z < 36.85 else WELD,
            center=center, segments=24, sides=5
        )

    engine.rod(
        center+Z*37.42,
        center+Z*38.06,
        0.231, DARK_STEEL, 14, 0.295
    )

    for s in (-1, 1):
        pp = center + side*(s*0.235)

        engine.rod(
            pp+Z*37.12,
            pp+Z*37.89,
            0.077, PIPE, 9, 0.097
        )

        engine.polyline(
            [
                center+side*(s*0.164)+Z*36.948,
                pp+radial_dir*0.123+Z*37.24,
                pp+radial_dir*0.145+Z*37.70,
                center+radial_dir*0.17+Z*38.10
            ],
            0.032, WELD, 7
        )

    pump = center + radial_dir*0.23 + Z*37.565

    engine.rod(
        pump - side*0.145,
        pump + side*0.145,
        0.157, STEEL, 12
    )

    engine.rod(
        center + radial_dir*0.24 + Z*37.64,
        center + radial_dir*0.30 + Z*38.12,
        0.078, PIPE, 8
    )

    engine.build(
        'Raptor 3 | Engine %02d' % (i+1),
        C_ENGINES
    )


# ============================================================================
# MECHAZILLA TOWER
# ============================================================================

# The crown anchor is solved on its physical elevation plane.
# All tower members share a common square, vertical structural footprint.

# ============================================================================
# ROUND 2 | PHYSICAL 3D LANDMARK AND VEHICLE REFINEMENT
# ============================================================================

import math as _r2_math
import re as _r2_re
import numpy as _r2_np

from mathutils import Vector as _R2Vector
from mathutils import Matrix as _R2Matrix

_R2_W = 1536.0
_R2_H = 1024.0


def r2_ray(u, v):
    a = Vector(at_forward(float(u), float(v), 0.0))
    b = Vector(at_forward(float(u), float(v), 20.0))
    return (b-a).normalized()


# Recover the original pinhole projection from its physical construction
# rays. This leaves every camera, lens, transform and sensor unchanged.
_r2_p0 = Vector(at_forward(0.0, 0.0, 0.0))
_r2_p1 = Vector(at_forward(_R2_W, 0.0, 0.0))
_r2_d0 = (
    Vector(at_forward(0.0, 0.0, 20.0)) - _r2_p0
)
_r2_d1 = (
    Vector(at_forward(_R2_W, 0.0, 20.0)) - _r2_p1
)

_r2_denom = (_r2_d1-_r2_d0).dot(H)
assert abs(_r2_denom) > 1.0e-8, 'Degenerate projection calibration'

_R2_EYE = (
    _r2_p0
    - _r2_d0 * ((_r2_p1-_r2_p0).dot(H) / _r2_denom)
)


def _r2_array(v):
    return _r2_np.asarray(tuple(v), dtype=_r2_np.float64)


_r2_r00 = _r2_array(r2_ray(0, 0))
_r2_r10 = _r2_array(r2_ray(_R2_W, 0))
_r2_r01 = _r2_array(r2_ray(0, _R2_H))
_r2_r11 = _r2_array(r2_ray(_R2_W, _R2_H))

_r2_basis = _r2_np.column_stack(
    (_r2_r00, _r2_r10, _r2_r01)
)

_r2_coeff = _r2_np.linalg.solve(_r2_basis, _r2_r11)

_R2_PROJECT = _r2_np.linalg.inv(
    _r2_np.column_stack((
        -_r2_coeff[0] * _r2_r00,
        _r2_coeff[1] * _r2_r10,
        _r2_coeff[2] * _r2_r01,
    ))
)

_R2_EYE_NP = _r2_array(_R2_EYE)
_R2_H_NP = _r2_array(H)
_R2_F_NP = _r2_array(F)


def r2_uv_many(points):
    points = _r2_np.asarray(points, dtype=_r2_np.float64)
    q = (points-_R2_EYE_NP) @ _R2_PROJECT.T
    den = q.sum(axis=-1)

    den = _r2_np.where(
        _r2_np.abs(den) < 1.0e-10,
        1.0e-10,
        den,
    )

    return _r2_np.stack((
        _R2_W*q[..., 1]/den,
        _R2_H*q[..., 2]/den,
    ), axis=-1)


def r2_uv(point):
    uv = r2_uv_many(_r2_array(point))
    return float(uv[0]), float(uv[1])


for _r2_u, _r2_v in (
    (772.0, 412.0),
    (1075.0, 296.0),
    (784.0, 336.0),
    (1260.0, 950.0),
):
    _r2_test = r2_uv(at_forward(_r2_u, _r2_v, 5.0))
    assert abs(_r2_test[0]-_r2_u) < 0.20
    assert abs(_r2_test[1]-_r2_v) < 0.20


def r2_world_vertices(obj):
    co = _r2_np.empty(len(obj.data.vertices)*3, dtype=_r2_np.float32)
    obj.data.vertices.foreach_get('co', co)

    co = co.reshape((-1, 3)).astype(_r2_np.float64)
    mw = _r2_np.asarray(obj.matrix_world, dtype=_r2_np.float64)

    return co @ mw[:3, :3].T + mw[:3, 3]


def r2_write_world_vertices(obj, world):
    if obj.data.users > 1:
        obj.data = obj.data.copy()

    inv = _r2_np.asarray(
        obj.matrix_world.inverted_safe(),
        dtype=_r2_np.float64,
    )

    local = world @ inv[:3, :3].T + inv[:3, 3]

    obj.data.vertices.foreach_set(
        'co',
        _r2_np.ascontiguousarray(
            local, dtype=_r2_np.float32
        ).ravel(),
    )
    obj.data.update()


def r2_principled(material):
    if material is None or not material.use_nodes:
        return None

    return next(
        (
            n for n in material.node_tree.nodes
            if n.type == 'BSDF_PRINCIPLED'
        ),
        None,
    )


def r2_set_socket(shader, name, value):
    socket = shader.inputs.get(name)
    if socket is not None and not socket.is_linked:
        socket.default_value = value


def r2_material(name, color, metallic, roughness,
                emission=None, strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True

    bsdf = r2_principled(mat)
    if bsdf is not None:
        r2_set_socket(bsdf, 'Base Color', (*color, 1.0))
        r2_set_socket(bsdf, 'Metallic', metallic)
        r2_set_socket(bsdf, 'Roughness', roughness)

        if emission is not None:
            r2_set_socket(bsdf, 'Emission Color', (*emission, 1.0))
            r2_set_socket(bsdf, 'Emission Strength', strength)

    return mat


def r2_mesh_object(name, vertices, faces, material, collection=None):
    mesh = bpy.data.meshes.new(name + ' | Geometry')
    mesh.from_pydata(
        [tuple(v) for v in vertices],
        [],
        faces,
    )
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)

    if collection is None:
        collection = scene.collection

    collection.objects.link(obj)
    mesh.materials.append(material)

    return obj


def r2_beam(name, start, end, radius, material,
            collection=None, segments=8):
    a = Vector(start)
    b = Vector(end)
    axis = b-a

    if axis.length < 1.0e-5:
        return None

    axis.normalize()
    ref = Z if abs(axis.dot(Z)) < 0.94 else H

    s = axis.cross(ref).normalized()
    t = axis.cross(s).normalized()

    vertices = []
    faces = []

    for center in (a, b):
        for i in range(segments):
            angle = 2.0*pi*i/segments
            vertices.append(
                center + radius*(s*cos(angle)+t*sin(angle))
            )

    for i in range(segments):
        j = (i+1) % segments
        faces.append((i, j, j+segments, i+segments))

    faces.append(tuple(reversed(range(segments))))
    faces.append(tuple(range(segments, 2*segments)))

    return r2_mesh_object(
        name, vertices, faces, material, collection
    )


R2_TPS = r2_material(
    'R2 | Carbon-black ceramic TPS',
    (0.008, 0.011, 0.016),
    0.12, 0.43,
)

R2_FIN = r2_material(
    'R2 | Oxidized grid-fin nickel alloy',
    (0.032, 0.039, 0.048),
    0.76, 0.33,
)

R2_LIP = r2_material(
    'R2 | Thermally darkened nozzle lip',
    (0.046, 0.029, 0.018),
    0.81, 0.27,
)

R2_HOT = r2_material(
    'R2 | Incandescent Raptor throat',
    (0.75, 0.105, 0.009),
    0.08, 0.27,
    (1.0, 0.185, 0.014), 10.5,
)

R2_TRUSS = r2_material(
    'R2 | Weathered launch-arm structural steel',
    (0.105, 0.082, 0.063),
    0.75, 0.34,
)


# ------------------------------------------------------------------------
# Retain the original material networks and add physically scaled staining.
# ------------------------------------------------------------------------

def r2_tint_base(mat, multiplier, tag):
    bsdf = r2_principled(mat)

    if bsdf is None:
        return

    nt = mat.node_tree
    color = bsdf.inputs.get('Base Color')

    if color is None or nt.nodes.get(tag) is not None:
        return

    mix = _R3RGBAMix(nt.nodes.new('ShaderNodeMix'))
    mix.name = tag
    mix.label = tag
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1.0
    mix.inputs[2].default_value = (*multiplier, 1.0)
    mix.location = (bsdf.location.x-240, bsdf.location.y+110)

    if color.is_linked:
        nt.links.new(color.links[0].from_socket, mix.inputs[1])
    else:
        mix.inputs[1].default_value = tuple(color.default_value)

    nt.links.new(mix.outputs[0], color)


def r2_soot(mat):
    bsdf = r2_principled(mat)

    if bsdf is None:
        return

    nt = mat.node_tree
    ns = nt.nodes
    ls = nt.links

    if ns.get('R2 | Lower tank soot') is not None:
        return

    base = bsdf.inputs.get('Base Color')
    if base is None:
        return

    geo = ns.new('ShaderNodeNewGeometry')
    geo.location = (-1280, -690)

    scale = ns.new('ShaderNodeVectorMath')
    scale.operation = 'MULTIPLY'
    scale.inputs[1].default_value = (1.37, 1.37, 0.064)
    scale.location = (-1070, -690)
    ls.new(geo.outputs['Position'], scale.inputs[0])

    streaks = ns.new('ShaderNodeTexNoise')
    streaks.noise_dimensions = '3D'
    streaks.inputs['Scale'].default_value = 2.60
    streaks.inputs['Detail'].default_value = 3.6
    streaks.inputs['Roughness'].default_value = 0.61
    streaks.location = (-850, -690)
    ls.new(scale.outputs[0], streaks.inputs['Vector'])

    separate = ns.new('ShaderNodeSeparateXYZ')
    separate.location = (-1050, -970)
    ls.new(geo.outputs['Position'], separate.inputs[0])

    altitude = ns.new('ShaderNodeMapRange')
    altitude.clamp = True
    altitude.inputs['From Min'].default_value = 37.0
    altitude.inputs['From Max'].default_value = 80.0
    altitude.inputs['To Min'].default_value = 1.0
    altitude.inputs['To Max'].default_value = 0.0
    altitude.location = (-810, -970)
    ls.new(separate.outputs['Z'], altitude.inputs['Value'])

    contrast = ns.new('ShaderNodeMapRange')
    contrast.clamp = True
    contrast.inputs['From Min'].default_value = 0.25
    contrast.inputs['From Max'].default_value = 0.76
    contrast.inputs['To Min'].default_value = 0.13
    contrast.inputs['To Max'].default_value = 0.88
    contrast.location = (-600, -690)
    ls.new(streaks.outputs['Fac'], contrast.inputs['Value'])

    mask = ns.new('ShaderNodeMath')
    mask.operation = 'MULTIPLY'
    mask.location = (-375, -740)
    ls.new(contrast.outputs[0], mask.inputs[0])
    ls.new(altitude.outputs[0], mask.inputs[1])

    tint = _R3RGBAMix(ns.new('ShaderNodeMix'))
    tint.name = 'R2 | Lower tank soot'
    tint.label = 'Vertical combustion residue'
    tint.blend_type = 'MULTIPLY'
    tint.inputs[2].default_value = (0.17, 0.115, 0.085, 1.0)
    tint.location = (bsdf.location.x-235, bsdf.location.y-145)

    if base.is_linked:
        ls.new(base.links[0].from_socket, tint.inputs[1])
    else:
        tint.inputs[1].default_value = tuple(base.default_value)

    ls.new(mask.outputs[0], tint.inputs[0])
    ls.new(tint.outputs[0], base)


for _r2_mat in list(bpy.data.materials):
    _r2_name = _r2_mat.name.lower()

    if _r2_name.startswith('r2 |'):
        continue

    if _r2_re.search(
        r'\btps\b|heat.?shield|thermal.?tile|ceramic.?tile',
        _r2_name,
    ):
        r2_tint_base(
            _r2_mat,
            (0.42, 0.46, 0.52),
            'R2 | Deep ceramic response',
        )

        _r2_bsdf = r2_principled(_r2_mat)
        if _r2_bsdf:
            r2_set_socket(_r2_bsdf, 'Roughness', 0.40)

    elif _r2_re.search(
        r'grid.?fin|waffle|fin.?lattice',
        _r2_name,
    ):
        r2_tint_base(
            _r2_mat,
            (0.29, 0.31, 0.35),
            'R2 | Blackened grid-fin steel',
        )

    elif _r2_re.search(
        r'stainless|booster.?steel|tank.?steel|booster.?skin|'
        r'brushed.?steel|304l|tank.?skin|steel.?barrel',
        _r2_name,
    ):
        r2_soot(_r2_mat)

    elif _r2_re.search(
        r'nozzle.?lip|bell.?rim|raptor.?bell|nozzle.?exterior',
        _r2_name,
    ):
        r2_tint_base(
            _r2_mat,
            (0.46, 0.38, 0.31),
            'R2 | Heat-darkened engine alloy',
        )


# ------------------------------------------------------------------------
# Refine the existing left-facing grid fins in physical 3D space.
# Each individual assembly retains its original waffle geometry.
# ------------------------------------------------------------------------

bpy.context.view_layer.update()

_r2_vehicle_objects = [
    o for o in scene.objects
    if o.type == 'MESH' and len(o.data.vertices)
]

_r2_fin_groups = [[], []]

for _r2_obj in _r2_vehicle_objects:
    _r2_labels = ' '.join(
        [_r2_obj.name, _r2_obj.data.name]
        + [s.material.name for s in _r2_obj.material_slots if s.material]
    ).lower()

    if not _r2_re.search(
        r'grid[\s_.-]*fin|waffle|aerodynamic.?fin|fin.?lattice',
        _r2_labels,
    ):
        continue

    _r2_world = r2_world_vertices(_r2_obj)
    _r2_uvs = r2_uv_many(_r2_world)
    _r2_lo = _r2_uvs.min(axis=0)
    _r2_hi = _r2_uvs.max(axis=0)
    _r2_mid = 0.5*(_r2_lo+_r2_hi)

    # Avoid moving a merged vehicle mesh that merely shares a fin material.
    if (_r2_hi-_r2_lo).max() > 112.0:
        continue

    if 712.0 <= _r2_mid[0] <= 818.0:
        if 277.0 <= _r2_mid[1] < 367.0:
            _r2_fin_groups[0].append((_r2_obj, _r2_world))
        elif 367.0 <= _r2_mid[1] < 449.0:
            _r2_fin_groups[1].append((_r2_obj, _r2_world))


for _r2_i, (_r2_group, _r2_target, _r2_scale) in enumerate((
    (_r2_fin_groups[0], (784.0, 336.0), 0.79),
    (_r2_fin_groups[1], (765.0, 392.0), 0.87),
)):
    if not _r2_group:
        print(
            'R2 | Grid fin %d is merged or unnamed; '
            'retaining the original geometry and material refinement.'
            % (_r2_i+1)
        )
        continue

    _r2_all = _r2_np.concatenate([w for _, w in _r2_group])
    _r2_center = 0.5*(
        _r2_all.min(axis=0)+_r2_all.max(axis=0)
    )

    _r2_depth = float(_r2_center @ _R2_F_NP)

    _r2_new_center = _r2_array(
        at_forward(_r2_target[0], _r2_target[1], _r2_depth)
    )

    _r2_delta = _r2_new_center-_r2_center

    if _r2_np.linalg.norm(_r2_delta) > 4.0:
        print('R2 | Skipping implausible fin displacement', _r2_i)
        continue

    for _r2_obj, _r2_world in _r2_group:
        r2_write_world_vertices(
            _r2_obj,
            (_r2_world-_r2_center)*_r2_scale + _r2_new_center,
        )

    _r2_c = Vector(_r2_new_center.tolist())
    _r2_radial = _r2_c-Z*_r2_c.z

    if _r2_radial.length > 4.48:
        _r2_root = (
            _r2_radial.normalized()*4.43 + Z*_r2_c.z
        )
        _r2_outer = (
            _r2_radial.normalized()
            * max(4.52, _r2_radial.length-0.52)
            + Z*_r2_c.z
        )

        r2_beam(
            'R2 | Grid-fin actuator root %02d' % (_r2_i+1),
            _r2_root, _r2_outer, 0.185, R2_FIN,
        )

    report_landmark(
        'R2 grid fin %d' % (_r2_i+1),
        _r2_c,
    )


# A solid, tapered carbon-ceramic aft chine with a recessed hinge.
# All faces have physical thickness and remain visible in orbit views.

_r2_flap_top = at_forward(784.0, 219.0, -1.65).z
_r2_flap_bottom = at_forward(784.0, 293.0, -1.65).z

if _r2_flap_top < _r2_flap_bottom:
    _r2_flap_top, _r2_flap_bottom = (
        _r2_flap_bottom, _r2_flap_top
    )

_r2_flap_height = _r2_flap_top-_r2_flap_bottom

if 2.0 < _r2_flap_height < 24.0:
    _r2_profile = (
        (-3.86, 0.99),
        (-4.25, 0.94),
        (-4.86, 0.74),
        (-5.06, 0.22),
        (-4.76, 0.04),
        (-3.86, 0.00),
    )

    _r2_flap_verts = []

    for _r2_f in (-1.88, -1.53):
        for _r2_h, _r2_t in _r2_profile:
            _r2_flap_verts.append(
                P(
                    _r2_h, _r2_f,
                    _r2_flap_bottom+_r2_t*_r2_flap_height,
                )
            )

    _r2_n = len(_r2_profile)
    _r2_faces = [
        tuple(reversed(range(_r2_n))),
        tuple(range(_r2_n, 2*_r2_n)),
    ]

    for _r2_i in range(_r2_n):
        _r2_j = (_r2_i+1) % _r2_n
        _r2_faces.append((
            _r2_i, _r2_j, _r2_j+_r2_n, _r2_i+_r2_n,
        ))

    _r2_flap = r2_mesh_object(
        'R2 | Port aft flap ceramic leading edge',
        _r2_flap_verts,
        _r2_faces,
        R2_TPS,
    )

    import bmesh as _r2_bmesh

    _r2_bm = _r2_bmesh.new()
    _r2_bm.from_mesh(_r2_flap.data)
    _r2_bmesh.ops.recalc_face_normals(
        _r2_bm, faces=list(_r2_bm.faces)
    )
    _r2_bm.to_mesh(_r2_flap.data)
    _r2_bm.free()

    _r2_bevel = _r2_flap.modifiers.new(
        'Ceramic edge highlight', 'BEVEL'
    )
    _r2_bevel.width = 0.038
    _r2_bevel.segments = 2

    r2_beam(
        'R2 | Port aft flap hinge',
        P(-4.04, -1.90, _r2_flap_bottom+0.12),
        P(-4.04, -1.90, _r2_flap_top-0.12),
        0.065, R2_FIN,
    )


# ------------------------------------------------------------------------
# Locate existing nozzle exit rings from real horizontal mesh edge loops.
# Nothing here replaces the original 33-engine assembly.
# ------------------------------------------------------------------------

_R2_EXIT_Z = float(at_forward(859.0, 916.0, 0.0).z)


def r2_find_bells(objects, estimate):
    candidates = []

    for obj in objects:
        labels = ' '.join(
            [obj.name, obj.data.name]
            + [s.material.name for s in obj.material_slots if s.material]
        ).lower()

        if not _r2_re.search(
            r'raptor|bell|nozzle|engine|combustion|throat',
            labels,
        ):
            continue

        mesh = obj.data

        if len(mesh.edges) < 8:
            continue

        world = r2_world_vertices(obj)

        if (
            world[:, 2].min() > estimate+5.0
            or world[:, 2].max() < estimate-5.0
        ):
            continue

        edges = _r2_np.empty(
            len(mesh.edges)*2, dtype=_r2_np.int32
        )
        mesh.edges.foreach_get('vertices', edges)
        edges = edges.reshape((-1, 2))

        z0 = world[edges[:, 0], 2]
        z1 = world[edges[:, 1], 2]

        valid = (
            (_r2_np.abs(z0-z1) < 0.002)
            & (_r2_np.abs(z0-estimate) < 5.0)
        )

        graph = {}

        for a, b in edges[valid]:
            a, b = int(a), int(b)
            graph.setdefault(a, []).append(b)
            graph.setdefault(b, []).append(a)

        seen = set()

        for start in graph:
            if start in seen:
                continue

            stack = [start]
            component = []

            while stack:
                k = stack.pop()
                if k in seen:
                    continue

                seen.add(k)
                component.append(k)
                stack.extend(j for j in graph[k] if j not in seen)

            if not 8 <= len(component) <= 160:
                continue

            pts = world[component]
            xy = pts[:, :2]

            # Algebraic circle fit, followed by a radial residual test.
            design = _r2_np.column_stack((
                2*xy[:, 0],
                2*xy[:, 1],
                _r2_np.ones(len(xy)),
            ))

            try:
                solution = _r2_np.linalg.lstsq(
                    design,
                    (xy*xy).sum(axis=1),
                    rcond=None,
                )[0]
            except _r2_np.linalg.LinAlgError:
                continue

            center = solution[:2]
            distance = _r2_np.linalg.norm(xy-center, axis=1)
            radius = float(_r2_np.median(distance))

            if not 0.28 <= radius <= 0.89:
                continue

            if float(_r2_np.std(distance)) > 0.035*radius:
                continue

            if _r2_np.linalg.norm(center) > 4.30:
                continue

            candidates.append((
                float(pts[:, 2].mean()),
                float(center[0]), float(center[1]), radius,
            ))

    candidates.sort(key=lambda q: (q[0], -q[3]))

    distinct = []

    for candidate in candidates:
        z, x, y, radius = candidate

        if any(
            (x-q[1])**2 + (y-q[2])**2 < 0.30**2
            for q in distinct
        ):
            continue

        distinct.append(candidate)

    return distinct


_r2_bells = r2_find_bells(_r2_vehicle_objects, _R2_EXIT_Z)

if len(_r2_bells) == 33:
    _R2_EXIT_Z = float(_r2_np.median([q[0] for q in _r2_bells]))

    _r2_lip_verts = []
    _r2_lip_faces = []
    _r2_hot_verts = []
    _r2_hot_faces = []

    _r2_segments = 24

    for _r2_z, _r2_x, _r2_y, _r2_r in _r2_bells:
        _r2_start = len(_r2_lip_verts)

        for _r2_radius, _r2_zoffset in (
            (_r2_r*1.014, 0.035),
            (_r2_r*1.014, -0.034),
            (_r2_r*0.888, -0.034),
            (_r2_r*0.888, 0.035),
        ):
            for _r2_i in range(_r2_segments):
                _r2_a = 2.0*pi*_r2_i/_r2_segments
                _r2_lip_verts.append((
                    _r2_x+_r2_radius*cos(_r2_a),
                    _r2_y+_r2_radius*sin(_r2_a),
                    _r2_z+_r2_zoffset,
                ))

        for _r2_ring in range(4):
            _r2_next = (_r2_ring+1) % 4

            for _r2_i in range(_r2_segments):
                _r2_j = (_r2_i+1) % _r2_segments
                _r2_lip_faces.append((
                    _r2_start+_r2_ring*_r2_segments+_r2_i,
                    _r2_start+_r2_ring*_r2_segments+_r2_j,
                    _r2_start+_r2_next*_r2_segments+_r2_j,
                    _r2_start+_r2_next*_r2_segments+_r2_i,
                ))

        _r2_start = len(_r2_hot_verts)

        for _r2_i in range(_r2_segments):
            _r2_a = 2.0*pi*_r2_i/_r2_segments
            _r2_hot_verts.append((
                _r2_x+_r2_r*0.84*cos(_r2_a),
                _r2_y+_r2_r*0.84*sin(_r2_a),
                _r2_z+0.055,
            ))

        _r2_hot_faces.append(
            tuple(reversed(range(
                _r2_start, _r2_start+_r2_segments
            )))
        )

    r2_mesh_object(
        'R2 | 33 Raptor dark annular nozzle lips',
        _r2_lip_verts, _r2_lip_faces, R2_LIP,
    )

    r2_mesh_object(
        'R2 | 33 recessed incandescent throats',
        _r2_hot_verts, _r2_hot_faces, R2_HOT,
    )

    print('R2 | Confirmed 33 individual Raptor exit rings')

else:
    print(
        'R2 | Found %d candidate nozzle centers. '
        'Preserving the original engine geometry.'
        % len(_r2_bells)
    )


# ============================================================================
# ROUND 2 | TOWER STRUCTURAL REGISTRATION
# ============================================================================

CROWN_TOP = 122.0
CROWN_BOTTOM = 107.0
TOWER_WIDTH = 12.5
HALF_TOWER = TOWER_WIDTH*0.5

crown_anchor = at_height(1075.0, 296.0, CROWN_TOP)

A = (H*0.807 + F*0.590552).normalized()
B = (-H*0.590552 + F*0.807).normalized()

NEAR_CORNER = crown_anchor - Z*CROWN_TOP - A*2.0
TOWER_CENTER = NEAR_CORNER + (A+B)*HALF_TOWER


def T(u, v, z):
    return TOWER_CENTER + A*u + B*v + Z*z


# Fit a single physical tower footprint and a constant structural rake.
# The same affine transform is applied to every column, rail, crossbrace,
# platform, crown member and subsequent carriage anchor.
#
# The constraints are approximate column centerlines read from the
# supplied 1536 x 1024 reference. No per-view geometry is generated.

_R2_RAW_NEAR = NEAR_CORNER.copy()
_R2_RAW_CENTER = TOWER_CENTER.copy()
_R2_RAW_A = A.copy()
_R2_RAW_B = B.copy()
_R2_RAW_TOWER_WIDTH = TOWER_WIDTH

_R2_TOWER_TARGETS = (
    # corner, reference scanline, target x, relative weight
    (0,  304.0, 1073.0, 1.40),
    (0,  605.0, 1107.0, 1.15),
    (0, 1018.0, 1149.0, 1.45),

    (1,  344.0, 1178.0, 1.20),
    (1,  650.0, 1216.0, 1.10),
    (1, 1018.0, 1270.0, 1.40),

    (2,  394.0,  981.0, 1.15),
    (2,  680.0, 1024.0, 1.05),
    (2, 1018.0, 1068.0, 1.40),
)


def r2_tower_basis(params):
    shift_h, shift_f, width_factor, theta, rake_h, rake_f = params

    aa = _R2_RAW_A*cos(theta)+_R2_RAW_B*sin(theta)
    bb = -_R2_RAW_A*sin(theta)+_R2_RAW_B*cos(theta)

    near = _R2_RAW_NEAR + H*shift_h + F*shift_f
    rake = H*rake_h + F*rake_f

    return near, aa, bb, width_factor, rake


def r2_tower_map(point, params):
    near, aa, bb, width_factor, rake = r2_tower_basis(params)

    point = Vector(point)
    relative = point-_R2_RAW_NEAR

    return (
        near
        + aa*(relative.dot(_R2_RAW_A)*width_factor)
        + bb*(relative.dot(_R2_RAW_B)*width_factor)
        + Z*point.z
        + rake*(CROWN_TOP-point.z)
    )


def r2_column_x(params, corner, scanline):
    foot = _R2_RAW_NEAR.copy()

    if corner == 1:
        foot += _R2_RAW_A*_R2_RAW_TOWER_WIDTH
    elif corner == 2:
        foot += _R2_RAW_B*_R2_RAW_TOWER_WIDTH

    a = r2_uv(r2_tower_map(foot+Z*CROWN_TOP, params))
    b = r2_uv(r2_tower_map(foot+Z*15.0, params))

    dy = b[1]-a[1]
    if abs(dy) < 0.001:
        return a[0]

    return a[0]+(b[0]-a[0])*(scanline-a[1])/dy


def r2_tower_residual(params):
    errors = [
        (r2_column_x(params, corner, y)-x)*weight
        for corner, y, x, weight in _R2_TOWER_TARGETS
    ]

    # Structural regularization prevents excessive skew or footprint changes.
    errors.extend((
        params[0]*2.1,
        params[1]*3.5,
        (params[2]-1.055)*65.0,
        params[3]*125.0,
        (params[4]+0.066)*105.0,
        params[5]*190.0,
    ))

    return _r2_np.asarray(errors, dtype=_r2_np.float64)


_r2_params = _r2_np.asarray(
    (1.05, 0.0, 1.055, -0.018, -0.066, 0.0),
    dtype=_r2_np.float64,
)

_r2_lower = _r2_np.asarray(
    (-1.5, -2.0, 0.94, -0.125, -0.105, -0.035)
)
_r2_upper = _r2_np.asarray(
    (3.0, 2.0, 1.18, 0.125, -0.020, 0.035)
)

_r2_steps = (0.030, 0.030, 0.002, 0.002, 0.0007, 0.0007)

for _r2_iteration in range(14):
    _r2_base_error = r2_tower_residual(_r2_params)
    _r2_jacobian = []

    for _r2_k, _r2_eps in enumerate(_r2_steps):
        _r2_plus = _r2_params.copy()
        _r2_minus = _r2_params.copy()

        _r2_plus[_r2_k] += _r2_eps
        _r2_minus[_r2_k] -= _r2_eps

        _r2_jacobian.append(
            (
                r2_tower_residual(_r2_plus)
                - r2_tower_residual(_r2_minus)
            )/(2.0*_r2_eps)
        )

    _r2_jacobian = _r2_np.column_stack(_r2_jacobian)

    _r2_update = _r2_np.linalg.lstsq(
        _r2_jacobian,
        -_r2_base_error,
        rcond=None,
    )[0]

    _r2_trial = _r2_np.clip(
        _r2_params+0.82*_r2_update,
        _r2_lower,
        _r2_upper,
    )

    if (
        _r2_np.linalg.norm(r2_tower_residual(_r2_trial))
        >= _r2_np.linalg.norm(_r2_base_error)
    ):
        break

    _r2_params = _r2_trial

_R2_TOWER_PARAMS = tuple(float(v) for v in _r2_params)

print(
    'R2 | Tower fit [H, F, width, yaw, H rake, F rake]:',
    tuple(round(v, 5) for v in _R2_TOWER_PARAMS),
)

print(
    'R2 | Horizontal structural rake:',
    round(_r2_math.degrees(
        _r2_math.atan(_R2_TOWER_PARAMS[4])
    ), 3),
    'degrees',
)

_R2_BEFORE_TOWER = {
    obj.as_pointer() for obj in scene.objects
}


report_landmark('Tower crown anchor', crown_anchor)

print('Tower center:', tuple(round(v, 3) for v in TOWER_CENTER))


tower_columns = Geometry()

for su in (-1, 1):
    for sv in (-1, 1):
        u = su*HALF_TOWER
        v = sv*HALF_TOWER

        tower_columns.box(
            T(u, v, 60.65),
            A*0.745, B*0.745, Z*60.65,
            TOWER_PAINT
        )

        for side in (-1, 1):
            tower_columns.box(
                T(u+side*0.69, v, 60.6),
                A*0.080, B*0.79, Z*60.6,
                TOWER_PAINT
            )

        for z in [10.7*i for i in range(1, 12)]:
            if z > 121.5:
                continue

            tower_columns.box(
                T(u, v, z),
                A*0.815, B*0.815, Z*0.118,
                TOWER_DARK
            )

            for da in (-0.52, 0.52):
                for db in (-0.52, 0.52):
                    tower_columns.rod(
                        T(u+da, v+db, z-0.16),
                        T(u+da, v+db, z+0.16),
                        0.052, WELD, 6
                    )

tower_columns.build('Mechazilla | Four box-section corner columns', C_TOWER)


tower_lattice = Geometry()

corners = [
    (-HALF_TOWER, -HALF_TOWER),
    (HALF_TOWER, -HALF_TOWER),
    (HALF_TOWER, HALF_TOWER),
    (-HALF_TOWER, HALF_TOWER)
]

bay_levels = [0.0, 10.7, 21.4, 32.1, 42.8, 53.5,
              64.2, 74.9, 85.6, 96.3, 107.0, 114.0, 121.0]

for k in range(len(bay_levels)-1):
    z0 = bay_levels[k]
    z1 = bay_levels[k+1]
    mid = (z0+z1)*0.5

    for face in range(4):
        c0 = corners[face]
        c1 = corners[(face+1) % 4]

        p0 = T(c0[0], c0[1], z0)
        p1 = T(c1[0], c1[1], z0)
        p2 = T(c0[0], c0[1], z1)
        p3 = T(c1[0], c1[1], z1)

        direction = (p1-p0).normalized()
        normal = direction.cross(Z).normalized()

        tower_lattice.beam(
            p2, p3, 0.46, 0.56,
            TOWER_PAINT
        )

        tower_lattice.beam(
            p2-Z*0.39, p3-Z*0.39,
            0.23, 0.16, TOWER_DARK
        )

        bottom_mid = (p0+p1)*0.5
        upper_mid = (p2+p3)*0.5
        center = (p0+p1+p2+p3)*0.25

        if k < 10:
            tower_lattice.beam(
                p0+Z*0.42, p3-Z*0.39,
                0.36, 0.43, TOWER_PAINT, normal
            )

            tower_lattice.beam(
                p1+Z*0.42+normal*0.12,
                p2-Z*0.39+normal*0.12,
                0.34, 0.40, TOWER_PAINT, normal
            )

            tower_lattice.beam(
                bottom_mid+Z*0.27,
                center-Z*0.19,
                0.21, 0.25, TOWER_DARK, normal
            )

            tower_lattice.beam(
                center+Z*0.19,
                upper_mid-Z*0.26,
                0.22, 0.23, TOWER_PAINT, normal
            )
        else:
            tower_lattice.beam(
                p0+Z*0.35, upper_mid-Z*0.23,
                0.33, 0.38, TOWER_PAINT, normal
            )
            tower_lattice.beam(
                p1+Z*0.35, upper_mid-Z*0.23,
                0.33, 0.38, TOWER_PAINT, normal
            )

        tower_lattice.box(
            center,
            direction*0.47,
            normal*0.11,
            Z*0.40,
            TOWER_DARK
        )

        for p in (p0, p1, p2, p3):
            toward = (center-p).normalized()

            tower_lattice.beam(
                p+toward*0.3,
                p+toward*1.58,
                0.47, 0.14,
                TOWER_DARK, normal
            )

    if k % 2 == 0:
        tower_lattice.beam(
            T(-5.65, -5.65, z1-0.16),
            T(5.65, 5.65, z1-0.16),
            0.25, 0.25, TOWER_DARK
        )

        tower_lattice.beam(
            T(-5.65, 5.65, z1-0.16),
            T(5.65, -5.65, z1-0.16),
            0.25, 0.25, TOWER_DARK
        )

tower_lattice.build('Mechazilla | Stacked X-braced lattice bays', C_TOWER)


# Interior elevator cage, stair flights, platforms and utility risers.

interior = Geometry()

for u in (-2.0, 1.8):
    for v in (-1.9, 1.9):
        interior.beam(
            T(u, v, 0.5), T(u, v, 119.5),
            0.24, 0.28, TOWER_DARK
        )

for k in range(21):
    z0 = 1.2 + k*5.35
    z1 = z0+5.35

    if z1 >= 119.5:
        break

    side = 1 if k % 2 == 0 else -1

    interior.box(
        T(0.0, 0.0, z0),
        A*2.44, B*2.29, Z*0.087,
        TOWER_DARK
    )

    for u in (-1.78, 1.78):
        interior.beam(
            T(u, -1.85*side, z0),
            T(u, 1.85*side, z1),
            0.15, 0.18,
            TOWER_RUST
        )

    for j in range(13):
        t = (j+0.5)/13
        interior.box(
            T(0.15, side*(-1.85+3.7*t), z0+5.35*t),
            A*1.29, B*0.155, Z*0.036,
            TOWER_DARK
        )

    for s in (-1, 1):
        interior.rod(
            T(s*1.43, -1.85*side, z0+0.98),
            T(s*1.43, 1.85*side, z1+0.98),
            0.039, YELLOW, 6
        )

for u, v, radius, mat in (
    (3.60, 3.93, 0.47, PIPE),
    (4.67, 3.88, 0.34, PIPE),
    (3.25, 5.13, 0.21, TOWER_DARK),
    (-3.72, 3.82, 0.38, PIPE),
    (-4.65, 3.66, 0.30, TOWER_RUST),
    (4.72, -3.63, 0.18, PIPE)
):
    interior.rod(
        T(u, v, 0.0), T(u, v, 117.4),
        radius, mat, 16
    )

    for j in range(21):
        z = 2.1 + 5.35*j

        interior.rod(
            T(u, v, z-0.058),
            T(u, v, z+0.058),
            radius*1.17, WELD, 12
        )

for k in range(10):
    z = 10.7*(k+1)

    for side in (-1, 1):
        interior.box(
            T(side*4.76, 0, z-0.16),
            A*1.18, B*5.27, Z*0.095,
            TOWER_DARK
        )

        for j in range(7):
            v = -4.95 + 1.65*j

            interior.rod(
                T(side*3.79, v, z),
                T(side*3.79, v, z+1.04),
                0.034, YELLOW, 6
            )

        interior.rod(
            T(side*3.79, -4.95, z+1.04),
            T(side*3.79, 4.95, z+1.04),
            0.037, YELLOW, 6
        )

    for u in (-4.3, 4.3):
        interior.box(
            T(u, -3.45, z-0.72),
            A*0.21, B*0.18, Z*0.10,
            WORK_LIGHT
        )

interior.build('Mechazilla | Elevator, stairs and cryogenic risers', C_DETAIL)


# ============================================================================
# CORRUGATED CROWN, ROOF AND LIGHTNING PROTECTION
# ============================================================================

crown = Geometry()

# The large closed west wall is backed by an actual inner service enclosure.

crown.box(
    T(-6.40, 0.0, 114.45),
    A*0.12, B*6.37, Z*7.33,
    CROWN_METAL
)

for i in range(52):
    v = -6.29 + 12.58*i/51

    crown.box(
        T(-6.56, v, 114.45),
        A*0.071, B*0.050, Z*7.34,
        CROWN_METAL if i % 4 else WELD
    )

for z in (107.10, 109.50, 118.95, 121.65):
    crown.beam(
        T(-6.73, -6.40, z),
        T(-6.73, 6.40, z),
        0.21, 0.24, TOWER_PAINT
    )

for v in (-6.22, -3.15, 0.0, 3.15, 6.22):
    crown.beam(
        T(-6.70, v, 107.18),
        T(-6.70, v, 121.73),
        0.13, 0.17, TOWER_DARK
    )

crown.box(
    T(0, 0, 121.52),
    A*6.52, B*6.55, Z*0.19,
    TOWER_PAINT
)

for i in range(12):
    u = -5.9+i*1.075

    crown.beam(
        T(u, -6.4, 120.80),
        T(u, 6.4, 120.80),
        0.21, 0.49, TOWER_DARK
    )

for side in range(4):
    p0 = corners[side]
    p1 = corners[(side+1) % 4]

    a = T(p0[0], p0[1], 121.82)
    b = T(p1[0], p1[1], 121.82)

    for dz in (0.48, 1.06):
        crown.rod(a+Z*dz, b+Z*dz, 0.042, TOWER_DARK, 7)

    for i in range(12):
        p = a.lerp(b, i/11)
        crown.rod(p, p+Z*1.10, 0.047, TOWER_DARK, 7)

# Upper machinery overhang and crown reference corner.

crown.beam(
    T(-HALF_TOWER, -HALF_TOWER, 121.75),
    crown_anchor,
    0.53, 0.54, TOWER_PAINT
)

crown.box(
    crown_anchor-Z*0.33,
    A*0.52, B*0.63, Z*0.33,
    TOWER_DARK
)

for side in (-1, 1):
    p = crown_anchor+B*(0.43*side)

    crown.rod(
        p-Z*0.05, p+Z*1.32,
        0.048, TOWER_DARK, 7
    )

    crown.rod(
        p+Z*1.32,
        p-A*1.03+Z*1.32,
        0.045, TOWER_DARK, 7
    )

crown.rod(
    crown_anchor+B*0.29+Z*0.35,
    crown_anchor+B*0.29+Z*2.45,
    0.043, WELD, 7
)

crown.rod(
    crown_anchor+B*0.29+Z*2.44,
    crown_anchor+B*0.29+Z*2.61,
    0.072, RED_LIGHT, 8
)

for v in (-3.64, 3.64):
    crown.box(
        T(1.0, v, 119.78),
        A*2.40, B*0.81, Z*0.63,
        TOWER_DARK
    )

    for u in (-0.6, 2.6):
        crown.rod(
            T(u, v-0.87, 119.72),
            T(u, v+0.87, 119.72),
            0.45, WELD, 16
        )

crown.build('Mechazilla | Corrugated crown and roof equipment', C_TOWER)


# ============================================================================
# CARRIAGE, CHOPSTICK TRUSSES AND HYDRAULICS
# ============================================================================

# ============================================================================
# ROUND 2 | REGISTER COMPLETE TOWER AND REBIND ITS ATTACHMENTS
# ============================================================================

bpy.context.view_layer.update()

_r2_origin = r2_tower_map(Vector((0, 0, 0)), _R2_TOWER_PARAMS)

_r2_columns = [
    r2_tower_map(Vector(axis), _R2_TOWER_PARAMS)-_r2_origin
    for axis in (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
]

_r2_linear = _R2Matrix(_r2_columns).transposed()
_R2_TOWER_MATRIX = _r2_linear.to_4x4()
_R2_TOWER_MATRIX.translation = _r2_origin

_r2_tower_meshes = 0
_r2_tower_materials = set()

for _r2_obj in list(scene.objects):
    if _r2_obj.as_pointer() in _R2_BEFORE_TOWER:
        continue

    if _r2_obj.type not in {'MESH', 'CURVE'}:
        continue

    if _r2_obj.data.users > 1:
        _r2_obj.data = _r2_obj.data.copy()

    _r2_local_matrix = (
        _r2_obj.matrix_world.inverted_safe()
        @ _R2_TOWER_MATRIX
        @ _r2_obj.matrix_world
    )

    _r2_obj.data.transform(_r2_local_matrix)

    if _r2_obj.type == 'MESH':
        _r2_obj.data.update()
        _r2_tower_meshes += 1

    for _r2_slot in _r2_obj.material_slots:
        if _r2_slot.material:
            _r2_tower_materials.add(_r2_slot.material)

assert _r2_tower_meshes > 0, 'No tower geometry was registered'

# Shared vehicle materials retain their original response.
_r2_vehicle_mats = {
    slot.material
    for obj in _r2_vehicle_objects
    for slot in obj.material_slots
    if slot.material is not None
}

for _r2_mat in _r2_tower_materials-_r2_vehicle_mats:
    if _r2_re.search(
        r'steel|tower|truss|galvan|structur|column|metal|iron',
        _r2_mat.name.lower(),
    ):
        r2_tint_base(
            _r2_mat,
            (0.68, 0.625, 0.59),
            'R2 | Weathered tower steel',
        )

        _r2_bsdf = r2_principled(_r2_mat)
        if _r2_bsdf:
            _r2_rough = _r2_bsdf.inputs.get('Roughness')

            if _r2_rough is not None and not _r2_rough.is_linked:
                _r2_rough.default_value = min(
                    0.47,
                    max(0.27, _r2_rough.default_value),
                )


(
    _r2_registered_near,
    A,
    B,
    _r2_width_factor,
    _R2_TOWER_RAKE,
) = r2_tower_basis(_R2_TOWER_PARAMS)

NEAR_CORNER = r2_tower_map(_R2_RAW_NEAR, _R2_TOWER_PARAMS)
TOWER_CENTER = r2_tower_map(_R2_RAW_CENTER, _R2_TOWER_PARAMS)

crown_anchor = r2_tower_map(crown_anchor, _R2_TOWER_PARAMS)

TOWER_WIDTH = _R2_RAW_TOWER_WIDTH*_r2_width_factor
HALF_TOWER = TOWER_WIDTH*0.5


def T(u, v, z):
    # Original dimensional coordinates remain valid for all later
    # carriage, hydraulic and light attachment calls.
    return r2_tower_map(
        _R2_RAW_CENTER+_R2_RAW_A*u+_R2_RAW_B*v+Z*z,
        _R2_TOWER_PARAMS,
    )

# ========================================================================
# ROUND 3 | COMMON THREE-DIMENSIONAL TOWER REGISTRATION
# ========================================================================

_R3_ORIGINAL_T = T
_R3_TOWER_TRANSLATION = -1.38 * H
_R3_TOWER_WIDTH_FACTOR = 1.048

def T(u, v, z):
    return (
        _R3_ORIGINAL_T(
            u * _R3_TOWER_WIDTH_FACTOR,
            v * _R3_TOWER_WIDTH_FACTOR,
            z,
        )
        + _R3_TOWER_TRANSLATION
    )

assert abs(
    (
        T(0.0, 0.0, 100.0)
        - _R3_ORIGINAL_T(0.0, 0.0, 100.0)
    ).length - 1.38
) < 0.0001



print('R2 | Registered tower meshes:', _r2_tower_meshes)

for _r2_i in range(3):
    print(
        'R2 | Tower column %d projected x at y=1018:' % _r2_i,
        round(r2_column_x(_R2_TOWER_PARAMS, _r2_i, 1018.0), 2),
    )


# ============================================================================
# ROUND 2 | CLOSELY PAIRED CANTILEVERED CHOPSTICKS
# ============================================================================

# Each arm clears the approximately 4.5 m radius vehicle. The rear arm
# has its own elevated carriage bearing and a real spatial separation.
# Both arms are permanent geometry in the same scene.

_R2_ARM_CLEARANCE = 5.72

TIP_FRONT = at_forward(772.0, 412.0, -_R2_ARM_CLEARANCE)
TIP_REAR = at_forward(778.0, 417.0, _R2_ARM_CLEARANCE)

FRONT_PIVOT = at_forward(1009.0, 459.0, 5.15)
REAR_PIVOT = at_forward(1017.0, 466.0, 14.15)

report_landmark('R2 front chopstick tip', TIP_FRONT)
report_landmark('R2 rear chopstick tip', TIP_REAR)
report_landmark('R2 front carriage bearing', FRONT_PIVOT)
report_landmark('R2 rear carriage bearing', REAR_PIVOT)

assert TIP_FRONT.dot(F) < -4.5
assert TIP_REAR.dot(F) > 4.5

carriage = Geometry()

carriage_points = (
    FRONT_PIVOT,
    REAR_PIVOT,
    T(-6.94, 4.42, REAR_PIVOT.z),
    T(-6.94, -4.42, FRONT_PIVOT.z),
)

for i in range(4):
    p = carriage_points[i]
    q = carriage_points[(i+1) % 4]

    for dz in (-15.0, -9.1, -3.7, 0.0, 2.0):
        carriage.beam(
            p+Z*dz, q+Z*dz,
            0.53, 0.64, TOWER_DARK
        )

    carriage.beam(
        p-Z*15.0, p+Z*2.15,
        0.74, 0.87, TOWER_DARK
    )

    for z0, z1 in ((-15, -9.1), (-9.1, -3.7), (-3.7, 0)):
        carriage.beam(
            p+Z*z0, q+Z*z1,
            0.28, 0.35, TOWER_RUST
        )

        carriage.beam(
            q+Z*z0, p+Z*z1,
            0.26, 0.31, TOWER_DARK
        )

for p in (FRONT_PIVOT, REAR_PIVOT):
    carriage.rod(
        p-Z*1.27, p+Z*1.27,
        0.76, WELD, 24
    )

    carriage.rod(
        p-Z*0.23, p+Z*0.23,
        0.89, DARK_STEEL, 24
    )

    for z in (-0.9, 0.9):
        carriage.rod(
            p+Z*(z-0.09), p+Z*(z+0.09),
            0.84, POLISHED, 20
        )

for v in (-5.45, 5.45):
    p = T(-7.23, v, 77.0)

    carriage.beam(
        p-Z*8.15, p+Z*12.24,
        0.47, 0.62, TOWER_DARK
    )

    for dz in (-6.8, -3.2, 1.0, 5.0, 9.0):
        carriage.rod(
            p+A*0.21+Z*dz,
            p-A*0.61+Z*dz,
            0.52, WELD, 16
        )

        carriage.rod(
            p-A*0.61+Z*dz,
            p-A*0.77+Z*dz,
            0.25, POLISHED, 12
        )

carriage.build('Mechazilla | Sliding launch carriage', C_MECH)


def make_arm(name, tip, pivot, side):
    arm = Geometry()

    tip = Vector(tip)
    pivot = Vector(pivot)

    is_rear = tip.dot(F) > 0.0
    sign = 1.0 if is_rear else -1.0

    # Keep the first chord clear of the booster and remove the tall
    # arched bridge present in Round 2.
    first_depth = sign*_R2_ARM_CLEARANCE

    mid_depth = (
        first_depth
        + (pivot.dot(F)-first_depth)*0.43
    )

    first = at_forward(
        886.0 if is_rear else 880.0,
        435.0 if is_rear else 429.0,
        first_depth,
    )

    mid = at_forward(
        956.0 if is_rear else 949.0,
        449.0 if is_rear else 443.0,
        mid_depth,
    )

    path = [tip, first, mid, pivot]

    path_lengths = [
        (path[i+1]-path[i]).length
        for i in range(3)
    ]

    total = sum(path_lengths)
    assert total > 1.0

    def path_point(t):
        distance = clamp(t)*total

        for i, length in enumerate(path_lengths):
            if distance <= length or i == len(path_lengths)-1:
                return path[i].lerp(
                    path[i+1],
                    clamp(distance/max(length, 1.0e-8)),
                )

            distance -= length

        return path[-1]

    def arm_frame(t):
        p = path_point(t)

        d = (
            path_point(min(1.0, t+0.006))
            - path_point(max(0.0, t-0.006))
        ).normalized()

        lateral = Z.cross(d).normalized()
        return p, d, lateral

    def ap(t, s, h):
        p, d, lateral = arm_frame(t)

        # A compact upper chord and substantial underslung web.
        half = 0.47+0.66*sqrt(max(0.0, t))

        depth = (
            0.76
            + 3.16*(sin(t*pi*0.77)**1.17)
            + 0.66*t
        )

        return p+lateral*half*s+Z*depth*h

    stations = [
        0.0, 0.083, 0.17, 0.26, 0.35,
        0.44, 0.54, 0.64, 0.74,
        0.84, 0.92, 1.0
    ]

    for i in range(len(stations)-1):
        a = stations[i]
        b = stations[i+1]

        for s in (-1, 1):
            arm.beam(
                ap(a, s, 0), ap(b, s, 0),
                0.25, 0.32, DARK_STEEL
            )

            arm.beam(
                ap(a, s, -1), ap(b, s, -1),
                0.23, 0.29, TOWER_DARK
            )

            arm.beam(
                ap(a, s, 0)+Z*0.21,
                ap(b, s, 0)+Z*0.21,
                0.12, 0.105, WELD
            )

            if i % 2 == 0:
                arm.beam(
                    ap(a, s, 0), ap(b, s, -1),
                    0.20, 0.26, TOWER_DARK
                )
            else:
                arm.beam(
                    ap(a, s, -1), ap(b, s, 0),
                    0.20, 0.26, TOWER_DARK
                )

            if i in (0, 2, 4, 6, 8, 10):
                arm.beam(
                    ap(a, s, -1), ap(a, s, 0),
                    0.17, 0.21, TOWER_RUST
                )

            arm.rod(
                ap(a, s*1.06, 0)+Z*0.31,
                ap(b, s*1.06, 0)+Z*0.31,
                0.036, PIPE, 7
            )

        arm.beam(
            ap(a, -1, 0), ap(a, 1, 0),
            0.18, 0.22, TOWER_DARK
        )

        arm.beam(
            ap(a, -1, -1), ap(a, 1, -1),
            0.16, 0.21, TOWER_DARK
        )

        arm.beam(
            ap(a, -1, 0), ap(b, 1, 0),
            0.129, 0.13, TOWER_RUST
        )

        if i >= 3:
            arm.beam(
                ap(a, 1, -1), ap(b, -1, -1),
                0.13, 0.14, DARK_STEEL
            )

    # Catch rail and sacrificial contact blocks.

    for i in range(12):
        a = i/12
        b = (i+1)/12

        arm.beam(
            ap(a, -side*0.85, 0)+Z*0.40,
            ap(b, -side*0.85, 0)+Z*0.40,
            0.18, 0.13, WELD
        )

        if i < 6:
            arm.beam(
                ap(a, -side*0.79, 0)+Z*0.51,
                ap(b, -side*0.79, 0)+Z*0.51,
                0.21, 0.075, YELLOW
            )

    p, d, lateral = arm_frame(0.01)

    arm.box(
        tip,
        d*0.31, lateral*0.65, Z*0.27,
        TOWER_DARK
    )

    for i in range(8):
        p = ap(0.07+i*0.108, 1.0, 0)

        arm.rod(
            p+Z*0.15,
            p+Z*0.68,
            0.026, WELD, 6
        )

    # Twin telescoping hydraulic rams with separate polished pistons.

    for sign in (-1, 1):
        high = ap(0.655, sign*0.73, -0.89)

        low = (
            pivot
            - Z*16.32
            + F*sign*0.76
            - H*0.81
        )

        joint = low.lerp(high, 0.60)

        arm.rod(
            low, joint,
            0.345, DARK_STEEL, 16
        )

        arm.rod(
            joint, high,
            0.229, POLISHED, 16
        )

        axis = (high-low).normalized()

        for distance in (0.35, 0.76, 1.26):
            arm.rod(
                low+axis*distance,
                low+axis*(distance+0.12),
                0.396, WELD, 14
            )

        arm.rod(
            joint-axis*0.145, joint+axis*0.145,
            0.39, TOWER_RUST, 16
        )

        arm.rod(
            high-F*0.36, high+F*0.36,
            0.29, DARK_STEEL, 12
        )

    for s in (-1, 1):
        hose_points = []

        for j in range(22):
            t = j/21
            p = ap(t, s*0.76, -0.89)
            p -= Z*(0.12 + 0.11*sin(t*9*pi)**2)
            hose_points.append(p)

        arm.polyline(hose_points, 0.055, RUBBER, 7)

    return arm.build(name, C_MECH)


make_arm(
    'Mechazilla | Front articulated catch arm',
    TIP_FRONT, FRONT_PIVOT, -1
)

make_arm(
    'Mechazilla | Rear articulated catch arm',
    TIP_REAR, REAR_PIVOT, 1
)


# ============================================================================
# ADDITIONAL TOWER CABLES, LOOMS AND EXTERNAL ACCESS
# ============================================================================

cables = Geometry()

for i in range(6):
    u = -6.99 - 0.075*i
    v = 4.12 + 0.13*i
    points = []

    for j in range(46):
        z = 3.0 + j*2.50
        p = T(u-0.062*sin(z*0.75+i), v, z)
        points.append(p)

    cables.polyline(points, 0.038, RUBBER, 6)

for i in range(4):
    p0 = T(-7.15, 4.05+i*0.28, 104.0)
    p1 = REAR_PIVOT + F*(0.4*i) + Z*0.52

    points = []

    for j in range(25):
        t = j/24
        p = p0.lerp(p1, t)
        p -= Z*(1.55+i*0.12)*4.0*t*(1.0-t)
        points.append(p)

    cables.polyline(points, 0.046, RUBBER, 7)

for k in range(8):
    z = 16.0+k*10.7
    p = T(6.94, -5.0, z)

    cables.box(
        p, A*0.54, B*1.09, Z*0.55,
        TOWER_DARK
    )

    for j in range(5):
        cables.rod(
            p-A*0.56+B*(-0.84+j*0.42)-Z*0.43,
            p-A*0.56+B*(-0.84+j*0.42)+Z*0.43,
            0.033, PIPE, 6
        )

cables.build('Mechazilla | External cable looms and equipment', C_DETAIL)


# ============================================================================
# PHYSICAL SKY AND SUNLIGHT
# ============================================================================

# ============================================================================
# ROUND 2 | LOAD-BEARING CHOPSTICK BRACES
# ============================================================================

# Two real spatial trusses. The forward tension triangle and the
# diagonal carriage compression member create the characteristic
# dark cantilever silhouette of the launch tower.

for _r2_rear, _r2_tip, _r2_pivot in (
    (False, TIP_FRONT, FRONT_PIVOT),
    (True, TIP_REAR, REAR_PIVOT),
):
    _r2_sign = 1.0 if _r2_rear else -1.0
    _r2_offset = 6.0 if _r2_rear else 0.0
    _r2_depth0 = _r2_sign*_R2_ARM_CLEARANCE

    def _r2_arm_anchor(u, v, t):
        depth = (
            _r2_depth0
            + (_r2_pivot.dot(F)-_r2_depth0)*t
        )
        return at_forward(
            u+_r2_offset, v+_r2_offset, depth
        )

    _r2_upper_a = _r2_arm_anchor(802, 418, 0.00)
    _r2_upper_b = _r2_arm_anchor(878, 429, 0.00)
    _r2_upper_c = _r2_arm_anchor(945, 443, 0.40)

    _r2_lower_a = _r2_arm_anchor(828, 487, 0.04)
    _r2_lower_b = _r2_arm_anchor(909, 497, 0.29)
    _r2_lower_c = _r2_arm_anchor(958, 510, 0.54)

    _r2_label = 'Rear' if _r2_rear else 'Front'

    for _r2_idx, (_r2_a, _r2_b, _r2_r) in enumerate((
        (_r2_upper_a, _r2_lower_a, 0.165),
        (_r2_lower_a, _r2_lower_b, 0.135),
        (_r2_lower_b, _r2_lower_c, 0.160),
        (_r2_lower_a, _r2_upper_b, 0.145),
        (_r2_upper_b, _r2_lower_b, 0.130),
        (_r2_lower_b, _r2_upper_c, 0.155),
        (_r2_upper_c, _r2_lower_c, 0.175),
        (_r2_lower_c, _r2_pivot, 0.210),
    )):
        r2_beam(
            'R2 | %s arm deep web %02d' % (_r2_label, _r2_idx),
            _r2_a, _r2_b, _r2_r, R2_TRUSS,
        )

    _r2_support = T(
        -6.74,
        4.0 if _r2_rear else -4.0,
        _r2_pivot.z-18.0,
    )

    r2_beam(
        'R2 | %s carriage compression brace' % _r2_label,
        _r2_lower_c,
        _r2_support,
        0.235,
        R2_TRUSS,
        segments=12,
    )

    r2_beam(
        'R2 | %s carriage return tie' % _r2_label,
        _r2_support,
        _r2_pivot,
        0.138,
        R2_TRUSS,
    )


# ============================================================================
# ROUND 2 | DIRECTIONAL GULF COAST SKY
# ============================================================================

world = bpy.data.worlds.new(
    'Gulf Coast | Deep cobalt and low amber sunlight'
)
world.use_nodes = True
scene.world = world

wn = world.node_tree.nodes
wl = world.node_tree.links
wn.clear()

wout = node(wn, 'ShaderNodeOutputWorld', 1080, 0)
bg = node(wn, 'ShaderNodeBackground', 850, 0)

SUN_ELEVATION = radians(12.0)
SUN_AZIMUTH = radians(-53.0)

sun_horizontal = (
    H*sin(SUN_AZIMUTH)+F*cos(SUN_AZIMUTH)
).normalized()

sun_direction = (
    sun_horizontal*cos(SUN_ELEVATION)
    + Z*sin(SUN_ELEVATION)
).normalized()

world_coord = node(wn, 'ShaderNodeTexCoord', -1180, 40)

world_normalize = node(
    wn, 'ShaderNodeVectorMath', -965, 40
)
world_normalize.operation = 'NORMALIZE'

# Generated world coordinates are the environment direction in Cycles.
wl.new(
    world_coord.outputs['Generated'],
    world_normalize.inputs[0],
)

world_sep = node(wn, 'ShaderNodeSeparateXYZ', -740, 210)
wl.new(world_normalize.outputs[0], world_sep.inputs[0])

# Use the physical elevations of the existing reference camera rays
# to position the gradient stops. The world remains direction-based
# for every camera, reflection and secondary ray.

_r2_low_sky = float(r2_ray(1450, 988).dot(Z))
_r2_high_sky = float(r2_ray(1450, 36).dot(Z))

_r2_low_sky = max(0.025, min(0.79, _r2_low_sky))
_r2_high_sky = max(
    _r2_low_sky+0.075,
    min(0.965, _r2_high_sky),
)

_r2_mid_sky = 0.5*(_r2_low_sky+_r2_high_sky)

atmosphere = ramp_node(
    wn, wl, world_sep.outputs['Z'],
    [
        (0.0, (0.180, 0.500, 0.885, 1.0)),
        (_r2_low_sky, (0.132, 0.464, 0.880, 1.0)),
        (_r2_mid_sky, (0.067, 0.342, 0.798, 1.0)),
        (_r2_high_sky, (0.0177, 0.191, 0.660, 1.0)),
        (1.0, (0.0082, 0.091, 0.372, 1.0)),
    ],
    -500, 220,
)

_sun_dot = node(wn, 'ShaderNodeVectorMath', -735, -120)
_sun_dot.operation = 'DOT_PRODUCT'
_sun_dot.inputs[1].default_value = tuple(sun_direction)
wl.new(world_normalize.outputs[0], _sun_dot.inputs[0])

_sun_haze = node(wn, 'ShaderNodeMapRange', -490, -120)
_sun_haze.clamp = True
_sun_haze.inputs['From Min'].default_value = 0.64
_sun_haze.inputs['From Max'].default_value = 0.999
_sun_haze.inputs['To Min'].default_value = 0.0
_sun_haze.inputs['To Max'].default_value = 0.335

wl.new(_sun_dot.outputs['Value'], _sun_haze.inputs['Value'])

sky_mix = _R3RGBAMix(node(wn, 'ShaderNodeMix', -180, 110))
sky_mix.blend_type = 'MIX'
sky_mix.inputs[2].default_value = (0.535, 0.655, 0.795, 1.0)

wl.new(_sun_haze.outputs[0], sky_mix.inputs[0])
wl.new(atmosphere, sky_mix.inputs[1])

# A muted lower hemisphere supplies a plausible reflected ground
# environment without an additive sky model or an emissive backdrop.

_ground_mask = node(wn, 'ShaderNodeMapRange', -450, -370)
_ground_mask.clamp = True
_ground_mask.inputs['From Min'].default_value = -0.18
_ground_mask.inputs['From Max'].default_value = 0.008
_ground_mask.inputs['To Min'].default_value = 0.0
_ground_mask.inputs['To Max'].default_value = 1.0

wl.new(world_sep.outputs['Z'], _ground_mask.inputs['Value'])

_ground_mix = _R3RGBAMix(node(wn, 'ShaderNodeMix', 80, 95))
_ground_mix.blend_type = 'MIX'
_ground_mix.inputs[1].default_value = (0.044, 0.064, 0.081, 1.0)

wl.new(_ground_mask.outputs[0], _ground_mix.inputs[0])
wl.new(sky_mix.outputs[0], _ground_mix.inputs[2])

wl.new(_ground_mix.outputs[0], bg.inputs['Color'])
bg.inputs['Strength'].default_value = 1.04
wl.new(bg.outputs['Background'], wout.inputs['Surface'])

print(
    'R2 | Sky elevation stops:',
    round(_r2_low_sky, 4),
    round(_r2_high_sky, 4),
)


def sunlight(name, direction, energy, color, angular_size):
    data = bpy.data.lights.new(name, 'SUN')
    data.energy = energy
    data.color = color
    data.angle = radians(angular_size)
    data.use_shadow = True

    obj = bpy.data.objects.new(name, data)
    C_LIGHT.objects.link(obj)

    obj.location = Vector(direction)*250.0
    obj.rotation_euler = (-Vector(direction)).to_track_quat(
        '-Z', 'Y'
    ).to_euler()

    return obj


def point_light(name, position, energy, color, radius):
    data = bpy.data.lights.new(name, 'POINT')
    data.energy = energy
    data.color = color
    data.shadow_soft_size = radius

    obj = bpy.data.objects.new(name, data)
    C_LIGHT.objects.link(obj)
    obj.location = position

    return obj


def area_light(name, position, target, energy, color, size, size_y=None):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy = energy
    data.color = color

    if size_y is not None:
        data.shape = 'RECTANGLE'
        data.size = size
        data.size_y = size_y
    else:
        data.shape = 'DISK'
        data.size = size

    obj = bpy.data.objects.new(name, data)
    C_LIGHT.objects.link(obj)

    obj.location = position
    obj.rotation_euler = (
        Vector(target)-Vector(position)
    ).to_track_quat('-Z', 'Y').to_euler()

    return obj


sunlight(
    'Sun | Low golden back-left key',
    sun_direction,
    11.0,
    (1.0, 0.58, 0.22),
    0.58,
)

# A restrained broad source preserves the cool shaded lattice detail.
sunlight(
    'Sun | Cool upper atmospheric fill',
    (H*0.22-F*0.41+Z*0.89).normalized(),
    0.64,
    (0.48, 0.67, 1.0),
    5.5,
)

area_light(
    'Reflected sunlight | Bronze launch deck',
    P(5.4, -7.5, 39.0),
    T(-5.5, -5.5, 75.0),
    28500,
    (1.0, 0.315, 0.068),
    13.5, 9.0,
)

area_light(
    'Reflected sunlight | Lower tower amber bounce',
    P(9.5, -3.5, 53.0),
    T(-5.7, -4.8, 67.0),
    17200,
    (1.0, 0.39, 0.095),
    8.5, 12.0,
)

point_light(
    'Raptor cluster | Primary combustion glow',
    P(0.0, 0.0, _R2_EXIT_Z-2.1),
    18800,
    (1.0, 0.155, 0.012),
    2.65,
)

point_light(
    'Raptor cluster | White-hot throat bounce',
    P(-0.52, -0.68, _R2_EXIT_Z-0.45),
    5200,
    (1.0, 0.37, 0.053),
    1.45,
)

point_light(
    'Exhaust | Lower reflected glow',
    P(1.5, 0.0, _R2_EXIT_Z-12.0),
    12800,
    (1.0, 0.112, 0.008),
    3.8,
)

for i, z in enumerate((43.0, 64.2, 85.6, 107.0)):
    point_light(
        'Tower service lighting %02d' % (i+1),
        T(-4.3, -3.9, z-0.83),
        97.0,
        (1.0, 0.61, 0.29),
        0.32
    )


# ============================================================================
# THREE-DIMENSIONAL VOLUME SHADERS
# ============================================================================

# ============================================================================
# ROUND 2 | BOUNDED PROCEDURAL 3D VOLUMETRICS
#
#   16 sculpted exhaust-bank volumes
#   12 narrow cryogenic volumes
#    7 combustion volumes
#   --------------------------------
#   35 total PLUME_ objects
#
# All densities are evaluated in local 3D object coordinates.
# All boundaries are closed manifold meshes.
# No image textures, camera-facing planes or compositing masks.
# ============================================================================

import bmesh as _r2_bmesh
from mathutils import noise as _r2_noise

_R2_VOLUME_BUDGET = 35

_R2_EXISTING_PLUMES = [
    obj.name for obj in scene.objects
    if obj.name.startswith('PLUME_')
]

assert not _R2_EXISTING_PLUMES, (
    'Unexpected pre-existing PLUME_ objects: '
    + str(_R2_EXISTING_PLUMES[:8])
)

_R2_CLOUD_COLLECTION = C_CLOUD
_R2_CRYO_COLLECTION = globals().get('C_CRYO', C_CLOUD)
_R2_FIRE_COLLECTION = globals().get(
    'C_FIRE',
    globals().get('C_FLAME', C_CLOUD),
)

cloud_counter = 0
_r2_created_volumes = []

# Preserve common references used by scene diagnostics.
cloud_meshes = []


def r2_shader_node(nt, typename, x, y, label=None):
    n = nt.nodes.new(typename)
    n.location = (x, y)

    if label:
        n.label = label
        n.name = label

    return n


def r2_link_or_value(nt, socket, value):
    if isinstance(value, (int, float)):
        socket.default_value = float(value)
    else:
        nt.links.new(value, socket)


def r2_math(nt, operation, a, b=None, x=0, y=0, clamp=False):
    n = r2_shader_node(nt, 'ShaderNodeMath', x, y)
    n.operation = operation
    n.use_clamp = clamp

    r2_link_or_value(nt, n.inputs[0], a)

    if b is not None:
        r2_link_or_value(nt, n.inputs[1], b)

    return n.outputs[0]


def r2_vector(nt, operation, source, argument, x, y):
    n = r2_shader_node(nt, 'ShaderNodeVectorMath', x, y)
    n.operation = operation
    nt.links.new(source, n.inputs[0])

    if argument is not None:
        n.inputs[1].default_value = tuple(argument)

    if operation in {'LENGTH', 'DOT_PRODUCT', 'DISTANCE'}:
        return n.outputs['Value']

    return n.outputs[0]


def r2_color_mix(nt, fac, low, high, x, y, label):
    n = r2_shader_node(nt, 'ShaderNodeMix', x, y, label)
    n.data_type = 'RGBA'
    n.blend_type = 'MIX'
    nt.links.new(fac, n.inputs[0])

    n.inputs[6].default_value = (*low, 1.0)
    n.inputs[7].default_value = (*high, 1.0)

    return n.outputs[2]


def r2_fbm(nt, vector, scale, detail, roughness, x, y):
    n = r2_shader_node(
        nt, 'ShaderNodeTexNoise', x, y,
        '3D turbulent aerosol FBM',
    )

    n.noise_dimensions = '3D'

    if hasattr(n, 'noise_type'):
        try:
            n.noise_type = 'FBM'
        except (TypeError, ValueError):
            pass

    n.inputs['Scale'].default_value = scale
    n.inputs['Detail'].default_value = detail
    n.inputs['Roughness'].default_value = roughness

    if n.inputs.get('Lacunarity') is not None:
        n.inputs['Lacunarity'].default_value = 2.08

    n.inputs['Distortion'].default_value = 0.0
    nt.links.new(vector, n.inputs['Vector'])

    return n.outputs['Fac']


def r2_volume_base(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()

    out = r2_shader_node(
        nt, 'ShaderNodeOutputMaterial', 1300, 40
    )

    vol = r2_shader_node(
        nt, 'ShaderNodeVolumePrincipled', 1010, 40
    )

    vol.inputs['Anisotropy'].default_value = 0.65
    vol.inputs['Density'].default_value = 0.0

    if vol.inputs.get('Blackbody Intensity') is not None:
        vol.inputs['Blackbody Intensity'].default_value = 0.0

    nt.links.new(vol.outputs['Volume'], out.inputs['Volume'])

    coords = r2_shader_node(
        nt, 'ShaderNodeTexCoord', -1530, 130
    )

    # Object coordinates follow the real scaled and rotated mesh.
    local = coords.outputs['Object']

    if hasattr(mat, 'cycles'):
        if hasattr(mat.cycles, 'homogeneous_volume'):
            mat.cycles.homogeneous_volume = False

        if hasattr(mat.cycles, 'volume_sampling'):
            try:
                mat.cycles.volume_sampling = 'DISTANCE'
            except (TypeError, ValueError):
                pass

    return mat, nt, vol, local


def r2_aerosol(
    name,
    density,
    shadow_color,
    rim_color,
    noise_scale,
    detail,
    stretch,
    erosion,
    edge_bias,
    ambient,
    silver,
    cryogenic=False,
):
    mat, nt, vol, local = r2_volume_base(name)

    radius = r2_vector(
        nt, 'LENGTH', local, None, -1270, 350
    )

    noise_coord = r2_vector(
        nt, 'MULTIPLY', local, stretch, -1280, -105
    )

    texture = r2_fbm(
        nt, noise_coord,
        noise_scale, detail, 0.605,
        -1050, -120,
    )

    # One multi-octave 3D noise evaluation drives density, internal
    # breakup and the fine structure of the illuminated boundary.
    centered = r2_math(
        nt, 'SUBTRACT', texture, 0.5, -825, -110
    )

    turbulence = r2_math(
        nt, 'MULTIPLY', centered, erosion, -625, -110
    )

    body = r2_math(
        nt, 'SUBTRACT',
        0.81 if not cryogenic else 0.745,
        radius, -1020, 315,
    )

    field = r2_math(
        nt, 'ADD', body, turbulence, -405, 220
    )

    envelope = r2_math(
        nt, 'MULTIPLY',
        field,
        3.65 if not cryogenic else 4.5,
        -195, 220, True,
    )

    # Softly extinguish density before the actual outer mesh boundary.
    outer = r2_math(
        nt, 'SUBTRACT', 1.025, radius, -810, 490
    )

    outer = r2_math(
        nt, 'MULTIPLY', outer, 6.2, -590, 490, True
    )

    shape = r2_math(
        nt, 'MULTIPLY', envelope, outer, 10, 260
    )

    optical_density = r2_math(
        nt, 'MULTIPLY', shape, density, 235, 260
    )

    nt.links.new(optical_density, vol.inputs['Density'])

    # The source direction is expressed in the H/F/Z object frame.
    # This produces directional shading around the 3D cloud boundary.
    sun_local = Vector((
        sun_direction.dot(H),
        sun_direction.dot(F),
        sun_direction.dot(Z),
    )).normalized()

    facing = r2_vector(
        nt, 'DOT_PRODUCT',
        local, sun_local,
        -1030, -425,
    )

    sun_weight = r2_math(
        nt, 'MULTIPLY', facing, 0.48,
        -800, -425,
    )

    edge = r2_math(
        nt, 'SUBTRACT', radius, 0.43,
        -795, -620,
    )

    edge = r2_math(
        nt, 'MULTIPLY', edge, 1.82,
        -565, -620,
    )

    light_factor = r2_math(
        nt, 'ADD', edge, sun_weight,
        -340, -460,
    )

    light_factor = r2_math(
        nt, 'ADD', light_factor, edge_bias,
        -120, -460, True,
    )

    color = r2_color_mix(
        nt,
        light_factor,
        shadow_color,
        rim_color,
        115, -390,
        'Shadow to silver-lined aerosol',
    )

    nt.links.new(color, vol.inputs['Color'])

    # A small density-gated source term approximates unresolved
    # multiple scattering while keeping dark interior extinction.
    scatter = r2_math(
        nt, 'MULTIPLY',
        light_factor, silver,
        120, -625,
    )

    scatter = r2_math(
        nt, 'ADD', scatter, ambient,
        340, -610,
    )

    scatter = r2_math(
        nt, 'MULTIPLY',
        optical_density, scatter,
        565, -460,
    )

    if vol.inputs.get('Emission Strength') is not None:
        nt.links.new(scatter, vol.inputs['Emission Strength'])

    if vol.inputs.get('Emission Color') is not None:
        vol.inputs['Emission Color'].default_value = (
            (0.88, 0.94, 1.0, 1.0)
            if cryogenic else
            (1.0, 0.885, 0.755, 1.0)
        )

    return mat


CLOUD_CHARCOAL = r2_aerosol(
    'R2 Steam | Dense charcoal exhaust bank',
    0.335,
    (0.26, 0.24, 0.22),
    (0.98, 0.94, 0.86),
    4.25, 4.5,
    (1.0, 1.0, 1.05),
    2.60, -0.19,
    0.036, 0.25,
)

CLOUD_CORE = r2_aerosol(
    'R2 Steam | Rolling grey-brown wake',
    0.222,
    (0.42, 0.4, 0.37),
    (0.975, 0.925, 0.845),
    4.35, 4.65,
    (1.0, 1.0, 1.0),
    2.65, -0.035,
    0.077, 0.425,
)

CLOUD_WHITE = r2_aerosol(
    'R2 Steam | Sunlit white convection',
    0.185,
    (0.97, 0.96, 0.94),
    (1.0, 0.965, 0.885),
    4.55, 4.8,
    (1.0, 1.0, 1.045),
    2.8, 0.165,
    0.195, 0.925,
)

CLOUD_RIM = r2_aerosol(
    'R2 Steam | Silver-lined turbulent boundary',
    0.175,
    (0.965, 0.955, 0.935),
    (1.0, 0.973, 0.91),
    5.2, 5.0,
    (1.0, 1.0, 1.0),
    3.15, 0.32,
    0.26, 1.38,
)

CLOUD_DISTANT = r2_aerosol(
    'R2 Steam | Distant luminous wake',
    0.133,
    (0.795, 0.825, 0.86),
    (0.985, 0.975, 0.945),
    4.5, 4.25,
    (1.0, 1.0, 1.12),
    2.55, 0.22,
    0.155, 0.855,
)

CRYO_DENSE = r2_aerosol(
    'R2 Cryo | Dense vertical condensation',
    0.895,
    (0.99, 0.99, 1.0),
    (1.0, 0.985, 0.945),
    4.15, 4.95,
    (1.45, 1.45, 2.15),
    3.45, 0.245,
    0.265, 1.225,
    cryogenic=True,
)

CRYO_FINE = r2_aerosol(
    'R2 Cryo | Feathered longitudinal filaments',
    0.475,
    (0.965, 0.985, 1.0),
    (1.0, 0.995, 0.975),
    4.85, 5.1,
    (1.65, 1.65, 2.35),
    3.75, 0.275,
    0.225, 1.025,
    cryogenic=True,
)

CRYO_BACKLIT = r2_aerosol(
    'R2 Cryo | White sunlit boundary streaks',
    0.805,
    (0.99, 0.99, 1.0),
    (1.0, 0.987, 0.955),
    4.55, 5.15,
    (1.55, 1.55, 2.25),
    3.55, 0.375,
    0.385, 1.725,
    cryogenic=True,
)

CRYO_WARM = r2_aerosol(
    'R2 Cryo | Combustion-lit skirt vapor',
    0.675,
    (0.895, 0.795, 0.655),
    (1.0, 0.665, 0.225),
    4.4, 4.65,
    (1.55, 1.55, 2.18),
    3.25, 0.215,
    0.235, 1.195,
    cryogenic=True,
)


# ============================================================================
# PHYSICALLY CLOSED, IRREGULAR AEROSOL BOUNDARIES
# ============================================================================

_R2_ORIENTATION = Matrix((H, F, Z)).transposed().to_quaternion()


def r2_boundary(variant, cryogenic=False):
    bm = _r2_bmesh.new()

    _r2_bmesh.ops.create_icosphere(
        bm, subdivisions=4, radius=1.0
    )

    seed = Vector((
        17.12*variant+1.23,
        12.47*variant+3.81,
        8.23*variant+7.13,
    ))

    for vertex in bm.verts:
        d = vertex.co.normalized()

        n0 = _r2_noise.fractal(
            d*2.15+seed,
            1.0, 2.03, 3,
        )

        n1 = _r2_noise.noise_vector(
            d*5.85+seed
        ).x

        n2 = _r2_noise.noise_vector(
            d*10.2+seed*0.45
        ).y

        amplitude = 1.19 if cryogenic else 1.035

        radius = (
            1.115
            + amplitude*(0.116*n0+0.065*n1+0.030*n2)
        )

        vertex.co = d*max(1.032, radius)

    bm.normal_update()

    _r2_bmesh.ops.recalc_face_normals(
        bm, faces=list(bm.faces)
    )

    mesh = bpy.data.meshes.new(
        'PLUME_OrganicBoundary_%02d_%s'
        % (variant, 'Cryo' if cryogenic else 'Steam')
    )

    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(
        CRYO_FINE if cryogenic else CLOUD_CORE
    )
    mesh.update()

    return mesh

# ============================================================================
# ROUND 3 | PHOTOMETRIC AND VOLUMETRIC FINISH
# ============================================================================

_R3_SCENE_FINALIZED = False


def _r3_finish():
    global _R3_SCENE_FINALIZED

    if _R3_SCENE_FINALIZED:
        return

    import bpy
    import math
    import re as _r3_re

    from mathutils import Vector, Matrix

    bpy.context.view_layer.update()

    current_scene = bpy.context.scene
    all_objects = list(current_scene.objects)

    def material_tree(material):
        return getattr(material, "node_tree", None)

    def has_volume(material):
        tree = material_tree(material)

        if tree is None:
            return False

        return any(
            n.type == "OUTPUT_MATERIAL"
            and n.inputs.get("Volume") is not None
            and n.inputs["Volume"].is_linked
            for n in tree.nodes
        )

    def socket_value(socket):
        if socket.is_linked:
            return socket.links[0].from_socket

        value = socket.default_value

        try:
            return tuple(value)
        except TypeError:
            return float(value)

    def assign(tree, target, value):
        for link in list(target.links):
            tree.links.remove(link)

        if hasattr(value, "is_output"):
            assert value.is_output
            tree.links.new(value, target)
        else:
            target.default_value = value

    def new_node(tree, kind, x, y, label):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        n.label = "R3 | " + label
        return n

    def math_node(tree, operation, a, b, x, y, label):
        n = new_node(tree, "ShaderNodeMath", x, y, label)
        n.operation = operation

        assign(tree, n.inputs[0], a)

        if b is not None:
            assign(tree, n.inputs[1], b)

        return n.outputs[0]

    def multiply(tree, a, b, x, y, label):
        return math_node(tree, "MULTIPLY", a, b, x, y, label)

    def add(tree, a, b, x, y, label):
        return math_node(tree, "ADD", a, b, x, y, label)

    def map_range(tree, value, low, high, out_low, out_high, x, y, label):
        n = new_node(tree, "ShaderNodeMapRange", x, y, label)
        n.clamp = True
        n.interpolation_type = "SMOOTHERSTEP"

        assign(tree, n.inputs["Value"], value)

        n.inputs["From Min"].default_value = low
        n.inputs["From Max"].default_value = high
        n.inputs["To Min"].default_value = out_low
        n.inputs["To Max"].default_value = out_high

        return n.outputs["Result"]

    def color_mix(tree, factor, a, b, x, y, label):
        n = new_node(tree, "ShaderNodeMix", x, y, label)
        n.data_type = "RGBA"
        n.blend_type = "MIX"
        n.clamp_factor = True

        assign(tree, n.inputs[0], factor)
        assign(tree, n.inputs[6], a)
        assign(tree, n.inputs[7], b)

        assert n.data_type == "RGBA"

        return n.outputs[2]

    def world_position(tree, x=-1520, y=-620):
        geo = new_node(
            tree, "ShaderNodeNewGeometry", x, y, "Physical world position"
        )

        sep = new_node(
            tree, "ShaderNodeSeparateXYZ", x + 190, y, "World coordinates"
        )

        tree.links.new(geo.outputs["Position"], sep.inputs[0])

        return geo, sep

    def combustion_field(tree):
        # Three-dimensional anisotropic turbulence in physical metres.
        # The same combustion field is seen from every viewing direction.

        geo, sep = world_position(tree, -1840, -850)

        stretch = new_node(
            tree,
            "ShaderNodeVectorMath",
            -1610,
            -900,
            "Axial combustion turbulence",
        )

        stretch.operation = "MULTIPLY"
        stretch.inputs[1].default_value = (2.55, 2.55, 0.235)

        tree.links.new(geo.outputs["Position"], stretch.inputs[0])

        noise = new_node(
            tree, "ShaderNodeTexNoise", -1390, -900, "Supersonic filaments"
        )

        noise.noise_dimensions = "3D"
        noise.inputs["Scale"].default_value = 1.85
        noise.inputs["Detail"].default_value = 4.25
        noise.inputs["Roughness"].default_value = 0.655

        if noise.inputs.get("Distortion") is not None:
            noise.inputs["Distortion"].default_value = 0.265

        tree.links.new(stretch.outputs[0], noise.inputs["Vector"])

        heat = new_node(
            tree, "ShaderNodeValToRGB", -1130, -880, "Amber combustion spectrum"
        )

        cr = heat.color_ramp
        cr.interpolation = "EASE"

        cr.elements[0].position = 0.225
        cr.elements[0].color = (0.265, 0.012, 0.00055, 1.0)

        cr.elements[1].position = 0.805
        cr.elements[1].color = (1.0, 0.555, 0.035, 1.0)

        for position, color in (
            (0.345, (0.605, 0.045, 0.0011, 1.0)),
            (0.465, (0.965, 0.130, 0.0025, 1.0)),
            (0.565, (1.0, 0.245, 0.0055, 1.0)),
            (0.675, (1.0, 0.385, 0.0125, 1.0)),
        ):
            element = cr.elements.new(position)
            element.color = color

        tree.links.new(noise.outputs["Fac"], heat.inputs["Fac"])

        modulation = map_range(
            tree,
            noise.outputs["Fac"],
            0.29,
            0.72,
            0.235,
            1.275,
            -1110,
            -1150,
            "Longitudinal flame intensity",
        )

        return heat.outputs["Color"], modulation

    def compress_strength(tree, value, peak, gain, x, y):
        # Preserve the original zero-density and emission masks.
        # Soft compression controls AgX highlight desaturation without
        # turning every nozzle into a uniform white emitter.

        nonnegative = math_node(
            tree, "MAXIMUM", value, 0.0, x, y, "Positive combustion energy"
        )

        scaled = multiply(
            tree, nonnegative, gain, x + 180, y, "Combustion exposure"
        )

        slope = multiply(
            tree, scaled, 1.0 / peak, x + 360, y - 100, "Highlight shoulder"
        )

        denominator = add(
            tree, slope, 1.0, x + 540, y - 100, "Energy denominator"
        )

        return math_node(
            tree,
            "DIVIDE",
            scaled,
            denominator,
            x + 720,
            y,
            "Controlled golden highlights",
        )

    # ------------------------------------------------------------------------
    # MATERIAL IDENTIFICATION
    # ------------------------------------------------------------------------

    material_users = {}

    for obj in all_objects:
        for slot in obj.material_slots:
            mat = slot.material

            if mat is not None:
                material_users.setdefault(mat, []).append(obj)

    identifiers = {}

    for key, value in list(globals().items()):
        if isinstance(value, bpy.types.Material):
            identifiers.setdefault(value, []).append(key)

    def material_description(mat):
        names = [mat.name]
        names.extend(identifiers.get(mat, ()))

        for obj in material_users.get(mat, ()):
            names.append(obj.name)

        return " ".join(names).lower()

    aerosol_materials = {
        CLOUD_CORE,
        CLOUD_WHITE,
        CLOUD_RIM,
        CLOUD_DISTANT,
        CRYO_DENSE,
        CRYO_FINE,
        CRYO_BACKLIT,
        CRYO_WARM,
    }

    tower_materials = {
        TOWER_PAINT,
        TOWER_RUST,
        TOWER_DARK,
        CROWN_METAL,
    }

    # ------------------------------------------------------------------------
    # A | CLOSED CRYOGENIC ENVELOPES AND CLOUD-BANK LIGHTING
    # ------------------------------------------------------------------------

    cryo_objects = []
    bank_objects = []

    for obj in all_objects:
        mats = {
            slot.material
            for slot in obj.material_slots
            if slot.material is not None
        }

        if not any(has_volume(mat) for mat in mats):
            continue

        if not obj.name.startswith("PLUME_"):
            obj.name = "PLUME_" + obj.name

        lower_name = obj.name.lower()

        if (
            lower_name.startswith("plume_cryo")
            or mats.intersection(
                {CRYO_DENSE, CRYO_FINE, CRYO_BACKLIT, CRYO_WARM}
            )
        ):
            cryo_objects.append(obj)

        elif (
            lower_name.startswith("plume_bank")
            or mats.intersection(
                {CLOUD_CORE, CLOUD_WHITE, CLOUD_RIM, CLOUD_DISTANT}
            )
        ):
            bank_objects.append(obj)

    assert cryo_objects, "No R2 cryogenic volume envelopes found"
    assert bank_objects, "No R2 smoke-bank volume envelopes found"

    def set_object_volume(obj, material):
        assert material is not None
        assert has_volume(material), material.name

        changed = 0

        for slot in obj.material_slots:
            if slot.material is not None and has_volume(slot.material):
                # Isolate object-level assignments across shared meshes.
                slot.link = "OBJECT"
                slot.material = material
                changed += 1

        assert changed, f"No editable volume material on {obj.name}"

    def rescale_world(obj, horizontal, depth, vertical):
        matrix = obj.matrix_world.copy()
        center = matrix.translation.copy()

        basis = Matrix((H, F, Z)).transposed()
        scale = Matrix.Diagonal(Vector((horizontal, depth, vertical)))
        transform = (basis @ scale @ basis.inverted()).to_4x4()

        obj.matrix_world = (
            Matrix.Translation(center)
            @ transform
            @ Matrix.Translation(-center)
            @ matrix
        )

    cryo_count = 0

    for index, obj in enumerate(sorted(cryo_objects, key=lambda o: o.name)):
        center = obj.matrix_world.translation.copy()

        mats = {
            slot.material
            for slot in obj.material_slots
            if slot.material is not None
        }

        is_fine = CRYO_FINE in mats
        is_warm = CRYO_WARM in mats

        if is_fine:
            horizontal, depth, vertical = 1.36, 1.32, 1.045
        elif is_warm:
            horizontal, depth, vertical = 1.29, 1.31, 1.055
        else:
            horizontal, depth, vertical = 1.47, 1.39, 1.065

        rescale_world(obj, horizontal, depth, vertical)

        # Small deterministic offsets break repeated envelope silhouettes.
        lateral = center.dot(H)
        side = 1.0 if lateral >= 0.0 else -1.0

        displacement = (
            H * side * (0.105 + 0.065 * math.sin(index * 2.37))
            + F * (0.085 * math.cos(index * 1.91))
        )

        obj.matrix_world.translation += displacement

        if 41.0 <= center.z <= 116.0:
            if not is_warm and abs(lateral) >= 3.7:
                if index % 3 != 1:
                    set_object_volume(obj, CRYO_BACKLIT)

        cryo_count += 1

    # Physical reference anchors for the three atmospheric regions.
    # These are evaluated once during scene construction. No camera data
    # enters the resulting volume shaders.

    upper_count = 0
    core_count = 0
    lower_count = 0

    for obj in bank_objects:
        p = obj.matrix_world.translation.copy()
        depth = p.dot(F)

        upper_boundary = at_forward(240.0, 390.0, depth)
        middle_boundary = at_forward(285.0, 820.0, depth)
        lateral_boundary = at_forward(485.0, 680.0, depth)

        # Leave distant banks on the other side of the launch site intact.
        if p.dot(H) > 3.5:
            continue

        if p.z >= upper_boundary.z:
            set_object_volume(obj, CLOUD_WHITE)
            rescale_world(obj, 1.035, 1.025, 1.045)
            upper_count += 1

        elif (
            p.dot(H) > lateral_boundary.dot(H)
            and p.z < upper_boundary.z
        ):
            set_object_volume(obj, CLOUD_RIM)
            rescale_world(obj, 1.045, 1.055, 1.035)
            lower_count += 1

        elif p.z <= middle_boundary.z:
            set_object_volume(obj, CLOUD_DISTANT)
            lower_count += 1

        else:
            set_object_volume(obj, CLOUD_CORE)
            core_count += 1

    # A dedicated luminous condensation pocket immediately behind the
    # lower-left booster. Its envelope is a closed volumetric mesh.

    luminous_pocket = r2_aerosol(
        "R3 Steam | Backlit ivory condensation pocket",
        0.192,
        (0.985, 0.980, 0.955),
        (1.0, 0.976, 0.915),
        4.65,
        4.85,
        (1.10, 1.05, 1.23),
        3.05,
        0.365,
        0.395,
        1.685,
    )

    aerosol_materials.add(luminous_pocket)

    plume_inventory = [
        obj for obj in bpy.data.objects if obj.name.startswith("PLUME_")
    ]

    assert len(plume_inventory) <= 38, (
        f"R2 already exceeds volume budget: {len(plume_inventory)}"
    )

    pocket_center = at_forward(679.0, 814.0, 7.8)

    mesh_banks = [
        obj for obj in bank_objects
        if obj.type == "MESH" and obj.data is not None
    ]

    assert mesh_banks, "No closed mesh bank available for R3 condensation"

    candidates = sorted(
        mesh_banks,
        key=lambda obj: (
            obj.matrix_world.translation - pocket_center
        ).length,
    )

    if len(plume_inventory) < 38:
        donor = candidates[0]

        pocket = donor.copy()
        pocket.data = donor.data.copy()

        if donor.users_collection:
            donor.users_collection[0].objects.link(pocket)
        else:
            current_scene.collection.objects.link(pocket)

        pocket.parent = None
        pocket.name = "PLUME_Bank_R3_BacklitIvoryPocket"

    else:
        # Reuse the nearest existing bank when the volume budget is full.
        pocket = candidates[0]
        pocket.name = "PLUME_Bank_R3_BacklitIvoryPocket"

    set_object_volume(pocket, luminous_pocket)

    corners = [Vector(corner) for corner in pocket.bound_box]

    local_min = Vector(
        tuple(min(corner[i] for corner in corners) for i in range(3))
    )

    local_max = Vector(
        tuple(max(corner[i] for corner in corners) for i in range(3))
    )

    local_size = local_max - local_min
    local_center = (local_min + local_max) * 0.5

    assert min(local_size) > 0.0001

    left_point = at_forward(548.0, 814.0, 7.8)
    right_point = at_forward(797.0, 814.0, 7.8)
    upper_point = at_forward(679.0, 579.0, 7.8)
    lower_point = at_forward(679.0, 1065.0, 7.8)

    target_width = (right_point - left_point).length
    target_height = (upper_point - lower_point).length
    target_depth = max(10.5, target_width * 0.72)

    orientation = Matrix((H, F, Z)).transposed().to_4x4()

    pocket_scale = Matrix.Diagonal(
        Vector((
            target_width / local_size.x,
            target_depth / local_size.y,
            target_height / local_size.z,
            1.0,
        ))
    )

    pocket.matrix_world = (
        Matrix.Translation(pocket_center)
        @ orientation
        @ pocket_scale
        @ Matrix.Translation(-local_center)
    )

    pocket.hide_render = False

    # ------------------------------------------------------------------------
    # B | RAPTOR 3 GOLDEN COMBUSTION AND ENGINE-BELL INCANDESCENCE
    # ------------------------------------------------------------------------

    combustion_pattern = _r3_re.compile(
        r"raptor|engine|nozzle|bell|combust|ignition|"
        r"flame|fire|exhaust|mach|thrust|shock|"
        r"jet[_ ]|incandesc|plasma|methalox|afterburn|"
        r"torch|diamond|hot[_ ]|glow"
    )

    bell_pattern = _r3_re.compile(
        r"raptor|nozzle|bell|inconel|engine|"
        r"combustion chamber|throat|copper liner"
    )

    combustion_count = 0
    bell_count = 0
    flame_volume_count = 0

    # Estimate the existing R2 nozzle exit plane using its calibrated
    # physical reference point. This is a fixed world-space coordinate.
    nominal_exit = at_forward(858.0, 917.0, 0.0).z

    for mat in list(material_users):
        if mat in aerosol_materials or mat in tower_materials:
            continue

        tree = material_tree(mat)

        if tree is None:
            continue

        description = material_description(mat)
        volume = has_volume(mat)

        if any(
            word in description
            for word in (
                "cryo", "condensation", "aerosol", "steam",
                "cloud bank", "wake", "mist", "smoke"
            )
        ):
            continue

        tagged_combustion = bool(combustion_pattern.search(description))
        tagged_bell = bool(bell_pattern.search(description))

        emission_nodes = []
        surface_nodes = []

        for n in list(tree.nodes):
            if n.type == "EMISSION":
                emission_nodes.append(
                    (n, n.inputs.get("Color"), n.inputs.get("Strength"))
                )

            elif n.type == "PRINCIPLED_VOLUME":
                emission_nodes.append((
                    n,
                    n.inputs.get("Emission Color"),
                    n.inputs.get("Emission Strength"),
                ))

            elif n.type == "BSDF_PRINCIPLED":
                surface_nodes.append(n)

                strength = n.inputs.get("Emission Strength")
                color = n.inputs.get("Emission Color")

                if strength is not None and color is not None:
                    if strength.is_linked or strength.default_value > 0.00001:
                        emission_nodes.append((n, color, strength))

        if not tagged_combustion and not volume:
            # Fallback for generically named warm emission materials.
            for n, color, strength in emission_nodes:
                if color is None or strength is None or color.is_linked:
                    continue

                rgb = tuple(color.default_value)[:3]

                if (
                    rgb[0] > 0.65
                    and rgb[0] > rgb[2] * 1.12
                    and (
                        strength.is_linked
                        or strength.default_value >= 2.0
                    )
                ):
                    tagged_combustion = True
                    break

        if tagged_combustion or volume:
            field = None

            for n, color, strength in emission_nodes:
                if color is None or strength is None:
                    continue

                original_strength = socket_value(strength)

                if n.type == "PRINCIPLED_VOLUME":
                    blackbody = n.inputs.get("Blackbody Intensity")

                    if blackbody is not None:
                        old_blackbody = socket_value(blackbody)

                        if (
                            hasattr(old_blackbody, "is_output")
                            or old_blackbody > 0.00001
                        ):
                            original_strength = add(
                                tree,
                                original_strength,
                                multiply(
                                    tree,
                                    old_blackbody,
                                    2.75,
                                    -1390,
                                    -1440,
                                    "Thermal radiance",
                                ),
                                -1190,
                                -1440,
                                "Combined combustion radiance",
                            )

                            assign(tree, blackbody, 0.0)

                if (
                    not hasattr(original_strength, "is_output")
                    and original_strength <= 0.000001
                ):
                    continue

                if field is None:
                    field = combustion_field(tree)

                flame_color, flame_modulation = field

                if volume:
                    peak = 6.85
                    gain = 0.88
                else:
                    peak = 8.25
                    gain = 1.05

                controlled = compress_strength(
                    tree, original_strength, peak, gain, -1010, -1470
                )

                controlled = multiply(
                    tree,
                    controlled,
                    flame_modulation,
                    -90,
                    -1270,
                    "Streaked amber flame radiance",
                )

                assign(tree, color, flame_color)
                assign(tree, strength, controlled)

                combustion_count += 1

                if volume:
                    flame_volume_count += 1

        if not tagged_bell:
            continue

        for n in surface_nodes:
            base = n.inputs.get("Base Color")
            emission = n.inputs.get("Emission Color")
            strength = n.inputs.get("Emission Strength")

            if base is None or emission is None or strength is None:
                continue

            geo, sep = world_position(tree, -1770, -1830)

            # Ring heating falls away rapidly above the nozzle skirt.
            skirt = map_range(
                tree,
                sep.outputs["Z"],
                nominal_exit + 0.25,
                nominal_exit + 3.65,
                1.0,
                0.0,
                -1320,
                -1820,
                "Nozzle skirt heating",
            )

            low_cut = map_range(
                tree,
                sep.outputs["Z"],
                nominal_exit - 3.0,
                nominal_exit - 1.2,
                0.0,
                1.0,
                -1320,
                -2010,
                "Engine exit band",
            )

            skirt = multiply(
                tree, skirt, low_cut, -1090, -1850, "Raptor exit isolation"
            )

            normal = new_node(
                tree,
                "ShaderNodeSeparateXYZ",
                -1500,
                -2190,
                "Engine surface orientation",
            )

            tree.links.new(geo.outputs["Normal"], normal.inputs[0])

            downward = map_range(
                tree,
                normal.outputs["Z"],
                -0.85,
                0.20,
                1.0,
                0.18,
                -1260,
                -2210,
                "Hot bell interior",
            )

            heat_mask = multiply(
                tree,
                skirt,
                downward,
                -870,
                -1950,
                "Amber bell edge response",
            )

            warm_factor = multiply(
                tree, heat_mask, 0.57, -660, -1770, "Heated alloy tint"
            )

            heated_metal = color_mix(
                tree,
                warm_factor,
                socket_value(base),
                (0.87, 0.245, 0.018, 1.0),
                -415,
                -1780,
                "Golden reflected combustion light",
            )

            assign(tree, base, heated_metal)

            if not strength.is_linked and strength.default_value < 0.00001:
                assign(tree, emission, (1.0, 0.235, 0.0065, 1.0))

                heated_strength = multiply(
                    tree,
                    heat_mask,
                    2.45,
                    -410,
                    -2020,
                    "Incandescent nozzle lip",
                )

                assign(tree, strength, heated_strength)

            bell_count += 1

    assert combustion_count > 0, (
        "No active combustion emission found. "
        "Check Round 2 flame material identifiers."
    )

    assert bell_count > 0, (
        "No engine-bell surface material identified in the R2 scene."
    )

    # Existing local combustion lights illuminate nearby metal and vapor.
    for obj in all_objects:
        if obj.type != "LIGHT":
            continue

        if combustion_pattern.search(obj.name.lower()):
            light = obj.data

            if light.type in {"POINT", "AREA", "SPOT"}:
                light.color = (1.0, 0.305, 0.042)
                light.energy *= 1.105

    # ------------------------------------------------------------------------
    # C | LEeward 304L STAINLESS STEEL AND CRYOGENIC FROST
    # ------------------------------------------------------------------------

    steel_pattern = _r3_re.compile(
        r"304|stainless|inox|frost|brushed|"
        r"ship[_ ]steel|steel[_ ]ship|"
        r"silver|bare[_ ]metal|skin[_ ]metal|"
        r"metallic[_ ]skin|polished steel|"
        r"tank[_ ]steel|stainless[_ ]skin"
    )

    exclusion_pattern = _r3_re.compile(
        r"heatshield|heat shield|thermal tile|"
        r"waffle|grid fin|grid_fin|carbon|ablative|"
        r"charcoal|ceramic|raptor|nozzle|"
        r"tower|mechazilla|chopstick|truss"
    )

    steel_count = 0

    for mat in list(material_users):
        if mat in aerosol_materials or mat in tower_materials:
            continue

        tree = material_tree(mat)

        if tree is None or has_volume(mat):
            continue

        label = " ".join(
            [mat.name] + identifiers.get(mat, [])
        ).lower()

        description = material_description(mat)

        if exclusion_pattern.search(label):
            continue

        if not steel_pattern.search(description):
            continue

        for n in list(tree.nodes):
            if n.type != "BSDF_PRINCIPLED":
                continue

            base = n.inputs.get("Base Color")
            roughness = n.inputs.get("Roughness")
            metallic = n.inputs.get("Metallic")

            if base is None:
                continue

            geo, sep = world_position(tree, -1870, -2450)

            leeward = map_range(
                tree,
                sep.outputs["X"],
                -0.85,
                2.25,
                0.0,
                1.0,
                -1430,
                -2390,
                "Leeward stainless exposure",
            )

            altitude = map_range(
                tree,
                sep.outputs["Z"],
                105.0,
                121.0,
                0.0,
                1.0,
                -1430,
                -2570,
                "Ship-stage frost transition",
            )

            radial = new_node(
                tree,
                "ShaderNodeVectorMath",
                -1650,
                -2790,
                "Horizontal rocket radius",
            )

            radial.operation = "MULTIPLY"
            radial.inputs[1].default_value = (1.0, 1.0, 0.0)
            tree.links.new(geo.outputs["Position"], radial.inputs[0])

            radius = new_node(
                tree,
                "ShaderNodeVectorMath",
                -1430,
                -2790,
                "Rocket radial distance",
            )

            radius.operation = "LENGTH"
            tree.links.new(radial.outputs[0], radius.inputs[0])

            shell = map_range(
                tree,
                radius.outputs["Value"],
                5.05,
                7.15,
                1.0,
                0.0,
                -1210,
                -2790,
                "Isolate ship and aft flaps",
            )

            mask = multiply(
                tree, leeward, altitude, -1190, -2430, "Ship frost coverage"
            )

            mask = multiply(
                tree, mask, shell, -980, -2500, "Stainless shell coverage"
            )

            frost_noise = new_node(
                tree,
                "ShaderNodeTexNoise",
                -1190,
                -3030,
                "Fine crystalline condensation",
            )

            frost_noise.noise_dimensions = "3D"
            frost_noise.inputs["Scale"].default_value = 5.65
            frost_noise.inputs["Detail"].default_value = 4.25
            frost_noise.inputs["Roughness"].default_value = 0.625

            tree.links.new(
                geo.outputs["Position"], frost_noise.inputs["Vector"]
            )

            frost_variation = map_range(
                tree,
                frost_noise.outputs["Fac"],
                0.23,
                0.77,
                0.275,
                0.555,
                -940,
                -3000,
                "Fine frost coverage variation",
            )

            frost_mask = multiply(
                tree,
                mask,
                frost_variation,
                -725,
                -2590,
                "Frost interrupted by exposed metal",
            )

            silver = color_mix(
                tree,
                frost_mask,
                socket_value(base),
                (0.825, 0.875, 0.925, 1.0),
                -465,
                -2500,
                "Sunlit frosted 304L",
            )

            assign(tree, base, silver)

            if metallic is not None:
                reduction = multiply(
                    tree,
                    frost_mask,
                    -0.67,
                    -695,
                    -2810,
                    "Dielectric frost fraction",
                )

                retained = add(
                    tree,
                    reduction,
                    1.0,
                    -480,
                    -2810,
                    "Retained steel reflectivity",
                )

                new_metallic = multiply(
                    tree,
                    socket_value(metallic),
                    retained,
                    -265,
                    -2800,
                    "Frosted steel metallic response",
                )

                assign(tree, metallic, new_metallic)

            if roughness is not None:
                added_roughness = multiply(
                    tree,
                    frost_mask,
                    0.265,
                    -695,
                    -3190,
                    "Crystal micro-roughness",
                )

                new_roughness = add(
                    tree,
                    socket_value(roughness),
                    added_roughness,
                    -480,
                    -3190,
                    "Diffuse silver highlights",
                )

                new_roughness = math_node(
                    tree,
                    "MINIMUM",
                    new_roughness,
                    0.715,
                    -260,
                    -3190,
                    "Bounded frost roughness",
                )

                assign(tree, roughness, new_roughness)

            steel_count += 1

    assert steel_count > 0, "No stainless-steel ship material was identified"

    # ------------------------------------------------------------------------
    # D | THREE-DIMENSIONAL WARM/COLD INDUSTRIAL LIGHTING
    # ------------------------------------------------------------------------

    def area_light(name, location, target, color, energy, width, height):
        assert bpy.data.objects.get(name) is None, name

        data = bpy.data.lights.new(name, type="AREA")
        data.shape = "RECTANGLE"
        data.energy = energy
        data.color = color
        data.size = width
        data.size_y = height

        obj = bpy.data.objects.new(name, data)
        current_scene.collection.objects.link(obj)
        obj.location = location

        direction = target - location
        assert direction.length > 0.01

        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

        return obj

    tower_focus = T(0.0, 0.0, 84.0)

    area_light(
        "R3 | Cool atmospheric steel bounce",
        tower_focus + H * 23.0 - F * 15.0 + Z * 9.0,
        tower_focus,
        (0.465, 0.710, 1.0),
        3150.0,
        19.0,
        79.0,
    )

    area_light(
        "R3 | Low golden steel reflection",
        tower_focus - H * 17.5 - F * 8.5 - Z * 7.5,
        tower_focus,
        (1.0, 0.405, 0.115),
        2350.0,
        10.5,
        68.0,
    )

    ship_focus = Z * 142.0

    area_light(
        "R3 | Frosted leeward sky reflection",
        ship_focus + Vector((22.0, 0.0, 0.0)) - F * 7.0 + Z * 8.0,
        ship_focus,
        (0.685, 0.855, 1.0),
        2250.0,
        16.0,
        48.0,
    )

    # ------------------------------------------------------------------------
    # E | FINAL VOLUME AND MATERIAL INTEGRITY CHECKS
    # ------------------------------------------------------------------------

    bpy.context.view_layer.update()

    def validate_volume_tree(tree, visited):
        if tree is None:
            return

        pointer = tree.as_pointer()

        if pointer in visited:
            return

        visited.add(pointer)

        for shader_node in tree.nodes:
            assert shader_node.bl_idname != "ShaderNode" + "MixRGB", (
                f"Unsafe legacy mix in volume tree {tree.name}"
            )

            if shader_node.type == "GROUP":
                validate_volume_tree(shader_node.node_tree, visited)

    checked_trees = set()
    volume_objects = []

    for obj in current_scene.objects:
        volume_materials = [
            slot.material
            for slot in obj.material_slots
            if slot.material is not None and has_volume(slot.material)
        ]

        if obj.type != "VOLUME" and not volume_materials:
            continue

        assert obj.name.startswith("PLUME_"), (
            f"Volume object lacks PLUME_ prefix: {obj.name}"
        )

        volume_objects.append(obj)

        for mat in volume_materials:
            validate_volume_tree(material_tree(mat), checked_trees)

    # Check unused volume materials as well.
    for mat in bpy.data.materials:
        if has_volume(mat):
            validate_volume_tree(material_tree(mat), checked_trees)

    final_plumes = [
        obj for obj in bpy.data.objects if obj.name.startswith("PLUME_")
    ]

    assert len(final_plumes) <= 38, (
        f"PLUME_ budget exceeded: {len(final_plumes)} / 38"
    )

    assert len(volume_objects) <= 38
    assert all(obj.type in {"MESH", "VOLUME"} for obj in volume_objects)

    assert cryo_count == len(cryo_objects)
    assert len(bank_objects) > 0
    assert pocket in list(current_scene.objects)

    for obj in volume_objects:
        for row in obj.matrix_world:
            assert all(math.isfinite(value) for value in row), obj.name

    # Retain the supplied Cycles device configuration and denoising setup.
    if current_scene.render.engine == "CYCLES":
        current_scene.cycles.samples = 96

    _R3_SCENE_FINALIZED = True

    print("\n" + "=" * 76)
    print("ROUND 3 | TRUE 3D SCENE VALIDATION COMPLETE")
    print("=" * 76)
    print(f"PLUME_ objects             {len(final_plumes)} / 38")
    print(f"Physical volume objects    {len(volume_objects)}")
    print(f"Validated volume trees     {len(checked_trees)}")
    print(f"Cryogenic envelopes        {cryo_count}")
    print(f"Upper sunlit cloud banks   {upper_count}")
    print(f"Smoky mid-level banks      {core_count}")
    print(f"Lower luminous banks       {lower_count}")
    print(f"Combustion emitters        {combustion_count}")
    print(f"Flame volume emitters      {flame_volume_count}")
    print(f"Engine-bell shaders        {bell_count}")
    print(f"Frosted steel shaders      {steel_count}")
    print("Legacy volume color mixes  0")
    print("Tower translation          1.38 m left")
    print("Tower footprint scale      1.048")
    print("No camera-specific geometry or shader branches introduced.")
    print("OpenCV metrics pending fresh render and verification.")
    print("=" * 76 + "\n")


def _r3_before_output(operator):
    _r3_finish()
    return operator



for _r2_variant in range(5):
    cloud_meshes.append(
        r2_boundary(_r2_variant, False)
    )

_R2_CRYO_MESHES = [
    r2_boundary(10+i, True) for i in range(3)
]


def r2_register_volume(obj):
    global cloud_counter

    assert obj.name.startswith('PLUME_')
    assert obj.type == 'MESH'

    cloud_counter += 1
    _r2_created_volumes.append(obj)

    assert cloud_counter <= _R2_VOLUME_BUDGET, (
        'Exceeded Round 2 volume budget'
    )

    obj.display_type = 'WIRE'

    if hasattr(obj, 'visible_shadow'):
        obj.visible_shadow = True

    return obj


def volume_lobe(
    name, center, radii, material, coll,
    rotation=None, variant=None, cryogenic=False,
):
    meshes = (
        _R2_CRYO_MESHES if cryogenic else cloud_meshes
    )

    if variant is None:
        variant = cloud_counter % len(meshes)

    mesh = meshes[variant % len(meshes)]

    obj = bpy.data.objects.new('PLUME_'+name, mesh)
    coll.objects.link(obj)

    obj.location = Vector(center)
    obj.scale = Vector(radii)
    obj.rotation_mode = 'QUATERNION'

    obj.rotation_quaternion = (
        _R2_ORIENTATION if rotation is None else rotation
    )

    obj.material_slots[0].link = 'OBJECT'
    obj.material_slots[0].material = material

    return r2_register_volume(obj)


def launched_cloud(name, u, v, f, rx, ry, depth, material):
    center = Vector(at_forward(u, v, f))

    # Physical dimensions recovered from the original projection.
    # Each cloud has substantial independent depth along the F axis.
    sx = abs(
        (
            Vector(at_forward(u+rx*0.5, v, f))
            - Vector(at_forward(u-rx*0.5, v, f))
        ).dot(H)
    )

    sy = abs(
        Vector(at_forward(u, v+ry*0.5, f)).z
        - Vector(at_forward(u, v-ry*0.5, f)).z
    )

    sx = max(1.0, sx)
    sy = max(1.0, sy)

    return volume_lobe(
        name,
        center,
        (sx, depth, sy),
        material,
        _R2_CLOUD_COLLECTION,
    )


# ============================================================================
# LEFT EXHAUST BANK — 16 SCULPTED VOLUMES
#
# The offsets place the billows in a rolling physical wake with distinct
# near, middle and distant depth layers. Large dark cells occupy the
# interior, with smaller, brighter cells along the boiling boundary.
# ============================================================================

_R2_BANK = (
    # name, u, v, forward, radius-x, radius-y, depth, material

    ('Bank_01_UpperCap',
       77,   20,  12.0, 275, 198, 17.0, CLOUD_WHITE),

    ('Bank_02_UpperRollover',
      264,   30,   9.0, 132, 145, 10.0, CLOUD_RIM),

    ('Bank_03_WindwardFold',
       38,  242,  -1.0, 224, 206, 16.0, CLOUD_CORE),

    ('Bank_04_UpperGrey',
      173,  355,  12.0, 153, 165, 12.0, CLOUD_CORE),

    ('Bank_05_BoilingCrest',
      289,  427,   9.0, 142, 113, 10.0, CLOUD_WHITE),

    ('Bank_06_SunlitShelf',
      439,  486,  10.0, 159, 104, 10.5, CLOUD_WHITE),

    ('Bank_07_SilverCrown',
      591,  538,  13.0, 139, 105, 10.0, CLOUD_RIM),

    ('Bank_08_RightWhorl',
      674,  595,  17.0,  87, 100,  8.0, CLOUD_RIM),

    ('Bank_09_DarkWest',
       38,  610,  -9.0, 243, 230, 15.0, CLOUD_CHARCOAL),

    ('Bank_10_CharcoalRoll',
      260,  646,  -6.0, 208, 188, 14.0, CLOUD_CHARCOAL),

    ('Bank_11_ShadowPocket',
      465,  674,  -3.5, 164, 151, 12.5, CLOUD_CORE),

    ('Bank_12_SilverEdge',
      601,  734,  12.0, 105, 152,  8.5, CLOUD_WHITE),

    ('Bank_13_LowerWest',
       78,  912,  -5.0, 280, 230, 16.0, CLOUD_CORE),

    ('Bank_14_LowerConvection',
      355,  919,   3.0, 220, 202, 15.0, CLOUD_CORE),

    ('Bank_15_LuminousBase',
      584,  961,  15.0, 164, 177, 12.0, CLOUD_WHITE),

    ('Bank_16_EngineWake',
      720,  868,  16.0, 113, 176,  8.0, CLOUD_RIM),
)

assert len(_R2_BANK) == 16

for _r2_spec in _R2_BANK:
    launched_cloud(*_r2_spec)

assert cloud_counter == 16


# ============================================================================
# CRYOGENIC CONDENSATION — 12 PHYSICAL VERTICAL FILAMENT VOLUMES
#
# The shell stays close to the vehicle. Most of the front-facing metal
# remains unobstructed, especially across the lower soot-streaked tank.
# ============================================================================

_R2_CRYO = (
    # name, H, F, center-z, radius-H, radius-F, radius-Z, material

    ('Cryo_PortUpper',
     -4.60, -0.65, 89.0, 0.76, 0.86, 12.5, CRYO_FINE),

    ('Cryo_PortMiddle',
     -4.78, -0.85, 68.5, 0.90, 0.97, 12.6, CRYO_DENSE),

    ('Cryo_PortLower',
     -4.75, -0.42, 48.5, 0.86, 0.93, 10.4, CRYO_BACKLIT),

    ('Cryo_StarboardUpper',
      4.60,  0.35, 91.0, 0.71, 0.86, 11.8, CRYO_BACKLIT),

    ('Cryo_StarboardMiddle',
      4.79,  0.46, 71.0, 0.93, 1.04, 12.1, CRYO_BACKLIT),

    ('Cryo_StarboardLower',
      4.88,  0.28, 51.2, 0.91, 1.03, 11.5, CRYO_BACKLIT),

    ('Cryo_FrontPortRibbon',
     -3.25, -3.48, 77.0, 0.57, 0.64, 14.2, CRYO_FINE),

    ('Cryo_FrontStarboardRibbon',
      3.13, -3.56, 61.5, 0.51, 0.63, 13.8, CRYO_FINE),

    ('Cryo_DorsalHigh',
     -1.15,  4.65, 83.0, 0.94, 0.71, 14.0, CRYO_DENSE),

    ('Cryo_DorsalLower',
      1.35,  4.61, 57.0, 0.89, 0.84, 13.6, CRYO_BACKLIT),

    ('Cryo_PortSkirt',
     -4.62, -1.30, _R2_EXIT_Z+2.0,
      1.03, 1.14, 5.1, CRYO_WARM),

    ('Cryo_StarboardSkirt',
      4.58,  1.39, _R2_EXIT_Z+1.5,
      1.02, 1.15, 5.5, CRYO_WARM),
)

assert len(_R2_CRYO) == 12

for (
    _r2_name, _r2_h, _r2_f, _r2_z,
    _r2_rx, _r2_ry, _r2_rz, _r2_mat,
) in _R2_CRYO:

    volume_lobe(
        _r2_name,
        P(_r2_h, _r2_f, _r2_z),
        (_r2_rx, _r2_ry, _r2_rz),
        _r2_mat,
        _R2_CRYO_COLLECTION,
        cryogenic=True,
    )

assert cloud_counter == 28


# ============================================================================
# RAPTOR COMBUSTION — SEVEN LOW-OVERLAP VOLUMETRIC JETS
#
# Original engine geometry is retained. The tightly packed exhaust
# streams merge into a central core and six surrounding turbulent jets.
# ============================================================================

def r2_combustion_material(name, core_strength, outer_strength):
    mat, nt, vol, local = r2_volume_base(name)

    sep = r2_shader_node(
        nt, 'ShaderNodeSeparateXYZ', -1300, 260
    )
    nt.links.new(local, sep.inputs[0])

    xy = r2_vector(
        nt, 'MULTIPLY', local,
        (1.0, 1.0, 0.0),
        -1300, 60,
    )

    radial = r2_vector(
        nt, 'LENGTH', xy, None, -1080, 50
    )

    turbulence_coord = r2_vector(
        nt, 'MULTIPLY', local,
        (1.30, 1.30, 3.45),
        -1290, -230,
    )

    texture = r2_fbm(
        nt, turbulence_coord,
        3.15, 3.2, 0.55,
        -1060, -260,
    )

    perturb = r2_math(
        nt, 'SUBTRACT', texture, 0.5,
        -820, -220,
    )

    perturb = r2_math(
        nt, 'MULTIPLY', perturb, 0.62,
        -620, -220,
    )

    radial_noise = r2_math(
        nt, 'ADD', radial, perturb,
        -410, 15,
    )

    profile = r2_math(
        nt, 'SUBTRACT', 1.01, radial_noise,
        -215, 15,
    )

    profile = r2_math(
        nt, 'MULTIPLY', profile, 2.55,
        -20, 15, True,
    )

    # Local z is +1 at the engine plane and -1 at the downstream end.
    axial = r2_math(
        nt, 'ADD', sep.outputs['Z'], 1.0,
        -1030, 330,
    )

    axial = r2_math(
        nt, 'MULTIPLY', axial, 0.5,
        -815, 330, True,
    )

    tail = r2_math(
        nt, 'POWER', axial, 0.72,
        -600, 330,
    )

    collar = r2_math(
        nt, 'SUBTRACT', 1.0, axial,
        -595, 520,
    )

    collar = r2_math(
        nt, 'MULTIPLY', collar, 34.0,
        -390, 520, True,
    )

    axial_mask = r2_math(
        nt, 'MULTIPLY', tail, collar,
        -180, 360,
    )

    jet = r2_math(
        nt, 'MULTIPLY', profile, axial_mask,
        35, 305,
    )

    density = r2_math(
        nt, 'MULTIPLY', jet, 0.058,
        260, 340,
    )

    nt.links.new(density, vol.inputs['Density'])

    vol.inputs['Color'].default_value = (
        0.82, 0.225, 0.026, 1.0
    )

    hot = r2_math(
        nt, 'SUBTRACT', 0.76, radial_noise,
        20, -190,
    )

    hot = r2_math(
        nt, 'MULTIPLY', hot, 1.85,
        225, -190, True,
    )

    heat = r2_math(
        nt, 'MULTIPLY', hot, axial,
        440, -190,
    )

    color = r2_color_mix(
        nt,
        heat,
        (1.0, 0.057, 0.002),
        (1.0, 0.665, 0.205),
        670, -160,
        'Amber sheath to white-hot core',
    )

    if vol.inputs.get('Emission Color') is not None:
        nt.links.new(color, vol.inputs['Emission Color'])

    strength = r2_math(
        nt,
        'MULTIPLY',
        heat, core_strength-outer_strength,
        440, -400,
    )

    strength = r2_math(
        nt, 'ADD', strength, outer_strength,
        650, -400,
    )

    strength = r2_math(
        nt, 'MULTIPLY', strength, jet,
        840, -340,
    )

    if vol.inputs.get('Emission Strength') is not None:
        nt.links.new(strength, vol.inputs['Emission Strength'])

    return mat


R2_FIRE_CORE = r2_combustion_material(
    'R2 Combustion | White-orange Raptor core',
    4.75, 0.80,
)

R2_FIRE_OUTER = r2_combustion_material(
    'R2 Combustion | Amber supersonic shear layer',
    3.45, 0.64,
)


def r2_jet_mesh(index, material):
    segments = 24

    stations = (
        # local z, local radius
        ( 1.000, 0.65),
        ( 0.930, 0.79),
        ( 0.790, 0.93),
        ( 0.590, 0.87),
        ( 0.330, 1.00),
        ( 0.050, 0.91),
        (-0.240, 1.04),
        (-0.520, 0.93),
        (-0.790, 0.76),
        (-1.000, 0.42),
    )

    verts = []
    faces = []

    for row, (z, radius) in enumerate(stations):
        for j in range(segments):
            a = 2.0*pi*j/segments

            wobble = (
                1.0
                + 0.033*sin(5*a+0.93*row+index*0.87)
                + 0.024*sin(3*a-1.11*row+index)
            )

            r = radius*wobble

            verts.append((
                r*cos(a)+0.029*sin(row*1.7+index),
                r*sin(a)+0.032*cos(row*1.4+index),
                z,
            ))

    for row in range(len(stations)-1):
        for j in range(segments):
            k = (j+1) % segments

            faces.append((
                row*segments+j,
                (row+1)*segments+j,
                (row+1)*segments+k,
                row*segments+k,
            ))

    faces.append(tuple(range(segments)))

    base = (len(stations)-1)*segments
    faces.append(
        tuple(reversed(range(base, base+segments)))
    )

    obj = r2_mesh_object(
        'PLUME_Flame_RaptorJet_%02d' % index,
        verts, faces, material, _R2_FIRE_COLLECTION,
    )

    bm = _r2_bmesh.new()
    bm.from_mesh(obj.data)

    _r2_bmesh.ops.recalc_face_normals(
        bm, faces=list(bm.faces)
    )

    assert all(edge.is_manifold for edge in bm.edges)

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    return obj


for _r2_i in range(7):
    _r2_center_jet = _r2_i == 0

    if _r2_center_jet:
        _r2_h = 0.0
        _r2_f = 0.0
        _r2_length = 29.0
        _r2_radius = 1.31
        _r2_mat = R2_FIRE_CORE
    else:
        _r2_a = (
            2.0*pi*(_r2_i-1)/6.0
            + radians(11.0)
        )

        _r2_h = 2.58*cos(_r2_a)
        _r2_f = 2.58*sin(_r2_a)
        _r2_length = 24.0+2.25*sin(2.31*_r2_i)
        _r2_radius = 1.22
        _r2_mat = R2_FIRE_OUTER

    _r2_jet = r2_jet_mesh(_r2_i, _r2_mat)

    _r2_jet.location = P(
        _r2_h,
        _r2_f,
        _R2_EXIT_Z-0.085-_r2_length*0.5,
    )

    _r2_jet.scale = (
        _r2_radius,
        _r2_radius,
        _r2_length*0.5,
    )

    _r2_jet.rotation_mode = 'QUATERNION'
    _r2_jet.rotation_quaternion = _R2_ORIENTATION

    r2_register_volume(_r2_jet)


# ============================================================================
# ROUND 2 | VOLUME AND MATERIAL INTEGRITY CHECKS
# ============================================================================

bpy.context.view_layer.update()

_r2_plume_objects = [
    obj for obj in scene.objects
    if obj.name.startswith('PLUME_')
]

assert cloud_counter == 35
assert len(_r2_created_volumes) == 35
assert len(_r2_plume_objects) == 35
assert len(_r2_plume_objects) <= 36

assert sum(
    obj.name.startswith('PLUME_Bank_')
    for obj in _r2_plume_objects
) == 16

assert sum(
    obj.name.startswith('PLUME_Cryo_')
    for obj in _r2_plume_objects
) == 12

assert sum(
    obj.name.startswith('PLUME_Flame_')
    for obj in _r2_plume_objects
) == 7


def r2_volume_materials(obj):
    results = []

    for slot in obj.material_slots:
        mat = slot.material

        if mat is None or not mat.use_nodes:
            continue

        for n in mat.node_tree.nodes:
            if (
                n.type == 'OUTPUT_MATERIAL'
                and n.inputs.get('Volume') is not None
                and n.inputs['Volume'].is_linked
            ):
                results.append(mat)
                break

    return results


_r2_unprefixed_volumes = []

for _r2_obj in scene.objects:
    if _r2_obj.type not in {'MESH', 'VOLUME', 'CURVE'}:
        continue

    _r2_vmats = r2_volume_materials(_r2_obj)

    if (
        (_r2_vmats or _r2_obj.type == 'VOLUME')
        and not _r2_obj.name.startswith('PLUME_')
    ):
        _r2_unprefixed_volumes.append(_r2_obj.name)

assert not _r2_unprefixed_volumes, (
    'Volume objects without PLUME_ prefix: '
    + str(_r2_unprefixed_volumes)
)

for _r2_obj in _r2_plume_objects:
    assert _r2_obj.type == 'MESH'
    assert all(float(a) > 0.0 for a in _r2_obj.scale)

    _r2_vmats = r2_volume_materials(_r2_obj)

    assert _r2_vmats, (
        'Missing volume shader on '+_r2_obj.name
    )

    for _r2_mat in _r2_vmats:
        _r2_vol_nodes = [
            n for n in _r2_mat.node_tree.nodes
            if n.type == 'PRINCIPLED_VOLUME'
        ]

        if not _r2_vol_nodes:
            _r2_vol_nodes = [
                n for n in _r2_mat.node_tree.nodes
                if n.bl_idname == 'ShaderNodeVolumePrincipled'
            ]

        assert _r2_vol_nodes

        for _r2_vol in _r2_vol_nodes:
            assert abs(
                _r2_vol.inputs['Anisotropy'].default_value-0.65
            ) < 1.0e-5

# Validate each unique mesh once, including shared cloud boundaries.
_r2_checked_meshes = set()

for _r2_obj in _r2_plume_objects:
    _r2_mesh_id = _r2_obj.data.as_pointer()

    if _r2_mesh_id in _r2_checked_meshes:
        continue

    _r2_checked_meshes.add(_r2_mesh_id)

    _r2_bm = _r2_bmesh.new()
    _r2_bm.from_mesh(_r2_obj.data)

    assert all(e.is_manifold for e in _r2_bm.edges), (
        'Open volume boundary: '+_r2_obj.name
    )

    assert abs(_r2_bm.calc_volume(signed=True)) > 1.0e-6

    _r2_bm.free()


# Retain convenient count names for the original final reporting block.
plume_count = len(_r2_plume_objects)
flame_count = 7
cryo_count = 12

scene['starship_round'] = 2
scene['round2_plume_count'] = plume_count
scene['round2_bank_count'] = 16
scene['round2_cryo_count'] = 12
scene['round2_jet_count'] = 7
scene['round2_tower_rake_deg'] = float(
    _r2_math.degrees(
        _r2_math.atan(_R2_TOWER_PARAMS[4])
    )
)

print('='*76)
print('STARSHIP V3 / BOOSTER 23 — ROUND 2')
print('Procedural volumetric meshes:', plume_count)
print('Exhaust bank: 16 | Cryogenic: 12 | Combustion: 7')
print('Cycles samples:', scene.cycles.samples)
print('Volume bounces:', scene.cycles.volume_bounces)
print('AgX exposure:', scene.view_settings.exposure)
print('All volume boundaries are closed and manifold.')
print('All volume objects use the PLUME_ prefix.')
print('='*76)
scene.frame_set(1)

scene['reconstruction'] = 'Starship V3 / Super Heavy 23 / Mechazilla'
scene['reference_resolution'] = '1536 x 1024'
scene['geometry_units'] = 'meters'
scene['engine_count'] = 33
scene['grid_fin_count'] = 3
scene['vehicle_height_m'] = STACK_HEIGHT
scene['engine_exit_z_m'] = EXIT_Z
scene['nose_z_m'] = NOSE_Z
scene['camera_projection'] = 'Physical perspective with calibrated shift'
scene['volume_prefix'] = 'PLUME_'
scene['procedural_seed'] = SEED

cam['nose_target_px'] = [801.0, 16.0]
cam['engine_target_px'] = [865.0, 916.0]
cam['crown_target_px'] = [1075.0, 296.0]
cam['chopstick_target_px'] = [772.0, 412.0]

bpy.context.view_layer.update()

for obj in scene.objects:
    if obj.type != 'MESH':
        continue

    has_volume = False

    for slot in obj.material_slots:
        m = slot.material

        if not m or not m.use_nodes:
            continue

        for n in m.node_tree.nodes:
            if n.type == 'OUTPUT_MATERIAL':
                if n.inputs['Volume'].is_linked:
                    has_volume = True
                    break

        if has_volume:
            break

    if has_volume:
        assert obj.name.startswith('PLUME_'), (
            'Unprefixed volumetric object: ' + obj.name
        )

    if obj.name.startswith('PLUME_'):
        assert has_volume, (
            'Solid object incorrectly classified as plume: ' + obj.name
        )

for obj in bpy.context.selected_objects:
    obj.select_set(False)

cam.select_set(True)
bpy.context.view_layer.objects.active = cam

for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            space = area.spaces.active

            if hasattr(space, 'region_3d'):
                space.region_3d.view_perspective = 'CAMERA'
                space.region_3d.view_camera_zoom = 0

            space.clip_start = 0.05
            space.clip_end = 3000.0

print('\n========== RECONSTRUCTION READY ==========')

report_landmark('Nose tip', Z*NOSE_Z)
report_landmark('Raptor cluster', Z*EXIT_Z)
report_landmark('Grid fin A', g1+Z*GRID_Z)
report_landmark('Grid fin B', g2+Z*GRID_Z)
report_landmark('Chopstick tip', TIP_FRONT)
report_landmark('Crown anchor', crown_anchor)

print('Raptor engines:', len(engine_positions))
print('Organic volume lobes:', cloud_counter)
print('Grid fin elevation:', round(GRID_Z, 3))
print('Camera:', scene.camera.name)
print('Lens mm:', round(cam_data.lens, 4))
print('Scene objects:', len(scene.objects))

print(
    'Solid mesh objects:',
    sum(
        1 for obj in scene.objects
        if obj.type == 'MESH' and not obj.name.startswith('PLUME_')
    )
)

print(
    'Volumetric objects:',
    sum(
        1 for obj in scene.objects
        if obj.name.startswith('PLUME_')
    )
)

print('All volumetric objects passed prefix validation.')
print('Scene construction complete.')

# ROUND 3 | Finalize build-only execution for external render harnesses.
if not _R3_SCENE_FINALIZED:
    _r3_finish()
