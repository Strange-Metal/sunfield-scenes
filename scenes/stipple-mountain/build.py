import math, bpy, numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 2
scene.render.use_persistent_data = True

# Standard view transform keeps #ffffff exact (255, 255, 255) instead of AgX grey.
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0

def srgb_to_linear(hex_str):
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    c = lambda v: v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return (c(r), c(g), c(b), 1.0)

def _hash2(ix, iy, seed=1337):
    n = ix * 374761393 + iy * 668265263 + seed * 1442695041
    n = (n ^ (n >> 13)) * 1274126177
    return ((n ^ (n >> 16)) & 0x7FFFFFFF).astype(np.float64) / 2147483647.0

def value_noise(x, y, seed=1337):
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - ix, y - iy
    ux = fx**3 * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy**3 * (fy * (fy * 6.0 - 15.0) + 10.0)
    v00, v10 = _hash2(ix, iy, seed), _hash2(ix + 1, iy, seed)
    v01, v11 = _hash2(ix, iy + 1, seed), _hash2(ix + 1, iy + 1, seed)
    return (v00 + (v10 - v00) * ux) + ((v01 + (v11 - v01) * ux) - (v00 + (v10 - v00) * ux)) * uy

def fbm(x, y, octaves=3, base_freq=0.055, seed=101):
    tot, amp, freq, norm = np.zeros_like(x), 1.0, base_freq, 0.0
    for i in range(octaves):
        ca, sa = math.cos(0.45 * i + 0.2), math.sin(0.45 * i + 0.2)
        tot += (2.0 * value_noise((x * ca - y * sa) * freq, (x * sa + y * ca) * freq, seed + i * 53) - 1.0) * amp
        norm += amp; freq *= 2.04; amp *= 0.5
    return tot / norm

def ridged_mf(x, y, octaves=6, base_freq=0.092, seed=42):
    tot, amp, freq, wt, norm = np.zeros_like(x), 1.0, base_freq, np.ones_like(x), 0.0
    for i in range(octaves):
        ca, sa = math.cos(0.62 * i + 0.35), math.sin(0.62 * i + 0.35)
        n = value_noise((x * ca - y * sa) * freq, (x * sa + y * ca) * freq, seed + i * 97)
        sig = ((1.0 - np.abs(2.0 * n - 1.0)) ** 2.05) * wt
        wt = np.clip(sig * 1.85, 0.25, 1.0)
        tot += sig * amp; norm += amp; freq *= 2.12; amp *= 0.50
    return tot / norm

def eval_terrain(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    wx = x + 3.0 * fbm(x, y, seed=101)
    wy = y + 2.4 * fbm(x + 19.7, y - 11.3, seed=202)
    crag = ridged_mf(wx, wy)
    roll = 0.5 + 0.5 * fbm(wx, wy, base_freq=0.10, seed=919)
    u_r = np.clip((x + 23.0) / 40.0, 0.0, 1.25)
    chain = (0.5 + 0.5 * np.sin((0.62 * wy - 0.14 * wx) * 0.96 + 0.5)) ** 1.60
    fg = (2.1 + 1.4 * u_r) * np.exp(-((y - 4.8) / 6.2) ** 2) * (0.28 + 0.88 * chain) * (0.58 + 0.52 * roll)
    fg += 3.3 * np.exp(-(((x + 17.5) / 5.4) ** 2 + ((y - 3.6) / 2.6) ** 2)) * (0.82 + 0.25 * roll)
    fg += 3.25 * np.exp(-(((x + 11.2) / 4.4) ** 2 + ((y - 4.8) / 2.5) ** 2)) * (0.80 + 0.28 * roll)
    fg += 3.65 * np.exp(-(((x - 4.8) / 4.3) ** 2 + ((y - 7.2) / 2.6) ** 2)) * (0.76 + 0.34 * crag)
    fg += 4.45 * np.exp(-(((x - 13.8) / 5.0) ** 2 + ((y - 5.0) / 2.8) ** 2)) * (0.78 + 0.30 * roll)
    mid = (1.5 + 5.0 * (u_r ** 1.6)) * np.exp(-((y - 17.5) / 8.0) ** 2) * (0.25 + 0.90 * chain) * (0.42 + 0.85 * crag)
    back = (2.6 + 4.2 * (u_r ** 1.45)) * np.exp(-((y - 34.5) / 8.0) ** 2) * (0.35 + 0.90 * crag)
    dp = np.sqrt(((x - 14.4) / 1.22) ** 2 + ((y - 24.8) / 0.98) ** 2 + 0.14)
    hero = (11.6 * np.maximum(0.0, 1.0 - dp / 15.8) ** 1.38 + 2.2 * np.exp(-dp / 5.4)) * (0.78 + 0.28 * crag)
    s1 = 6.9 * np.exp(-np.sqrt(((x - 8.2) / 4.7) ** 2 + ((y - 21.6) / 3.6) ** 2 + 0.14)) * (0.74 + 0.32 * crag)
    s2 = 5.2 * np.exp(-np.sqrt(((x - 2.6) / 4.5) ** 2 + ((y - 19.0) / 3.5) ** 2 + 0.16)) * (0.72 + 0.34 * crag)
    return np.maximum(0.0, fg + mid + back + hero + s1 + s2 - 1.05 * (1.0 - chain) * 0.68)

NX, NY = 700, 535
xs, ys = np.linspace(-26.0, 25.0, NX), np.linspace(0.6, 44.0, NY)
GX, GY = np.meshgrid(xs, ys)
GX[1::2, :] += 0.5 * (xs[1] - xs[0])
GZ = eval_terrain(GX, GY)

# Find hero summit and aim 50mm telephoto camera to place apex at NDC (0.914, 0.902)
mask = (GX > 9.0) & (GX < 20.0) & (GY > 20.0) & (GY < 30.0)
py_i, px_i = np.unravel_index(np.argmax(np.where(mask, GZ, -1e9)), GZ.shape)
SUMMIT = Vector((float(GX[py_i, px_i]), float(GY[py_i, px_i]), float(GZ[py_i, px_i])))
CAM_POS = Vector((-1.8, -24.0, 6.2))
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
scene.collection.objects.link(cam)
cam.location, cam.data.lens, scene.camera = CAM_POS, 50.0, cam
scene.render.resolution_x, scene.render.resolution_y = 1200, 630
tx, tz = 0.5, 6.8
for _ in range(14):
    cam.rotation_euler = (Vector((tx, 18.0, tz)) - CAM_POS).normalized().to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    ndc = world_to_camera_view(scene, cam, SUMMIT)
    tx += (ndc.x - 0.914) * 18.0; tz += (ndc.y - 0.902) * 10.0

# Surface normals, back-right rim light, valley mist, and dual-polarity shading
dZ_dy, dZ_dx = np.gradient(GZ, ys, xs)
inv = 1.0 / np.sqrt(dZ_dx**2 + dZ_dy**2 + 1.0)
NX_n, NY_n, NZ_n = -dZ_dx * inv, -dZ_dy * inv, inv
L = np.array([0.66, 0.64, 0.39]); L /= np.linalg.norm(L)
ndotl = np.clip(NX_n * L[0] + NY_n * L[1] + NZ_n * L[2], 0.0, 1.0)
local_max = np.maximum.reduce([GZ, np.roll(GZ, 12, 0), np.roll(GZ, -12, 0), np.roll(GZ, 12, 1), np.roll(GZ, -12, 1)])
mist = np.clip(np.clip((GY - 0.52 * np.maximum(0.0, GX + 2.0) - 15.0) / 24.0, 0.0, 0.94) ** 1.25
               + 0.54 * np.clip((local_max - GZ) / 3.2, 0.0, 1.0) ** 1.3 * np.clip((GY - 2.0) / 10.0, 0.24, 1.0), 0.0, 0.97)
surf_dark = np.clip(np.clip((0.61 - ndotl) / 0.42, 0.0, 1.0) ** 0.82 * (1.0 - mist) * 1.25, 0.0, 0.98)

# 1. Opaque occluder mesh recessed 26 mm behind the dots
m = bpy.data.meshes.new("Occluder")
verts = np.column_stack(((GX - NX_n * 0.026).ravel(), (GY - NY_n * 0.026).ravel(), (GZ - NZ_n * 0.026).ravel())).astype(np.float32)
r_i, c_i = np.arange(NY - 1, dtype=np.int32)[:, None], np.arange(NX - 1, dtype=np.int32)[None, :]
v00 = (r_i * NX + c_i).ravel()
faces = np.column_stack((v00, v00 + 1, v00 + NX + 1, v00 + NX))
m.vertices.add(len(verts)); m.vertices.foreach_set("co", verts.ravel())
m.loops.add(len(faces) * 4); m.loops.foreach_set("vertex_index", faces.ravel())
m.polygons.add(len(faces)); m.polygons.foreach_set("loop_start", np.arange(0, len(faces) * 4, 4, dtype=np.int32))
m.polygons.foreach_set("loop_total", np.full(len(faces), 4, dtype=np.int32))
m.attributes.new("surf_dark", "FLOAT", "POINT").data.foreach_set("value", surf_dark.ravel().astype(np.float32))
m.update()
occ = bpy.data.objects.new("Occluder", m); scene.collection.objects.link(occ)
occ.visible_diffuse = occ.visible_glossy = occ.visible_shadow = False

# 2. Helper to turn vertex arrays into native OptiX PointCloud spheres via Geometry Nodes
def make_dots(name, pts, rad, attrs, mat):
    dm = bpy.data.meshes.new(name)
    dm.vertices.add(len(rad)); dm.vertices.foreach_set("co", pts.astype(np.float32).ravel())
    dm.attributes.new("pt_radius", "FLOAT", "POINT").data.foreach_set("value", rad.astype(np.float32))
    for k, v in attrs.items():
        dm.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", v.astype(np.float32))
    dm.update()
    o = bpy.data.objects.new(name, dm); scene.collection.objects.link(o)
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    ng = bpy.data.node_groups.new(name + "_GN", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ni, no = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    nr = ng.nodes.new("GeometryNodeInputNamedAttribute"); nr.data_type = "FLOAT"; nr.inputs["Name"].default_value = "pt_radius"
    m2p = ng.nodes.new("GeometryNodeMeshToPoints"); sm = ng.nodes.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat
    ng.links.new(ni.outputs[0], m2p.inputs["Mesh"]); ng.links.new(nr.outputs["Attribute"], m2p.inputs["Radius"])
    ng.links.new(m2p.outputs["Points"], sm.inputs["Geometry"]); ng.links.new(sm.outputs[0], no.inputs[0])
    o.modifiers.new("ToPoints", "NODES").node_group = ng

# Materials + world wired for instant palette swaps
def build_materials():
    w = bpy.data.worlds.new("W"); scene.world = w; wt = w.node_tree; wt.nodes.clear()
    bg = wt.nodes.new("ShaderNodeBackground"); bg.name = "WorldBg"; wt.links.new(bg.outputs[0], wt.nodes.new("ShaderNodeOutputWorld").inputs[0])

    om = bpy.data.materials.new("OccMat"); ot = om.node_tree; ot.nodes.clear()
    mix = ot.nodes.new("ShaderNodeMix"); mix.name = "SurfaceToneMix"; mix.data_type = "RGBA"
    a = ot.nodes.new("ShaderNodeAttribute"); a.attribute_name = "surf_dark"
    em = ot.nodes.new("ShaderNodeEmission")
    ot.links.new(a.outputs["Fac"], mix.inputs["Factor"]); ot.links.new(mix.outputs["Result"], em.inputs["Color"])
    ot.links.new(em.outputs[0], ot.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    occ.data.materials.append(om)

    pm = bpy.data.materials.new("StippleMat"); pt = pm.node_tree; pt.nodes.clear()
    mp = pt.nodes.new("ShaderNodeMix"); mp.name = "PolarityMix"; mp.data_type = "RGBA"
    mm = pt.nodes.new("ShaderNodeMix"); mm.name = "MistFadeMix"; mm.data_type = "RGBA"
    ap = pt.nodes.new("ShaderNodeAttribute"); ap.attribute_name = "polarity"
    am = pt.nodes.new("ShaderNodeAttribute"); am.attribute_name = "mist"
    pe = pt.nodes.new("ShaderNodeEmission")
    pt.links.new(ap.outputs["Fac"], mp.inputs["Factor"]); pt.links.new(am.outputs["Fac"], mm.inputs["Factor"])
    pt.links.new(mp.outputs["Result"], mm.inputs["A"]); pt.links.new(mm.outputs["Result"], pe.inputs["Color"])
    pt.links.new(pe.outputs[0], pt.nodes.new("ShaderNodeOutputMaterial").inputs[0])

    cm = bpy.data.materials.new("AccentMat"); ct = cm.node_tree; ct.nodes.clear()
    ce = ct.nodes.new("ShaderNodeEmission"); ce.name = "AccentEmission"
    ct.links.new(ce.outputs[0], ct.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    return pm, cm

dot_mat, curve_mat = build_materials()
pol = np.clip((surf_dark.ravel() - 0.44) / 0.16, 0.0, 1.0)
rad = np.full(GX.size, 0.020, dtype=np.float32)
make_dots("Stipple", np.column_stack((GX.ravel(), GY.ravel(), GZ.ravel())), rad, {"polarity": pol, "mist": mist.ravel()}, dot_mat)

# Accent trajectory climbing to summit (replace with any CSV / benchmark array)
wp = np.array([(-19.0, 9.2), (-11.2, 7.6), (-5.0, 10.0), (1.8, 14.5), (7.8, 19.0), (13.0, 22.2), (SUMMIT.x, SUMMIT.y)])
t_lin = np.linspace(0, len(wp) - 1, 250)
cx = np.interp(t_lin, np.arange(len(wp)), wp[:, 0])
cy = np.interp(t_lin, np.arange(len(wp)), wp[:, 1])
cz = eval_terrain(cx, cy) + 0.22; cz[-1] = SUMMIT.z + 0.24
cr = np.full(250, 0.052, dtype=np.float32); cr[-1] = 0.135
make_dots("Trajectory", np.column_stack((cx, cy, cz)), cr, {}, curve_mat)

def apply_palette(bg, surf_dark_hex, dot_light, dot_dark, accent, strength=1.05):
    scene.world.node_tree.nodes["WorldBg"].inputs["Color"].default_value = srgb_to_linear(bg)
    sm = bpy.data.materials["OccMat"].node_tree.nodes["SurfaceToneMix"]
    sm.inputs["A"].default_value, sm.inputs["B"].default_value = srgb_to_linear(bg), srgb_to_linear(surf_dark_hex)
    pm = bpy.data.materials["StippleMat"].node_tree.nodes["PolarityMix"]
    pm.inputs["A"].default_value, pm.inputs["B"].default_value = srgb_to_linear(dot_light), srgb_to_linear(dot_dark)
    bpy.data.materials["StippleMat"].node_tree.nodes["MistFadeMix"].inputs["B"].default_value = srgb_to_linear(bg)
    ae = bpy.data.materials["AccentMat"].node_tree.nodes["AccentEmission"]
    ae.inputs["Color"].default_value, ae.inputs["Strength"].default_value = srgb_to_linear(accent), strength

apply_palette("#ffffff", "#0a0a0a", "#080808", "#f0f0f0", "#ff5200", 1.05)
