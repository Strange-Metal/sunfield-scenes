# sunfield-scenes

Blender 5.2 `.blend` scenes and Python build scripts published alongside the [Sunfield blog](https://sunfield.dev/blog).

All `.blend` files are stored in Git LFS with packed textures so they open and render offline with no external mounts.

## Scenes

| Scene | `.blend` (Git LFS) | Script | Blog post |
|---|---|---|---|
| [Starship V3 liftoff](scenes/starship-v3-opencv/) | `starship-v3.blend` (2.5 MB) | `build.py`, `opencv_verify.py` | [OpenCV visual verification on Starship V3](https://sunfield.dev/blog/opencv-visual-verification-loop-3d-ai-blender-starship-v3) |
| [Library of Alexandria](scenes/library-of-alexandria/) | `alexandria-48bc.blend` (98 MB) | `build.py` | [240-frame Cycles OptiX dolly under $1](https://sunfield.dev/blog/240-frame-cycles-optix-dolly-under-one-dollar) |
| [Midnight Rangefinder](scenes/midnight-rangefinder/) | `midnight-rangefinder.blend` (186 MB) | `build.py` | [gLTF to Cycles AgX product packshots](https://sunfield.dev/blog/gltf-to-cycles-agx-product-packshots) |
| [Stipple Mountain](scenes/stipple-mountain/) | `stipple-mountain.blend` (16 MB) | `build.py` | [Procedural stipple mountain launch graphics](https://sunfield.dev/blog/procedural-stipple-mountain-launch-graphics-blender-api) |

## Usage

Install Git LFS before cloning so `.blend` binaries download instead of pointer files:

```bash
git lfs install
git clone https://github.com/Strange-Metal/sunfield-scenes.git
```

Open any `.blend` in Blender 5.2 LTS (Cycles GPU or CPU) or run the scene scripts on [sunfield.dev](https://sunfield.dev).

## License

Code is MIT. Packed PolyHaven textures and HDRIs inside `alexandria-48bc.blend` and `midnight-rangefinder.blend` are CC0.
