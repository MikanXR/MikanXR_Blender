# CLAUDE.md

Guidance for Claude Code when working in this repository. MikanXR_Blender is a Blender extension that imports a shot folder (format `mikan-shot`) written by the MikanXR editor and builds a Cycles scene from it. The format is defined by MikanXR's `docs/reference/shot-export.md`. This repo only reads it.

## Layout

- `mikanxr_blender/`: the extension, the folder that gets zipped
	- `shot.py`: parses and validates the folder. No `bpy`.
	- `convert.py`: every conversion between Mikan and Blender. No `bpy`.
	- `build_scene.py`: makes the camera, plate, meshes, world and key light
	- `compositor.py`: the default plate composite
	- `operators.py`: File > Import > Mikan Shot
- `tests/`: `test_shot.py` (pytest), `blender_checks.py` (headless Blender), `synthetic_shot.py` (the fixture both use)

## Rules

- `convert.py` is the single conversion point. Mikan's world is right handed, +Y up, -Z forward, meters. Blender (x, y, z) is Mikan (x, -z, y). Nothing else in the tree flips an axis or converts an intrinsic.
- `shot.py` and `convert.py` stay free of `bpy`, so they run under plain pytest.
- The minimum Blender is 5.0. The compositor is a node group on `scene.compositing_node_group`, and animation goes through `Action.fcurve_ensure_for_datablock`. Neither exists before 5.0.
- Standard library and Blender's bundled modules only. No third-party packages.
- A change to anything that places the camera, a mesh, or the environment is not done until `tests/blender_checks.py` passes in headless Blender.
- A newer `mikan-shot` version than the add-on knows is refused with a message, never read on a guess.

## Facts found by experiment

- A shadow catcher under a transparent film leaves alpha 0 where it hides an object behind it, so the meshes need no holdout copy.
- Where the shadow goes depends on the Shadow Catcher pass. With the pass off, the shadow is in the render's alpha (black at about 0.94 alpha in a hard shadow). With the pass on, the render's alpha carries no shadow at all and the pass holds a colour to multiply the plate by, bounce light included. The default composite turns the pass on and multiplies.
- A camera record belongs to the plate frame its `time_us` names, and Blender decides which scene frame shows that plate frame. Frame n of a movie clip looks for the time (n - 1) / rate, with the rate Blender reads from the movie, and shows the latest plate frame presented at or before it. It does not round. One real take runs at 29.9967 fps in a 30 fps stream with a 67 ms first frame, so each plate frame is presented a few microseconds past its mark and shows a frame later than rounding its time gives. Keyed by rounding, the camera ran one frame ahead of the plate for the whole take, about 10 px of slide at the marker. `shot.first_frame_showing` is the rule, `shot.records_by_frame` the record on each scene frame, and a frame on which the plate repeats is keyed with the same record again.
- The plate against the camera is not covered by `blender_checks.py`, which has no second decoder to say which plate frame a render shows. It was checked once by rendering the take and matching each render's background against the plate decoded with OpenCV by timestamp: all 864 frames showed the plate frame of their keyed record.
- Blender's default AgX view transform dims and desaturates the plate in the composite. The import sets Standard.
- The reprojection check compares only points the frame shows. A vertex beside the camera projects thousands of pixels outside the image, where float rounding alone reads as tens of pixels of error.
- In a 5.x compositor node group, `ShaderNodeMix` has several sockets of the same name. Pick them by `identifier` (`A_Color`, `B_Color`, `Result_Color`) and `enabled`.
- A world Environment Texture needs its vector turned by -90 degrees about Z for a Mikan lat-long image (centre -Z, right +X, top +Y) to land where Mikan's world puts it. `blender_checks.py` renders the world along three axes to hold this.
- `world_to_camera_view` accounts for lens shift, sensor fit and pixel aspect, which is what makes it a fair reference for the reprojection check.

## Verification

```
python -m pytest tests
blender --background --factory-startup --python tests/blender_checks.py
```

## Writing

Plain text, short sentences, no em dashes, no emoji. Paths and placeholders in backticks. Keep README.md aimed at users and this file aimed at Claude.
