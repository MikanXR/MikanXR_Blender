# CLAUDE.md

Guidance for Claude Code when working in this repository. MikanXR_Blender is a Blender extension that imports a shot folder (format `mikan-shot`, versions 1 and 2) written by the MikanXR editor and builds a Cycles scene from it, or a recording folder (format `mikan-recording`) and builds one scene per shot. The format is defined by MikanXR's `docs/reference/shot-export.md`. This repo only reads it.

## Layout

- `mikanxr_blender/`: the extension, the folder that gets zipped
	- `shot.py`: parses and validates a shot folder and a recording's `recording.json`. No `bpy`.
	- `convert.py`: every conversion between Mikan and Blender. No `bpy`.
	- `build_scene.py`: makes the camera, plate, meshes, avatars, shape planes, spot lights, sound strips, world and key light, into the context's scene or one given, and a recording's scenes
	- `compositor.py`: the default plate composite
	- `operators.py`: File > Import > Mikan Shot and File > Import > Mikan Recording
- `tests/`: `test_shot.py` (pytest), `blender_checks.py` (headless Blender), `synthetic_shot.py` (the fixture both use, with one avatar whose model is not a VRM and two audio stems that are real WAV files, a shapes and textures block behind `with_shapes` whose one real movie `blender_checks.py` writes, a `lights.json` behind `with_lights`, and a recording of two version 2 shots sharing one mesh in `shared/meshes`)

## Rules

- `convert.py` is the single conversion point. Mikan's world is right handed, +Y up, -Z forward, meters. Blender (x, y, z) is Mikan (x, -z, y). Nothing else in the tree flips an axis or converts an intrinsic.
- `shot.py` and `convert.py` stay free of `bpy`, so they run under plain pytest.
- The minimum Blender is 5.0. The compositor is a node group on `scene.compositing_node_group`, and animation goes through `Action.fcurve_ensure_for_datablock`. Neither exists before 5.0.
- Standard library and Blender's bundled modules only. No third-party packages.
- The VRM add-on (extension id `vrm`, VRM Add-on for Blender) is an optional dependency for avatars. It is reached only through its operator `bpy.ops.import_scene.vrm` and the RNA properties it registers, never by importing its modules. Its absence is detected with `"vrm" in dir(bpy.ops.import_scene)` and turns into a warning.
- An avatar's model space is the recording client's (glTF axes, facing -Z). `convert.MODEL_TO_IMPORTED` is where the VRM add-on's import puts it in Blender, and the avatar keying reads every bone through it. Joint poses are relative to the avatar root, not the parent.
- A change to anything that places the camera, a mesh, or the environment is not done until `tests/blender_checks.py` passes in headless Blender.
- A shape's plane is built in the shape's own space from its size (`convert.quad_corners`), with no axis change, so its object matrix is `convert.shape_matrix_to_blender`: `MIKAN_TO_BLENDER @ transform`, the camera's composition. The conjugated `mesh_matrix_to_blender` is only for a glTF import, whose vertices the importer has already moved into Blender's axes.
- A shape plane is a picture card: an emission of its texture movie at strength 1, seen by camera rays only, not a shadow catcher, and outside `report.mesh_roots` (it is in `report.shapes`). A texture movie's image user starts on `build_scene.PLATE_FIRST_FRAME`, the plate clip's `frame_start`, with no offset, so movie frame N shows on the scene frame of plate frame N. Each scene loads its own image, so a recording's scenes keep their own timing.
- A light's object matrix is `convert.light_matrix_to_blender`, the shape's composition: a Mikan spot and a Blender spot both shine down their own -Z. A key's bytes become colour and power only in `convert.light_color_and_watts`: colour is the bytes over the largest, and watts are `max_wattage * lumens_per_watt * largest / 255 / 683 * 2 / (1 - cos(half)) * LIGHT_STRENGTH_SCALE`, with `half` half the cone angle Blender takes. The cone factor is there because a fixture puts all its lumens in its cone and Blender's spot `energy` is the power of the whole point light.
- A light's colour and energy are keyed on the light datablock with `CONSTANT` interpolation, on the scene frame the camera is keyed on for the key's plate frame (`shot.light_keys_by_frame`, through `frame_numbers`), never on the plate frame's own number. A key past the last plate frame goes on the last frame, and `add_lights` warns once per light. A light whose keys are all zero is still made, with zero energy. Lights are in `report.lights`.
- A light's cone angle and range may be 0, since the editor clamps neither. `shot.py` refuses only a negative or missing value. A cone angle under 1 degree gets Blender's narrowest cone, 1 degree, and the power of that cone. A range of 0 leaves `use_custom_distance` off.
- Known limits of the lights, stated in the README: the environment was captured with the real fixtures lit, so it and the spot lights can count the same light twice. A light that moves keeps its starting transform. Pixel grids are not exported.
- `shot.py` reports what it skips (an unknown shape kind, a shape naming an unlisted texture, an unknown light kind) in `Shot.warnings`, and `build_scene` copies them into the report.
- Every key of an import is put on its scene frame by one rate, the plate clip's `fps` (the shot's nominal rate with no plate), which `_build` passes to the camera, the avatars, the lights and the sound strips and records in `report.plate_rate`. The scene's `fps / fps_base` is that rate rounded into two fields, and on a real plate the two put some plate frames on different scene frames (10 of 252 in one take, at 30.12417030 against 30.12417060). Nothing keys by the scene's rate, and `blender_checks.py` reads `report.plate_rate`.
- The empty that places a shot's mesh is named `<mesh name> Root`. A MikanXR export names the glTF node inside the file as the shot names the mesh, so the empty cannot take that name without Blender numbering one of the two.
- A newer `mikan-shot` or `mikan-recording` version than the add-on knows is refused with a message, never read on a guess.
- A member path resolves inside the shot folder, or, for a version 2 shot only, inside the `shared` folder beside it. `shot._path_in_folder` is the one place that rule lives.
- A recording's shot is built into a scene of its own by `build_scene.build_scene(..., scene=, label=)`. The label, the shot folder's name, ends every datablock name the import gives, and an importer's names are relabelled the same way. An empty label leaves the single shot import's names as they were.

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
- A pose bone that inherits rotation and scale and is not connected is posed as `T = T_parent parent_rest^-1 rest basis` in armature space. `blender_checks.py` holds `convert.avatar_bone_bases` to it on a hand-built armature.

- An image loaded from an `.mp4` comes in with source `MOVIE`, and its `frame_duration` is the movie's frame count straight after the load. An image user maps a scene frame to a movie frame as a movie clip does: frame `frame_start` shows movie frame 1.
- A shape plane seen by camera rays alone renders at alpha 1 under the transparent film, so the default composite lays it over the plate with no change to the compositor. Left visible to other rays it would shadow the catchers and light them, and the Shadow Catcher pass would carry both onto the plate.
- A headless session writes an H.264 movie through a scene's sequencer: image strips, `image_settings.media_type = "VIDEO"`, `file_format = "FFMPEG"`, then `bpy.ops.render.render(animation=True, scene=name)`. Blender keeps a loaded movie open until it quits, so `blender_checks.py` lets its temporary folder fail to clean up.
- In 5.1 a sequence editor holds its strips in `strips` and `strips_all`. `sequences` and `sequences_all` are gone. A sound strip comes from `strips.new_sound(name, filepath, channel, frame_start)`, and its extent is read from `left_handle`, `right_handle` and `duration`, since `frame_final_start`, `frame_final_end` and `frame_final_duration` are deprecated for 6.0. A new scene has no sequence editor until `scene.sequence_editor_create()`.
- `new_sound` does not fail on a file that is missing or is not sound. It returns a strip one frame long whose `sound.samplerate` is 0 and whose `sound.channels` is `INVALID`. The import reads the sample rate to tell.
- A spot light's `energy` is the power of the point light its cone is cut from. A spot of 4 pi^2 W one meter above a white diffuse plane renders a radiance of 1.0 on its axis at a `spot_size` of 60 and of 120 degrees alike, which is an irradiance of P / (4 pi d^2). The manual says only that the watts are radiant flux and not a bulb's electrical watts.
- A spot is at full strength where the cosine of the angle off its axis is at least `cos(half) + (1 - cos(half)) * spot_blend`, and fades to nothing at `cos(half)`. Rendered at 60 degrees and a blend of 0.3, the light is whole at 0.8 of the half angle and at 0.70, 0.19 and 0.03 of whole at 0.90, 0.95 and 0.99 of it. `convert.spot_blend_for_inner_cone` rests on this.
- Cycles takes no notice of a light's `use_custom_distance` and `cutoff_distance`: a plane past the distance is lit as before. EEVEE is the engine that cuts the light there.
- In 5.1 a light's shadow is `Light.use_shadow`. `light.cycles.cast_shadow` is gone.
- `scene.frame_set(n, subframe=0.5)` evaluates an fcurve between two frames, which is how `blender_checks.py` holds that a light's keys do not ease.
- Blender 5.1 reads a 32 bit float WAV at 96 kHz and an RF64 WAV (checked with a small file that has the RF64 header, not one past 4 GB).
- A sound strip needs no scene audio setting to play or to mix down. A render carries sound only when the output is a video and `render.ffmpeg.audio_codec` is not `NONE`, which is its default. The import leaves the output settings alone.

- The glTF and VRM import operators link into the context's scene and view layer. `context.temp_override(scene=, view_layer=)` points them at another scene, headless included (a background session has a window). The VRM import also turns the window to that scene, so `build_scene` puts the window back.
- A scene that is not the window's is not flushed back to its original objects on `frame_set`. `blender_checks.py` reads a recording scene's camera and meshes from the depsgraph that `evaluated_depsgraph_get()` gives under an override for that scene.
- A dynamic `EnumProperty` with `ENUM_FLAG` takes its value from `bpy.ops` keyword arguments in either order against `filepath`, so the recording operator's shot list can be set from a script.
- Removing a scene leaves its objects, actions and worlds in the file until `bpy.data.orphans_purge`, and a later import of the same shot then numbers its names.

## Facts found by reading the VRM add-on (version 4.2.2)

- It imports through Blender's glTF importer with `guess_original_bind_pose=False`, so bones rest at the file's node transforms, and every bone has `use_connect` off. The bone heuristic (`FORTUNE` for VRM 0.x, `BLENDER` for 1.0) changes a bone's own axes, not its head.
- It turns a VRM 0.x armature half about Blender's +Z and applies the rotation, so both versions face Blender's -Y. This is what `MODEL_TO_IMPORTED` rests on. It holds for a real VRM 1.0 import. A VRM 0.x import has not been checked.
- A headless session that imports a VRM must enable the add-on with `addon_utils.enable("bl_ext.blender_org.vrm", default_set=True, persistent=False)` and set `preferences.use_preferences_save = False`. Without `default_set=True` the add-on has no preferences and every VRM 1.0 import fails inside its MToon material code.
- Spring bones are off unless `Armature.vrm_addon_extension.spring_bone1.enable_animation` is on. The MToon outline is a geometry nodes modifier named `MToon Outline (<material>)`.
- A VRM 0.x model whose license asks for confirmation opens a dialog instead of importing when the operator runs from a script.

## Verification

```
python -m pytest tests
blender --background --factory-startup --python tests/blender_checks.py
blender --background --factory-startup --python tests/blender_checks.py -- <recording folder>/recording.json
```

## Writing

Plain text, short sentences, no em dashes, no emoji. Paths and placeholders in backticks. Keep README.md aimed at users and this file aimed at Claude.
