# MikanXR for Blender

A Blender add-on that builds a ready-to-render scene from a shot exported by the [MikanXR](https://github.com/MikanXR/MikanXR) editor. Record a moving camera take with MikanARStreamer, let MikanXR solve the camera, the room mesh and the lighting, then render a character into the take with Cycles.

## What an import makes

- A camera keyed on every frame of the take: position, rotation, focal length and lens shift
- The take's video as the camera's background and as the plate in the compositor
- The take's occlusion meshes as shadow catchers, so they take the character's shadow and hide whatever stands behind them
- A world lit by the take's lighting estimate
- A sun lamp along the estimate's key light direction, switched off. Switch it on for a harder shadow than the estimate alone gives.
- Each avatar the take recorded, imported from its VRM model and keyed on the frames of the take: the armature's position, its bones, and its shape keys
- A compositor that multiplies the plate by the Shadow Catcher pass and lays the render over it
- Cycles with a transparent film, the Standard view transform so the plate keeps its colours, and the scene's resolution, frame rate and frame range set to the take's

## Requirements

- Blender 5.0 or later
- A shot folder exported from MikanXR with the scene function "Export Shot for Blender"
- For avatars only: the VRM format add-on (VRM Add-on for Blender, from Get Extensions), enabled. Without it the import skips the avatars with a warning and builds the rest of the scene.

## Install

Zip the `mikanxr_blender` folder and install the zip from Edit > Preferences > Get Extensions > Install from Disk.

## Use

1. In MikanXR, run the scene's Export Shot for Blender function. The scene's camera has to play an aligned track camera take. The folder lands in the project's `exports` folder.
2. In Blender, choose File > Import > Mikan Shot and pick the folder's `shot.json`.
3. Add your character and animate it. One Blender frame is one frame of the plate.
4. Render the animation. The compositor output is the character over the plate. For your own compositing, save the render layers as multilayer EXR.

## Known limits

- The lighting estimate is low frequency. It lights matte surfaces well and gives a glossy surface nothing to reflect.
- Each scene frame is keyed with the camera record of the plate frame Blender shows on it. Where the plate holds a frame, because the take has a gap or runs slower than the movie's stated rate, the camera holds its pose with it. The scene takes the frame rate Blender reads from the plate.
- The view transform is set to Standard. AgX or Filmic would grade the plate along with the render.
- Only model stencils are exported. The per-frame occlusion matte is not.
- An avatar whose model the take does not hold is skipped with a warning. A client does not upload the model of a restricted avatar.
- A VRM whose license asks for confirmation does not import from a script. Such an avatar is skipped with a warning.
- Bones are matched to the track's joints by name, and shape keys to its morph targets by name. A joint or morph target with no match is left unkeyed, and the import says how many.
- The import turns off the avatar's spring bones and its MToon outline modifiers, so the track alone moves the bones and the render has no outline. Turn them back on from the VRM add-on's panels.

## Tests

The pure modules run under pytest:

```
python -m pytest tests
```

The checks that need Blender run headless. With no folder they use a synthetic shot. With a folder they check that shot's camera against its own meshes:

```
blender --background --factory-startup --python tests/blender_checks.py
blender --background --factory-startup --python tests/blender_checks.py -- <shot folder>
```

A pass means every mesh vertex projects through Blender's camera to within half a pixel of where the shot's pinhole camera puts it. The synthetic shot also keys its avatar onto an armature built by hand, so the avatar check needs no VRM add-on.
