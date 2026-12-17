# MikanXR for Blender

A Blender add-on that builds a ready-to-render scene from a shot exported by the [MikanXR](https://github.com/MikanXR/MikanXR) editor, or one scene per shot from a recording. Record a moving camera take with MikanARStreamer, let MikanXR solve the camera, the room mesh and the lighting, then render a character into the take with Cycles.

## What an import makes

- A camera keyed on every frame of the take: position, rotation, focal length and lens shift
- The camera's depth of field, when the scene's camera blurred by depth: its focus distance, and an f-stop keyed with the focal length, both following a focus pull or an aperture change during the shot, described under [Depth of field](#depth-of-field)
- The take's video as the camera's background and as the plate in the compositor
- The take's occlusion meshes as shadow catchers, so they take the character's shadow and hide whatever stands behind them
- A world lit by the take's lighting estimate
- A sun lamp along the estimate's key light direction, switched off. Switch it on for a harder shadow than the estimate alone gives.
- Each avatar the take recorded, imported from its VRM model and keyed on the frames of the take: the armature's position, its bones, and its shape keys. Its MToon materials are replaced by toon materials that the scene's lights and world light in Cycles.
- Each quad shape the scene drew as a plane that plays the shape's texture movie, such as a browser window shown on a panel in the room
- Each box shape as a box that plays the movie on its six faces, and each model shape as its model, with the model's own materials or with the movie over every mesh
- Each surface shape the scene drew as a mesh that shows its texture movie cut out by the picture's alpha, such as a 2D character on a bent card, and casts the cutout's shadow
- Each quad and box stencil of the scene as a shadow catcher, as the occlusion meshes are
- Each DMX spot light of the scene's stage as a spot light, with its colour and power keyed on the frames they changed
- Each DMX pixel grid of the stage as a panel of one glowing face per pixel, which shows the colours the grid had on each frame and lights the scene with them
- Each shape, stencil, occlusion mesh, spot light and pixel grid that moved during the shot keyed on every frame of the take: position, rotation and scale, described under [Transform tracks](#transform-tracks)
- Each audio stem the take recorded as a sound strip in the scene's sequencer, named by the stem's label, on a channel of its own, starting on the plate's first frame, with a stem that drifts against the plate resampled to stay with the picture
- A compositor that multiplies the plate by the Shadow Catcher pass and lays the render over it
- For a shot with an occlusion matte, a second view layer and a compositor branch that correct the outlines of the occlusion meshes that held still, on every frame, described under [Occlusion matte](#occlusion-matte)
- Cycles with a transparent film, the Standard view transform so the plate keeps its colours, and the scene's resolution, frame rate and frame range set to the take's

## Requirements

- Blender 5.0 or later
- A shot folder exported from MikanXR with the scene function "Export Shot for Blender", or a recording folder written by MikanXR's take recorder
- For avatars only: the VRM format add-on (VRM Add-on for Blender, from Get Extensions), enabled. Without it the import skips the avatars with a warning and builds the rest of the scene.

## Install

Zip the `mikanxr_blender` folder and install the zip from Edit > Preferences > Get Extensions > Install from Disk.

## Use

1. In MikanXR, run the scene's Export Shot for Blender function. The scene's camera has to play an aligned track camera take. The folder lands in the project's `exports` folder.
2. In Blender, choose File > Import > Mikan Shot and pick the folder's `shot.json`. The import options are Composite Over Plate, which sets up the compositor, Occlusion Matte, described under [Occlusion matte](#occlusion-matte), and Avatar Shading, described under [Avatar shading](#avatar-shading).
3. Add your character and animate it. One Blender frame is one frame of the plate.
4. Render the animation. The compositor output is the character over the plate. For your own compositing, save the render layers as multilayer EXR.

## Recordings

A recording is a folder that holds one shot folder per stretch of a take that played one scene, and a `shared` folder with the meshes and avatar models more than one shot uses:

```
<recording>/
	recording.json
	shared/meshes/<sha256>.glb
	shared/avatars/<sha256>.vrm
	shot_01_<scene>/
		shot.json
		plate.mp4, camera.json, ...
	shot_02_<scene>/
```

Choose File > Import > Mikan Recording and pick the folder's `recording.json`. The import makes one Blender scene per shot, named after the shot's folder, and builds each as Mikan Shot builds its scene: its own camera, plate, world, sound strips and compositor. The names the import gives its cameras, collections, actions, worlds and lights, and its surfaces' meshes, placing empties and materials, end with the shot's folder name in parentheses, so the scenes keep names of their own. A mesh or a model that several shots share is imported once into each scene. After the import the window shows the first shot's scene.

The import options:

- Composite Over Plate: as for a single shot, for every scene
- Occlusion Matte: as for a single shot, for every scene whose shot has a matte
- Avatar Shading: as for a single shot, for every scene
- All Shots: on by default. Switch it off to list the recording's shots and tick the ones to import.

A shot that `recording.json` lists and whose folder is missing is skipped with a warning, since a shot can fail to record. One shot folder in a recording also imports on its own through File > Import > Mikan Shot.

A shot in a recording is `mikan-shot` version 2. It carries every key of version 1 with the same meaning, and adds the optional keys `recording` (the recording's id), `shot_index` and `scene` (the scene's `name` and `id`). Its mesh and avatar model paths may lead into the recording's `shared` folder (`../shared/...`). Any other path that leaves the shot folder is refused, and a version 1 shot may not leave its folder at all.

## Depth of field

A shot whose camera blurred by depth carries a `lens` member in its `shot.json`, with `focus_distance`, the meters from the camera along its view to the plane in focus, and `aperture_diameter_mm`, the diameter of the lens's entrance pupil. An aperture of 0, or a shot without the member, leaves depth of field off. With an open aperture the import turns the camera's depth of field on at that focus distance, keys its f-stop on every frame as the focal length over the aperture's diameter, and says so in the import's report.

A lens that changed during the shot also carries `keys`, a list of `[plate frame, focus_distance, aperture_diameter_mm]`, with a key on frame 0 and on each frame either value changed. A key holds until the next one, and `focus_distance` and `aperture_diameter_mm` are then the first frame's values. The import gives each scene frame the focus distance and the aperture of the latest key on or before the plate frame that scene frame shows, so the focus distance is keyed on every frame too, and the f-stop is the focal length over that frame's aperture. A frame whose aperture is 0 has depth of field keyed off, and depth of field is on for the shot when any frame's aperture is open. A lens without `keys` imports as before. A key that is not three numbers, with a focus distance above 0 and an aperture of 0 or more, on frames in rising order from frame 0, is refused.

The f-stop blurs each depth by the same number of pixels as MikanXR's live depth of field. The import expresses the focal length against a nominal 36 mm sensor, so the f-stop shown in Blender is the real lens's f-number only when the real sensor is 36 mm wide too.

## Audio

A take recorded with sound puts an `audio` block in the shot's `shot.json` and one WAV file per stem in the shot folder, under the path the stem's `file` names. A stem is one device: a microphone (`input`) or what a playback device played (`loopback`). A shot without the block has no sound, and the import makes no strips.

Each stem in the block has these members:

- `label`: the stem's name, which the strip takes
- `kind`: `input` or `loopback`
- `file`: the WAV file, relative to the shot folder. A stem longer than 4 GB is RF64.
- `sample_rate`, `channel_count`, `frame_count`: the file's nominal rate, its channels and its length in frames
- `sample_format`: `s16`, `s24`, `s32` or `f32`
- `anchors`: `[frame of the stem, time in microseconds of plate time]` pairs, about one a second. Frame 0 of a stem is plate time 0.

The import adds one sound strip per stem to the scene's sequencer. A stem whose file is missing from the folder, or is not sound Blender can read, is skipped with a warning.

A sound device runs on its own clock, so a stem drifts against the plate over a long take. A strip plays its file at the file's nominal rate, so the import corrects the file. The anchors say which frame of the stem was captured at which plate time: between two anchors the stem ran at one rate, and before the first and after the last it is taken to have run at the rate of the nearest pair. For each stem the import works out how far the sound would be from its picture, played at the nominal rate from the plate's first frame.

- A stem that stays within 1 ms of its picture from start to end is played as recorded. 1 ms is far under a frame, which is 33 ms at 30 fps, and above the scatter of the anchors themselves.

- Any other stem is resampled along its anchors into a new file, and the strip plays that file. The new file has the stem's sample rate, channels and sample format. Its first frame is the sound at the plate's first frame and it ends where the anchors put the stem's end, so the strip starts on the same frame as an uncorrected one.

**The import writes into the shot folder.** A corrected stem goes to `audio/corrected/<the stem file's name>.wav` inside the shot folder. It is the only thing the import writes there, and the stems themselves are not changed. A later import uses a corrected file as it is when the file is newer than the stem and than `shot.json`, has the stem's format and has the length the anchors give. Otherwise it writes the file again. Delete the `audio/corrected` folder to get rid of the files. In a folder the import cannot write to, the strip plays the stem as recorded and the import warns.

For each stem the import reports the rate the anchors measure against the nominal one, how many milliseconds the sound would be before or after the picture at the end of the shot and where the two are furthest apart, and what it did. For a corrected stem it gives the file and how far the file's end is from the plate time the anchors give the stem's end, which is under half a sample. Read it in the Info editor after the import.

The resample reads a frame between two of the stem's frames with a cubic through the four frames around it. It works a block at a time, so a long stem does not need to fit in memory. A three minute stereo stem at 48 kHz takes under a second.

The sound is in a render only when the output is a video with an audio codec. Set Output > Media Type to Video and choose a codec under Encoding > Audio, which starts at No Audio. An image sequence carries no sound. Render > Render Audio writes the mix alone.

## Shapes

A shot whose scene drew shapes carries a `shapes` block in its `shot.json`, and a `textures` block that lists the texture movies the shapes show. Each texture movie is a file in the shot folder, under the path its `file` names, with the plate's frame count and rate: movie frame N is what the texture showed on plate frame N.

A texture has these members:

- `name`: the name a shape uses to point at it
- `file`: the movie, relative to the shot folder
- `width`, `height`: the picture's size in pixels
- `frame_count`: the movie's length in frames
- `layout`: optional. Without it the movie is the picture, opaque. With `color_alpha` the movie is twice as wide as `width`: its left half is the picture's colour, not multiplied by its alpha, and its right half is the picture's alpha as grey. A texture of any other layout is not read: a shape that shows it is built without a picture, with a warning.

A shape's `kind` is `quad`, `box`, `model` or `surface`. A shape of another kind is skipped with a warning.

A quad has these members:

- `name`: the name the plane takes
- `width`, `height`: the quad's size in meters
- `double_sided`: whether the scene drew both faces. The plane always renders both.
- `transform`: 16 numbers, row-major, from the shape's own space to the world. It does not carry the size.
- `casts_shadow`: whether the shape casts a shadow. False when left out, for a quad, a box and a model.
- `material`, `sampler`, `texture`: the material the scene drew it with, and the texture it showed. A shape without `texture` has no picture.

A quad is the rectangle `width` by `height` in its own XY plane, centred on its origin and facing its +Z. The picture's top row is at its +Y, and the picture's left is at its -X when seen from +Z.

The import makes one plane per quad, named after the shape, in the shot's collection. Its material is an emission of the texture movie at strength 1, so the plane shows the picture as it was, unlit. The movie plays one frame per scene frame from the frame that shows the plate's first frame, so it keeps time with the plate. Shapes that show the same texture and cast alike share one material. A shape without a picture, or whose texture the shot does not list or has a layout the add-on does not read, gets a plain dark material. A shape whose movie is missing from the folder gets the dark material and a warning. A movie whose length is not the shot's or the plate's is reported with a warning.

A plane without `casts_shadow` is seen by the camera only. It casts no shadow and gives no light, so it does not darken or brighten the room through the Shadow Catcher pass, and the scene's character is not lit by it. To light the character from a screen, turn on the plane's ray visibility under Object Properties > Visibility. A plane with `casts_shadow` is seen by every ray and casts a shadow, as a surface does. It still gives no light: its picture is an emission that only the camera's rays see, and to every other ray the plane is a black body. A plane is not a shadow catcher: it is opaque in the render, so the composite shows it over the plate, and a mesh in front of it hides it. A quad that shows a `color_alpha` texture shows the colour half, uncut.

### Boxes

A box has a quad's members, with `size_x`, `size_y` and `size_z` in meters in place of `width` and `height`, and no `double_sided`. It is the box of that size centred on its origin, and `transform` does not carry the size.

Each face shows the whole picture, not mirrored when seen from outside the box. The table gives, for each face, the local axis the picture's top edge is toward and the one its left edge is toward:

| Face | Top | Left |
| --- | --- | --- |
| +X | +Z | -Y |
| -X | -Z | -Y |
| +Y | +X | -Z |
| -Y | +X | +Z |
| +Z | +Y | -X |
| -Z | +Y | +X |

The import makes one mesh of six faces per box, named after the shape, in the shot's collection. Its material, its timing, its shadow and what it does without a picture are a quad's.

### Models

A model is a glTF model placed in the scene. It has `name`, `transform`, `casts_shadow`, `material`, `sampler` and `texture` as a quad has them, and `mesh`, a glTF file in the shot folder or the recording's `shared` folder. The file is in the model's own space, with its materials and textures inside it. An entry without `mesh`, or whose file is missing, is skipped with a warning.

The import brings the file in under an empty named `<name> Root` that holds the transform, as for the shot's occlusion meshes. Its objects, meshes and materials are named `<name> <the file's own name>`. A model without `texture` keeps the file's materials, so the scene's lights and world light it. That is not what MikanXR draws: live, every mesh of a model shows the one material its shape picked, and the file's materials never show. A model with `texture` shows the movie on every mesh through that mesh's own UVs, in place of every material of the file, as a quad shows it. A model whose texture cannot be read keeps the file's materials, with a warning.

A model without `casts_shadow` is seen by the camera only. A model is not a shadow catcher.

### Surfaces

A surface is a picture on a bent mesh, drawn as a cutout: the picture shows where its alpha reaches a cutoff and nothing shows where it does not. It is how the scene draws a 2D character that a sender delivers as a transparent picture.

```
{"name": "SHP_Character", "kind": "surface",
 "mesh": "../shared/meshes/<sha256>.glb",
 "transform": [16 numbers],
 "alpha_cutoff": 0.5, "casts_shadow": true, "double_sided": true,
 "material": "surfaceCutout", "sampler": "rgbaTexture", "texture": "SRC_Character"}
```

A surface has these members:

- `name`: the name the mesh takes
- `mesh`: a glTF file with one mesh, in the shot folder or the recording's `shared` folder. A surface that showed nothing when the shot began, such as one whose sender was gone, is listed without it, and the import skips it with a warning. The mesh is in the surface's own space, in meters: the picture faces +Z, +Y is up, and the picture's left edge is at -X. Its UVs are the picture's, with v = 0 at the top row as glTF has it.
- `transform`: 16 numbers, row-major, from the surface's own space to the world, with no scale
- `alpha_cutoff`: from 0 to 1, 0.5 when left out. The picture shows where its alpha is the cutoff or more. A cutoff of 0 cuts nothing.
- `casts_shadow`: whether the surface casts a shadow. True when left out.
- `double_sided`: whether the scene drew both faces. True when left out, as the scene draws a surface.
- `material`, `sampler`, `texture`: as for a quad

The import makes one mesh per surface, named after the shape, under an empty named `<name> Root` that holds the transform, as for the shot's occlusion meshes. The mesh has a material of its own, named after the shape. It is an emission of the movie's colour half that only the camera sees, mixed with a transparent shader where the alpha half is under the cutoff. The movie keeps time with the plate as a quad's does. A surface that is not double sided is not seen from behind.

A surface takes no light and no shadow: it shows the picture as it was. It gives no light either. With `casts_shadow` it shadows the shadow catchers and the rest of the scene through its cutout, under the scene's lights and its world alike, whichever face the light falls on. To every ray but the camera's it is a black body with holes. Without `casts_shadow` it is seen by the camera only, as a quad is.

A surface whose texture has no `color_alpha` layout shows the whole picture, uncut, and the import says so. One without a picture, or whose movie is missing, gets the plain dark material. That material is an ordinary one: the surface takes the scene's light, and its whole mesh casts a shadow, with no cutout. One whose mesh file is missing is skipped with a warning.

A surface's shadow shows in the composite only where a shadow catcher takes it. The catchers are the shot's occlusion meshes, so in a shot that carries none, nothing catches a surface's shadow until you add a catcher of your own, such as a plane on the floor with Object Properties > Visibility > Shadow Catcher on.

## Stencils

A shot lists the quad and box stencils of its scene in a `stencils` block of its `shot.json`. A model stencil is not in the block: it is one of the shot's occlusion meshes. A shot without the block has none. A stencil of another kind is skipped with a warning.

```
"stencils": [
	{"name": "STN_Window", "kind": "quad", "width": 1.2, "height": 0.8, "double_sided": false,
	 "transform": [16 numbers], "cull_mode": "zAxis"},
	{"name": "STN_Desk", "kind": "box", "size_x": 1.5, "size_y": 0.75, "size_z": 0.6,
	 "transform": [16 numbers], "cull_mode": "none"}
]
```

A quad stencil is the rectangle `width` by `height` in its own XY plane, and a box stencil the box `size_x` by `size_y` by `size_z`, both centred on the origin, in meters. `transform` does not carry the size.

The import makes one mesh per stencil, named after it, in the shot's collection. It is a shadow catcher with the material of the occlusion meshes: it takes the character's shadow and hides whatever stands behind it.

Two members are read and not applied:

- `cull_mode`: `none`, `zAxis`, `yAxis` or `xAxis`, on a stencil and on each of the shot's meshes. In MikanXR a stencil with an axis named draws only while the camera is on the positive side of that axis. The import makes the stencil or mesh a catcher wherever the camera is.
- `double_sided`: a quad stencil's flag. In MikanXR a single sided quad stencil draws only while the camera sees its +Z side. The import's quad hides and catches shadows from both sides.

The import names each stencil or mesh this touches in its report, in the Info editor. Where the camera crosses to the side a stencil does not draw from, hide the object for those frames by keying its Disable in Renders.

## Occlusion matte

An occlusion mesh is a stand-in for a real object, and its outline is never quite the object's. MikanXR's `MikanCmd -occlusionMatte` builds a matte for a shot that corrects the outline on every plate frame, and adds a `matte` member to the shot's `shot.json`:

```
"matte": {"folder": "matte", "pattern": "label_%06d.png", "width": 1280, "height": 720,
          "frame_count": 95, "band_px": 64}
```

Plate frame N has the label image `<folder>/<pattern>` with N in the pattern, from 0. Each is an 8-bit grey PNG of `width` by `height`, the plate's size or a fraction of it. A pixel is one of three labels:

- 0, removed: the meshes cover the pixel and the real object does not
- 128, keep: the meshes' answer stands
- 255, added: the real object covers the pixel though no mesh does

`band_px` is how far from a mesh's outline, in plate pixels, a label may differ from keep.

The matte covers the occlusion meshes that held still during the shot, since those stand for real objects and the plate shows the objects' edges. A quad or box stencil stands for a virtual object, and so does a mesh that moved, one with a [transform track](#transform-tracks). Their edges match nothing in the plate, so they are outside the matte, and they hide and catch shadows as they do in a shot without one.

With the import option Occlusion Matte on, which it is by default, and Composite Over Plate on, the import applies the labels in the compositor:

- The occlusion meshes that held still go into a collection of their own inside the shot's, `Mikan Shot Meshes`. The import does this for every shot with such a mesh. A mesh that moved is in the shot's collection, with the quad and box stencils.
- The scene gets a second view layer, `Mikan Matte`, in which that collection is indirect only: its meshes still shade and shadow the scene, and they neither hide what is behind them nor catch a shadow. The stencils and the meshes that moved hide and catch in both view layers.
- Where a label is removed, the composite takes the render and its shadow pass from that layer. What the mesh hid shows, and the shadow the mesh caught is not laid on the plate.
- Where a label is added, the composite cuts the render, so the plate shows, wherever the render is behind the real object. The shot does not hold the object's depth, so the import takes it as MikanXR does: the depth of the nearest occlusion mesh that held still within `band_px` of the pixel, which is the mesh whose outline the label moved. A render nearer to the camera than that stays.
- Everywhere else the composite is the one without the matte.

The labels follow the plate: each scene frame reads the labels of the plate frame it shows.

The second view layer renders the scene's own objects a second time, so a render can take up to twice as long. On one take with little in the scene a frame took a tenth longer. Switch Occlusion Matte off in the import to leave the matte out: the scene then has one view layer and the plain composite.

A matte with an image missing, or an image of another size than the member gives, is skipped with a warning. A shot without meshes, or whose meshes all moved, has nothing for a matte to correct, and its matte is left out with a warning.

What the matte does not do:

- A removed pixel shows whatever stands behind the mesh there, a render behind the wall further back included. MikanXR hides what is behind the farthest mesh near the pixel.
- For an added pixel, a mesh that the render itself hides is not counted as near. Where the render covers all of the mesh within the band, the render stays.
- The nearest mesh within the band can be another surface than the object, such as a desk before it. A render between the two is then cut inside the added pixels, as it is in MikanXR.
- The band is counted in pixels of a render at 100 percent. At a lower resolution percentage the import looks for the nearest mesh in a wider band than the labels were made with.
- The labels are hard, one per plate pixel. With depth of field on, Cycles blurs the edge at which a mesh hides the render, and the corrected edge stays sharp.

## Lights

A shot whose scene's stage has DMX spot lights or pixel grids names a `lights.json` under the `lights` key of its `shot.json`. A shot without the key has no lights. The file lists each light with where it stood when the shot began, its cone, its emitter, and the colour it showed over the shot:

```
{
	"format": "mikan-shot-lights", "version": 1,
	"frame_count": 217,
	"lights": [
		{"name": "LIGHT_gen_0", "kind": "spot",
		 "transform": [16 numbers],
		 "cone_angle_degrees": 90.0, "cone_range_meters": 0.3,
		 "max_wattage": 0.3, "lumens_per_watt": 83.0,
		 "keys": [[0, 255, 180, 120], [95, 0, 0, 0]]}
	]
}
```

A light has these members:

- `name`: the name the light takes
- `kind`: `spot` or `pixel_grid`. A light of another kind is skipped with a warning. The members below are a spot's, and [Pixel grids](#pixel-grids) has a grid's.
- `transform`: 16 numbers, row-major, from the light's own space to the world. A spot shines along its own -Z.
- `cone_angle_degrees`: the full angle of the cone. It may be 0.
- `cone_range_meters`: the cone's range. It may be 0, for a light with no range.
- `max_wattage`, `lumens_per_watt`: the emitter. At full output the light gives `max_wattage * lumens_per_watt` lumens.
- `keys`: `[plate frame, red, green, blue]` entries, the colour in DMX bytes from 0 to 255. The first key is on plate frame 0, and a key holds until the next one.

The import makes one spot light per entry, named after the light, in the shot's collection, placed and aimed by the transform. The light's Spot Size is the cone angle, or 1 degree, Blender's narrowest, for a smaller one, and its Blend puts full strength inside a cone 0.8 of that angle. It casts shadows from a point, so they are hard. Raise the light's Radius for softer ones. Custom Distance is on and set to the cone's range, and off for a light whose range is 0. Cycles takes no notice of it. EEVEE stops the light there, so turn it off or raise it when rendering with EEVEE.

Each key becomes a keyframe of the light's Color and Power on the scene frame the camera is keyed on for the key's plate frame, so the light changes on the frame the plate shows the change, also where the plate holds a frame. A key that names a plate frame past the shot's last is put on the last frame, with a warning. The keyframes are constant, so a colour holds until the next key and nothing fades between two. A key's colour is its bytes divided by the largest of them. Its power comes from the largest byte and the cone:

```
lumens = max_wattage * lumens_per_watt * largest byte / 255
Power in watts = lumens / 683 * 2 / (1 - cos(cone angle / 2)) * LIGHT_STRENGTH_SCALE
```

Blender's Power is radiant watts, the light given off, and not the electrical watts a fixture is rated at, which is why the lumens are divided by 683 lumens per watt. Blender does not gather a spot light's power into its cone: the Power is that of a light shining all round, and the cone keeps only its share. A real fixture puts all its lumens inside its cone, so the import raises the Power by the sphere over the cone's share of it, the last factor. The example light above, 24.9 lumens in a cone of 90 degrees, comes to 0.249 W before the scale and gets 1.74 W. A light that was dark for the whole shot is made with a Power of 0.

`LIGHT_STRENGTH_SCALE` is 7. It is not derived: it was fitted against MikanStudio's live picture of one take, so that the avatar's head under a white light preset renders about as bright with the import's toon materials as MikanStudio drew it. A factor of 2 of it belongs to the toon material, which returns half of what MToon does for one light. The rest covers what the formula leaves out. 683 lumens per watt holds for green light alone, and the Blender manual's own table of bulbs (an 800 lumen bulb at 2.1 W) works out near 380.

So the powers are a starting point, not a match, and the scale is the knob to turn. To make every light brighter or dimmer, change `LIGHT_STRENGTH_SCALE` in the add-on's `convert.py` before the import, or scale the keyframes of Power in the Graph Editor after it.

### Pixel grids

A pixel grid is a panel of RGB LEDs, each one a pixel. Its entry in `lights.json` has no `keys`. The colours are in an image:

```
{"name": "GRID_Panel", "kind": "pixel_grid",
 "transform": [16 numbers],
 "columns": 8, "rows": 8, "pixel_size_mm": [30.0, 30.0, 10.0], "pixel_separation_mm": [40.0, 40.0],
 "max_wattage": 0.3, "lumens_per_watt": 83.0,
 "pixels": "lights/GRID_Panel.png"}
```

- `transform`: from the grid's own space to the world. The panel faces its own +Z. Columns run along +X and rows along -Y, and the grid is centred on its origin, so column 0 is at the left and row 0 at the top when the panel is seen from its front.
- `columns`, `rows`: the number of pixels across and down
- `pixel_size_mm`: one pixel's size in millimeters. Z is the panel's depth, which the import does not build.
- `pixel_separation_mm`: the distance between the centres of two neighbours, in millimeters
- `max_wattage`, `lumens_per_watt`: the emitter, as a spot light has it
- `pixels`: an 8-bit PNG in the shot folder, `columns * rows` pixels wide, with one row per plate frame, the first frame at the top. Pixel `row * columns + column` of an image row is the colour of that grid pixel on that plate frame.

The import makes one mesh per grid, named after it, in the shot's collection, with one flat face per pixel, of the pixel's size, at the pixel's centre. The panel's material is an emission of the image. Each face reads its own column of the image, and the row is keyed on every scene frame to the plate frame the camera is keyed with there, so a pixel changes on the frame the plate shows the change, also where the plate holds a frame. The keys are constant, and the image is read without filtering, so nothing fades between two frames or two pixels. The faces give light from their front only. From behind they are black, and between the pixels the panel is open.

The camera sees the panel and the panel lights the scene. A face's emission strength at full white comes from the emitter and the face's area:

```
watts = max_wattage * lumens_per_watt / 683 * LIGHT_STRENGTH_SCALE
Strength = watts / (pi * pixel_size_x * pixel_size_y), the sizes in meters
```

This is a convention of the import, not something the format states. MikanXR writes the emitter as the project holds it and gives it no rule for a grid. The import reads it as one pixel's: each pixel at full white gives `max_wattage * lumens_per_watt` lumens, as much as a spot light with the same emitter puts into its cone. The first factor turns the lumens into Blender's watts as a spot light's Power does, `LIGHT_STRENGTH_SCALE` included, and the division by pi and the area makes a flat face give off that many watts from its front. A pixel of 30 by 30 mm with the default emitter, 0.3 W at 83 lumens per watt, gets a Strength of 90.3. The Strength is the same for every pixel and every frame: the image's colour scales it.

The image's bytes are read straight as power, as a spot light's keys are, so a byte of 128 gives half of full strength and a grid and a spot given the same bytes agree. The panel's mid values therefore render brighter than the same bytes look on a screen.

A lit pixel is far brighter than white in the render, so it clips. That is the light it gives. To see the panel's colours as the image has them, lower the Strength in the panel's material and let the scene go darker with it, or switch the panel's camera ray visibility off and put a picture of your own in its place.

A grid whose image is missing, is not a PNG, or is not `columns * rows` wide is skipped with a warning. An image with fewer rows than the shot has frames shows its last row on the frames past it, with a warning.

## Transform tracks

A shot in which something moved carries a `tracks.bin` and names it under the `tracks` key of its `shot.json`:

```
"tracks": {"file": "tracks.bin", "frame_count": 217}
```

The file is little endian with no header. A track is `frame_count` records of 16 32-bit floats, a row-major matrix with the meaning of the item's `transform`, and record N goes with plate frame N. An item that moved has a `track` member beside its `transform`, with the byte offset of its track in the file:

```
"track": {"offset": 13888}
```

These entries may carry one:

- an entry of `meshes`, `stencils` and `shapes` in `shot.json`
- a `spot` and a `pixel_grid` entry of `lights.json`

The entry's `transform` is still where the item stood when the shot began. An item without `track` stood still, and a shot without `tracks` has nothing that moved.

The import keys each tracked item's location, rotation and scale on every scene frame, from the record of the plate frame that scene frame shows, as the camera is keyed. Where the plate holds a frame, the item holds its place with it. The keys are in an action named `<object name> Track`. A quad, a box, a stencil, a spot light and a pixel grid are keyed on their own object. A model, a surface and an occlusion mesh are keyed on the empty named `<name> Root` that places them. The import's report names the objects it keyed.

- A track that runs past the end of `tracks.bin`, a `track` without a whole number `offset`, and a malformed `tracks` are refused.
- An entry with `track` in a shot without `tracks` stays where its `transform` puts it, with a warning.
- A `frame_count` that is not the shot's number of frames is reported with a warning. A plate frame past a track's last record shows the last record.

## Avatar shading

The VRM add-on builds an avatar's MToon materials for EEVEE. In Cycles they render as an emission of their texture, so an avatar shows the same colours whatever the lights do. The import option Avatar Shading chooses what the avatar renders with:

- Toon, lit by the scene: the default. Each MToon material of the avatar gets a new material named after it, `<name> Toon`, and the avatar's material slots take the new one. The name leaves out a number Blender added, so `Clothing.001` gets `Clothing Toon`.
- As imported: the slots keep the materials the VRM add-on made.

A toon material follows the lights in two bands, as MToon's ramp does. Where a light reaches a surface within the ramp, the surface shows its base colour. Past the ramp, and all the way round to the edge of the light's side, it shows its shade colour. The material is two diffuse Toon BSDF nodes added together: one as wide as the hemisphere in the shade colour, and one with the ramp's size and smoothness in the base colour less the shade colour. Both colours come from the MToon material's textures and factors, and the ramp from its shading shift and toony. The emissive texture and colour are added as an emission. The alpha modes mask and blend make the surface transparent by the base colour's alpha, and a material that is not double sided is not seen from behind.

The world lights the avatar too, and so does anything else in the scene that gives light. A light's colour tints the avatar.

The import leaves the materials it replaced in the file. Nothing uses them any more, so each gets a fake user, which keeps it through a save. To go back to one, pick it in the mesh's material slot in place of its `Toon` material. A toon material is an ordinary node material, and the VRM add-on does not rebuild it.

A model can come in with two copies of one material, such as `Clothing` and `Clothing.001`, of which the VRM add-on makes only one MToon. The other copy takes the same toon material when it shows the same base texture. A material that is not MToon and is no such copy stays as imported, and the import names it in a warning.

## Known limits

- The lighting estimate is low frequency. It lights matte surfaces well and gives a glossy surface nothing to reflect.
- Each scene frame is keyed with the camera record of the plate frame Blender shows on it. Where the plate holds a frame, because the take has a gap or runs slower than the movie's stated rate, the camera holds its pose with it. The scene takes the frame rate Blender reads from the plate.
- The view transform is set to Standard. AgX or Filmic would grade the plate along with the render.
- A corrected audio stem follows the stem's anchors as they stand. Where two anchors disagree with the rest, as when the first second of a stem reads much faster than the device's rate, the sound of that stretch is squeezed or stretched to fit and its pitch moves with it.
- The cubic that resamples a stem is not a band limited filter. On a 48 kHz stem a 3 kHz tone comes out with an error 62 dB under it, and a 10 kHz tone 0.3 dB low with an error 27 dB under it. On a 96 kHz stem those are the figures of 6 kHz and 20 kHz.
- A stencil's and a mesh's `cull_mode` and a quad stencil's `double_sided` are not applied: each hides and catches shadows from every side. The import names each in its report.
- The occlusion matte's limits are listed under [Occlusion matte](#occlusion-matte).
- The lighting estimate was taken from the real set, which the real fixtures were already lighting. The world and the imported spot lights can therefore count the same light twice. Lower the world's strength or the lights' power to taste.
- `LIGHT_STRENGTH_SCALE` was fitted on one take with one avatar. Another stage or model may want another value.
- A part of the avatar in the avatar's own shadow gets the world's light only. MikanStudio's shader gives it the shade colour under the light.
- The world lights both bands of a toon material. MikanStudio's shader puts indirect light on the base colour alone, evened out by the material's GI equalization.
- A toon material fades from the base to the shade colour evenly over the angle, where MToon fades evenly over the cosine. The band's edge is as soft as the render's sampling makes it.
- A toon material does not carry MToon's rim light, matcap, shading shift texture, normal map, texture transform, UV animation or outline. The outline modifiers stay off.
- A material of an avatar that is not MToon, and is not a copy of one that is, does not react to the lights. Neither does an MToon material whose values the import cannot read from the VRM add-on, which another version of the add-on could cause. The import names each in a warning.
- A toon material reads its textures with Blender's default filter and the mesh's active UV map. The texture's own sampler filter and its texture coordinate set are not carried.
- Where a material's shade colour is brighter than its base colour, the lit band shows the shade colour, not the base.
- A light behind a surface gives it nothing. MikanStudio's shader gives it the shade colour.
- A pixel grid's power is a convention: the emitter is read as one pixel's, and its bytes straight as power. A grid's pixels are flat faces, not boxes, and a lit pixel clips in the render.
- A model shape without a picture shows its file's materials under the scene's light. MikanXR draws it with one material of the shape's own.
- A quad, box or model shape that casts a shadow is black to the rays of a reflection, as a surface is. A texture movie without a `color_alpha` layout is opaque, so a picture with transparent parts shows them as the movie's colour. A plane or a surface shows its picture as an emission and takes no light.
- A surface keeps the mesh it had when the shot began. A surface that bent during the shot does not follow: only its transform moves.
- A tracked item whose transform mirrors it, with a negative scale along one axis, is keyed with the wrong rotation. A track is taken to hold a move, a turn and a scale of positive size along the item's own axes.
- A surface's alpha is a half of an H.264 movie, which the compression blurs a little, so the cut edge can shimmer by a pixel from frame to frame. The cut is hard: a pixel shows or it does not, and a soft edge in the picture becomes a step at the cutoff.
- Only camera rays see a surface's picture. To the rays of a reflection a surface that casts a shadow is black.
- A surface's shadow needs a shadow catcher to land on. A shot with no occlusion meshes has none, so its surfaces' shadows do not show until a catcher is added by hand.
- EEVEE has no shadow catchers. A shot rendered in EEVEE shows the plate, and the occlusion meshes and stencils still hide what stands behind them, but nothing casts a shadow on the plate and the occlusion matte is not applied. Use EEVEE to check motion and placement, and Cycles for the final render. The engine can be switched at any time without importing again.
- An avatar whose model the take does not hold is skipped with a warning. A client does not upload the model of a restricted avatar.
- A VRM whose license asks for confirmation does not import from a script. Such an avatar is skipped with a warning.
- Bones are matched to the track's joints by name, and shape keys to its morph targets by name. A joint or morph target with no match is left unkeyed, and the import says how many.
- The import turns off the avatar's spring bones and its MToon outline modifiers, so the track alone moves the bones and the render has no outline. Turn them back on from the VRM add-on's panels.

## Tests

The pure modules run under pytest:

```
python -m pytest tests
```

The checks that need Blender run headless. With no argument they use a synthetic shot and a synthetic recording. With a shot folder they check that shot's camera against its own meshes, or against its surfaces when it has no meshes, and each surface against its mesh file. With a `recording.json` they import every shot of the recording and check each scene the same way, and that each scene is there under its shot's name:

```
blender --background --factory-startup --python tests/blender_checks.py
blender --background --factory-startup --python tests/blender_checks.py -- <shot folder>
blender --background --factory-startup --python tests/blender_checks.py -- <recording folder>/recording.json
```

A take whose surfaces all show MikanXR's surface test sender takes one more flag, which renders each scene and reads the sender's picture and its shadow back:

```
blender --background --factory-startup --python tests/blender_checks.py -- <recording folder>/recording.json --surface-test-card
```

The sender's picture is eight bands down the central half of its width, the top one white at an alpha byte of 128 and the others opaque red, green, blue, yellow, cyan, magenta and white, with nothing at the sides. Through the shot's camera on one plate frame, each band must show its colour, top band first, the top band kept or cut as its alpha stands against the surface's cutoff, and the sides nothing. On a shadow catcher laid on the stage floor and seen from above, under the first lit spot light alone, the floor must be in shadow under the bands and not under the sides. The shot's other lights are hidden for that render. When every spot light is dark on that frame, a light of the check's own stands where the first one is. A shot with no spot lights has no shadow read, and the check prints that.

Where the bands and the sides lie on a surface comes from its mesh file's UVs, so a mesh cropped to a part of the picture is held to that part. The picture is the same mirrored, so a mesh of the whole picture does not tell a mirrored one. A mesh cropped to one side does, and so does the synthetic shot.

The frame is the middle plate frame, or the one `--frame=<plate frame>` gives, counted from 0. Each `--blank=<shape name>` names a shape whose movie holds no picture on that frame, as when its sender started after the shot did. That surface must show nothing and shade nothing. The checks refuse an argument they do not know, a value given after a space in place of `=`, and `--frame` or `--blank` without `--surface-test-card`.

For any shot, each surface's vertices and UVs are held to its mesh file, read by the checks apart from Blender's importer, and every surface the shot lists must be built or skipped with a warning. A shot without meshes is checked by its surfaces' vertices.

A pass means every mesh vertex projects through Blender's camera to within half a pixel of where the shot's pinhole camera puts it. The synthetic shot also keys its avatar onto an armature built by hand, so the avatar check needs no VRM add-on. Its two audio stems are real WAV files, one that drifts and one that does not, and the checks hold each strip's start frame, channel, name and length, that the first plays its corrected file and the second its own. A three minute stem whose device ran fast and then slow is corrected and read back: its length must be the anchors' and each of its clicks on the frame of its plate time, to a hundredth of a frame. Stems of 24 and 32 bit integers, 32 bit float and six channels are held the same way. A second import must leave the corrected file untouched, a newer stem or `shot.json` must have it written again, a stem within the tolerance must leave no file, and a folder the file cannot go into must leave a warning and a strip of the stem as recorded. Its shapes include one of each case: a quad whose movie the checks write through Blender's own encoder, a second quad sharing that movie, one whose movie is missing, one without a picture, one naming a texture the shot does not list, and a shape of an unknown kind. Behind one more flag of the fixture the synthetic shots carry the scene's other content: boxes with and without a picture and a shadow, models that keep their file's material or show a picture, one whose file is missing and one without a mesh, quad and box stencils of each cull mode and side setting with one of an unknown kind, a mesh with a cull mode, and four pixel grids, of which one is whole, one has an image a row short, one has no image and one an image of the wrong width. The checks hold every box corner and its UV to the format's table, every stencil corner and pixel face to a position worked out by hand, and each grid's image, strength and row on every frame. Three renders read the content back. Two boxes seen from outside three faces each must show the picture's top, bottom and left where the table puts them, on two frames of the movie. A bright card behind a quad stencil and a box stencil must show beside the stencil and not through it, from in front and from behind, and show whole with the stencil hidden. Every pixel of a grid of 4 by 3, whose colours differ along both axes and from frame to frame, must render its image's colour at the grid's strength on two plate frames, be black from behind and leave the gaps open, and one white pixel must light a white wall a meter away by the radiance its strength and area give, and a wall behind it not at all. On a take whose plate holds a frame, a grid must read each row on the frames the camera is keyed with that plate frame. The checks hold each plane's corners to the shot's camera as they hold the meshes, read the picture back from a render on two frames, and check the material's movie and its timing. The synthetic shot's surfaces share one bent strip of a mesh that shows a crop of the picture's width, and a `color_alpha` movie the checks write, whose alpha is nothing at the sides, whole in the middle and a half in one band. The surfaces are one of each case: cut out by its alpha, showing an opaque movie, with its movie missing, without a picture, showing a texture of an unknown layout, which is built dark, naming a mesh file the shot does not hold, which is skipped with a warning, and a shape of an unknown kind. A surface whose file holds no mesh must be skipped and leave nothing behind. The checks hold each mesh's vertices and UVs to the shot's values and each material's wiring. A render before a shadow catcher under one sun must show the picture's colours where the alpha is whole, nothing where it is cut, the half band at a cutoff of 0.25 and not at 0.75, everything at a cutoff of 0, a shadow under what shows and none under what is cut, no shadow at all without `casts_shadow`, the movie's second frame on the scene's second, and nothing from behind when single sided. Under a uniform world alone, a white plane beside the surface must be as bright with the surface's picture as with the picture black. On a flat mesh that spans the whole picture, the last column must show its colour whole and the first, where the alpha is nothing, must show nothing, so neither half of the movie bleeds into the other. The synthetic recording has two shots of different lengths that share one mesh in `shared/meshes`, and the surfaces' mesh. The first has the avatar, with its model in `shared/avatars`, the audio stems, and a `lens` member with an open aperture, which the second and the single synthetic shot leave out. Both carry the shapes, and the checks hold that each scene plays a movie image of its own, so each keeps its own timing. The synthetic shots also carry three lights: a spot that changes colour, goes dark and comes back, a spot that is dark throughout, and a light of an unknown kind. The checks hold each spot's place, that its -Z points along the shot's light direction, its cone, and its colour and power on every frame, half a frame before each key included. A second pass keys a light on a take whose plate holds a frame, and holds that each key waits for the frame the camera is keyed on, and that keys past the last plate frame land on the last frame with one warning.

For any shot, the camera's depth of field is held to the shot's `lens`: off without an open aperture, and with one at the shot's focus distance and with the focal length over the aperture's diameter as the f-stop on every frame. A lens with keys is held frame by frame to the key in view: its focus distance, its f-stop, and depth of field off where the aperture is closed. The first shot of the synthetic recording has such a lens. The synthetic checks also render the edge of a white card through the camera of a shot with a wide aperture, its focus 4 m away and the card at 0.8 m, and hold the width of the blurred edge to within a quarter of a pixel of the blur MikanXR draws at that depth. A second card on the focus plane must stay sharp.

For any shot, each item with a transform track must be keyed on every scene frame, and on sample frames its points must stand where the track's record of the plate frame in view puts them, worked out by hand from the record. An item without a track must have no action. The first shot of the synthetic recording moves its mesh, a quad, a box, a model, a surface, a quad and a box stencil, a spot light and a pixel grid, some with a change of scale. A stencil on a plate that holds a frame must hold that frame's record, and show the last record past the end of a short track.

The toon material is checked without the VRM add-on, from a description written by hand. A sphere under one spot light must show the base colour where the light is inside the ramp and the shade colour past it, each at the value the light's strength predicts, and one colour all over under a uniform world with the light off. A plane holds the alpha modes, the single sided case and the emission. The rule for a model's material copies is held on materials made by hand.

The synthetic checks render a shot with a matte through its composite, with the matte and without, on two plate frames whose labels differ. A card under the table mesh must show inside the removed rectangle and nowhere else on the table, the plate must show inside the added rectangle where the card is without the matte, a card nearer than the mesh must stay inside the added rectangle, and outside the two rectangles the two composites must be the same. Under a shade, the mesh's shadow must be on the plate beside the removed rectangle and not inside it. For any shot with a matte, the labels of every scene frame must be those of the plate frame in view. For any shot, the meshes that held still must be in the meshes' collection and those that moved in the shot's. The synthetic checks import a shot with a matte, one mesh that moved and one that did not, of which the still one alone must be the matte's, and a shot whose only mesh moved, which must get the warning and no second view layer.

`--factory-startup` leaves the VRM add-on off, so a shot or recording with avatars imports without them. To check the avatars of a real take, toon materials included, enable the VRM add-on in Blender and run the check without the flag:

```
blender --background --python tests/blender_checks.py -- <recording folder>/recording.json
```
