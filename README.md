# MikanXR for Blender

A Blender add-on that builds a ready-to-render scene from a shot exported by the [MikanXR](https://github.com/MikanXR/MikanXR) editor, or one scene per shot from a recording. Record a moving camera take with MikanARStreamer, let MikanXR solve the camera, the room mesh and the lighting, then render a character into the take with Cycles.

## What an import makes

- A camera keyed on every frame of the take: position, rotation, focal length and lens shift
- The camera's depth of field, when the scene's camera blurred by depth: its focus distance, and an f-stop keyed with the focal length, described under [Depth of field](#depth-of-field)
- The take's video as the camera's background and as the plate in the compositor
- The take's occlusion meshes as shadow catchers, so they take the character's shadow and hide whatever stands behind them
- A world lit by the take's lighting estimate
- A sun lamp along the estimate's key light direction, switched off. Switch it on for a harder shadow than the estimate alone gives.
- Each avatar the take recorded, imported from its VRM model and keyed on the frames of the take: the armature's position, its bones, and its shape keys. Its MToon materials are replaced by toon materials that the scene's lights and world light in Cycles.
- Each quad shape the scene drew as a plane that plays the shape's texture movie, such as a browser window shown on a panel in the room
- Each surface shape the scene drew as a mesh that shows its texture movie cut out by the picture's alpha, such as a 2D character on a bent card, and casts the cutout's shadow
- Each DMX spot light of the scene's stage as a spot light, with its colour and power keyed on the frames they changed
- Each audio stem the take recorded as a sound strip in the scene's sequencer, named by the stem's label, on a channel of its own, starting on the plate's first frame
- A compositor that multiplies the plate by the Shadow Catcher pass and lays the render over it
- Cycles with a transparent film, the Standard view transform so the plate keeps its colours, and the scene's resolution, frame rate and frame range set to the take's

## Requirements

- Blender 5.0 or later
- A shot folder exported from MikanXR with the scene function "Export Shot for Blender", or a recording folder written by MikanXR's take recorder
- For avatars only: the VRM format add-on (VRM Add-on for Blender, from Get Extensions), enabled. Without it the import skips the avatars with a warning and builds the rest of the scene.

## Install

Zip the `mikanxr_blender` folder and install the zip from Edit > Preferences > Get Extensions > Install from Disk.

## Use

1. In MikanXR, run the scene's Export Shot for Blender function. The scene's camera has to play an aligned track camera take. The folder lands in the project's `exports` folder.
2. In Blender, choose File > Import > Mikan Shot and pick the folder's `shot.json`. The import options are Composite Over Plate, which sets up the compositor, and Avatar Shading, described under [Avatar shading](#avatar-shading).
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
- Avatar Shading: as for a single shot, for every scene
- All Shots: on by default. Switch it off to list the recording's shots and tick the ones to import.

A shot that `recording.json` lists and whose folder is missing is skipped with a warning, since a shot can fail to record. One shot folder in a recording also imports on its own through File > Import > Mikan Shot.

A shot in a recording is `mikan-shot` version 2. It carries every key of version 1 with the same meaning, and adds the optional keys `recording` (the recording's id), `shot_index` and `scene` (the scene's `name` and `id`). Its mesh and avatar model paths may lead into the recording's `shared` folder (`../shared/...`). Any other path that leaves the shot folder is refused, and a version 1 shot may not leave its folder at all.

## Depth of field

A shot whose camera blurred by depth carries a `lens` member in its `shot.json`, with `focus_distance`, the meters from the camera along its view to the plane in focus, and `aperture_diameter_mm`, the diameter of the lens's entrance pupil. An aperture of 0, or a shot without the member, leaves depth of field off. With an open aperture the import turns the camera's depth of field on at that focus distance, keys its f-stop on every frame as the focal length over the aperture's diameter, and says so in the import's report.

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

A sound device runs on its own clock, so a stem drifts against the plate over a long take. The import does not correct this: a strip plays at its file's nominal rate. For each stem it reports the rate the anchors measure against the nominal one, and how many milliseconds the sound is before or after the picture at the end of the shot. Read it in the Info editor after the import. A frame at 30 fps is 33 ms. When the figure matters, stretch the stem by the ratio of the two rates in an audio editor.

The sound is in a render only when the output is a video with an audio codec. Set Output > Media Type to Video and choose a codec under Encoding > Audio, which starts at No Audio. An image sequence carries no sound. Render > Render Audio writes the mix alone.

## Shapes

A shot whose scene drew shapes carries a `shapes` block in its `shot.json`, and a `textures` block that lists the texture movies the shapes show. Each texture movie is a file in the shot folder, under the path its `file` names, with the plate's frame count and rate: movie frame N is what the texture showed on plate frame N.

A texture has these members:

- `name`: the name a shape uses to point at it
- `file`: the movie, relative to the shot folder
- `width`, `height`: the picture's size in pixels
- `frame_count`: the movie's length in frames
- `layout`: optional. Without it the movie is the picture, opaque. With `color_alpha` the movie is twice as wide as `width`: its left half is the picture's colour, not multiplied by its alpha, and its right half is the picture's alpha as grey. A texture of any other layout is not read: a shape that shows it is built without a picture, with a warning.

A shape's `kind` is `quad` or `surface`. A shape of another kind is skipped with a warning.

A quad has these members:

- `name`: the name the plane takes
- `width`, `height`: the quad's size in meters
- `double_sided`: whether the scene drew both faces. The plane always renders both.
- `transform`: 16 numbers, row-major, from the shape's own space to the world. It does not carry the size.
- `material`, `sampler`, `texture`: the material the scene drew it with, and the texture it showed. A shape without `texture` has no picture.

A quad is the rectangle `width` by `height` in its own XY plane, centred on its origin and facing its +Z. The picture's top row is at its +Y, and the picture's left is at its -X when seen from +Z.

The import makes one plane per quad, named after the shape, in the shot's collection. Its material is an emission of the texture movie at strength 1, so the plane shows the picture as it was, unlit. The movie plays one frame per scene frame from the frame that shows the plate's first frame, so it keeps time with the plate. Shapes that show the same texture share one material. A shape without a picture, or whose texture the shot does not list or has a layout the add-on does not read, gets a plain dark material. A shape whose movie is missing from the folder gets the dark material and a warning. A movie whose length is not the shot's or the plate's is reported with a warning.

A plane is seen by the camera only. It casts no shadow and gives no light, so it does not darken or brighten the room through the Shadow Catcher pass, and the scene's character is not lit by it. To light the character from a screen, turn on the plane's ray visibility under Object Properties > Visibility. A plane is not a shadow catcher: it is opaque in the render, so the composite shows it over the plate, and a mesh in front of it hides it. A quad that shows a `color_alpha` texture shows the colour half, uncut. A quad's `casts_shadow` is not followed: a plane casts none.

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

## Lights

A shot whose scene's stage has DMX spot lights names a `lights.json` under the `lights` key of its `shot.json`. A shot without the key has no lights. The file lists each light with where it stood when the shot began, its cone, its emitter, and the colour it showed over the shot:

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
- `kind`: `spot`. A light of another kind is skipped with a warning.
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
- The focus distance and the aperture are those at the shot's start. A focus pull during the shot is not followed.
- An audio stem's drift against the plate is reported and not corrected.
- Only model stencils are exported. The per-frame occlusion matte is not.
- The lighting estimate was taken from the real set, which the real fixtures were already lighting. The world and the imported spot lights can therefore count the same light twice. Lower the world's strength or the lights' power to taste.
- A light that moved during the shot stays where it stood when the shot began.
- `LIGHT_STRENGTH_SCALE` was fitted on one take with one avatar. Another stage or model may want another value.
- A part of the avatar in the avatar's own shadow gets the world's light only. MikanStudio's shader gives it the shade colour under the light.
- The world lights both bands of a toon material. MikanStudio's shader puts indirect light on the base colour alone, evened out by the material's GI equalization.
- A toon material fades from the base to the shade colour evenly over the angle, where MToon fades evenly over the cosine. The band's edge is as soft as the render's sampling makes it.
- A toon material does not carry MToon's rim light, matcap, shading shift texture, normal map, texture transform, UV animation or outline. The outline modifiers stay off.
- A material of an avatar that is not MToon, and is not a copy of one that is, does not react to the lights. Neither does an MToon material whose values the import cannot read from the VRM add-on, which another version of the add-on could cause. The import names each in a warning.
- A toon material reads its textures with Blender's default filter and the mesh's active UV map. The texture's own sampler filter and its texture coordinate set are not carried.
- Where a material's shade colour is brighter than its base colour, the lit band shows the shade colour, not the base.
- A light behind a surface gives it nothing. MikanStudio's shader gives it the shade colour.
- Only spot lights are imported. Pixel grids are not exported.
- Only quad and surface shapes are imported. A texture movie without a `color_alpha` layout is opaque, so a picture with transparent parts shows them as the movie's colour. A plane or a surface shows its picture as an emission and takes no light.
- A surface keeps the mesh and the transform it had when the shot began. A surface that moved or bent during the shot does not follow.
- A surface's alpha is a half of an H.264 movie, which the compression blurs a little, so the cut edge can shimmer by a pixel from frame to frame. The cut is hard: a pixel shows or it does not, and a soft edge in the picture becomes a step at the cutoff.
- Only camera rays see a surface's picture. To the rays of a reflection a surface that casts a shadow is black.
- A surface's shadow needs a shadow catcher to land on. A shot with no occlusion meshes has none, so its surfaces' shadows do not show until a catcher is added by hand.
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

A pass means every mesh vertex projects through Blender's camera to within half a pixel of where the shot's pinhole camera puts it. The synthetic shot also keys its avatar onto an armature built by hand, so the avatar check needs no VRM add-on. Its two audio stems are real WAV files, and the checks hold each strip's start frame, channel, name and length. Its shapes include one of each case: a quad whose movie the checks write through Blender's own encoder, a second quad sharing that movie, one whose movie is missing, one without a picture, one naming a texture the shot does not list, and a shape of an unknown kind. The checks hold each plane's corners to the shot's camera as they hold the meshes, read the picture back from a render on two frames, and check the material's movie and its timing. The synthetic shot's surfaces share one bent strip of a mesh that shows a crop of the picture's width, and a `color_alpha` movie the checks write, whose alpha is nothing at the sides, whole in the middle and a half in one band. The surfaces are one of each case: cut out by its alpha, showing an opaque movie, with its movie missing, without a picture, showing a texture of an unknown layout, which is built dark, naming a mesh file the shot does not hold, which is skipped with a warning, and a shape of an unknown kind. A surface whose file holds no mesh must be skipped and leave nothing behind. The checks hold each mesh's vertices and UVs to the shot's values and each material's wiring. A render before a shadow catcher under one sun must show the picture's colours where the alpha is whole, nothing where it is cut, the half band at a cutoff of 0.25 and not at 0.75, everything at a cutoff of 0, a shadow under what shows and none under what is cut, no shadow at all without `casts_shadow`, the movie's second frame on the scene's second, and nothing from behind when single sided. Under a uniform world alone, a white plane beside the surface must be as bright with the surface's picture as with the picture black. On a flat mesh that spans the whole picture, the last column must show its colour whole and the first, where the alpha is nothing, must show nothing, so neither half of the movie bleeds into the other. The synthetic recording has two shots of different lengths that share one mesh in `shared/meshes`, and the surfaces' mesh. The first has the avatar, with its model in `shared/avatars`, the audio stems, and a `lens` member with an open aperture, which the second and the single synthetic shot leave out. Both carry the shapes, and the checks hold that each scene plays a movie image of its own, so each keeps its own timing. The synthetic shots also carry three lights: a spot that changes colour, goes dark and comes back, a spot that is dark throughout, and a light of an unknown kind. The checks hold each spot's place, that its -Z points along the shot's light direction, its cone, and its colour and power on every frame, half a frame before each key included. A second pass keys a light on a take whose plate holds a frame, and holds that each key waits for the frame the camera is keyed on, and that keys past the last plate frame land on the last frame with one warning.

For any shot, the camera's depth of field is held to the shot's `lens`: off without an open aperture, and with one at the shot's focus distance and with the focal length over the aperture's diameter as the f-stop on every frame. The synthetic checks also render the edge of a white card through the camera of a shot with a wide aperture, its focus 4 m away and the card at 0.8 m, and hold the width of the blurred edge to within a quarter of a pixel of the blur MikanXR draws at that depth. A second card on the focus plane must stay sharp.

The toon material is checked without the VRM add-on, from a description written by hand. A sphere under one spot light must show the base colour where the light is inside the ramp and the shade colour past it, each at the value the light's strength predicts, and one colour all over under a uniform world with the light off. A plane holds the alpha modes, the single sided case and the emission. The rule for a model's material copies is held on materials made by hand.

`--factory-startup` leaves the VRM add-on off, so a shot or recording with avatars imports without them. To check the avatars of a real take, toon materials included, enable the VRM add-on in Blender and run the check without the flag:

```
blender --background --python tests/blender_checks.py -- <recording folder>/recording.json
```
