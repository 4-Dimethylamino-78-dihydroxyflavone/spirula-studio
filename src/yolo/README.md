# Class-prompted instance masks, YOLO26 (`src/yolo/`)

Ultralytics YOLO26 instance segmentation on the inference layer (`src/nn/`):
an image in, one box, score, class and mask per instance out, prompted with
COCO class names. It exists for the capture where the thing to remove is
known by name and there are thousands of frames -- the camera holder in a 360
capture -- which SAM answers at a quarter of a second a frame and this at a
few hundredths.

`sam::Masker` drives it (`MaskOptions::model` = a YOLO id or `.onnx` file,
`text` = class names), so the CLI, the GUI's preview and the dataset run all
reach it the same way; every instance becomes one detection and goes through
the same margin, union and polarity as a prompted object. The named classes
are *removed* by default, which is the camera-holder case.

A class model reads its class names and nothing else, so the GUI's prompt
fields follow the model: class names as the examples, the model's own names
as a chip palette in place of SAM's phrases, and a name it has no class for
flagged as it is typed, with a one-click guess (`people` -> `person`, or
`cloud` -> `sky` for a sky model). Create Dataset waits until every field
reads, rather than the run stopping at `Masker::init` after the frames are
out. The tables and the matching rule are one header, `Classes.h`, which the
masker reads too.

## Rules

- **Vulkan only**, like every model directory on `nn/`. Built with
  `SS_BUILD_SAM`.
- **Model-specific things live here, never in `nn/`.** The one general op it
  needed, padding on `nn::maxpool`, went into `nn/` and is tested there.
- **The checkpoint is Ultralytics' own ONNX export, parsed in process.** We host
  nothing and convert nothing; `nn/io/Onnx.cpp` reads the initializers and the
  graph is hard-coded in `model/Model.cpp`.
- **AGPL-3.0.** Ultralytics releases the weights under it, so every id names
  the `yolo` licence family and the download is gated like the others
  (`app/ModelLicenses.h`).

## Checkpoints

| id | file (release `v8.4.0` of `ultralytics/assets`) | bytes | params | GFLOPs at 640² |
|---|---|---|---|---|
| `yolo26n-seg` | `yolo26n-seg.onnx` | 11.2 MB | 3.1 M | 10.5 |
| `yolo26s-seg` | `yolo26s-seg.onnx` | 41.9 MB | 11.5 M | 37.4 |

Exported by ultralytics 8.4.38 with `end2end=True`: the one-to-one head only,
BatchNorm fused into every conv, no DFL, no NMS. Any other `yolo26*-seg.onnx`
from the same release should load, since every width and block count is read
off the file; a YOLO11 export is refused at load (its box branch is 64 wide,
the DFL bins).

The same release's **semantic** exports load as `Task::Semantic` (the loader
tells the heads apart by their initializers):

| id | file | bytes | classes |
|---|---|---|---|
| `yolo26n-sem` | `yolo26n-sem.onnx` | 6.3 MB | 19, Cityscapes (`sky` = 10) |
| `yolo26s-sem` | `yolo26s-sem.onnx` | 24.9 MB | the same |

They share layers 0..16 with the seg model and end in `SemanticSegment`: a
3x3 conv and a 1x1 classifier on P3, which this port follows with
`softmax_rows`, a `strided_copy` of the named channel and `resize_binarize`
at the probability threshold. They exist for the sky pass below.

## Layout

```
Yolo.h                 the public surface: Predictor, DetectOptions, Detection, Canvas
Classes.h              COCO's and Cityscapes' names and the matching rule, header-only for the GUI
Yolo.cpp               letterbox, host decode, device masks
model/Fetch.{h,cpp}    the id table: URL + SHA-256, the licence family
model/Weights.{h,cpp}  initializers -> device tensors, folded (below)
model/Model.{h,cpp}    the forward pass, read against ultralytics' block.py / head.py
tests/yolo_test.cpp    checkpoint gate, timing, the raw dump the parity script reads
```

## The graph on the op layer

Feature maps are channel-last, so a 1x1 conv is `nn::linear` and a 3x3 is
`nn::conv2d`. Nothing in the network depends on the grid size, so the canvas
is the image scaled to the longest side (`img_size`, 640 by default) and padded
right and bottom to multiples of 32 -- a 2:1 panorama runs at 640x320, not
640x640.

**No concat and no split exist on the device.** Every concat in this network is
consumed by a 1x1 conv and every split is produced by one, so at load
`Weights.cpp` cuts the matrices instead: a conv over `[x0 | x1 | x2]` becomes
one GEMM per block accumulating through the epilogue's residual, and a conv
whose output is halved becomes two GEMMs writing each half where it is read.
That covers `C3k2.cv1` / `cv2`, `C3k.cv3`, `SPPF.cv2`, `C2PSA.cv1` / `cv2` and
the four head concats.

## Conventions that are not guessable

Each was settled by the exported graph, not by the module source as first read.

1. **SPPF's first conv has no activation, and the block adds its input back.**
   YOLO26 rows pass four arguments to `SPPF` and `parse_model` only restores
   the SiLU for the older three-argument rows; the graph shows `Conv -> MaxPool`
   with nothing between, and an `Add` of `model.8`'s output after `cv2`.
2. **Layer 22 is not a C3k.** `C3k2 [1024, True, 0.5, True]` sets `attn=True`,
   and its inner module is a `Bottleneck` followed by a `PSABlock` -- the
   initializers are `m.0.0.*` and `m.0.1.attn.*`.
3. **Proto26 sums three levels.** P4 and P5 each go through a 1x1 and a
   nearest upsample (x2, x4) and are *added* to P3, then `feat_fuse` and the
   usual Proto. The semantic branch is fused away at export.
4. **The attention's q and k are 32 wide and v is 64.** `nn::attention` takes
   one `head_dim`, so the qkv matrix is re-laid out at load as
   `[q heads | k heads | v heads]` with q and k zero-padded to 64 rows: a zero
   row changes no dot product, and the scale stays `32^-0.5`.
5. **The box branch emits distances, not bins.** Four channels, left / top /
   right / bottom in grid units from the cell centre `(x + 0.5, y + 0.5)`,
   times the level's stride. The anchor and stride constants in the file are
   not read.

## Decode and masks

The device copies out the requested classes' logit columns, and the host
downloads those and the boxes (`[A, 4]` and `[A, k]`, 168 KB at 640² for one
class, against 3.9 MB for every head buffer), keeps every anchor whose best
requested class clears the threshold -- compared as logits, so the sigmoid
runs on survivors only -- and sorts by score. The one-to-one head is trained to
emit one box per object, so there is no NMS; `DetectOptions::max_det` caps the
count.

Masks: the survivors' coefficients are gathered on the device as `[n, 32]`,
one `matmul_nt` against the prototypes gives `[n, hp * wp]` logits, and
`resize_binarize` writes each row as packed bytes at the canvas size mapped to
the image, thresholded at logit 0 (Ultralytics' `gt_(0.0)`). Only the box's
rows come down, and the host crops them to the image and the box.
Ultralytics crops at prototype resolution before upsampling; cropping after is
a boundary-pixel difference the masking margin swallows.

## Memory across frames

A class model sees each frame alone, and a 360 capture's holder is mostly a
sleeve or a shoulder at the rim of a fisheye, which YOLO scores far under 0.5
or not at all. `MaskOptions::class_memory` (`--class-memory <frames>`; in the
GUI, "Track objects across frames" under a class model, video inputs only, off
by default) keeps, per sequence, where each named class was found above the
threshold, and for that many frames keeps a candidate down to 0.05 whose box
meets one of those, grown by half its size on each side. Only a confident find
refreshes it, so weak ones cannot keep each other alive, and
`Masker::new_sequence()` empties it at each camera folder.

One lens of a 360 walk (540 frames of 832x832 LRV video, yolo26s-seg,
`--text person`, two alternating runs on the GPU path):

| memory | frames with the person masked | ms / frame |
|---|---|---|
| off | 115 | 53-59 |
| 15 frames | 350 | 58-63 |
| 50 frames | 410 | 59-61 |

Of 48 sampled additions, 44 were the person; the rest were a reflection in a
glass door, a dark doorway and a sign, each in a frame that held
the person too. What memory still misses is the holder where YOLO proposes
nothing at all for many frames running. The matching is a few box tests per
candidate; the milliseconds are the masks and margins of the frames it adds.

## Speed

`spirula sam track` end to end over 40 frames of a 360 capture (one lens of an
Insta360 X4, 1920x1920 JPEGs, which `--max-size` caps at 1600), `--text
person`, masks written, RTX 4060 Ti, medians of three runs. Another GPU job
and about 1.5 cores of other work ran beside them throughout:

| run | ms / frame |
|---|---|
| `yolo26n-seg` | 106 |
| `yolo26n-seg --dilate-ratio 0` | 93 |
| `yolo26s-seg` | 104 |
| `yolo26n-seg` + `--feature-model yolo26n-sem --feature-text sky` | 119 |
| `birefnet-lite`, same loop and frames | 306 |

Where a person + sky frame goes, under the same load: the reading thread
decodes the next JPEG (stb, ~75 ms) and makes the 1600 px downscale beside it
(`sam::Masker::prepare`, ~16 ms). The main thread makes the one letterbox both
models read (~25 ms; on the reading thread too, that thread fell behind), waits
~21 ms on the seg forward and ~12 on the sky's, and spends ~12 on transfers,
decode and the instance mask. The margin (~18 ms, the distance transform
one-sided and threaded) and the person mask's upscale (~4) run on a third
thread while the sky pass is on the GPU. So at these sizes the loop is bound
by JPEG decoding, not by masking.

None of the threading or loop order changes an output byte: every sum runs in
the order a per-pixel loop would, and the 40 frames' masks were compared byte
for byte under eight option sets (both models, the sky, `--refine-sky`,
`--overlay`, no margin, a negative one, BiRefNet). The first frame costs ~4.5 s
of pipeline creation when the driver's shader cache is cold (a new build) and
~0.1 s when it is warm, ~110 ms on a 40-frame average. The forward alone on a
640x640 canvas is 36 ms with the whole raw head downloaded (`yolo_test
--repeat`). SAM 2.1 Tiny is 246 ms/frame on the laptop `src/sam/README.md`
measured and was not timed here.

## The sky pass

COCO has no sky, so a class model cannot answer `--feature-text sky` by
itself. A semantic export can: `sam::Masker` runs one as
`MaskOptions::feature_model` beside whatever the main model is (SAM, BiRefNet
or a seg model), or alone, and every named class becomes one detection with
an empty box, so the default margin does not grow the sky into the rooftops.

```bash
spirula sam track --model yolo26n-sem --text sky --out feature_masks/ --dilate-ratio 0
spirula sam track --model yolo26n-seg --text person \
    --feature-model yolo26n-sem --feature-text sky --feature-out feature_masks/ ...
```

In the GUI it is the "Sky model" combo under the mask model (Advanced), which
also puts the sky field under BiRefNet and the seg models. A seg model with
nothing named and a sky model set runs the sky pass alone, no seg forward.

Measured on the RTX 4060 Ti, `trees_bright.jpg` (1920x2560, a canopy against
open sky, Wikimedia CC0) and the 40-frame loop above:

| run | ms / frame |
|---|---|
| `yolo26n-sem`, sky alone, track loop (bound by JPEG decoding) | 84 |
| `yolo26n-seg` person + `yolo26n-sem` sky, same loop | 119 |
| `yolo26n-sem` detect at `--img-size` 640 / 1024 / 1280 | 58-70 / 71-86 / 106-116 |
| `yolo26s-sem` detect at 1024 | ~125 |

What it gets right and wrong:

- Open sky and the canopy silhouette are clean at every size, and the sky
  fraction barely moves (0.685 at 640, 0.707 at 1280, 0.714 for the s model
  at 1024): the model is not the limit there.
- Thin twigs keep a halo of unmasked sky, 20-40 px at 640 and 10-20 px at
  1280 on this frame, and sky *between* close twigs is not recovered: the
  head predicts at 1/8 of the canvas and the x8 upsample cannot invent it.
  `--img-size` does not fix it at any affordable cost; `--refine-sky` does
  (below).
- Daylight only. A dusk sky (dark blue, no cloud texture) is labelled
  `vegetation`: 49 k sky pixels at conf 0.5 on a 1920x2560 twilight frame,
  72 k at 0.15, against 2.7 M of vegetation. Cityscapes has no night.
- MoGe-2's "no geometry" mask (what `spirula geometry` could offer instead)
  is coarser still: 80 % of the same frame, whole branches swallowed.

### Sharp edges: `--refine-sky`

The sharper edge comes from the image, not from a bigger model.
`DetectOptions::refine` (`yolo_test --refine`, `spirula sam ... --refine-sky`,
"Sharp sky edges" under the GUI's sky model) decides each pixel of the sky mask
from the probability and the pixel's own colour: `nn::guide_models` measures a
colour model of the confident sky (p > 0.8) and of the confident rest (p < 0.2)
per grid cell on the canvas the network saw, and `nn::guided_binarize` adds
their log-likelihood ratio to logit(p) at every image pixel where p reaches
0.1, or the threshold when that is lower (`src/nn/README.md`, "Guided
binarize"). Off by default; other classes are thresholded as before.

Two choices the frames forced, both in the README of `nn/` too:

- The models are local, each grid cell's window shrunk toward a wider one and
  that toward the frame. A sky running from slate blue overhead to near-white
  at the horizon has no one colour, and a frame-wide model misses both ends.
- Rest samples that look like the local sky are dropped, and a pixel leaves
  the coarse sky only when it is clearly darker than the sky there. On the
  twilight frame the network calls most of the sky vegetation, so "the rest"
  is sky-blue; without both rules the refinement carved away 0.4 % of the
  frame that the model had right.

`trees_bright.jpg` at `--img-size 640`, measured against the twigs themselves
(a pixel under 0.45 of the local sky luminance), within 64 px of the plain
mask's boundary:

| | plain | `--refine` |
|---|---|---|
| sky-coloured px left unmasked | 297,045 | 137,393 |
| of them over 3 px from a twig | 204,657 | 62,760 |
| the same where p >= 0.1 | 143,724 | 2,500 |
| median / p90 distance to the twig | 6.7 / 40 px | 2.8 / 16 px |
| twig px swallowed by the sky | 2,005 | 0 |
| agreement with the 1280 mask | 97.24 % | 97.92 % |

Where the network gives p >= 0.1 the halo is gone to a pixel or two; what
remains is sky the network is sure is not sky, between the low twigs, which
the floor keeps out on purpose. The floor is the one knob that mattered: 0.2,
0.1 and 0.05 left 97k, 64k and 47k px of halo over 3 px, with no false sky on
any facade or building frame at any of them; 0.1 ships.

The twilight frame goes from 1.43 % to 1.58 % sky, nothing removed: the
refinement grows the sky the model found and cannot find the rest.

Across 32 ETH3D facade / bridge and Agisoft building / interior frames at 1920
px it added 0.3-3.5 % of the frame along roof lines, balustrades and canopy
edges and removed at most 0.13 % (roof pixels the coarse mask had swallowed);
no facade, trim, window or cloud changed, and the bridge and interior frames
have no sky either way.

Cost, `yolo_test --repeat` on the 1920x2560 frame, medians of 40 runs
alternating with plain ones on the RTX 4060 Ti (with a dense reconstruction
running beside it): 30.8 ms plain, 39.4 ms refined. On the GPU it is 0.36 ms
(`guided_binarize` 0.28, the statistics 0.09); the rest is copying the 15 MB
frame to the device. The masker caps frames at `--max-size` 1600 first, which
is 2.5x fewer bytes.

## Testing

```bash
./build_vulkan/yolo_test                                   # cached checkpoint, synthetic canvas, or SKIP
./build_vulkan/yolo_test --model yolo26n-seg --image IMG --text person --out mask.png --repeat 3
./build_vulkan/yolo_test --model yolo26n-sem --image IMG --text sky --conf 0.5 --refine --out sky.png
python3 tools/yolo/compare_ort.py --onnx yolo26n-seg.onnx --image IMG --dir /tmp/yolo \
    --test build_vulkan/yolo_test.exe [--stages]
```

The parity script exposes the graph's own pre-selection tensor as an output, so
the comparison is over every anchor rather than the 300 the export keeps, and
`--stages` compares each layer's output to bisect a mismatch.

Measured on `yolo26n-seg` over a 640x640 letterbox of Ultralytics' bus street
scene, all 8400 anchors, RTX 4060 Ti:

| | f32 weights, `SS_NN_COOPMAT=0` | as shipped (f16, tensor cores) |
|---|---|---|
| boxes, max px | 9.5e-4 | 1.05 |
| class probabilities, max | 8.3e-6 | 3.1e-2 |
| mask coefficients, rel L2 | 1.0e-6 | 1.2e-3 |
| prototypes, rel L2 | 1.6e-6 | 1.8e-3 |
| the export's top-300 class ids | identical | identical |

In the first column every layer's output agrees to a relative L2 between 2e-7
and 2e-6: fp32 accumulation order and nothing else. The second column is the
tensor-core path's fp16 operands, the same size of effect `src/moge/README.md`
and `src/birefnet/README.md` report; neither is a quality knob.
