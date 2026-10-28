# YOLO-seg masking on the inference layer

Plan for a third non-SAM masker beside `src/gdino/` and `src/birefnet/`: an
Ultralytics YOLO26 instance-segmentation model, prompted with COCO class
names, on `src/nn/`. Its job is the camera holder in a 360 capture: ten
thousand frames where SAM 2.1 Tiny costs ~250 ms each and SAM 3 ~1 s, and a
10.5 GFLOP network should cost tens of milliseconds.

Status (2026-10-29): **phases 1, 1b, 2 and 4 are built.** `spirula sam
segment` and `track` take `--model yolo26n-seg` through `yolo26x-seg` with
`--text` as COCO class names, parity with onnxruntime is at fp32 rounding
(section 5), and the end-to-end loop runs at 64 ms/frame against
BiRefNet-lite's 266 on the same frames (`src/yolo/README.md`, "Speed"; which
size to use is its "Sizes on 360 frames"). The sky pass runs on the semantic
exports (section 9, measured), `--feature-model` / the GUI's "Sky model" combo
run it beside any main model, and the dataset screen lists the n, s, m and x
instance checkpoints and both semantic ones. `spirula geometry --model
moge3-vitl` runs. Not done: phase 3 (throughput on 16 MP frames), the open
decisions in section 10. Delete sections as they land and fold what survives
into `src/yolo/README.md`.

---

## 1. What lands, and where it plugs in

`sam::Masker` is the one mask policy (`src/sam/Masking.h`), and BiRefNet shows
the shape of a non-SAM model under it: the model returns per-instance masks,
each becomes a `sam::Detection`, and the union, the signed margin, the
negative-phrase carve-out and the keep/remove polarity are inherited. YOLO
slots in the same way, with one difference from BiRefNet: it *does* read the
prompt, as a list of class names.

```
spirula sam track --model yolo26n-seg --frames frames/ --text "person" --out masks/
```

- `--text` / `--neg-text` are COCO class names (`person; backpack`), exact and
  case-insensitive. An unknown name fails `init()` naming it; an empty prompt
  fails as it does for SAM ("nothing to segment").
- `--threshold` is the detection confidence. `--nms` is ignored: the
  one-to-one head is trained to emit one box per object, so nothing is
  suppressed and every survivor is unioned.
- `video`, `seeds`, `detector`, `feature_text`: no memory bank (every frame is
  detected on its own), no clicks, no detector pairing, no sky class. The first
  is silently per-frame; the next two are refused with a message; the last is
  cleared as BiRefNet clears it.
- Polarity: `keep_prompted = false` by default, so the named classes come out
  black. That is the camera-holder case.
- Masks come back at the `max_size`-scaled resolution and go through the same
  nearest upscale as every other model.

### The checkpoint

Ultralytics publishes ONNX exports beside the `.pt` files in its assets
release, so this follows the ALIKED / Metric3D rule exactly: fetch the
publisher's bytes, verify the SHA-256, read the initializers in process with
`nn/io/Onnx.cpp`, hard-code the graph. No converter, nothing hosted. The
community re-exports on Hugging Face are the same graph with other export
settings (dynamic shapes, quantized variants) and add nothing for this use.

| id | file (release `v8.4.0` of `ultralytics/assets`) | bytes | SHA-256 |
|---|---|---|---|
| `yolo26n-seg` | `yolo26n-seg.onnx` | 11,218,582 | `711e0ef8…7d2e` |
| `yolo26s-seg` | `yolo26s-seg.onnx` | 41,912,273 | `d205b2c4…22c3` |

Read off `yolo26n-seg.onnx`: exported by ultralytics 8.4.38 on 2026-04-17
with `end2end=True`, opset 20, 263 initializers named `model.N.<module>.conv.weight`
with BatchNorm already fused, input `[1, 3, 640, 640]`, outputs `output0
[1, 300, 38]` (the graph's own top-300: xyxy, score, class, 32 coefficients)
and `output1 [1, 32, 160, 160]`. The one-to-many branches are absent.
Licence AGPL-3.0, gated like every other family (section 6).

### Why YOLO26 and not YOLO11

Decided 2026-10-23. YOLO26's head has no DFL (`reg_max: 1`: the box branch
emits four distances) and no NMS (`end2end: True`), so the host side of the
port is a threshold and a sort. The cost was reading ultralytics 8.4's
`Segment26` / `Proto26` / `SPPF` / `C3k2`, which the local 8.3 did not have;
8.4.184 is installed now. A YOLO11 export is refused at load by its 64-wide
box branch, and adding it later is a DFL decode plus the older SPPF.

## 2. The graph on the op layer

Scale `n`: width 0.25, depth 0.5, `max_channels` 1024, channels rounded to 8.
Feature maps are channel-last `[H, W, C]`, so every 1x1 conv is `nn::linear`
with bias and SiLU in the epilogue, and every 3x3 is `nn::conv2d`. Input
sizes are free as long as both sides are multiples of 32 (nothing in the
network depends on the grid size; the attention's position signal is a
depthwise conv).

| layer | module (n-scale channels) | ops |
|---|---|---|
| 0, 1 | Conv 3->16 s2, 16->32 s2 | `conv2d` stride 2 pad 1, bias, `Act::Silu` |
| 2, 4 | C3k2 32->64 (c=16), 64->128 (c=32), one plain bottleneck | below |
| 3, 5, 7 | Conv k3 s2 to 64, 128, 256 | `conv2d` |
| 6, 8 | C3k2 128->128 (c=64), 256->256 (c=128), one C3k | below |
| 9 | SPPF 256 (hidden 128): **unactivated** cv1, MaxPool 5/1/2 x3, cv2, **plus the input** | `linear`, `maxpool` with padding x3, `linear` over 4 blocks, `add` |
| 10 | C2PSA 256 (c=128), one PSABlock, 2 heads | below |
| 11, 14 | Upsample x2 nearest (asymmetric, floor) | `upsample_nearest2x` |
| 12, 15, 18, 21 | Concat | folded into the next block's `cv1` (below) |
| 13, 16, 19 | C3k2 384->128, 256->64, 192->128, one C3k each | below |
| 17, 20 | Conv k3 s2 to 64, 128 | `conv2d` |
| 22 | C3k2 384->256 with `attn=True`: a Bottleneck **then a PSABlock** | below |
| 23 | Segment26 over P3 (64 ch, /8), P4 (128, /16), P5 (256, /32) | below |

**Concat and split never materialise.** Every consumer of a concat in this
network is a 1x1 conv, and every producer of a split is one: so, at load time,

- a 1x1 conv over `[x0 | x1 | x2]` becomes one `linear` per input block, the
  first carrying the bias and the rest accumulating through
  `LinearOpts::residual` (the trick `birefnet/BiRefNet.cpp` plays on the ASPP's
  five branches);
- `C3k2.cv1` and `C2PSA.cv1`, whose outputs are split in two, become two
  linears with the weight's row halves, each writing its own contiguous tensor.

That covers `C3k2.cv2` over `[a, b, m...]`, `C3k.cv3`, `SPPF.cv2`, `C2PSA.cv2`
and the four head concats, which feed a `C3k2.cv1`. `model/Weights.cpp` does
the cutting and names the pieces `<layer>.cv1a`, `.cv1b`, `.cv2.w0..wk`.

**Bottleneck**: `conv2d` 3x3 then `conv2d` 3x3, and the block input added
*after* the second activation, so it is an `nn::add` rather than the conv
epilogue's residual. **C3k**: two 1x1s from the same input, two bottlenecks,
`cv3` over the pair. **PSABlock**: `x += attn(x); x += ffn(x)`, both residuals
in the GEMM epilogue since nothing is activated after them.

**SPPF**: `nn::maxpool` had no padding; `MaxPool2d(5, 1, 2)` needs one. The
`avgpool` kernel next to it already carries `pad_y`/`pad_x` in the shared
`PoolParams` and skips taps outside the input, which is exactly `-inf` padding
for a max. The change is a `pad` argument defaulting to 0, the same bounds test
in the shader, and a `maxpool 5x5 s1 pad2` case in `nn_ops_test`. It is the one
change under `src/nn/` this port needs.

**Attention**: `qkv` is a 1x1 conv to 256 channels laid out per head as
`[q(32) | k(32) | v(64)]`. `nn::attention` takes one `head_dim` for q, k and v,
so the qkv weight is permuted at load into `[q heads | k heads | v heads]` with
q and k zero-padded from 32 to 64 rows (a zero row changes no dot product),
giving a `[N, 384]` buffer the kernel addresses with `q/k/v_stride = 384`,
`n_heads = 2`, `head_dim = 64`, and `scale = 32^-0.5` set explicitly (the
graph's constant is 0.17677669). `pe` is `conv2d_depthwise` 3x3 on v
(compacted with `strided_copy`), added with `nn::add`.

**Segment26 head**, per level `i` with `ch = (64, 128, 256)`:

- box `one2one_cv2[i]`: Conv3x3 ->16, Conv3x3 16->16, 1x1 16->**4** (left,
  top, right, bottom, in grid units)
- class `one2one_cv3[i]`: DWConv3x3 + 1x1 ->80, DWConv3x3 + 1x1 80->80, 1x1
  80->80
- mask coefficients `one2one_cv4[i]`: Conv3x3 ->32, Conv3x3 32->32, 1x1 32->32
- `proto` (Proto26): P3 **plus** a 1x1 of P4 upsampled x2 **plus** a 1x1 of
  P5 upsampled x4 (nearest), then `feat_fuse` 3x3, Conv3x3, a 2x2 transposed
  conv (weight packed `[Cout*4, Cin]` at load as `sam/model/Weights.cpp` does),
  Conv3x3, 1x1 -> `[H/4, W/4, 32]`. The semantic branch is fused away.

Each branch's final 1x1 writes its level's rows into one `[A, C]` buffer at a
row offset (`A` = 8400 anchors at 640², levels in order 80², 40², 20²), so the
host downloads three tensors, not nine.

### Decode, on the host

Download `[A, 4]`, `[A, 80]`, `[A, 32]`: 3.9 MB at 640², under a millisecond.
Per anchor: `x0y0 = (cell + 0.5 - lt) * stride`, `x1y1 = (cell + 0.5 + rb) *
stride`, then one scale factor to image pixels; the best requested class's
logit against `logit(conf)`, so the sigmoid runs on survivors only; sort by
score, cap at `max_det`. No DFL, no NMS. The anchor and stride constants in
the file are not read.

### Masks, on the device

Survivors' coefficients go up as `[n, 32]` (`tensor_from_host`), and

```
matmul_nt(logits[n, Hp*Wp], coeff[n, 32], protos.view(Hp*Wp, 32))   // no act
resize_binarize(bytes, logits.row(i).view(Hp, Wp, 1), Ho, Wo, 0.0f) // per detection
```

give each instance's mask at the letterbox canvas scaled to the `max_size`
image, thresholded at logit 0 (= probability 0.5, Ultralytics' `gt_(0.0)`).
The host crops the downloaded bytes to the detection's box and to the unpadded
image rectangle and hands the result to `compose_hit` as a `sam::Detection`.
**No new shader.** Ultralytics crops at proto resolution before upsampling;
cropping after is a boundary-pixel difference the margin swallows.

## 3. Preprocessing and geometry

Letterbox: scale so the longest side is `img_size` (default 640; `--img-size`
is the lever, 960 or 1280 when the person is small), pad bottom and right to
multiples of 32 with grey 114, pixels / 255, RGB, no mean/std, never upscaled.
The graph is fully convolutional, so a 2:1 equirectangular frame runs at
640x320, half the FLOPs of Ultralytics' square 640x640, and nothing is lost:
the network never sees the padding Ultralytics adds.

Equirectangular seam: a person straddling the left/right edge is two half
people or none. If it bites, detect on the frame and on a copy rolled by half
its width and union the two: one extra forward pass, no model change. Not
built until a capture shows it.

### Speed, expected

10.5 GFLOPs through this engine's fp32 im2col+GEMM at the small channel counts
of an `n` model will not reach the 5-8 TFLOP/s the big SAM shapes do; expect
10-25 ms per frame at 640 on an RTX 4060 Ti, to be measured, against 246 ms for
SAM 2.1 Tiny on a 5070 Laptop (`src/sam/README.md`). At that cost the frame
loop is bound by JPEG decoding and PNG encoding of 16 MP equirectangular
frames (~100 ms of CPU each), which `app/WriterPool.h` and the one-frame
read-ahead in `sam_main.cpp` overlap only one deep. Phase 3.

## 4. Files

New, `src/yolo/` (a library `ss_yolo` on `ss_nn` alone, no shaders of its own,
the `ss_moge` shape in `cmake/SsNn.cmake`):

| file | holds |
|---|---|
| `Yolo.h` | `Predictor`, `DetectOptions`, `Detection`, `RawOutputs`; the COCO-80 table and `class_id(name)`; `is_checkpoint` |
| `Yolo.cpp` | letterbox, host decode, device masks, the public glue |
| `model/Fetch.{h,cpp}` | the id table: URL + SHA-256, the `yolo` licence family |
| `model/Weights.{h,cpp}` | initializers -> `nn::WeightStore` with the folds; block kinds and widths read off the file |
| `model/Model.{h,cpp}` | the forward pass, ending in the three `[A, C]` head buffers and the protos |
| `tests/yolo_test.cpp` | shape gate, `--image` run, `--repeat` timing, `--npy --dump` for the parity script |
| `README.md` | the conventions that were not guessable |
| `tools/yolo/compare_ort.py` | parity against onnxruntime over every anchor, and per stage |
| `LICENSES/AGPL-3.0-Ultralytics.txt` | the consent text |

Changed (not yet done):

- `src/nn/Ops.h`, `src/nn/OpMisc.cpp`, `src/nn/shaders/resample.slang`,
  `src/nn/tests/nn_ops_test.cpp`: `maxpool` padding.
- `src/sam/Masking.{h,cpp}`: `is_class_model()`, a `yolo::Predictor` in
  `Masker::Impl`, the branch beside `subject_mode` in `init()` and `run()`.
- `src/app/cli/sam_main.cpp`, `sam_extract.cpp`: route a YOLO id through the
  masker as BiRefNet is; the `model_kinds` help paragraph
  (`i18n/catalog/SamHelp.h`) names the new ids in 13 languages.
- `cmake/SsNn.cmake`: `ss_yolo`; `ss_sam` links it; `yolo/tests/*.cpp` in the
  test glob and link list.
- Licence: an entry in `tools/gen_license_texts.py` (regenerates
  `core/LicenseTexts.cpp`, a declaration in `core/LicenseTexts.h`), the family
  registered in `app/ModelLicenses.h` as RoMa's is.
- `tools/check_comments.sh`: ultralytics' `block`, `head`, `conv`, `tal` and
  `tasks` modules as external citations.

GUI (phase 2): `MaskModelKind::Classes` in `app/gui/ModelCache.h`, catalog
entries with label/blurb messages, the licence dialog's title/summary, the
text field restricted to class names with the palette listing them
(`MaskPrompt.cpp`), clicks disabled for the kind (`SegmentPanel.cpp`,
`GuiApp.cpp` where `MaskModelKind::Subject` is tested today).

## 5. Verification

1. `yolo_test` shape gate: every tensor the forward pass asks for exists at
   the width the rest of the model assumes (we do not own the weights, so a
   golden mask cannot be embedded).
2. Parity: `compare_ort.py` letterboxes one image to 640x640 as Ultralytics
   does, runs `yolo_test --npy --dump` on it with `SS_YOLO_F32_WEIGHTS=1
   SS_NN_COOPMAT=0`, exposes the graph's pre-selection tensor as an
   onnxruntime output, and compares boxes, class probabilities, coefficients
   and prototypes over every anchor; `--stages` compares each layer's output.
   Target: relative L2 under 1e-4 in f32, class ids of the top-300 identical.
3. `nn_ops_test`: the padded max-pool against the scalar reference.
4. End to end: `spirula sam track --model yolo26n-seg --text person` over a
   real capture; ms/frame beside SAM 2.1 Tiny.
5. The lints `build_develop.bat` runs: comment budget, `SS_FILE`, no
   windows.h macro names, `tools/check_i18n.sh` for the new messages.

## 6. Licence

Ultralytics releases the YOLO26 code and weights under AGPL-3.0. A new family
`yolo` ("Ultralytics YOLO License (AGPL-3.0)"), its text byte for byte from
`https://github.com/ultralytics/ultralytics/blob/main/LICENSE`, embedded and
shown in full, accepted once as every family is (`core/LicenseConsent.h`); on
a terminal `--accept-license yolo=yes`. The download is gated by
`nn::ensure_file` through the family on the `FetchFile`; a file named with
`--model` loads as it does for BiRefNet.

## 7. MoGe-3, alongside

Not a port: upstream has an open, mergeable pull request (#234, D1odeKing,
2026-10-22, one commit on top of current master) adding `moge3-vitl` with its
sparse 3D refiner, tested on Windows Vulkan, against issue #159. It lands
here as a fast-forward of branch `moge3-depth` *before* the YOLO edits, since
both touch `cmake/SsNn.cmake`, `src/nn/Ops.h`, `src/nn/OpMisc.cpp` and
`src/nn/tests/nn_ops_test.cpp`. Its checkpoint is the 1.48 GB `model.pt` from
`Ruicheng/moge-3-vitl`; `spirula geometry --model moge3-vitl` is the test.

## 8. Phases

| phase | content | state |
|---|---|---|
| 0 | environment: Vulkan build on this machine | done: `spirula sam devices` lists the RTX 4060 Ti |
| 1 | `src/yolo/` for YOLO26n-seg, `maxpool` padding, `Masker` branch, CLI, parity script, licence family | done: masks match onnxruntime; 64 ms/frame |
| 1b | the MoGe-3 branch merged and built | done: `spirula geometry --model moge3-vitl --depth` runs, 760 MB on device, 5.5 s/image |
| 2 | GUI catalog entries, the AGPL consent text, the "Sky model" combo, no clicks/palette/memory for a class model | done: dataset screen driven through tools/guictl.py for the YOLO, BiRefNet and SAM picks; the preview panel and a full dataset run not yet exercised |
| 3 | throughput: an N-deep decode pool for 16 MP frames; seam wrap if needed | not started |
| 4 | the sky pass below | done and measured (section 9) |

## 9. A sky pass, separate from the masking

YOLO's COCO classes have no sky, so in class mode the `feature_text` mask
(`feature_masks/`, which the reconstruction intersects with `masks/` and
training never reads) is off. Ultralytics ships **semantic** YOLO26 exports in
the same release: `yolo26n-sem.onnx` (6.3 MB, 6.1 GFLOPs, SHA-256
`7b3881f5…4e9d`, exported by 8.4.80), trained on Cityscapes, whose 19 classes
include `sky`, `vegetation`, `building`, `road`; and `yolo26{n,s,m,l,x}-sem-ade20k.pt`
(150 classes, sky among them) with no official ONNX.

Read off the n export: layers 0..16 are byte-identical in structure to the seg
model (the same backbone and the P3/P4 half of the neck), and the head
`model.17` is `SemanticSegment`: `Conv(64, 64, 3)` then `Conv2d(64, 19, 1)` on
P3, a bilinear x8 upsample and an argmax in the export (`output0 [1, H, W]`
class ids), the auxiliary P4 head fused away. On this engine: the ported
forward to `m16`, two convs, `softmax_rows` over the 19 logits, the sky
channel pulled out with `strided_copy`, and `resize_binarize` to the image at
a probability threshold -- no new shader, and a forward smaller than the seg
model's.

Shape of the feature: a semantic export is another *class model* under
`--model`, so

```
spirula sam track --model yolo26n-sem --text sky --out feature_masks/ --dilate-ratio 0
```

is the separate pass, writing the mask the SfM step already consumes, and the
GUI's "feature text" could later name this model instead of the SAM 3 / Grounding
DINO pass. Each named class becomes one detection with an EMPTY box, so the
default margin does not grow the sky into the rooftops (the existing feature
path makes the same choice). About 150 lines in `src/yolo/` plus the ids and
their class table; the expected cost is under the seg model's 42 ms.

**Result.** Built as written, plus `MaskOptions::feature_model` so the
semantic model answers the sky field beside any main model (`--feature-model`
on the CLI, the "Sky model" combo in the GUI). Parity with the export: sky
probability rel L2 6.6e-7, class map 99.2 % identical. Speed: 60 ms/frame
alone in the track loop, 166 with a person pass from `yolo26n-seg` in the
same loop; detect 58-70 ms at 640, 71-86 at 1024, 106-116 at 1280. Quality on
a canopy against open sky: silhouettes clean, thin twigs keep a 20-40 px halo
at 640 (10-20 at 1280), sky between close twigs is lost to the 1/8-resolution
head. A dusk sky is labelled vegetation (Cityscapes has no night). MoGe-2's
"no geometry" mask is coarser (80 % of the frame, branches swallowed). The
remaining lever is a full-resolution colour-guided refinement of the coarse
mask, not another model; see `src/yolo/README.md`, "The sky pass".

## 10. Decisions still open

1. **Class-name matching** (`yolo::class_id` and the `init()` error): exact
   COCO names only, or a short alias table (`people`, `human`, `man`, `woman`
   -> `person`)? Exact is honest about what the model knows; aliases are what
   a prompt field invites. Exact is what is written; five to ten lines to
   change.
2. **Dedupe policy**: none, as the one-to-one head intends, or a loose IoU
   suppression for the frames where it emits two boxes on one person? None is
   what is written; a kept duplicate costs one matmul row.
3. **`img_size` default for 360 frames**: 640 is Ultralytics' default; the
   camera holder fills the lower middle of an equirectangular frame, so it is
   probably enough. Measure 640 against 960 on a real capture before choosing.
