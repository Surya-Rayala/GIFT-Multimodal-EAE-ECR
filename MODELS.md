# Pose models

Detection is always the project's fine-tuned **RTMDet-m** person detector. The pose model
that runs on each detected person can be chosen per room config. Everything after it
(tracking, map positions, metrics, caches, the Analysis Viewer) works the same for every
choice, because every model's output is converted to the same 26-keypoint layout
([Keypoint layout](#keypoint-layout)).

All models are RTMPose-family (CSPNeXt backbone, SimCC head), served by the in-repo
`libs/giftpose` runtime: one implementation, shared preprocessing and export tools, no
extra dependencies.

- [Settings](#settings)
- [Choosing a model](#choosing-a-model)
- [The models](#the-models)
- [Downloading weights](#downloading-weights)
- [Keypoint layout](#keypoint-layout)
- [Overlay videos](#overlay-videos)
- [Exported backends](#exported-backends)

## Settings

Top-level keys of the room config; all optional.

| Key | Default | Meaning |
|---|---|---|
| `pose_backend` | `body2d` | `body2d`, `wholebody` or `pose3d`. |
| `pose_model_size` | `x` (`body2d`), `l` (others) | Size within the backend (tables below). |
| `auto_download_models` | false | Fetch missing official weights on first use. |
| `pose_backend_weights` | none | Use these weights instead of the official ones (e.g. a fine-tuned RTMW). |

Without these keys the engine runs the fine-tuned RTMPose-x (`models/pose.pth`).
`pose2d_config` and `pose2d_weights` still override the default model when the keys
above are absent.

## Choosing a model

- **Assessments:** keep the default (`body2d`, `x`, fine-tuned). It is the only model
  trained on this project's footage (helmets, camouflage, these rooms), and every
  validated score uses it.
- **Faster runs or weaker hardware:** `body2d` with `m` or `s`.
- **Face and hand keypoints:** `wholebody`. One pass gives all 133 keypoints. Not
  trained on this footage, so body keypoints are weaker than the default's; it costs
  roughly 10 to 20% more time.
- **Depth:** `pose3d` adds a depth value per keypoint. Not trained on this footage;
  the slowest option.

Fine-tuning RTMW or RTMW3D on project data is the path to production quality for
`wholebody` or `pose3d`; load the result with `pose_backend_weights`.

## The models

### `body2d` (default): 26 body keypoints (Halpe-26)

| Size | Input | Weights | Disk |
|---|---|---|---|
| **x (default)** | 384x288 | **fine-tuned `models/pose.pth`** | 191 MB |
| x (official) | 384x288 | `rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288` | 191 MB |
| l | 256x192 | `rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192` | 108 MB |
| m | 256x192 | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192` | 53 MB |
| s | 256x192 | `rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192` | 22 MB |
| t | 256x192 | `rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192` | 13 MB |

### `wholebody`: 133 keypoints (COCO-WholeBody, RTMW)

Adds 6 feet, 68 face and 42 hand keypoints in the same pass. All 133 are saved per
person in the tracker output (`keypoints_wb`, `keypoint_scores_wb`).

| Size | Input | Weights | Disk |
|---|---|---|---|
| x | 384x288 | `rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288` | 353 MB |
| l | 384x288 | `rtmw-dw-x-l_simcc-cocktail14_270e-384x288` (distilled) | 220 MB |
| m | 256x192 | `rtmw-dw-l-m_simcc-cocktail14_270e-256x192` (distilled) | 124 MB |

### `pose3d`: 133 keypoints with depth (RTMW3D)

Like `wholebody`, plus a depth per keypoint relative to the hips, in metres
(`keypoints_z`). Map positions still come from the ankles on the floor; depth is extra
information.

| Size | Input | Weights | Disk |
|---|---|---|---|
| l | 384x288 | `rtmw3d-l_8xb64_cocktail14-384x288` | 220 MB |

`pose3d` runs also save `{title}_Pose3D_Skeletons.mp4`, a 3D plot of every tracked
skeleton (turn off with `"annotate_pose3d_plot": false`).

## Downloading weights

With `"auto_download_models": true`, missing official weights are downloaded once from
`download.openmmlab.com` into `models/` and reused. Without it, a missing file stops the
run with the exact `curl` command to fetch it. The fine-tuned `models/pose.pth` and
`models/detect-best-mAP.pth` are never downloaded: they are provided separately
([README](README.md#installation)). `libs/giftpose/registry.py` lists every model and
its download address.

## Keypoint layout

Right after pose inference, every model's output is converted to the Halpe-26 layout
(`libs/giftpose/adapters.py`):

- `body2d`: unchanged.
- `wholebody` / `pose3d`: body keypoints 0-16 keep their indices; head (17), neck (18)
  and hip (19) are derived from the face centre, the shoulders and the hips; the six
  foot keypoints are moved to Halpe's 20-25.

So the ankles the tracker places on the map (`keypoint_indices` `[15, 16]`), the gaze
keypoints and every metric read the same indices for every model, with no config
change. The extra keypoints and depth are stored in their own fields, only when the
model produces them.

## Overlay videos

The tracking overlay draws the model's skeleton: 26 keypoints for `body2d`; for
`wholebody` and `pose3d`, the full 133 (body, feet and finger links, and the face as
dots). The gaze and map videos are the same for every model.

## Exported backends

The engine picks the fastest backend present (TensorRT, then ONNX, then TorchScript,
then PyTorch; see the [README](README.md#faster-backends-optional)). The export tools
take the model's tag:

```bash
python -m libs.giftpose.export.torchscript_export --pose-tag rtmw-x-cocktail14-133 \
    --pose-weights models/rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288.pth --device cpu --verify
python -m libs.giftpose.export.onnx_export --pose-tag rtmw-l-cocktail14-133 ...
```

`pose3d` runs on PyTorch: its exported files carry the depth output, but the exported
runtimes read only the 2D outputs. TensorRT needs CUDA; elsewhere the engine falls back
on its own.
