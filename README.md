# AnchorWorld

Training-free 3D world generation from sparse text anchors.

AnchorWorld turns a set of text anchors into one 3D Gaussian world. Each anchor is a ground-plane position and a text prompt. A frozen CLIP ViT-L/14 encoder maps every prompt to 77 contextual tokens of dimension 768. An optional raster sketch can add an extended structure such as a road, river, or wall. The generator is a frozen TRELLIS flow model. There is no scene-level training and no decoder fine-tuning.

The reference configuration is **OB**: token optimal transport (OT) for sparse structure, and prediction blending for structured latents.

## Method

### Shared world

Overlapping windows cover the world. Each window keeps the pretrained local domain of \(64^3\) occupancy voxels. The sparse-structure (SS) state is a shared dense latent. The structured-latent (SLAT) state is indexed by the occupied coordinates shared across windows.

The influence of anchor \(k\) on window \(j\) is a normalized Gaussian of the planar distance between the window center and the anchor. In the reference setting these weights are evaluated at the window center and held fixed inside the window. They are separate from the overlap weights used during sampling, the pooling weights used before decoding, and the opacity weights used when several windows emit the same Gaussian.

### Spatially weighted token transport

Each anchor prompt is treated as an empirical measure on its token features. For every SS window, AnchorWorld builds one text condition as the spatially weighted Wasserstein barycenter of those measures.

With two anchors, the barycenter is McCann interpolation along one optimal token matching. That matching does not depend on the anchor weights, so every two-anchor window can reuse it. Indexwise interpolation uses the identity matching instead; that baseline is Linear–B.

With three or more anchors, the free-support problem is solved iteratively. The solver starts from indexwise interpolation and alternates Hungarian matching with a support update. The resulting condition is computed once and then held fixed for every SS denoising step of that window. SS therefore evaluates the network once per window and step, for any number of anchors.

### Stage-specific fusion

SS reads the transported condition. SLAT does not transport tokens again. It evaluates the original anchor prompts separately and blends their velocity predictions with the SLAT anchor weights. Mixing the anchor features inside every token before the frozen SLAT network would ask the model to read a prompt it was not trained on.

The two stages are named by the letters O (token OT) and B (prediction blending):

| Name | SS | SLAT |
|------|----|------|
| BB | blend | blend |
| OB | OT | blend |
| BO | blend | OT |
| OO | OT | OT |

OB is the reference. BB is the all-blending baseline. BO and OO are stage controls.

All windows read the same world state and update it together. Overlap weights pool the guided local velocities, and one Euler step advances the shared state. The SS decoder runs once on the full world latent. SLAT noise is then gathered at the occupied coordinates.

### Optional sketch-guided structures

Sparse anchors do not fix the route of a road, river, or wall. An optional module inserts one between SS and SLAT. The sketch supplies the skeleton and width. Donor geometry chooses a ground-adapted surface, a raised segment, or a recessed carve. The composed occupancy records whether each voxel belongs to the environment or to a concept, and SLAT velocities are mixed with those weights. A second pass can add concept features while restoring protected environment features. The module is limited to one ground-guided layer.

### Coordinated Gaussian decoding

The Gaussian decoder still runs on local \(64^3\) crops, so the same world voxel can receive different parameters from different windows. AnchorWorld aligns those raw outputs by world voxel and by Gaussian slot, pools them with a spatial Gaussian weight, and only then converts the pooled vector into Gaussian parameters. Each voxel has 32 slots with a fixed offset pattern, so the slots correspond without matching Gaussian clouds.

OB emits that pooled prediction from every window that covers the voxel. Opacity is redistributed with normalized soft-Voronoi weights. When those weights sum to one, coincident copies recover the original opacity. Keeping every copy at full opacity overcovers; scaling opacity linearly undercovers. A hard-Voronoi rule, used only as a decoding ablation, keeps the Gaussian from the single nearest window.

## Run

From the repository root, with the paper environment:

```bash
python -m pipeline.build_anchorworld \
    --config configs/<config>.json \
    --out outputs/<run> \
    --seed <seed>
```

The paper runs used `/opt/conda/envs/smw/bin/python`. Example layouts are in `configs/`. A config needs `grid.w`, `grid.h`, and at least one anchor. Each anchor needs a unique `id`, a `position` inside the grid, and either a `prompt` or an `image`.

## Experiment configurations

`experiments/` contains the configs, batch scripts, protocols, and metric tables for every paper experiment and the project-page examples. See `experiments/README.md`.
