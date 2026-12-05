# Figure 2: two matched external-comparison examples

The user delegated selection of two representative anchor layouts and generation of their SynCity counterparts. The fixed selection is `grid3_case01` (city / forest, two diagonal anchors) and `grid3_case10` (city / forest / fields / industrial, four corner anchors), originally both at run seed 3403. The first-row AnchorWorld panel now uses seed 3404 at the user's request (see the replacement record below); all other panels retain seed 3403. Selection covers anchor-count and semantic diversity, rather than numerical rankings.

## Inputs and method scope

- `manifest.json` records anchor positions, complete prompts, native input conversion, source directories, and the SynCity repository commit.
- SynCity uses exactly the existing TRELLISWorld tile-to-anchor assignments. Its prompts remove aerial-camera wording and add isometric-square-slab wording; they retain the requested objects and regional semantics. See `configs/*_conversion.json` for every source/adapted pair.
- SynCity uses the public tile pipeline, native default rejection thresholds and attempts, and `compute_rescaled + stitch_images + stitch_slats`. FLUX runs 24 steps with the official Inpainting-Beta ControlNet and sequential CPU offload on this server. The CLI seed controls FLUX tile seeds; the public TRELLIS image pipeline uses its default seed 1. Equal run-seed numbers across methods do not mean equal random initial states.
- Map2World is the official stage 1 implementation, without DetailEnhancer. TRELLISWorld is an independent reproduction. AnchorWorld is OB.
- The original panels for the other three methods were recovered from their saved latents. The first-row AnchorWorld replacement is a new generation, documented below. The recovered external PLY hashes are checked against the original coordinate-conversion records; original AnchorWorld decoding settings and counts are checked against the original metadata.

## Runtime correction and excluded attempt

The original local FLUX service used Inpainting-Alpha. Its first tile produced an inverted RGB crop and the Blender postprocessor failed. That incomplete attempt is retained under `provenance/alpha_startup_attempt`, is excluded from the comparison, and is not a completed SynCity world. Both selected cases are subsequently run with the official Beta checkpoint, without changing cases, prompts or run seed. The checkpoint is verified against SHA-256 `ca46c5f7b5de02caee7c069f2aedbf628af8def8578319ceae3be1588d448448` (upstream revision `4c71e88b32ab247b3c2518803224c7c6473dbeb9`).

`scripts/syncity_entry.py` supplies absolute Blender executable/script paths, sets its working directory explicitly, preserves Blender logs, and propagates Python errors as nonzero exit codes. It does not change the generation or cutting algorithms. `scripts/syncity_memory.py` additionally moves inactive TRELLIS networks to CPU and activates only the networks used by each native inference stage. Initial TRELLIS loading is also deferred until the FLUX response returns in new queue invocations to respect the 50-GiB host-memory limit. This changes memory placement only: the same pretrained weights, operations, thresholds, steps and seeds are retained. It was required after an independent interactive camera-preview service began using about 10 GiB of the shared GPU; that service is left running. The initial full-residency Beta attempt ran out of GPU memory before completing a tile and is not a separate sampled result.

## Queue and status

`scripts/run_all.py` waits for the official checkpoint and the existing-method recovery queue; starts a dedicated Beta FLUX service on port 7861; generates the two SynCity cases sequentially; renders all eight worlds; builds Figure 2; and compiles the manuscript. The earlier local service on port 7860 is left untouched.

- `pipeline_status.json`: overall stage.
- `status.json`: SynCity tile/blending stage per case.
- `outputs/<run>/grid.json`: actual completed tile count (nine per case).
- `assets_status.json`: per-world recovery/render progress.
- `logs/`: native generation, Blender, model download, recovery, rendering and LaTeX logs.
- `SYNCITY_COMPLETE`, `ASSETS_COMPLETE`, `FIGURE2_EXPORTED`: progressively stronger completion markers. The last marker still requires final visual review of the composed figure and paper page.

## Deliverables

Native 4096 × 4096 top and oblique PNG panels go to `AnchorWorld_Writing/Version3/AnchorWorld_CVPR2027_source/figures/figure2_subfigures/<case>/<method>/`. Each has a camera/render manifest. The same orientation and bounding-box fitting rule is applied to each world; separate framing does not imply a shared physical scale. No color enhancement, selective geometry removal, semantic recropping or image upscaling is applied.

`external_comparison.pdf`, `.svg`, and 600-dpi `.png` are built from those panels. PDF and SVG embed native source pixels and keep labels/vector diagrams editable. The export audit checks all eight SVG image payloads against source RGB pixels and verifies PDF image dimensions.

`3DGS/Compare/cases/<case>/seed3403/<method>/` receives links to the 4096 images; `syncity/` additionally receives its native input/conversion records. `3DGS/Compare/Figure2_comparison.*` and `Figure2_contact_sheet.png` provide the aligned review view. Old 640-pixel previews of the original three methods remain available.

The manuscript update corrects the method implementation descriptions and replaces the schematic Figure 2 only after all real panels exist. `main_reference.tex`, the Abstract, existing quantitative metrics, and the other figures are not changed.

## 2026-11-17 morning resume

The first queue retained enough TRELLIS/allocator memory across quality retries to cause severe host-memory pressure (about 100 seconds per FLUX step). The updated entry point now defers initial loading, discards TRELLIS weights before a native quality retry, and collects/trims unused CPU allocations between completed tiles. Actual resumed FLUX steps returned to about 6–7 seconds. Sampling thresholds and the ten-attempt limit are unchanged.

Five completed tiles were preserved. Two of them had finished but were not yet reflected in the root grid because the public serial scheduler had not drained their DONE messages. Their exact returned descriptors were reconstructed from successful Blender invocations plus tile_info.json. Subsequent worker results are saved immediately as complete_tile.json and merged on restart. See provenance/20261117_memory_resume and manifest.json for evidence and seed/resume policy. Native skip_existing can alter the context of unfinished tiles by making completed neighbors available; it does not resample the completed tiles.

## 2026-11-17 AnchorWorld seed replacement

The user requested a new seed because the first-row AnchorWorld forest was too dark. One fresh candidate was generated at seed 3404, with only the config name and morphing seed changed. The native pipeline produced 7,052,426 Gaussians; native top and oblique renders are 4096 × 4096. Inactive model placement was staged to fit the shared GPU, without changing sampling operations. Original seed 3403 assets and quantitative metrics remain unchanged. The new canopy texture is more discernible, but the forest remains dark; changing the seed did not fully resolve the appearance. No exposure correction or image enhancement was applied.

`anchor_candidate_manifest.json` records the exact source/config hashes and generation code revision. `manifest.json` selects the new asset through `runs[0].panel_overrides.anchorworld_ob`; the run's original seed field must stay 3403 for the other methods and the active SynCity queue. Both figure construction and final publication honor this override and disclose the differing seed. The old draft is retained in `provenance/before_anchor_seed3404/`.

New assets are under `outputs/aw_exp_grid3_case01_ob_seed3404/` and the paper's `figure2_subfigures/grid3_case01/anchorworld_ob_seed3404/`. Review links are in `3DGS/Compare/cases/grid3_case01/seed3404/anchorworld_ob/`, and `3DGS/Compare/Figure2_AnchorWorld_seed3403_vs3404.{png,pdf,svg}` shows the old/new pair. The external-comparison draft uses the new panel; manuscript publication still waits for all SynCity panels. The dedicated SynCity processes were temporarily suspended for generation and resumed afterward; the unrelated camera-preview service stayed running.
