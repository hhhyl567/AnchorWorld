# Experiment configurations

This directory holds the inputs needed to rerun the paper experiments and the project-page examples: run configs, batch scripts, protocols, run manifests, and metric tables. Generated outputs are not included (Gaussian PLY/splat files, latent caches, renders, videos, and logs).

## Code version

Every paper batch was run between 2026-11-10 and 2026-11-22 from the working tree of the development repository. That tree was commit `bc9607f` plus four uncommitted changes, recorded in `paper/anchorworld_cvpr2027_paper_hires/experiments/manifest.json`. Those four changes are included in this repository:

- `core/ot_cond_fusion.py`: two-anchor Hungarian barycenter in closed form (McCann interpolation along one optimal matching).
- `core/spatial_ot_barycenter.py`: `ot_spatial.strength = 0` solves each window's barycenter independently.
- `core/anchorworld/world_multidiffusion.py`: stage fusion is allowed with `filaments.mode = "mix"` (used by the topo component ablation).
- `tests/test_ot_cond_fusion.py`: test for the closed form.

## Paths

Scripts and configs are copied verbatim. They use absolute paths from the original server:

- code root: `/root/gpufree-data/StyleMorphWorld` (same code as this repository);
- batch root: `/root/gpufree-data/AnchorWorldExperiment/<batch>`, which corresponds to `experiments/paper/<batch>` here.

To rerun elsewhere, replace these two prefixes. The run command for a single config is

```bash
python -m pipeline.build_anchorworld --config <config>.json --out outputs/<run> --seed <seed>
```

 The batch scripts (`scripts/run_generation.py`, `run_remaining.sh`, and so on) add evaluation and table generation around that command.

## Paper batches (`paper/`)

`EXPERIMENTS.md` is the overall experiment plan. Each batch has its own `PROTOCOL.md` with the sampling rules, seeds, and fixed settings.

| Batch | Contents |
|---|---|
| `anchorworld_cvpr2027` | V1 5×5 set: 12 cases, seeds 2025/314/42, BB, Linear–B, OB; BO/OO stage ablation; decoder conditions A–E; cost; OT diagnostics |
| `anchorworld_cvpr2027_v2` | V2 5×5 anchor set with the same design as V1 |
| `anchorworld_cvpr2027_grid3` | 3×3 main comparison: 12 cases × BB, Linear–B, OB × seeds 1201/2302/3403 |
| `anchorworld_cvpr2027_grid3_seed_replicates` | two further rounds of three seeds on the same 12 cases |
| `anchorworld_cvpr2027_v3` | a third round of three seeds on the same 12 cases |
| `anchorworld_cvpr2027_tile_semantics` | per-tile AC/RS matrices, redecoded from the saved 3×3 runs |
| `anchorworld_cvpr2027_k9_dense` | nine anchors on 5×5 (BB, Linear–B, OB) and the 81-anchor random layout |
| `anchorworld_cvpr2027_extensions` | topo component ablation (road, river, wall) and scale runs |
| `anchorworld_cvpr2027_external` | Map2World and TRELLISWorld inputs (segmentation maps, tile prompts) and runs |
| `anchorworld_cvpr2027_figure2` | the external four-anchor comparison figure, including SynCity conversion configs |
| `anchorworld_cvpr2027_paper_hires` | high-resolution reruns of the main-text qualitative cases and the Grid3 gallery |
| `renders` | 4096 px appendix renders, Figure 9 post-processing (ring repair, solidify, harmonize), teaser renders |

Grid3, the two seed-replicate rounds, and V3 together give 12 seeds per case. `metrics/*.tsv` and `paper/*.tex` in each batch are the measured values, so a rerun can be compared run by run.

## Project-page examples (`website/`)

The configs for these runs are in the top-level `configs/` directory: `demo50_*`, `site_loop_*`, `color52_*`, and `site53_*`. Several of them set `env_coords_cache` to reuse the environment of an earlier run (`outputs/demo41_river_scurve_ob_seed42`, from `configs/demo41_river_scurve_ob.json`, or `outputs/color52_sakura_seed42`). Run that source config first, or remove the key to generate the environment again.

`website/scripts` holds the batch scripts, the flower-band height cap (`flatten_band_height.py`), and the turntable video renderer.

`website/integrated_reference/configs` holds the flower-strip configs from a separate integration branch of the development code. Its `topo_assemble` changes are not part of this repository, so these configs are kept as a record only. The page's multicoloured flower strip is the `demo51` output from that branch after `flatten_band_height.py`.
