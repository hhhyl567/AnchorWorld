"""Probe CLIP text vs vision cond token statistics (demo13 follow-up).

Compares the token distributions that actually enter the DiT cross-attention
cond slot:
  - text cond: CLIP text tower last_hidden_state [1,77,768]
  - image cond: vision tower last_hidden_state -> visual_projection [1,257,768]
and candidate fixes (CLS pooled / token norm / text+image concat) so the
choice is driven by measured mismatch, not guesswork.
"""

import torch
from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizerFast

CLIP_DIR = "/root/gpufree-data/models/clip-vit-large-patch14"
IMAGE = "assets/ref_jade_water.png"
PROMPTS = [
    "A long continuous smooth river seen from directly overhead, calm clear river water, a single connected continuous channel with gentle curves, aerial top-down view on flat ground",
    "smooth clear river water",
    "a photo of a river",
    "",
]


def stats(name, t):
    # t: [1,T,768]
    norms = t.norm(dim=-1)[0]
    print(f"{name:34s} shape={list(t.shape)}  token L2: mean={norms.mean():.2f} "
          f"std={norms.std():.2f} min={norms.min():.2f} max={norms.max():.2f} | "
          f"val: mean={t.mean():.4f} std={t.std():.4f}")
    return norms


def main():
    model = CLIPModel.from_pretrained(CLIP_DIR).cuda().eval()
    proc = CLIPImageProcessor.from_pretrained(CLIP_DIR)
    tok = CLIPTokenizerFast.from_pretrained(CLIP_DIR)

    with torch.no_grad():
        text_conds = []
        for p in PROMPTS:
            inp = tok([p], padding="max_length", max_length=77, truncation=True,
                      return_tensors="pt").to("cuda")
            out = model.text_model(**inp)
            hs = out.last_hidden_state  # [1,77,768]
            text_conds.append(hs)
            label = (p[:28] + "..") if len(p) > 30 else (p or "<null>")
            stats(f"text '{label}'", hs)

        img = Image.open(IMAGE).convert("RGB")
        pix = proc(img, return_tensors="pt")["pixel_values"].to("cuda")
        vout = model.vision_model(pixel_values=pix)
        vproj = model.visual_projection(vout.last_hidden_state)  # [1,257,768]
        stats("image patch tokens (current)", vproj)
        stats("image CLS token only", vproj[:, :1])
        stats("image patches excl CLS", vproj[:, 1:])

        # Candidate 2: normalize image tokens to text-cond statistics.
        # Reference = mean per-token L2 norm + global mean/std of a real prompt.
        ref = text_conds[0]
        ref_norm = ref.norm(dim=-1).mean()
        img_norm = vproj.norm(dim=-1, keepdim=True).mean()
        scaled = vproj * (ref_norm / img_norm)
        stats("image scaled to text norm", scaled)

        zscore = (vproj - vproj.mean()) / vproj.std() * ref.std() + ref.mean()
        stats("image z-scored to text m/s", zscore)

        # Candidate 3: concat text tokens + image tokens.
        cat = torch.cat([ref, scaled], dim=1)
        stats("concat text+scaled-image", cat)


if __name__ == "__main__":
    main()
