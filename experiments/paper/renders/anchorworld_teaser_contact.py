from pathlib import Path
from PIL import Image, ImageDraw
import json
root=Path('/root/gpufree-data')
out=root/'StyleMorphWorld/outputs/teaser_20261116'
out.mkdir(exist_ok=True)
files=sorted((root/'AnchorWorldExperiment/anchorworld_cvpr2027/outputs/main').glob('*_ob_seed*/previews/*oblique.png'))
files+=sorted((root/'StyleMorphWorld/outputs').glob('demo4[578]*/previews_harm/*oblique2.png'))
records=[]
for page in range(0,len(files),24):
    canvas=Image.new('RGB',(1600,6*250),'white'); d=ImageDraw.Draw(canvas)
    for j,p in enumerate(files[page:page+24]):
        im=Image.open(p).convert('RGB'); im.thumbnail((390,210))
        x=(j%4)*400;y=(j//4)*250
        canvas.paste(im,(x+(400-im.width)//2,y))
        d.text((x+5,y+211),f'{page+j}: '+p.parents[1].name.replace('aw_exp_',''),fill='black')
        records.append(str(p))
    canvas.save(out/f'contact_{page//24}.jpg')
(out/'candidates.json').write_text(json.dumps(records,indent=2))
print(len(files))
