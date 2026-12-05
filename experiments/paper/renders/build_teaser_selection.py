from pathlib import Path
import json,html,shutil
from PIL import Image,ImageDraw,ImageFont
base=Path('/root/gpufree-data')
dest=base/'StyleMorphWorld/outputs/teaser_selection_20261117';dest.mkdir(exist_ok=True)
paths=json.loads((base/'StyleMorphWorld/outputs/teaser_20261116/candidates.json').read_text())
extra=sorted((base/'StyleMorphWorld/outputs').glob('aw_ot*/previews/gaussians_scene_oblique.png'))
paths+= [str(p) for p in extra if '_ob_' in p.parent.parent.name and str(p) not in paths]
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
records=[];cards=[]
for i,path in enumerate(paths):
 p=Path(path);run=p.parents[1];ident=f'C{i+1:02d}';folder=dest/ident;folder.mkdir(exist_ok=True)
 views={'oblique':p}
 for view in ['top','oblique2','high']:
  q=p.with_name(p.name.replace('oblique2',view).replace('oblique',view))
  if q.exists():views[view]=q
 for view,q in views.items():shutil.copy2(q,folder/f'{view}.png')
 cfg=run/'config.json';config=json.loads(cfg.read_text()) if cfg.exists() else {}
 if cfg.exists():shutil.copy2(cfg,folder/'config.json')
 rec={'id':ident,'run':run.name,'source':path,'views':list(views),'anchors':config.get('anchors',[]),'seed':config.get('morphing',{}).get('seed'),'preview_postprocessing':p.parent.name};records.append(rec)
 im=Image.open(p).convert('RGB');im.thumbnail((560,380))
 card=Image.new('RGB',(600,450),'white');card.paste(im,((600-im.width)//2,0));d=ImageDraw.Draw(card)
 name=run.name.replace('aw_exp_','').replace('aw_otdiverse_','')
 d.text((12,385),f'{ident}  {name[:47]}',font=font,fill='black')
 d.text((12,411),name[47:] or p.parent.name,font=font,fill='#666666');cards.append(card)
for start in range(0,len(cards),9):
 sheet=Image.new('RGB',(1800,1350),'white')
 for j,card in enumerate(cards[start:start+9]):sheet.paste(card,((j%3)*600,(j//3)*450))
 sheet.save(dest/f'sheet_{start//9+1:02d}.jpg',quality=92)
(dest/'manifest.json').write_text(json.dumps(records,indent=2))
body=['<html><meta charset="utf-8"><title>AnchorWorld case selection</title><style>body{font:16px Georgia;margin:30px}section{display:inline-block;width:46%;vertical-align:top;padding:1%}img{width:100%}h2{font-size:18px}p{overflow-wrap:anywhere}</style><h1>AnchorWorld — real output selection</h1><p>Selected qualitative candidates, including imperfect cases. Open view links for original previews. BB / Linear / all-OT baselines are excluded; historic OB variants and postprocessed structure pilots retain their source configurations.</p>']
for r in records:
 ident=r['id'];body.append(f'<section><h2>{ident}</h2><p>{html.escape(r["run"])}</p><a href="{ident}/oblique.png"><img src="{ident}/oblique.png"></a><p>'+ ' · '.join(f'<a href="{ident}/{v}.png">{v}</a>' for v in r['views'])+f' · <a href="{ident}/config.json">config</a></p></section>')
(dest/'index.html').write_text(''.join(body))
print(dest,len(records))
