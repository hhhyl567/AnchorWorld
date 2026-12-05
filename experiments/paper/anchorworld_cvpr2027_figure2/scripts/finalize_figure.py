#!/usr/bin/env python3
"""Publish real panels only after all eight native high-resolution renders exist."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image,ImageDraw
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/root/gpufree-data/AnchorWorld_Writing/Version3/AnchorWorld_CVPR2027_source')
COMPARE=Path('/root/gpufree-data/3DGS/Compare')
PY='/opt/conda/envs/smw/bin/python'
PANELS=SOURCE/'figures/figure2_subfigures'

PARAGRAPH=(r"Figure~\ref{fig:external_comparison} compares two matched layouts. SynCity uses its public pipeline with per-tile prompts; Map2World uses official stage~1 without DetailEnhancer; TRELLISWorld uses an independent reproduction. Anchor semantics and positions are converted to each method's native interface (tile prompts or segment maps). These conversions match the requested content and layout, but not continuous control or initial noise across methods.")
CAPTION=(r"\caption{\textbf{External qualitative comparison.} Top views for two-anchor city--forest (top) and four-anchor city--forest--fields--industrial (bottom) layouts, with seed 3403. SynCity uses adapted tile prompts, Map2World official stage~1, TRELLISWorld an independent reproduction, and \method OB. Views share the same orientation and framing rule, with each world framed separately. All panels are native $4096\times4096$ renders; these examples do not establish an aggregate ranking.}")


def main():
    assert (ROOT/'ASSETS_COMPLETE').exists()
    manifest=json.loads((ROOT/'manifest.json').read_text())
    runs={r['case_id']:r for r in manifest['runs']}
    def panel_directory(case,method):
        override=runs[case].get('panel_overrides',{}).get(method,{})
        return Path(override['panel_dir']) if override else PANELS/case/method
    recovery_audit=[]
    for case in ('grid3_case01','grid3_case10'):
        for method in ('map2world_stage1','trellisworld_reproduction','anchorworld_ob'):
            override=runs[case].get('panel_overrides',{}).get(method)
            if override:
                original=json.loads(Path(override['source_config']).read_text())
                candidate=json.loads((Path(override['output'])/'config.json').read_text())
                original['name']=candidate['name'];original['morphing']['seed']=candidate['morphing']['seed']
                assert original==candidate,'Unexpected non-seed change in replacement panel'
                assert candidate['morphing']['seed']==override['seed']
                recovery_audit.append({'case':case,'method':method,'fresh_generation':True,
                    'seed':override['seed'],'only_name_and_seed_changed':True,'output':override['output']})
                continue
            recovery=json.loads((ROOT/'recovered'/case/method/'recovery.json').read_text())
            for filename,digest in recovery['latents'].items():
                h=hashlib.sha256()
                with Path(filename).open('rb') as stream:
                    for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
                assert h.hexdigest()==digest,'Source latent changed during export'
            record={'case':case,'method':method,'source_latents_unchanged':True}
            if method!='anchorworld_ob':
                reference=json.loads((Path(recovery['source'])/'scene_yup.json').read_text())
                assert recovery['ply_sha256']==reference['source_sha256']
                record['original_native_ply_sha256_match']=True
            else:record['original_decoder_counts_matched']=True
            recovery_audit.append(record)
    backup=ROOT/'provenance/before_figure2_publish';backup.mkdir(parents=True,exist_ok=True)
    for path in (SOURCE/'main.tex',SOURCE/'figure_sources/build_main_figures.py'):
        if not (backup/path.name).exists():shutil.copy2(path,backup/path.name)
    tex=(SOURCE/'main.tex').read_text()
    abstract=re.search(r'\\begin\{abstract\}.*?\\end\{abstract\}',tex,re.S).group()
    reference_hash=hashlib.sha256((SOURCE/'main_reference.tex').read_bytes()).hexdigest()
    if 'Neither Map2World nor TRELLISWorld provides a public codebase' in tex:
        start=tex.index("SynCity's public implementation")
        end=tex.index('\n\n',start)
        tex=tex[:start]+PARAGRAPH+tex[end:]
    tex=tex.replace('figures/external_comparison_placeholder.pdf','figures/external_comparison.pdf')
    caption=CAPTION
    override=runs['grid3_case01'].get('panel_overrides',{}).get('anchorworld_ob')
    if override:
        caption=caption.replace('with seed 3403.',f'with seed 3403 except top-row \\method (seed {override["seed"]}).')
    if r'\textbf{Planned external qualitative comparison.}' in tex:
        start=tex.index(r'\caption{\textbf{Planned external qualitative comparison.}')
        end=tex.index('\n',start)
        tex=tex[:start]+caption+tex[end:]
    elif r'\caption{\textbf{External qualitative comparison.}' in tex:
        start=tex.index(r'\caption{\textbf{External qualitative comparison.}')
        end=tex.index('\n',start);tex=tex[:start]+caption+tex[end:]
    assert re.search(r'\\begin\{abstract\}.*?\\end\{abstract\}',tex,re.S).group()==abstract
    (SOURCE/'main.tex').write_text(tex)
    builder=SOURCE/'figure_sources/build_main_figures.py'
    code=builder.read_text()
    if 'def build_external_placeholder()' in code:
        start=code.index('def build_external_placeholder()')
        end=code.index('\ndef main()',start)
        code=code[:start]+('def build_external_comparison() -> None:\n'
                          '    from build_external_comparison import build\n    build()\n\n')+code[end:]
        code=code.replace('"external": build_external_placeholder','"external": build_external_comparison')
        builder.write_text(code)
    subprocess.run([PY,'figure_sources/build_main_figures.py','--only','external'],cwd=SOURCE,check=True)
    expected={}
    for run in manifest['runs']:
        for method in ('syncity','map2world_stage1','trellisworld_reproduction','anchorworld_ob'):
            f=panel_directory(run['case_id'],method)/'top.png'
            expected[hashlib.sha256(Image.open(f).convert('RGB').tobytes()).hexdigest()]=str(f)
    svg=ET.parse(SOURCE/'figures/external_comparison.svg')
    embedded=[]
    for node in svg.getroot().iter('{http://www.w3.org/2000/svg}image'):
        href=node.attrib['{http://www.w3.org/1999/xlink}href']
        im=Image.open(io.BytesIO(base64.b64decode(href.split(',',1)[1]))).convert('RGB')
        digest=hashlib.sha256(im.tobytes()).hexdigest()
        assert im.size==(4096,4096) and digest in expected
        embedded.append({'size':im.size,'source':expected[digest]})
    assert len(embedded)==8 and len({p['source'] for p in embedded})==8
    with pymupdf.open(SOURCE/'figures/external_comparison.pdf') as document:
        dims=[list(image[2:4]) for image in document[0].get_images(full=True)]
        assert len(dims)==8 and all(d==[4096,4096] for d in dims),dims
    with (ROOT/'logs/latexmk.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex'],
                       cwd=SOURCE,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert hashlib.sha256((SOURCE/'main_reference.tex').read_bytes()).hexdigest()==reference_hash
    log=(SOURCE/'main.log').read_text(errors='replace')
    warnings=[line for line in log.splitlines() if 'LaTeX Warning:' in line or 'Overfull' in line]
    audit={'recoveries':recovery_audit,'svg_pixel_exact_images':embedded,'pdf_image_dimensions':dims,'latex_warnings':warnings,
           'abstract_unchanged':True,'main_reference_unchanged':True}
    with pymupdf.open(SOURCE/'main.pdf') as document:
        audit['paper_pages']=len(document)
        audit['references_start_page']=next(i+1 for i,p in enumerate(document) if '\nReferences\n' in p.get_text())
        audit['figure2_pages']=[]
        for i,page in enumerate(document):
            if 'External qualitative comparison.' in page.get_text():
                audit['figure2_pages'].append(i+1)
                page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(PANELS/f'paper_page_{i+1}.png')
    (PANELS/'export_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(ROOT/'manifest.json',PANELS/'input_manifest.json')
    shutil.copy2(ROOT/'manifest.json',COMPARE/'figure2_selection.json')
    for ext in ('png','pdf','svg'):
        link=COMPARE/f'Figure2_comparison.{ext}'
        if not link.exists():link.symlink_to(SOURCE/f'figures/external_comparison.{ext}')
    contact=Image.new('RGB',(4*512,2*552),'white');draw=ImageDraw.Draw(contact)
    for row,case in enumerate(('grid3_case01','grid3_case10')):
        for col,method in enumerate(('syncity','map2world_stage1','trellisworld_reproduction','anchorworld_ob')):
            im=Image.open(panel_directory(case,method)/'top.png').convert('RGB').resize((512,512),Image.Resampling.LANCZOS)
            seed=runs[case].get('panel_overrides',{}).get(method,{}).get('seed',runs[case]['seed'])
            contact.paste(im,(col*512,row*552+40));draw.text((col*512+8,row*552+8),f'{case} | {method} | seed {seed}',fill='black')
    contact.save(COMPARE/'Figure2_contact_sheet.png')
    assert not warnings,warnings
    assert audit['references_start_page']<=9,'Main text exceeds eight pages; inspect layout before marking complete'
    (ROOT/'FIGURE2_EXPORTED').write_text(str(time.time())+'\n')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
