#!/usr/bin/env python3
"""One requested seed change, using native AnchorWorld math with staged placement."""
from functools import wraps
from pathlib import Path
import sys
import torch

sys.path.insert(0,'/root/gpufree-data/StyleMorphWorld')
from core import _env
from trellis.pipelines.trellis_text_to_3d import TrellisTextTo3DPipeline as Pipeline
from core.anchorworld import world_multidiffusion as world
from core.anchorworld import decode_logit_blend as decode


def activate(pipeline,names):
    names=set(names)
    for name,model in pipeline.models.items():
        if name not in names:model.cpu()
    pipeline.text_cond_model['model'].cpu()
    torch.cuda.empty_cache()
    for name in names:pipeline.models[name].cuda()
    print('[Figure2 candidate] active='+','.join(sorted(names)),flush=True)


def staged_to(self,device):
    for model in self.models.values():model.cpu()


Pipeline.to=staged_to
Pipeline.device=property(lambda self:torch.device('cuda'))
native_encode=Pipeline.encode_text
def encode(self,*args,**kwargs):
    self.text_cond_model['model'].cuda()
    return native_encode(self,*args,**kwargs)
Pipeline.encode_text=encode


def wrap(original,names):
    @wraps(original)
    def call(pipeline,*args,**kwargs):
        activate(pipeline,names)
        return original(pipeline,*args,**kwargs)
    return call


world.sample_ss_world_multidiffusion=wrap(world.sample_ss_world_multidiffusion,
    ['sparse_structure_flow_model','sparse_structure_decoder'])
world.sample_slat_world_multidiffusion=wrap(world.sample_slat_world_multidiffusion,['slat_flow_model'])
decode.decode_slat_windows_logit_blend=wrap(decode.decode_slat_windows_logit_blend,['slat_decoder_gs'])

if __name__=='__main__':
    from pipeline.build_anchorworld import main
    main(config=sys.argv[1],out=sys.argv[2],seed=3404)
