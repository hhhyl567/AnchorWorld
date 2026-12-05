#!/usr/bin/env python3
"""Public SynCity entry points with explicit Blender failure propagation/logs."""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO=Path('/root/gpufree-data/Code_base/syncity')
sys.path.insert(0,str(REPO))
original_check_call=subprocess.check_call


def checked(command,*args,**kwargs):
    if isinstance(command,list) and Path(command[0]).name=='blender':
        command=[str((REPO/command[0]).resolve()),'--python-exit-code','1',*command[1:]]
        if '-P' in command:
            i=command.index('-P')+1
            command[i]=str((REPO/command[i]).resolve())
        kwargs['cwd']=str(REPO)
        kwargs['env']=dict(kwargs.get('env',os.environ),PWD=str(REPO))
        log=Path(os.environ['FIGURE2_BLENDER_LOG'])
        with log.open('a') as handle:
            handle.write('\nCOMMAND '+json.dumps(command)+'\n');handle.flush()
            kwargs.update(stdout=handle,stderr=subprocess.STDOUT)
            return original_check_call(command,*args,**kwargs)
    return original_check_call(command,*args,**kwargs)


subprocess.check_call=checked

from syncity_memory import install
install()

if __name__=='__main__':
    import fire
    stage=sys.argv.pop(1)
    if stage=='tiles':
        import run_pipeline
        from syncity_memory import defer_pipeline_load
        defer_pipeline_load(run_pipeline)
        fire.Fire(run_pipeline.main)
    else:
        import blend_gaussians
        fire.Fire(blend_gaussians.merge_gaussians)
