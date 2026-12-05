"""Stage-wise model placement only; preserve native math, weights, seeds and steps."""
from functools import wraps
import inspect
import ctypes
import gc
import json
from pathlib import Path
import time
import torch


def release_unused():
    gc.collect()
    torch.cuda.empty_cache()
    ctypes.CDLL('libc.so.6').malloc_trim(0)


def seed_id(pos):
    # The public serial 3x3 scheduler visits diagonals, x descending per diagonal.
    order=sorted(((x,y) for x in range(3) for y in range(3)),key=lambda p:(sum(p),p[1]))
    return order.index(tuple(pos))


def attempt_checkpoint(prefix,pos,attempt=None):
    path=Path(prefix)/f'{pos[0]},{pos[1]}'/'runtime_checkpoint.json'
    if attempt is None:
        return int(json.loads(path.read_text())['attempt']) if path.exists() else 0
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'attempt':attempt,'tile_seed_id':seed_id(pos),
        'phase':'inpainting','updated_unix':time.time()},indent=2)+'\n');temporary.replace(path)


def install():
    from trellis.pipelines import TrellisImageTo3DPipeline as Pipeline
    if getattr(Pipeline,'_figure2_staged',False):return
    Pipeline._figure2_staged=True

    def activate(self,names):
        names=set(names)
        for key,model in self.models.items():
            if key not in names:model.to('cpu')
        torch.cuda.empty_cache()
        for key in names:self.models[key].to('cuda')
        print('[Figure2 memory] active='+','.join(sorted(names)),flush=True)

    def staged_to(self,device):
        # Loading a pipeline no longer transfers all seven networks to CUDA.
        # Every compute entry below places its required networks before calling
        # the unmodified native implementation.
        for model in self.models.values():model.to('cpu')
        if torch.cuda.is_available():torch.cuda.empty_cache()
    Pipeline.to=staged_to

    def wrap(original,names):
        @wraps(original)
        def call(self,*args,**kwargs):
            activate(self,names)
            return original(self,*args,**kwargs)
        return call

    for method,names in (
        ('encode_image',['image_cond_model']),
        ('sample_sparse_structure',['sparse_structure_flow_model','sparse_structure_decoder']),
        ('sample_slat',['slat_flow_model']),
        ('sample_slat_multi_image',['slat_flow_model']),
    ):
        if hasattr(Pipeline,method):setattr(Pipeline,method,wrap(getattr(Pipeline,method),names))

    native_decode=Pipeline.decode_slat
    @wraps(native_decode)
    def decode(self,slat,formats=('mesh','gaussian','radiance_field')):
        result={}
        for format,key in [('mesh','slat_decoder_mesh'),('gaussian','slat_decoder_gs'),
                           ('radiance_field','slat_decoder_rf')]:
            if format in formats:
                activate(self,[key]);result.update(native_decode(self,slat,[format]))
        return result
    Pipeline.decode_slat=decode


def defer_pipeline_load(module):
    """Avoid concurrent FLUX + TRELLIS host weights in the 50-GiB cgroup."""
    source=inspect.getsource(module.worker)
    eager='    pipeline_thread.start()\n'
    wait='            if not has_loaded_pipeline.is_set():\n'
    assert source.count(eager)==1 and source.count(wait)==1
    source=source.replace(eager,'    # Figure2: load TRELLIS after FLUX finishes to bound host memory.\n')
    source=source.replace(wait,wait+'                if pipeline_thread.ident is None:\n                    pipeline_thread.start()\n')
    # A rejected slab is retried with the same public attempt limit and seed
    # progression, but its inactive networks must not coexist with FLUX weights.
    rejection='            attempts += 1\n'
    assert source.count(rejection)==1
    source=source.replace(rejection,rejection+'''
            pipeline.models.clear()
            pipeline = None
            has_loaded_pipeline = threading.Event()
            pipeline_queue = Queue()
            pipeline_thread = threading.Thread(target=load_pipeline_in_thread, args=(has_loaded_pipeline, pipeline_queue))
            _figure2_release_unused()
''')
    assert source.count('    attempts = 0\n')==1
    source=source.replace('    attempts = 0\n','    attempts = _figure2_attempt_checkpoint(prefix, pos)\n')
    seed='        seed = init_seed + task_id + attempts\n'
    assert source.count(seed)==1
    source=source.replace(seed,'        seed = init_seed + _figure2_seed_id(pos) + attempts\n        _figure2_attempt_checkpoint(prefix, pos, attempts)\n')
    module.__dict__.update(_figure2_release_unused=release_unused,
        _figure2_attempt_checkpoint=attempt_checkpoint,_figure2_seed_id=seed_id)
    exec(compile(source,'<Figure2 native worker: deferred model load>','exec'),module.__dict__)
    native_worker=module.worker
    @wraps(native_worker)
    def checkpointed_worker(*args,**kwargs):
        result=native_worker(*args,**kwargs)
        if not isinstance(result,dict):raise RuntimeError('Native SynCity worker returned no completed tile')
        prefix=args[0] if args else kwargs['prefix']
        path=Path(prefix)/f'{result["x"]},{result["y"]}'/'complete_tile.json'
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(path)
        release_unused()
        return result
    module.worker=checkpointed_worker
