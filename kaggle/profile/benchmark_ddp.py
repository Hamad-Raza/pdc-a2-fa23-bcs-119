"""Measure separate GPU processes; images and temporary decoded files stay on Kaggle."""
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import torch
from torch import nn
from torchvision import models


def main():
    inputs=Path('/kaggle/input');output=Path('/kaggle/working')
    config_file=next(inputs.rglob('FA23-BCS-119.json'))
    bundle=config_file.parent
    config=json.loads(config_file.read_text())
    spec=importlib.util.spec_from_file_location('training_helpers',bundle/'training_helpers.py')
    helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
    root=next(p.parent.parent for p in inputs.rglob('classes.txt') if p.parent.name=='meta' and (p.parent.parent/'images').is_dir())
    subprocess.run([sys.executable,str(bundle/'split.py'),str(config_file),str(root),str(output)],check=True)
    ids=random.Random(config['seed']).sample((output/'train.txt').read_text().splitlines(),8192)
    classes=sorted((root/'meta/classes.txt').read_text().splitlines())
    indices={label:index for index,label in enumerate(classes)}
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices)!=2 or any('T4' not in name for name in devices):
        raise RuntimeError('DDP profiling requires two T4 GPUs')
    torch.manual_seed(config['seed'])
    model=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc=nn.Linear(model.fc.in_features,101)
    temporary=Path('/kaggle/temp');temporary.mkdir(exist_ok=True)
    results=[]
    with tempfile.TemporaryDirectory(prefix='pdc-ddp-profile-',dir=temporary) as directory:
        folder=Path(directory);cache=folder/'train.npy';starting=folder/'starting.pt'
        torch.save(model.state_dict(),starting)
        tick=time.perf_counter()
        helpers.write_uint8_cache(root,[(i,i.split('/')[0]) for i in ids],cache,True)
        cache_seconds=time.perf_counter()-tick
        for batch in (128,256):
            for count in (1,2):
                settings={'seed':config['seed'],'starting_state':str(starting),'train_cache':str(cache),
                          'train_labels':[indices[i.split('/')[0]] for i in ids],
                          'batch_size':batch,'workers':2,'learning_rate':.0003,
                          'mean':helpers.PREPROCESSING['mean'],'std':helpers.PREPROCESSING['std'],
                          'phase':'ddp-profile-'+str(batch),'epochs':1}
                result=helpers.launch_ddp(bundle/'ddp_worker.py',folder,settings,count)
                result.update({'optimized':True,'backend':'ddp','images':len(ids),
                               'seconds':result['epoch_seconds'][0],
                               'images_per_second':len(ids)/result['epoch_seconds'][0],
                               'projected_18_epoch_training_minutes_excluding_cache_and_evaluation':
                                   (result['warmup_seconds']+(70700*18-result['warmup_images'])/result['steady_images_per_second'])/60})
                results.append(result)
    report={'student_id':config['student_id'],'devices':devices,'backend':'ddp','sample_size':len(ids),
            'cache_seconds':cache_seconds,'measurements':results,
            'note':'Measured one epoch on 8192 personal training IDs. Projections exclude repeated warmup; no saved model is deployed.'}
    (output/'performance-profile.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
