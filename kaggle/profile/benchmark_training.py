"""Measured performance experiment; never publishes or deploys a model."""
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class OriginalImages(Dataset):
    def __init__(self, root, ids):
        self.root, self.ids = root, ids
        classes=sorted((root/'meta/classes.txt').read_text().splitlines())
        self.labels=[classes.index(image_id.split('/')[0]) for image_id in ids]
        self.transform = transforms.Compose([transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.root/'images'/(self.ids[index]+'.jpg')) as image:
            return self.transform(ImageOps.exif_transpose(image).convert('RGB')), self.labels[index]


class CachedImages(Dataset):
    def __init__(self, cache, labels):
        self.cache, self.labels = cache, labels
        self.transform = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()])

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, index):
        return self.transform(self.cache[index]), self.labels[index]


def trial(model, state, dataset, gpu_count, batch_size, optimized):
    random.seed(119);torch.manual_seed(119);torch.cuda.manual_seed_all(119)
    model.load_state_dict(state)
    fmt = torch.channels_last if optimized else torch.contiguous_format
    model.to(device='cuda', memory_format=fmt)
    network = nn.DataParallel(model, device_ids=list(range(gpu_count))) if gpu_count == 2 else model
    network.train()
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0003)
    scaler = torch.amp.GradScaler('cuda')
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.1)
    data = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2 if optimized else 4,
                      pin_memory=True, persistent_workers=False)
    mean = torch.tensor(MEAN,device='cuda').view(1,3,1,1)
    std = torch.tensor(STD,device='cuda').view(1,3,1,1)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize();started=time.perf_counter()
    count = 0
    for images, labels in data:
        images = images.to(device='cuda', non_blocking=True, memory_format=fmt)
        if optimized:
            images = images.float().div_(255).sub_(mean).div_(std)
        labels = labels.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            loss = loss_fn(network(images),labels)
        scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
        count += len(labels)
    torch.cuda.synchronize();elapsed=time.perf_counter()-started
    result={'optimized':optimized,'gpus':gpu_count,'batch_size':batch_size,'images':count,
            'seconds':elapsed,'images_per_second':count/elapsed,
            'projected_18_epoch_training_minutes_excluding_cache_and_evaluation':elapsed/count*70700*18/60,
            'peak_gpu0_allocated_bytes':torch.cuda.max_memory_allocated()}
    print(json.dumps(result),flush=True)
    model.zero_grad(set_to_none=True)
    del network,optimizer,scaler,data
    gc.collect();torch.cuda.empty_cache()
    return result


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=True
    inputs=Path('/kaggle/input');output=Path('/kaggle/working')
    config_file=next(inputs.rglob('FA23-BCS-119.json'))
    config=json.loads(config_file.read_text())
    root=next(p.parent.parent for p in inputs.rglob('classes.txt') if p.parent.name=='meta' and (p.parent.parent/'images').is_dir())
    subprocess.run([sys.executable,str(config_file.parent/'split.py'),str(config_file),str(root),str(output)],check=True)
    ids=random.Random(config['seed']).sample((output/'train.txt').read_text().splitlines(),8192)
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices)!=2 or any('T4' not in name for name in devices):
        raise RuntimeError('Performance measurements require two actual T4 GPUs')
    print('Devices:',devices,flush=True)
    model=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc=nn.Linear(model.fc.in_features,101)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    original=OriginalImages(root,ids)
    results=[trial(model,state,original,2,128,False)]
    cache=torch.empty((len(ids),3,256,256),dtype=torch.uint8)
    spatial=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(256)])
    started=time.perf_counter()
    for index,image_id in enumerate(ids):
        with Image.open(root/'images'/(image_id+'.jpg')) as image:
            array=np.array(spatial(ImageOps.exif_transpose(image).convert('RGB')),copy=True)
            cache[index].copy_(torch.from_numpy(array).permute(2,0,1))
    cache_seconds=time.perf_counter()-started
    print('Decoded uint8 cache seconds:',cache_seconds,flush=True)
    for count,batch in [(1,32),(2,32),(1,64),(2,64),(1,128),(2,128),(1,256),(2,256),(2,512)]:
        try:
            results.append(trial(model,state,CachedImages(cache,original.labels),count,batch,True))
        except torch.cuda.OutOfMemoryError:
            results.append({'optimized':True,'gpus':count,'batch_size':batch,'error':'CUDA out of memory'})
            gc.collect();torch.cuda.empty_cache()
    report={'student_id':config['student_id'],'devices':devices,'sample_size':len(ids),
            'cache_seconds':cache_seconds,'cache_bytes':cache.numel(),'measurements':results,
            'torch_version':str(torch.__version__),'cuda_version':torch.version.cuda,
            'cpu_count':os.cpu_count(),'cpu_affinity_count':len(os.sched_getaffinity(0)),
            'note':'Projections are not full training measurements; no saved model was produced or deployed.'}
    (output/'performance-profile.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
