"""One GPU per process. Invoked by torchrun inside Kaggle only."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader,Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import models,transforms
import torch.distributed as dist


class CachedImages(Dataset):
    def __init__(self,path,labels,training):
        self.images=np.load(path,mmap_mode='r')
        self.labels=labels
        self.transform=transforms.Compose([transforms.RandomResizedCrop(224),transforms.RandomHorizontalFlip()]) if training else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self,index):
        image=torch.from_numpy(np.array(self.images[index],copy=True))
        if self.transform:
            image=self.transform(image)
        return image,self.labels[index]


def loader(path,labels,training,config,world,rank):
    data=CachedImages(path,labels,training)
    sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=training,seed=config['seed']) if world>1 else None
    if config['batch_size']%world:
        raise ValueError('The global batch must divide across the GPU processes')
    workers=max(1,config.get('workers',2)//world)
    result=DataLoader(data,batch_size=config['batch_size']//world,shuffle=training and sampler is None,
                      sampler=sampler,num_workers=workers,pin_memory=True,persistent_workers=True)
    return result,sampler


def reduce(value,world):
    if world>1:
        dist.all_reduce(value,op=dist.ReduceOp.SUM)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    world=int(os.environ['WORLD_SIZE']);rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK'])
    if world not in (1,2) or torch.cuda.device_count()!=2:
        raise RuntimeError('Expected Kaggle T4 x2; benchmark uses one or both GPUs')
    torch.cuda.set_device(local)
    if 'T4' not in torch.cuda.get_device_name(local):
        raise RuntimeError('A DDP rank was assigned a non-T4 GPU')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    random.seed(config['seed']+rank);torch.manual_seed(config['seed']+rank);torch.cuda.manual_seed(config['seed']+rank)
    if world>1:
        dist.init_process_group('nccl',timeout=timedelta(minutes=10),device_id=torch.device('cuda',local))
    try:
        print(f'DDP rank {rank}/{world}: GPU {local} {torch.cuda.get_device_name(local)}',flush=True)
        model=models.resnet50(weights=None);model.fc=nn.Linear(model.fc.in_features,101)
        model.load_state_dict(torch.load(config['starting_state'],map_location='cpu',weights_only=True))
        model.to(device='cuda',memory_format=torch.channels_last)
        wrapped=DistributedDataParallel(model,device_ids=[local],output_device=local) if world>1 else model
        train,sampler=loader(config['train_cache'],config['train_labels'],True,config,world,rank)
        optimizer=torch.optim.AdamW(wrapped.parameters(),lr=config['learning_rate'],weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'])
        scaler=torch.amp.GradScaler('cuda')
        loss_fn=nn.CrossEntropyLoss(label_smoothing=.1)
        mean=torch.tensor(config['mean'],device='cuda').view(1,3,1,1)
        std=torch.tensor(config['std'],device='cuda').view(1,3,1,1)
        times=[];warmup_seconds=0;warmup_images=0
        for epoch in range(config['epochs']):
            if sampler:
                sampler.set_epoch(epoch)
            wrapped.train()
            if world>1:dist.barrier()
            torch.cuda.synchronize();started=time.perf_counter()
            stats=torch.zeros(3,device='cuda',dtype=torch.float64)
            for step,(images,labels) in enumerate(train):
                images=images.to(device='cuda',non_blocking=True,memory_format=torch.channels_last)
                images=images.float().div_(255).sub_(mean).div_(std)
                labels=labels.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    logits=wrapped(images);loss=loss_fn(logits,labels)
                scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
                stats[0]+=loss.detach()*len(labels)
                stats[1]+=(logits.detach().argmax(1)==labels).sum()
                stats[2]+=len(labels)
                if epoch==0 and step==4:
                    torch.cuda.synchronize()
                    warmup_seconds=time.perf_counter()-started
                    warmup_images=(step+1)*config['batch_size']
            scheduler.step()
            torch.cuda.synchronize()
            if world>1:dist.barrier()
            elapsed=time.perf_counter()-started;times.append(elapsed)
            reduce(stats,world)
            if rank==0:
                print(f'{config["phase"]} epoch={epoch+1}/{config["epochs"]} gpus={world} '
                      f'seconds={elapsed:.2f} loss={stats[0].item()/stats[2].item():.4f} '
                      f'train_accuracy={stats[1].item()/stats[2].item():.4f}',flush=True)
        accuracy=None;test_count=0
        if config.get('test_cache'):
            test,_=loader(config['test_cache'],config['test_labels'],False,config,world,rank)
            wrapped.eval();score=torch.zeros(2,device='cuda',dtype=torch.float64)
            with torch.inference_mode():
                for images,labels in test:
                    images=images.to(device='cuda',non_blocking=True,memory_format=torch.channels_last)
                    images=images.float().div_(255).sub_(mean).div_(std)
                    labels=labels.cuda(non_blocking=True)
                    with torch.autocast('cuda',dtype=torch.float16):
                        predictions=wrapped(images).argmax(1)
                    score[0]+=(predictions==labels).sum();score[1]+=len(labels)
            reduce(score,world)
            test_count=int(score[1].item());accuracy=score[0].item()/test_count
            if test_count!=len(config['test_labels']):
                raise ValueError('Distributed evaluation did not cover the exact test split')
        if rank==0:
            if config.get('save_state'):
                torch.save({key:value.detach().cpu() for key,value in model.state_dict().items()},config['save_state'])
            count=len(config['train_labels'])
            steady_seconds=times[0]-warmup_seconds
            steady_images=count-warmup_images
            result={'gpus':world,'batch_size':config['batch_size'],'epoch_seconds':times,
                    'accuracy':accuracy,'test_images':test_count,'training_images':count,
                    'warmup_seconds':warmup_seconds,'warmup_images':warmup_images,
                    'steady_images_per_second':steady_images/steady_seconds if steady_seconds>0 else None}
            Path(config['result']).write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result,indent=2),flush=True)
    finally:
        if world>1:dist.destroy_process_group()


if __name__=='__main__':
    main()
