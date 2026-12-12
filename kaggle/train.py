"""Kaggle training entrypoint. Food-101 images and decoded caches stay on Kaggle."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageOps
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PREPROCESSING = {
    "resize": 256, "crop": 224,
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
}


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_ids(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def read_batch(path, classes, test_ids, all_ids):
    """The supplied label is authoritative, even if it differs from the ID prefix."""
    rows, seen = [], set()
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_id", "label"]:
            raise ValueError("Batch CSV must have columns image_id,label")
        for row in reader:
            image_id, label = row["image_id"].strip(), row["label"].strip()
            if not re.fullmatch(r"[a-z_]+/[0-9]+", image_id) or image_id not in all_ids:
                raise ValueError(f"Unknown Food-101 image ID: {image_id}")
            if label not in classes:
                raise ValueError(f"Unknown Food-101 label: {label}")
            if image_id in test_ids:
                raise ValueError("Batch overlaps test.txt; refusing test-set training")
            if image_id in seen:
                raise ValueError(f"Duplicate batch image: {image_id}")
            seen.add(image_id)
            rows.append((image_id, label))
    if not rows:
        raise ValueError("Batch has no rows")
    return rows


def retraining_rows(train_ids, batch, seed, replay_size=30000):
    batch_ids = {image_id for image_id, _ in batch}
    candidates = [image_id for image_id in train_ids if image_id not in batch_ids]
    if len(candidates) < replay_size:
        raise ValueError("Not enough training images for the required replay sample")
    replay_ids = random.Random(seed).sample(candidates, replay_size)
    return batch + [(image_id, image_id.split("/")[0]) for image_id in replay_ids]


class FoodImages(Dataset):
    def __init__(self, root, rows, classes, training):
        self.root, self.rows = root, rows
        self.indices = {label: i for i, label in enumerate(classes)}
        spatial = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] if training else [
            transforms.Resize(256), transforms.CenterCrop(224),
        ]
        self.transform = transforms.Compose(spatial + [
            transforms.ToTensor(), transforms.Normalize(PREPROCESSING["mean"], PREPROCESSING["std"]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_id, label = self.rows[index]
        with Image.open(self.root / "images" / f"{image_id}.jpg") as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return tensor, self.indices[label]


class CachedFoodImages(Dataset):
    """Optional uint8 cache lives only in Kaggle RAM, never in output artifacts."""
    def __init__(self, root, rows, classes, training):
        self.rows = rows
        self.indices = {label: i for i, label in enumerate(classes)}
        side = 256 if training else 224
        required = len(rows) * 3 * side * side
        meminfo = Path('/proc/meminfo')
        if meminfo.exists():
            available = next(int(line.split()[1])*1024 for line in meminfo.read_text().splitlines()
                             if line.startswith('MemAvailable:'))
            cgroup = Path('/sys/fs/cgroup')
            try:
                limit=(cgroup/'memory.max').read_text().strip()
                if limit != 'max':
                    available=min(available,int(limit)-int((cgroup/'memory.current').read_text()))
            except (FileNotFoundError, ValueError):
                pass
            if required + 4*1024**3 > available:
                raise MemoryError('Insufficient Kaggle RAM for the optional decoded image cache')
        self.cache = torch.empty((len(rows),3,side,side),dtype=torch.uint8)
        destination = self.cache.numpy()
        spatial=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(side)])
        def decode(row):
            with Image.open(root/'images'/f'{row[0]}.jpg') as image:
                return np.array(spatial(ImageOps.exif_transpose(image).convert('RGB')),copy=True).transpose(2,0,1)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0,len(rows),128):
                for offset,array in enumerate(pool.map(decode,rows[start:start+128])):
                    destination[start+offset]=array
        self.transform = transforms.Compose([transforms.RandomResizedCrop(224),transforms.RandomHorizontalFlip()]) if training else None
        print(f'Cached {len(rows)} images: {required/1024**3:.2f} GiB uint8 in Kaggle RAM',flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        image = self.cache[index]
        if self.transform:
            image=self.transform(image)
        return image,self.indices[self.rows[index][1]]


def loader(root, rows, classes, settings, training):
    workers = settings["workers"]
    dataset = CachedFoodImages if settings.get('cache_images',False) else FoodImages
    return DataLoader(
        dataset(root, rows, classes, training), batch_size=settings["batch_size"],
        shuffle=training, num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0,
    )


def write_uint8_cache(root,rows,path,training):
    """Write only inside Kaggle temporary storage; workers share the mapped file."""
    side=256 if training else 224
    required=len(rows)*3*side*side
    path=Path(path)
    if shutil.disk_usage(path.parent).free<required+2*1024**3:
        raise RuntimeError('Insufficient Kaggle temporary disk space for the decoded cache')
    destination=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(rows),3,side,side))
    spatial=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(side)])
    def decode(row):
        with Image.open(root/'images'/f'{row[0]}.jpg') as image:
            return np.array(spatial(ImageOps.exif_transpose(image).convert('RGB')),copy=True).transpose(2,0,1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(rows),128):
            for offset,array in enumerate(pool.map(decode,rows[start:start+128])):
                destination[start+offset]=array
    destination.flush()
    del destination
    print(f'Kaggle-only mapped cache: {len(rows)} images, {required/1024**3:.2f} GiB',flush=True)


def launch_ddp(worker,folder,configuration,gpus):
    config_path=folder/(configuration['phase']+'-'+str(gpus)+'-config.json')
    result_path=folder/(configuration['phase']+'-'+str(gpus)+'-result.json')
    configuration=dict(configuration,result=str(result_path))
    config_path.write_text(json.dumps(configuration,indent=2)+'\n')
    environment=os.environ.copy()
    environment.update({'OMP_NUM_THREADS':'1','NCCL_DEBUG':'WARN','PYTHONDONTWRITEBYTECODE':'1'})
    subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
                    '--nproc_per_node='+str(gpus),str(worker),'--config',str(config_path)],
                   env=environment,check=True)
    result=json.loads(result_path.read_text())
    if result['gpus']!=gpus:
        raise ValueError('Distributed worker result has the wrong GPU process count')
    return result


def distributed_training(model,root,rows,test_ids,classes,settings,config,epochs,lr,bundle,previous):
    worker=bundle/'ddp_worker.py'
    if not worker.is_file():
        raise ValueError('The private batch dataset must include the actual ddp_worker.py source')
    temporary=Path('/kaggle/temp');temporary.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='pdc-ddp-',dir=temporary) as directory:
        folder=Path(directory)
        cache_started=time.perf_counter()
        train_cache=folder/'train.npy';test_cache=folder/'test.npy'
        write_uint8_cache(root,rows,train_cache,True)
        write_uint8_cache(root,[(i,i.split('/')[0]) for i in test_ids],test_cache,False)
        cache_seconds=time.perf_counter()-cache_started
        initial=folder/'starting.pt'
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},initial)
        indices={label:index for index,label in enumerate(classes)}
        common={'seed':config['seed'],'starting_state':str(initial),'train_cache':str(train_cache),
                'train_labels':[indices[label] for _,label in rows],
                'batch_size':settings['batch_size'],'workers':2,'learning_rate':lr,
                'mean':PREPROCESSING['mean'],'std':PREPROCESSING['std']}
        speedup=previous.get('speedup') if previous else None
        if not previous:
            measurements={}
            for count in (1,2):
                report=launch_ddp(worker,folder,dict(common,phase='benchmark',epochs=1),count)
                measurements[count]=report['epoch_seconds'][0]
            speedup={'one_gpu_epoch_seconds':measurements[1],'two_gpu_epoch_seconds':measurements[2],
                     'ratio':measurements[1]/measurements[2]}
            print('Measured DDP epoch speedup:',json.dumps(speedup),flush=True)
        trained=folder/'trained-state.pt'
        full=dict(common,phase='retrain' if previous else 'initial',epochs=epochs,
                  test_cache=str(test_cache),test_labels=[indices[i.split('/')[0]] for i in test_ids],
                  save_state=str(trained))
        started=time.perf_counter()
        report=launch_ddp(worker,folder,full,2)
        elapsed=(cache_seconds+time.perf_counter()-started)/60
        if report['training_images']!=len(rows) or report['test_images']!=20200:
            raise ValueError('Distributed training/evaluation used the wrong personal split')
        state=torch.load(trained,map_location='cpu',weights_only=True)
        model.load_state_dict(state)
        return report['accuracy'],report['epoch_seconds'],speedup,elapsed,cache_seconds


def train_epochs(model, data, epochs, gpu_count, learning_rate, title, optimized=False):
    wrapped = nn.DataParallel(model, device_ids=list(range(gpu_count))) if gpu_count > 1 else model
    wrapped.train()
    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    elapsed_epochs = []
    mean = torch.tensor(PREPROCESSING['mean'],device='cuda').view(1,3,1,1) if optimized else None
    std = torch.tensor(PREPROCESSING['std'],device='cuda').view(1,3,1,1) if optimized else None
    for epoch in range(epochs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        loss_total, correct, count = 0.0, 0, 0
        for images, labels in data:
            images = images.to(device='cuda',non_blocking=True,
                               memory_format=torch.channels_last if optimized else torch.contiguous_format)
            if optimized:
                images=images.float().div_(255).sub_(mean).div_(std)
            labels = labels.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = wrapped(images)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.detach().item() * labels.size(0)
            correct += (logits.detach().argmax(1) == labels).sum().item()
            count += labels.size(0)
        scheduler.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        elapsed_epochs.append(elapsed)
        print(f"{title} epoch={epoch + 1}/{epochs} gpus={gpu_count} "
              f"seconds={elapsed:.2f} loss={loss_total/count:.4f} "
              f"train_accuracy={correct/count:.4f}", flush=True)
    model.zero_grad(set_to_none=True)
    return elapsed_epochs


@torch.inference_mode()
def evaluate(model, data, optimized=False):
    wrapped = nn.DataParallel(model, device_ids=[0, 1])
    wrapped.eval()
    correct, count = 0, 0
    mean = torch.tensor(PREPROCESSING['mean'],device='cuda').view(1,3,1,1) if optimized else None
    std = torch.tensor(PREPROCESSING['std'],device='cuda').view(1,3,1,1) if optimized else None
    for images, labels in data:
        images=images.to(device='cuda',non_blocking=True,
                         memory_format=torch.channels_last if optimized else torch.contiguous_format)
        if optimized:
            images=images.float().div_(255).sub_(mean).div_(std)
        with torch.autocast('cuda',dtype=torch.float16,enabled=optimized):
            predictions = wrapped(images).argmax(1).cpu()
        correct += (predictions == labels).sum().item()
        count += labels.size(0)
    return correct / count


def main():
    input_root, output = Path("/kaggle/input"), Path("/kaggle/working")
    bundles = list(input_root.rglob("run.json"))
    if len(bundles) != 1:
        raise ValueError("Expected exactly one batch dataset containing run.json")
    bundle = bundles[0].parent
    run = json.loads(bundles[0].read_text())
    config_path = bundle / "FA23-BCS-119.json"
    config = json.loads(config_path.read_text())
    settings = run["training"]
    roots = [p.parent.parent for p in input_root.rglob("classes.txt")
             if p.parent.name == "meta" and (p.parent.parent / "images").is_dir()]
    if len(roots) != 1:
        raise ValueError("Cannot identify the Food-101 folder containing meta/ and images/")
    root = roots[0]
    # Execute the unmodified instructor script against Kaggle's mounted dataset.
    subprocess.run([sys.executable, str(bundle / "split.py"), str(config_path), str(root), str(output)], check=True)
    train_ids, test_ids = read_ids(output / "train.txt"), read_ids(output / "test.txt")
    if len(train_ids) != 70700 or len(test_ids) != 20200 or set(train_ids) & set(test_ids):
        raise ValueError("Unexpected personal split sizes or overlap")
    classes = sorted(read_ids(root / "meta" / "classes.txt"))
    if len(classes) != 101:
        raise ValueError("Expected 101 Food-101 classes")
    gpu_count = torch.cuda.device_count()
    print(f"GPU count: {gpu_count}", flush=True)
    for index in range(gpu_count):
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}", flush=True)
    if gpu_count != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("Select GPU T4 x2; this run must use exactly two T4 GPUs")
    seed_everything(config["seed"])
    torch.backends.cudnn.benchmark = True
    checkpoints = list(input_root.rglob("model.pt"))
    if len(checkpoints) > 1:
        raise ValueError("Multiple checkpoint models found")
    previous = None
    if checkpoints:
        checkpoint_path = checkpoints[0]
        previous = json.loads((checkpoint_path.parent / "metrics.json").read_text())
        if digest(checkpoint_path) != previous["model_sha256"]:
            raise ValueError("Checkpoint dataset contains a mismatched model and metrics")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["student_id"] != config["student_id"] or checkpoint["classes"] != classes:
            raise ValueError("Checkpoint belongs to a different student or class order")
        if checkpoint["split_sha256"] != digest(output / "train.txt"):
            raise ValueError("Checkpoint uses a different personal split")
        if checkpoint["preprocessing"] != PREPROCESSING:
            raise ValueError("Checkpoint uses different preprocessing")
        model = models.resnet50(weights=None)
    else:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 101)
    if previous:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        del checkpoint
        if run["batch_file"] is None:
            raise ValueError("Checkpoint exists: supply a new batch instead of an initial run")
        all_ids = set(read_ids(root / "meta" / "train.txt") + read_ids(root / "meta" / "test.txt"))
        batch = read_batch(bundle / run["batch_file"], set(classes), set(test_ids), all_ids)
        rows = retraining_rows(train_ids, batch, config["seed"] + run["replay_seed"], settings["replay_size"])
        epochs, lr = settings["retrain_epochs"], settings["learning_rate"] / 10
    else:
        if run["batch_file"] is not None:
            raise ValueError("Initial training must finish before processing grading batches")
        rows = [(image_id, image_id.split("/")[0]) for image_id in train_ids]
        epochs, lr = settings["initial_epochs"], settings["learning_rate"]
    if (previous and epochs != 5) or (not previous and not 15 <= epochs <= 20):
        raise ValueError("Assignment requires 15-20 initial epochs and 5 retraining epochs")
    if settings["replay_size"] != 30000:
        raise ValueError("Assignment requires 30,000 replay images")
    optimized = bool(settings.get('cache_images',False))
    distributed=bool(settings.get('distributed',False))
    if distributed:
        accuracy,epoch_times,speedup,elapsed_minutes,cache_seconds=distributed_training(
            model,root,rows,test_ids,classes,settings,config,epochs,lr,bundle,previous)
    else:
        if optimized:
            torch.set_num_threads(2)
        cache_started=time.perf_counter()
        training_data = loader(root, rows, classes, settings, True)
        test_data = loader(root, [(i, i.split("/")[0]) for i in test_ids], classes, settings, False)
        cache_seconds=time.perf_counter()-cache_started if optimized else 0
        model.to(device='cuda',memory_format=torch.channels_last if optimized else torch.contiguous_format)
        speedup = previous.get("speedup") if previous else None
        if not previous:
            # Both measurements start from identical pretrained weights and use the full split.
            initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            seconds = {}
            for count in (1, 2):
                model.load_state_dict(initial_state)
                seed_everything(config["seed"])
                seconds[count] = train_epochs(model, training_data, 1, count, lr, "benchmark",optimized=optimized)[0]
            model.load_state_dict(initial_state)
            del initial_state
            seed_everything(config["seed"])
            speedup = {"one_gpu_epoch_seconds": seconds[1], "two_gpu_epoch_seconds": seconds[2],
                       "ratio": seconds[1] / seconds[2]}
            print("GPU epoch speedup:", json.dumps(speedup), flush=True)
        started = time.perf_counter()
        epoch_times = train_epochs(model, training_data, epochs, 2, lr, "retrain" if previous else "initial",optimized=optimized)
        accuracy = evaluate(model, test_data,optimized=optimized)
        # Include the cache preparation cost, excluding only the separate speedup benchmarks.
        elapsed_minutes = (cache_seconds + time.perf_counter() - started) / 60
    batch_name = Path(run["batch_file"]).stem if run["batch_file"] else "none"
    saved = {
        "architecture": "resnet50", "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "classes": classes, "preprocessing": PREPROCESSING, "student_id": config["student_id"],
        "model_version": run["model_version"], "trained_on_batch": batch_name,
        "split_sha256": digest(output / "train.txt"),
    }
    torch.save(saved, output / "model.pt")
    metrics = {
        "accuracy": accuracy, "model_version": run["model_version"], "trained_on_batch": batch_name,
        "gpus": previous["gpus"] if previous else 2,
        "train_minutes": previous["train_minutes"] if previous else elapsed_minutes,
        "student_id": config["student_id"], "run_minutes": elapsed_minutes,
        "run_id": run["run_id"], "epochs": epochs, "training_images": len(rows),
        "test_images": len(test_ids), "speedup": speedup, "epoch_seconds": epoch_times,
        "model_sha256": digest(output / "model.pt"),
        "cache_images": optimized, "cache_seconds":cache_seconds,
        "parallel_backend":'ddp' if distributed else 'data_parallel',
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
