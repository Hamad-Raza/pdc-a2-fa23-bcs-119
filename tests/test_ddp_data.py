"""Verify the distributed data path without GPU work or real dataset images."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

ROOT=Path(__file__).resolve().parents[1]


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


training=load('ddp_training_helpers',ROOT/'kaggle/train.py')
worker=load('assignment_ddp_worker',ROOT/'kaggle/ddp_worker.py')


class DistributedDataTests(unittest.TestCase):
    def test_mapped_evaluation_pixels_match_serving_and_keep_provided_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'images/pizza').mkdir(parents=True)
            pixels=np.arange(289*325*3,dtype=np.uint8).reshape(289,325,3)
            Image.fromarray(pixels).save(root/'images/pizza/1.jpg')
            cache=root/'test.npy';rows=[('pizza/1','apple_pie')]
            training.write_uint8_cache(root,rows,cache,False)
            data=worker.CachedImages(cache,[0],False)
            raw,label=data[0]
            actual=transforms.Normalize(training.PREPROCESSING['mean'],training.PREPROCESSING['std'])(raw.float()/255)
            expected,_=training.FoodImages(root,rows,['apple_pie','pizza'],False)[0]
            torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)
            self.assertEqual(label,0)
            del data

    def test_two_evaluation_partitions_cover_each_even_split_id_once(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory)/'test.npy'
            np.save(cache,np.zeros((6,3,224,224),dtype=np.uint8))
            labels=list(range(6));parts=[]
            for rank in (0,1):
                data,sampler=worker.loader(cache,labels,False,{'batch_size':4,'workers':2,'seed':119},2,rank)
                parts.append(set(sampler));del data,sampler
            self.assertFalse(parts[0]&parts[1])
            self.assertEqual(parts[0]|parts[1],set(range(6)))


if __name__=='__main__':
    unittest.main()
