"""Utils module"""
import os
import bz2
import gzip
import json
import random
import numpy as np
import torch


def load_dump(filename: str, mode: str='rt', encoding: str='utf-8'):
    """
    Open a file, decode and decompress, depending on extension `gz`, or 'bz2`.
    :param filename: the file to open.
    """
    ext = os.path.splitext(filename)[1]
    if ext == '.gz':
        return gzip.open(filename, mode, encoding=encoding)
    elif ext == '.bz2':
        return bz2.open(filename, mode=mode, encoding=encoding)
    else:
        return open(filename, mode, encoding=encoding)
    
def load_json(filename: str):
    """Loads json file into dict"""
    with open(filename) as f:
        return json.load(f)
    
def make_folder(path: str):
    """Creates folder"""
    if not os.path.exists(path):
        os.makedirs(path)

def seed_everything(seed=42):
    """"
    Seed everything.
    """   
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

