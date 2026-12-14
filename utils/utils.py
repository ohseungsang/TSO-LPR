import torch
import torch.nn as nn
from torch.utils.data import Dataset

from tqdm import tqdm
import numpy as np 
import os
import random
from PIL import Image
import json
from pathlib import Path


class strLabelConverter(object):
    """Convert between str and label.
    NOTE:
        Insert `blank` to the alphabet for CTC. # erased by CSH
    Args:
        alphabet (str): set of the possible characters.
        ignore_case (bool, default=True): whether or not to ignore all of the case.
    """
    def __init__(self, alphabet):
        self.alphabet = alphabet
        self.dict = {}
        for i, char in enumerate(self.alphabet):
            # NOTE: 0 is reserved for 'blank' required by wrap_ctc # erased by CSH
            self.dict[char] = i

    def encode(self, text):
        """Support batch or single str.
        Args:
            text (str or list of str): texts to convert.
        Returns:
            torch.IntTensor [length_0 + length_1 + ... length_{n - 1}]: encoded texts.
            torch.IntTensor [n]: length of each text.
        """
        length = []
        result = []
        decode_flag = True if type(text[0])==bytes else False

        for item in text:
            if decode_flag:
                item = item.decode('utf-8','strict')
            length.append(len(item))
            if len(item)<1:
                continue
            for char in item:
                index = self.dict[char]
                result.append(index)
        text = result
        return (torch.IntTensor(text), torch.IntTensor(length))
    
    def encode_list(self, text, K=8):
        """Support batch or single str.
        Args:
            text (str or list of str): texts to convert.
            K : the max length of texts
        Returns:
            torch.IntTensor [length_0 + length_1 + ... length_{n - 1}]: encoded texts.
            torch.IntTensor [n]: length of each text.
        """
        length = []
        all_result = []
        decode_flag = True if type(text[0])==bytes else False

        for item in text:
            result = []
            if decode_flag:
                item = item.decode('utf-8','strict')
            length.append(len(item))
            for i in range(K):
                if i<len(item): 
                    char = item[i]
                    index = self.dict[char]
                    result.append(index)
                else:
                    result.append(0)
            all_result.append(result)
        return (torch.LongTensor(all_result))

    def encode_one(self, text, K=8):
        result = []
        if isinstance(text, bytes):
            text = text.decode("utf-8", "strict")
        for i in range(K):
            if i < len(text):
                result.append(self.dict[text[i]])
            else:
                result.append(0)
        return torch.LongTensor(result)
    
    def decode(self, t, length, raw=False):
        """Decode encoded texts back into strs.
        Args:
            torch.IntTensor [length_0 + length_1 + ... length_{n - 1}]: encoded texts.
            torch.IntTensor [n]: length of each text.
        Raises:
            AssertionError: when the texts and its length does not match.
        Returns:
            text (str or list of str): texts to convert.
        """
        if length.numel() == 1:
            length = length[0]
            assert t.numel() == length, "text with length: {} does not match declared length: {}".format(t.numel(), length)
            if raw:
                return ''.join([self.alphabet[i - 1] for i in t])
            else:
                char_list = []
                for i in range(length):
                    if t[i] != 0 and (not (i > 0 and t[i - 1] == t[i])):
                        char_list.append(self.alphabet[t[i]])
                return ''.join(char_list)
        else:
            # batch mode
            assert t.numel() == length.sum(), "texts with length: {} does not match declared length: {}".format(t.numel(), length.sum())
            texts = []
            index = 0
            for i in range(length.numel()):
                l = length[i]
                texts.append(
                    self.decode(
                        t[index:index + l], torch.IntTensor([l]), raw=raw))
                index += l
            return texts
    
    def decode_list(self, t):
        texts = []
        for i in range(t.shape[0]):
            t_item = t[i,:]
            char_list = []
            for i in range(t_item.shape[0]):
                char_list.append(self.alphabet[t_item[i]])
            texts.append(''.join(char_list))
        return texts

def resize(img, tgt_w=96, tgt_h=32):
    img = img.convert("RGB")
    tgt_r = 3
    w, h = img.size
    r = w/h
    fill = (0,0,0)

    if r > tgt_r:
        # too wide -> pad height
        new_h = int(round(w / tgt_r))
        pad_total = max(0, new_h - h)
        pad_top = pad_total // 2
        canvas = Image.new(img.mode, (w, new_h), color=fill)
        canvas.paste(img, (0, pad_top))
        img = canvas
    else:
        # too tall -> pad width
        new_w = int(round(h * tgt_r))
        pad_total = max(0, new_w - w)
        pad_left = pad_total // 2
        canvas = Image.new(img.mode, (new_w, h), color=fill)
        canvas.paste(img, (pad_left, 0))
        img = canvas

    img = img.resize((tgt_w, tgt_h), resample=Image.BICUBIC)
    img = torch.from_numpy(np.array(img)).float() / 255.0
    img = img.permute(2, 0, 1).contiguous() # (3, h, w)
    
    return img





#######################
### (Main) LRLPR-26 ###
#######################

class Train_LRLPR_26(Dataset):
    def __init__(self, path, args):
        self.data_path = args.data_path
        self.converter = strLabelConverter(args.alphabet)
        self.track_IDs = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                self.track_IDs.append(line.strip())

        self.index = []
        for i in range(len(self.track_IDs)):
            for j in range(1,6):
                self.index.append((i, j))

        self.labels = {}
        for k in range(len(self.track_IDs)):
            annotation = f'{self.data_path}/{self.track_IDs[k]}/annotations.json'
            with open(annotation, 'r') as f:
                data = json.load(f)
            label = data["plate_text"]
            self.labels[self.track_IDs[k]]=self.converter.encode_one(label, K=args.K)

        # Character-Constrained Masking Augmentation
        self.cma = args.cma
        self.horizontal_mask_length = int(16*args.ph)
        self.vertical_mask_num = int(32*args.pw)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        i,j = self.index[idx]

        # load low-resolution image
        try:            
            lr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/lr-00{j}.png')
        except:
            lr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/lr-00{j}.jpg')
        lr_img = resize(lr_img, tgt_w=48, tgt_h=16)
        # load high-resolution image
        try:
            _hr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/hr-00{j}.png')
        except:
            _hr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/hr-00{j}.jpg')
        hr_img      = resize(_hr_img, tgt_w=96, tgt_h=32)
        degrade_hr_img = resize(_hr_img, tgt_w=48, tgt_h=16)
        down_hr_img = degrade_hr_img.clone()

        # Character-Constrained Masking Augmentation
        # data.shape = (3,H=16,W=48) 
        if self.cma != 'False' and np.random.rand() < 0.7:
            # Horizontal Masking for lr image
            idx = np.random.randint(0,16-self.horizontal_mask_length+1)
            lr_img[:,idx:idx+self.horizontal_mask_length,:] = 0
            # Vertical Masking for lr image
            line_idx = np.random.randint(8,40,self.vertical_mask_num)
            for line in line_idx:
                lr_img[:,:,line] = 0

            # Horizontal Masking for down-sampled hr image
            idx = np.random.randint(0,16-self.horizontal_mask_length+1)
            degrade_hr_img[:,idx:idx+self.horizontal_mask_length,:] = 0
            # Vertical Masking for down-sampled hr image
            line_idx = np.random.randint(8,40,self.vertical_mask_num)
            for line in line_idx:
                degrade_hr_img[:,:,line] = 0
         
        ### load text label of LP
        labels = self.labels[self.track_IDs[i]]

        return lr_img, degrade_hr_img, down_hr_img, hr_img, labels

class Test_LRLPR_26(Dataset):
    def __init__(self, path, args):
        self.data_path = args.data_path
        self.converter = strLabelConverter(args.alphabet)
        self.track_IDs = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                self.track_IDs.append(line.strip())

        self.labels = {}
        for k in range(len(self.track_IDs)):
            annotation = f'{self.data_path}/{self.track_IDs[k]}/annotations.json'
            with open(annotation, 'r') as f:
                data = json.load(f)
            label = data["plate_text"]
            self.labels[self.track_IDs[k]]=self.converter.encode_one(label, K=args.K)

    def __len__(self):
        return len(self.track_IDs)

    def __getitem__(self, idx):
        img_list = []
        for i in range(1,6):
            try:
                _img = Image.open(f'{self.data_path}/{self.track_IDs[idx]}/lr-00{i}.png')
            except:
                _img = Image.open(f'{self.data_path}/{self.track_IDs[idx]}/lr-00{i}.jpg')
            img_list.append(_img)

        img1 = resize(img_list[0], tgt_w=48, tgt_h=16)
        img2 = resize(img_list[1], tgt_w=48, tgt_h=16)
        img3 = resize(img_list[2], tgt_w=48, tgt_h=16)
        img4 = resize(img_list[3], tgt_w=48, tgt_h=16)
        img5 = resize(img_list[4], tgt_w=48, tgt_h=16)
        img = torch.stack([img1,img2,img3,img4,img5], dim=0)

        # load text label of LP
        labels = self.labels[self.track_IDs[idx]]

        return img, labels

#############################
### (Main) UFPR-SR-Plates ###
#############################

class Train_UFPR_SR_Plates(Dataset):
    def __init__(self, path, args):
        self.data_path = args.data_path
        self.converter = strLabelConverter(args.alphabet)
        self.track_IDs = []
        self.labels = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                path, label, split_type = line.split(";")
                if split_type == "training":
                    path = path.lstrip("./")
                    self.track_IDs.append(path)
                    self.labels[path]=self.converter.encode_one(label, K=args.K)

        self.index = []
        for i in range(len(self.track_IDs)):
            for j in range(1,6):
                self.index.append((i, j))

        # Character-Constrained Masking Augmentation
        self.cma = args.cma
        self.horizontal_mask_length = int(16*args.ph)
        self.vertical_mask_num = int(32*args.pw)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        i,j = self.index[idx]

        # load low-resolution image
        try:            
            lr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/lr-00{j}.png')
        except:
            lr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/lr-00{j}.jpg')
        lr_img = resize(lr_img, tgt_w=48, tgt_h=16)
        # load high-resolution image
        try:
            _hr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/hr-00{j}.png')
        except:
            _hr_img = Image.open(f'{self.data_path}/{self.track_IDs[i]}/hr-00{j}.jpg')
        hr_img      = resize(_hr_img, tgt_w=96, tgt_h=32)
        degrade_hr_img = resize(_hr_img, tgt_w=48, tgt_h=16)
        down_hr_img = degrade_hr_img.clone()
        
        # Character-Constrained Masking Augmentation
        # data.shape = (3,H=16,W=48) 
        if self.cma != 'False' and np.random.rand() < 0.7:
            # Horizontal Masking for lr image
            idx = np.random.randint(0,16-self.horizontal_mask_length+1)
            lr_img[:,idx:idx+self.horizontal_mask_length,:] = 0
            # Vertical Masking for lr image
            line_idx = np.random.randint(8,40,self.vertical_mask_num)
            for line in line_idx:
                lr_img[:,:,line] = 0

            # Horizontal Masking for down-sampled hr image
            idx = np.random.randint(0,16-self.horizontal_mask_length+1)
            degrade_hr_img[:,idx:idx+self.horizontal_mask_length,:] = 0
            # Vertical Masking for down-sampled hr image
            line_idx = np.random.randint(8,40,self.vertical_mask_num)
            for line in line_idx:
                degrade_hr_img[:,:,line] = 0
        
        # load text label of LP
        labels = self.labels[self.track_IDs[i]]

        return lr_img, degrade_hr_img, down_hr_img, hr_img, labels

class Test_UFPR_SR_Plates(Dataset):
    def __init__(self, path, args):
        self.data_path = args.data_path
        self.converter = strLabelConverter(args.alphabet)
        self.track_IDs = []
        self.labels = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                path, label, split_type = line.split(";")
                if split_type == "testing":
                    path = path.lstrip("./")
                    self.track_IDs.append(path)
                    self.labels[path]=self.converter.encode_one(label, K=args.K)

    def __len__(self):
        return len(self.track_IDs)

    def __getitem__(self, idx):
        img_list = []
        for i in range(1,6):
            try:
                _img = Image.open(f'{self.data_path}/{self.track_IDs[idx]}/lr-00{i}.png')
            except:
                _img = Image.open(f'{self.data_path}/{self.track_IDs[idx]}/lr-00{i}.jpg')
            img_list.append(_img)

        img1 = resize(img_list[0], tgt_w=48, tgt_h=16)
        img2 = resize(img_list[1], tgt_w=48, tgt_h=16)
        img3 = resize(img_list[2], tgt_w=48, tgt_h=16)
        img4 = resize(img_list[3], tgt_w=48, tgt_h=16)
        img5 = resize(img_list[4], tgt_w=48, tgt_h=16)
        img = torch.stack([img1,img2,img3,img4,img5], dim=0)

        # load text label of LP
        labels = self.labels[self.track_IDs[idx]]

        return img, labels

###########################
### (Main) RodoSol-ALPR ###
###########################

class Train_RodoSol_ALPR(Dataset):
    def __init__(self, path, args):
        self.data_path = args.data_path
        self.converter = strLabelConverter(args.alphabet)
        self.track_IDs = []
        self.labels = {}
        
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                img_path, data_split = line.split(";")
                if data_split != 'training':
                    continue

                # ./images/cars-br/img_000008.jpg
                img_path = img_path.replace("./images/", "")

                rel_path = Path(img_path)

                folder = str(rel_path.parent) # cars-br
                stem   = str(rel_path.stem)   # img_000008.jpg

                if folder in ['cars-br', 'cars-me', 'motorcycles-br', 'motorcycles-me']:
                    data_ID = f"{self.data_path}/{folder}/{stem}"
                    self.track_IDs.append(data_ID)
                    
                    txt_path = f"{self.data_path}/{folder}/{stem}.txt"
                    ann = {}
                    with open(txt_path, "r") as f:
                        for line in f:
                            line = line.strip()
                            if ":" not in line:
                                continue
                            k, v = line.split(":", 1)
                            ann[k.strip()] = v.strip()
                    label = ann["plate"]
                    self.labels[data_ID]=self.converter.encode_one(label, K=args.K)

        # Character-Constrained Masking Augmentation
        self.cma = args.cma
        self.horizontal_mask_length = int(16*args.ph)
        self.vertical_mask_num = int(32*args.pw)

    def __len__(self):
        return len(self.track_IDs)

    def __getitem__(self, idx):
        id = self.track_IDs[idx]

        # load low-resolution image 
        lr_img = Image.open(f'{id}-LR.jpg')
        lr_img = resize(lr_img, tgt_w=48, tgt_h=16)
        
        _hr_img = Image.open(f'{id}-HR.jpg')
        hr_img  = resize(_hr_img, tgt_w=96, tgt_h=32)
        degrade_hr_img = resize(_hr_img, tgt_w=48, tgt_h=16)
        down_hr_img = degrade_hr_img.clone()

        # Character-Constrained Masking Augmentation
        # data.shape = (3,H=16,W=48) 
        if self.cma != 'False' and np.random.rand() < 0.7:
            # Horizontal Masking for lr image
            idx = np.random.randint(0,16-self.horizontal_mask_length+1)
            lr_img[:,idx:idx+self.horizontal_mask_length,:] = 0
            # Vertical Masking for lr image
            line_idx = np.random.randint(8,40,self.vertical_mask_num)
            for line in line_idx:
                lr_img[:,:,line] = 0

            # Horizontal Masking for down-sampled hr image
            idx = np.random.randint(0,16-self.horizontal_mask_length+1)
            degrade_hr_img[:,idx:idx+self.horizontal_mask_length,:] = 0
            # Vertical Masking for down-sampled hr image
            line_idx = np.random.randint(8,40,self.vertical_mask_num)
            for line in line_idx:
                degrade_hr_img[:,:,line] = 0

        # load text label of LP
        labels = self.labels[id]

        return lr_img, degrade_hr_img, down_hr_img, hr_img, labels

class Test_RodoSol_ALPR(Dataset):
    def __init__(self, path, args):
        self.data_path = args.data_path
        self.converter = strLabelConverter(args.alphabet)
        self.track_IDs = []
        self.labels = {}
        
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                img_path, data_split = line.split(";")
                if data_split != 'testing':
                    continue

                # ./images/cars-br/img_000008.jpg
                img_path = img_path.replace("./images/", "")

                rel_path = Path(img_path)

                folder = str(rel_path.parent) # cars-br
                stem   = str(rel_path.stem)   # img_000008.jpg

                if folder in ['cars-br', 'cars-me', 'motorcycles-br', 'motorcycles-me']:
                    data_ID = f"{self.data_path}/{folder}/{stem}"
                    self.track_IDs.append(data_ID)
                    
                    txt_path = f"{self.data_path}/{folder}/{stem}.txt"
                    ann = {}
                    with open(txt_path, "r") as f:
                        for line in f:
                            line = line.strip()
                            if ":" not in line:
                                continue
                            k, v = line.split(":", 1)
                            ann[k.strip()] = v.strip()
                    label = ann["plate"]
                    self.labels[data_ID]=self.converter.encode_one(label, K=args.K)

    def __len__(self):
        return len(self.track_IDs)

    def __getitem__(self, idx):
        id = self.track_IDs[idx]

        # load low-resolution image          
        img = Image.open(f'{id}-LR.jpg')
        img = resize(img, tgt_w=48, tgt_h=16).unsqueeze(dim=0)
        # load text label of LP
        labels = self.labels[id]

        return img, labels


def make_data_list_LRLPR_26(args, split):
    data_path = Path(args.data_path)
    all_tracks = []

    if split == 'train':
        train_dir = data_path / "train"
        output_txt = data_path / "train_list.txt"

        train_tracks = sorted(
            [p for p in train_dir.rglob("track_*") if p.is_dir()]
        )

        for p in train_tracks:
            relative_path = p.relative_to(data_path).as_posix()
            all_tracks.append(relative_path)

        with open(output_txt, "w", encoding="utf-8") as f:
            for path in all_tracks:
                f.write(path + "\n")

        assert len(all_tracks)== 20000


    elif split == 'test':
        train_dir = data_path / "test"
        output_txt = data_path / "test_list.txt"

        train_tracks = sorted(
            [p for p in train_dir.rglob("track_*") if p.is_dir()]
        )

        for p in train_tracks:
            relative_path = p.relative_to(data_path).as_posix()
            all_tracks.append(relative_path)

        with open(output_txt, "w", encoding="utf-8") as f:
            for path in all_tracks:
                f.write(path + "\n")

        assert len(all_tracks)== 3000


