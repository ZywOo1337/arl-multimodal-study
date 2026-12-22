import copy
import csv
import os
import pickle
import librosa
from scipy import signal
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
from torchvision import transforms
import pdb
import time
import numpy as np


class CramedDataset(Dataset):

    def __init__(self, args, mode='train'):
        self.args = args
        self.image = []
        self.audio = []
        self.label = []
        self.mode = mode

        # 情感标签字典
        class_dict = {'NEU': 0, 'HAP': 1, 'SAD': 2, 'FEA': 3, 'DIS': 4, 'ANG': 5}

        self.visual_feature_path = args.visual_path
        self.audio_feature_path = args.audio_path
        visual_base_dir = os.path.join(self.visual_feature_path, 'Image-{:02d}-FPS'.format(self.args.fps))

        # 1. 扫描所有提取好的音频文件
        if not os.path.exists(self.audio_feature_path):
            raise FileNotFoundError(f"找不到音频文件夹: {self.audio_feature_path}")

        all_files = [f for f in os.listdir(self.audio_feature_path) if f.endswith('.wav')]
        all_files.sort() # 排序，保证每次划分的随机性一致

        # 2. 免 CSV 自动切分：前 80% 作为训练集，后 20% 作为测试集
        split_idx = int(len(all_files) * 0.8)
        if mode == 'train':
            target_files = all_files[:split_idx]
        else:
            target_files = all_files[split_idx:]

        # 3. 自动配对音视频，并从文件名中“白嫖”标签
        for audio_name in target_files:
            base_name = audio_name.replace('.wav', '')  # 比如: 1001_DFA_ANG_XX
            audio_path = os.path.join(self.audio_feature_path, audio_name)
            visual_path = os.path.join(visual_base_dir, base_name)

            # 确保音频和对应的图片文件夹都存在
            if os.path.exists(audio_path) and os.path.exists(visual_path):
                # 拆解文件名，第 3 个部分就是情感标签
                parts = base_name.split('_')
                if len(parts) >= 3 and parts[2] in class_dict:
                    emotion = parts[2]
                    self.image.append(visual_path)
                    self.audio.append(audio_path)
                    self.label.append(class_dict[emotion])
            else:
                continue
                
        print(f"[{mode.upper()} 模式] 成功加载了 {len(self.image)} 个样本！")

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):

        # audio
        samples, rate = librosa.load(self.audio[idx], sr=22050)

        # 🐛 修复 Bug：只要音频长度不够 3 秒（22050 * 3），就一直循环复制自己
        while len(samples) < 22050 * 3:
            samples = np.tile(samples, 2)

        # 现在长度绝对足够了，安全地截取前 3 秒
        resamples = samples[:22050 * 3]

        resamples[resamples > 1.] = 1.
        resamples[resamples < -1.] = -1.

        spectrogram = librosa.stft(resamples, n_fft=512, hop_length=353)
        spectrogram = np.log(np.abs(spectrogram) + 1e-7)

        # ------------------ 下面的 Visual 部分保持原样不变 ------------------
        if self.mode == 'train':
            transform = transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(size=(224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        # Visual
        # origin
        # image_samples = os.listdir(self.image[idx])
        # images = torch.zeros((self.args.fps, 3, 224, 224))
        # for i in range(self.args.fps):
        #     img = Image.open(os.path.join(self.image[idx], image_samples[i])).convert('RGB')
        #     bt = time.time()
        #     img = transform(img)
        #     et = time.time()
        #     # print(et-bt)
        #     images[i] = img

        # revise
        image_samples = os.listdir(self.image[idx])
        image_samples.sort()
        if len(image_samples)>1:
            select_index = np.random.choice(np.arange(1, len(image_samples)), size=self.args.fps, replace=False)
        else:
            select_index=[0]
        select_index.sort()
        images = torch.zeros((self.args.fps, 3, 224, 224))
        for i in range(self.args.fps):
            img = Image.open(os.path.join(self.image[idx], image_samples[select_index[i]])).convert('RGB')
            bt = time.time()
            img = transform(img)
            et = time.time()
            # print(et-bt)
            images[i] = img

        images = torch.permute(images, (1, 0, 2, 3))

        # label
        label = self.label[idx]

        # print(images.shape)

        return spectrogram, images, label

class CramedDataset_swin(Dataset):

    def __init__(self, args, mode='train'):
        self.args = args
        self.image = []
        self.audio = []
        self.label = []
        self.mode = mode

        self.data_root = './dataset/data/'
        class_dict = {'NEU':0, 'HAP':1, 'SAD':2, 'FEA':3, 'DIS':4, 'ANG':5}

        self.visual_feature_path = args.visual_path
        self.audio_feature_path = args.audio_path

        self.train_csv = os.path.join(self.data_root, args.dataset + '/train.csv')
        self.test_csv = os.path.join(self.data_root, args.dataset + '/test.csv')

        if mode == 'train':
            csv_file = self.train_csv
        else:
            csv_file = self.test_csv

        with open(csv_file, encoding='UTF-8-sig') as f2:
            csv_reader = csv.reader(f2)
            for item in csv_reader:
                audio_path = os.path.join(self.audio_feature_path, item[0] + '.wav')  #wav路径
                visual_path = os.path.join(self.visual_feature_path, 'Image-{:02d}-FPS'.format(self.args.fps), item[0])  #包含多个image

                if os.path.exists(audio_path) and os.path.exists(visual_path):
                    self.image.append(visual_path)
                    self.audio.append(audio_path)
                    self.label.append(class_dict[item[1]])
                else:
                    continue


    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):

        # audio
        samples, rate = librosa.load(self.audio[idx], sr=22050)
        resamples = np.tile(samples, 3)[:22050*3]
        resamples[resamples > 1.] = 1.
        resamples[resamples < -1.] = -1.

        spectrogram = librosa.stft(resamples, n_fft=512, hop_length=353)
        spectrogram = np.log(np.abs(spectrogram) + 1e-7)

        spectrogram = np.resize(spectrogram, (224, 224))
        # spectrogram = np.reshape(spectrogram, (1, 224, 224))

        #mean = np.mean(spectrogram)
        #std = np.std(spectrogram)
        #spectrogram = np.divide(spectrogram - mean, std + 1e-9)

        if self.mode == 'train':
            transform = transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(size=(224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        # Visual
        image_samples = os.listdir(self.image[idx])
        select_index = np.random.choice(len(image_samples), size=self.args.fps, replace=False)
        select_index.sort()
        images = torch.zeros((self.args.fps, 3, 224, 224))
        for i in range(self.args.fps):
            img = Image.open(os.path.join(self.image[idx], image_samples[i])).convert('RGB')
            img = transform(img)
            images[i] = img

        images = torch.permute(images, (1,0,2,3))

        # label
        label = self.label[idx]

        return spectrogram, images, label
