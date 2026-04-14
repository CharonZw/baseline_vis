"""
Dinomaly on InsPLAD dataset (MVTec format)
Runs each of the 17 power line asset categories independently.
"""

import torch
import torch.nn as nn
from dataset import get_data_transforms
import numpy as np
import random
import os
from torch.utils.data import DataLoader
import torch.utils.data as data

from models.uad import ViTill
from models import vit_encoder
from torch.nn.init import trunc_normal_
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
import torch.backends.cudnn as cudnn
import argparse
from utils import evaluation_batch, global_cosine_hm_percent, WarmCosineScheduler, visualize
from torch.nn import functional as F
from functools import partial
from optimizers import StableAdamW
import warnings
import logging
from PIL import Image
import glob

warnings.filterwarnings("ignore")


class InsPLADMVTecDataset(data.Dataset):
    """InsPLAD dataset in MVTec format, compatible with Dinomaly evaluation pipeline."""

    def __init__(self, root, category, transform, gt_transform, phase):
        if phase == 'train':
            self.img_path = os.path.join(root, category, 'train')
        else:
            self.img_path = os.path.join(root, category, 'test')
            self.gt_path = os.path.join(root, category, 'ground_truth')
        self.transform = transform
        self.gt_transform = gt_transform
        self.img_paths, self.gt_paths, self.labels, self.types = self.load_dataset()

    def _scan_images(self, directory):
        """Scan for image files, handling Windows case-insensitive glob."""
        seen = set()
        results = []
        for ext in ('*.jpg', '*.png', '*.bmp'):
            for f in glob.glob(os.path.join(directory, ext)):
                key = os.path.normpath(f).lower()
                if key not in seen:
                    seen.add(key)
                    results.append(f)
        return results

    def load_dataset(self):
        img_tot_paths = []
        gt_tot_paths = []
        tot_labels = []
        tot_types = []

        if not os.path.exists(self.img_path):
            return [], [], [], []

        defect_types = sorted(os.listdir(self.img_path))
        for defect_type in defect_types:
            if defect_type == 'good':
                img_paths = self._scan_images(os.path.join(self.img_path, defect_type))
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend([0] * len(img_paths))
                tot_labels.extend([0] * len(img_paths))
                tot_types.extend(['good'] * len(img_paths))
            else:
                img_paths = self._scan_images(os.path.join(self.img_path, defect_type))
                gt_paths = self._scan_images(os.path.join(self.gt_path, defect_type))
                img_paths.sort()
                gt_paths.sort()
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend(gt_paths)
                tot_labels.extend([1] * len(img_paths))
                tot_types.extend([defect_type] * len(img_paths))

        return np.array(img_tot_paths), np.array(gt_tot_paths), np.array(tot_labels), np.array(tot_types)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt_path, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)

        if label == 0:
            gt = torch.zeros([1, img.size()[-2], img.size()[-2]])
        else:
            gt = Image.open(gt_path)
            gt = self.gt_transform(gt)

        assert img.size()[1:] == gt.size()[1:], "image.size != gt.size !!!"

        return img, gt, label, img_path


def get_logger(name, save_path=None, level='INFO'):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    log_format = logging.Formatter('%(message)s')
    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(log_format)
    logger.addHandler(streamHandler)
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        fileHandler = logging.FileHandler(os.path.join(save_path, 'log.txt'))
        fileHandler.setFormatter(log_format)
        logger.addHandler(fileHandler)
    return logger


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(item, print_fn):
    setup_seed(1)
    print_fn(f'===== {item} =====')
    total_iters = 500
    batch_size = 16
    image_size = 448
    crop_size = 392

    data_transform, gt_transform = get_data_transforms(image_size, crop_size)

    root_path = args.data_path
    train_data = InsPLADMVTecDataset(root=root_path, category=item, transform=data_transform,
                                     gt_transform=gt_transform, phase='train')
    test_data = InsPLADMVTecDataset(root=root_path, category=item, transform=data_transform,
                                    gt_transform=gt_transform, phase='test')

    # Skip categories with no test anomalies
    has_anomaly = int(test_data.labels.max()) >= 1 if len(test_data.labels) > 0 else False
    if not has_anomaly:
        print_fn(f'{item}: SKIPPED (no test anomalies)')
        return item, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0

    # Adjust batch_size for small datasets
    if len(train_data) < batch_size:
        batch_size = max(len(train_data), 1)

    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=4)

    encoder_name = 'dinov2reg_vit_base_14'
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    encoder = vit_encoder.load(encoder_name)
    embed_dim, num_heads = 768, 12

    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2)])
    decoder = nn.ModuleList([
        VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                 qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.,
                 attn=LinearAttention2)
        for _ in range(8)
    ])

    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder, target_layers=target_layers,
                   mask_neighbor_size=0, fuse_layer_encoder=fuse_layer_encoder, fuse_layer_decoder=fuse_layer_decoder)
    trainable = nn.ModuleList([bottleneck, decoder])

    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    model = model.to(device)

    optimizer = StableAdamW([{'params': trainable.parameters()}],
                            lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4, total_iters=total_iters,
                                       warmup_iters=100)

    print_fn(f'{item}: train={len(train_data)}, test={len(test_data)}, batch={batch_size}')

    auroc_sp = ap_sp = f1_sp = auroc_px = ap_px = f1_px = aupro_px = 0.0
    it = 0
    for epoch in range(int(np.ceil(total_iters / max(len(train_dataloader), 1)))):
        model.train()
        loss_list = []
        for batch in train_dataloader:
            img, _, label = batch[0], batch[1], batch[2]
            img = img.to(device)
            label = label.to(device)

            en, de = model(img)

            p_final = 0.9
            p = min(p_final * it / 1000, p_final)
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)

            optimizer.step()
            loss_list.append(loss.item())
            lr_scheduler.step()

            if (it + 1) % 500 == 0:
                results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
                auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results

                print_fn(
                    f'{item}: I-Auroc:{auroc_sp:.4f}, I-AP:{ap_sp:.4f}, I-F1:{f1_sp:.4f}, '
                    f'P-AUROC:{auroc_px:.4f}, P-AP:{ap_px:.4f}, P-F1:{f1_px:.4f}, P-AUPRO:{aupro_px:.4f}')

                # Save visualization
                print_fn(f'{item}: Saving visualization...')
                visualize(model, test_dataloader, device, _class_=item, save_name=args.save_name)
                print_fn(f'{item}: Visualization saved.')

                model.train()

            it += 1
            if it == total_iters:
                break
            if (it + 1) % 100 == 0:
                print_fn(f'{item}: iter [{it}/{total_iters}], loss:{np.mean(loss_list):.4f}')
                loss_list = []

    torch.cuda.empty_cache()
    return item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px


if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    import argparse

    parser = argparse.ArgumentParser(description='Dinomaly on InsPLAD')
    parser.add_argument('--data_path', type=str, default=r'D:\dataset\InsPLAD_mvtec')
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default='vitill_insplad_17cls')
    parser.add_argument('--categories', type=str, default=None,
                        help='Comma-separated category names to run. Default: all 17.')
    args = parser.parse_args()

    # All 17 InsPLAD categories
    all_categories = sorted([
        'damper-preformed', 'damper-stockbridge', 'glass-insulator',
        'glass-insulator-big-shackle', 'glass-insulator-small-shackle',
        'glass-insulator-tower-shackle', 'lightning-rod-shackle',
        'lightning-rod-suspension', 'plate', 'polymer-insulator',
        'polymer-insulator-lower-shackle', 'polymer-insulator-tower-shackle',
        'polymer-insulator-upper-shackle', 'spacer', 'vari-grip',
        'yoke', 'yoke-suspension'
    ])

    if args.categories:
        item_list = [c.strip() for c in args.categories.split(',')]
    else:
        item_list = all_categories

    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print_fn(f'Device: {device}')
    print_fn(f'Categories: {item_list}')
    print_fn(f'Total: {len(item_list)} categories')

    result_list = []
    for i, item in enumerate(item_list):
        print_fn(f'\n[{i + 1}/{len(item_list)}] Processing: {item}')
        result = train(item, print_fn)
        result_list.append(result)

    # Compute mean (only categories that were actually evaluated)
    eval_results = [r for r in result_list if r[1] != 1.0 or r[2] != 1.0]
    if eval_results:
        mean_vals = {
            'I-AUROC': np.mean([r[1] for r in eval_results]),
            'I-AP': np.mean([r[2] for r in eval_results]),
            'I-F1': np.mean([r[3] for r in eval_results]),
            'P-AUROC': np.mean([r[4] for r in eval_results]),
            'P-AP': np.mean([r[5] for r in eval_results]),
            'P-F1': np.mean([r[6] for r in eval_results]),
            'P-AUPRO': np.mean([r[7] for r in eval_results]),
        }
        print_fn('\n' + '=' * 80)
        print_fn('RESULTS SUMMARY')
        print_fn('=' * 80)
        header = f'{"Category":<42} {"I-AUROC":>8} {"I-AP":>8} {"I-F1":>8} {"P-AUROC":>8} {"P-AP":>8} {"P-F1":>8} {"P-AUPRO":>8}'
        print_fn(header)
        print_fn('-' * 100)
        for r in result_list:
            name = r[0]
            line = f'{name:<42} {r[1]:>8.4f} {r[2]:>8.4f} {r[3]:>8.4f} {r[4]:>8.4f} {r[5]:>8.4f} {r[6]:>8.4f} {r[7]:>8.4f}'
            print_fn(line)
        print_fn('-' * 100)
        mean_line = f'{"MEAN":<42} {mean_vals["I-AUROC"]:>8.4f} {mean_vals["I-AP"]:>8.4f} {mean_vals["I-F1"]:>8.4f} {mean_vals["P-AUROC"]:>8.4f} {mean_vals["P-AP"]:>8.4f} {mean_vals["P-F1"]:>8.4f} {mean_vals["P-AUPRO"]:>8.4f}'
        print_fn(mean_line)
        print_fn(f'\nEvaluated {len(eval_results)} categories (skipped {len(result_list) - len(eval_results)} with no anomalies)')
    else:
        print_fn('No categories were evaluated!')

    print_fn('\nDone!')
