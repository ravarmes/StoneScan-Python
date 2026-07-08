# -*- coding: utf-8 -*-
"""
Rock Image Classification Training Script
==========================================

Scientific training pipeline for ornamental rock classification using:
- Transfer Learning with ResNet18
- Stratified K-Fold Cross-Validation
- Extensive Data Augmentation
- Grid Search Hyperparameter Optimization
- Balanced Training (WeightedRandomSampler)

Author: Generated for scientific publication
Date: 2026-03-27
"""

import os
import json
import argparse
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    cohen_kappa_score
)

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

def load_class_mapping() -> Dict[str, str]:
    """Loads the class mapping dynamically from classes.json, falling back to defaults if not found."""
    path = Path(__file__).parent / "classes.json"
    if path.exists():
        try:
            with open(path, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
                print(f"[OK] Mapeamento de classes carregado: {len(mapping)} classes encontradas")
                return mapping
        except Exception as e:
            print(f"[AVISO] Falha ao carregar classes.json ({e}). Usando classes padrao.")
    return {
        'g-03': 'Granito Branco Itaúnas',
        'm-02': 'Mármore Matarazzo',
        'q-01': 'Quartzito Perla',
        'q-02': 'Quartzito Wakanda',
        'q-03': 'Quartzito Verde Gaya'
    }

class Config:
    """Configuration class for training parameters."""
    
    # Dataset paths
    DATASET_PATH = Path(__file__).parent / "dataset"
    RESULTS_PATH = Path(__file__).parent / "results"
    
    # Class mapping (folder_name -> display_name)
    CLASS_MAPPING = load_class_mapping()
    
    # Folders to exclude from dataset
    EXCLUDE_FOLDERS = ['backup_originals']
    
    # Image settings
    IMAGE_SIZE = 224
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    # Default training parameters
    DEFAULT_EPOCHS = 50
    DEFAULT_BATCH_SIZE = 16
    DEFAULT_LEARNING_RATE = 0.001
    DEFAULT_N_FOLDS = 5
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 7
    
    # Grid search parameters
    GRID_SEARCH_PARAMS = {
        'learning_rate': [0.0001, 0.0005, 0.001],
        'batch_size': [8, 16, 32],
        'optimizer': ['Adam', 'SGD', 'AdamW']
    }
    
    # Device configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Random seed for reproducibility
    RANDOM_SEED = 42


# ============================================================================
# DATASET CLASS
# ============================================================================

class RockDataset(Dataset):
    """Custom Dataset for rock images with domain awareness."""
    
    def __init__(
        self,
        root_dir: Path,
        class_mapping: Dict[str, str],
        transform: Optional[transforms.Compose] = None,
        exclude_folders: List[str] = None
    ):
        self.root_dir = Path(root_dir)
        self.class_mapping = class_mapping
        self.transform = transform
        self.exclude_folders = exclude_folders or []
        
        self.classes = list(class_mapping.keys())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        self.samples = []
        self._load_samples()
        
    def _load_samples(self):
        ignore_list = ['results', 'venv', '.git', '__pycache__', 'latex', 'saved_model', '_amostras', 'assets']
        for folder in self.root_dir.iterdir():
            if not folder.is_dir() or folder.name in self.exclude_folders or folder.name in ignore_list:
                continue
            
            folder_name = folder.name
            is_applied = folder_name.endswith("-a")
            base_class = folder_name[:-2] if is_applied else folder_name
            
            if base_class in self.class_to_idx:
                class_idx = self.class_to_idx[base_class]
                for item in folder.iterdir():
                    if item.is_file() and item.suffix.lower() in Config.IMAGE_EXTENSIONS:
                        self.samples.append({
                            'path': item,
                            'label': class_idx,
                            'is_applied': is_applied
                        })
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, sample['label']
    
    def get_labels(self) -> np.ndarray:
        return np.array([s['label'] for s in self.samples])
    
    def get_sample_weights(self) -> torch.Tensor:
        labels = self.get_labels()
        is_applied = np.array([s['is_applied'] for s in self.samples])
        counts = {}
        for l, a in zip(labels, is_applied):
            counts[(l, a)] = counts.get((l, a), 0) + 1
        weights = [1.0 / counts[(l, a)] for l, a in zip(labels, is_applied)]
        return torch.DoubleTensor(weights)

    def get_class_distribution(self) -> Dict[str, Dict[str, int]]:
        dist = {cls: {'lab': 0, 'applied': 0} for cls in self.classes}
        for s in self.samples:
            cls_name = self.idx_to_class[s['label']]
            domain = 'applied' if s['is_applied'] else 'lab'
            dist[cls_name][domain] += 1
        return dist


# ============================================================================
# TRANSFORMS
# ============================================================================

def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


# ============================================================================
# MODEL & TRAINING UTILS
# ============================================================================

class RockClassifier(nn.Module):
    def __init__(self, num_classes: int, freeze_backbone: bool = True):
        super(RockClassifier, self).__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class EarlyStopping:
    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience, self.min_delta = patience, min_delta
        self.counter, self.best_score, self.early_stop, self.best_model_state = 0, None, False, None
    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
            self.best_model_state = model.state_dict().copy()
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience: self.early_stop = True
        else:
            self.best_score = val_score
            self.best_model_state = model.state_dict().copy()
            self.counter = 0
            
    def load_best_model(self, model: nn.Module):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)

def get_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes)
    return torch.FloatTensor(len(labels) / (num_classes * counts + 1e-6))

def get_optimizer(model, name, lr, fine_tune=False):
    if fine_tune:
        backbone_params = []
        head_params = []
        for name_p, param in model.named_parameters():
            if 'backbone.fc' in name_p:
                head_params.append(param)
            else:
                backbone_params.append(param)
        params = [
            {'params': backbone_params, 'lr': lr / 10.0},
            {'params': head_params, 'lr': lr}
        ]
    else:
        params = model.parameters()
        
    if name == 'Adam': return optim.Adam(params, lr=lr)
    if name == 'AdamW': return optim.AdamW(params, lr=lr, weight_decay=0.01)
    return optim.SGD(params, lr=lr, momentum=0.9)

def train_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    loss_sum, correct, total = 0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        
        if scaler is not None and device.type == 'cuda':
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
        loss_sum += loss.item() * inputs.size(0)
        _, pred = outputs.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()
    return loss_sum / total, correct / total

def validate(model, loader, criterion, device):
    model.eval()
    loss_sum, all_preds, all_labels = 0, [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss_sum += criterion(outputs, labels).item() * inputs.size(0)
            _, pred = outputs.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return loss_sum / len(all_labels), accuracy_score(all_labels, all_preds), np.array(all_preds), np.array(all_labels)


# ============================================================================
# CROSS-VALIDATION
# ============================================================================

def train_fold(train_loader, val_loader, num_classes, class_weights, lr, opt_name, epochs, device, patience, fine_tune=False, use_amp=True):
    model = RockClassifier(num_classes, freeze_backbone=not fine_tune).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = get_optimizer(model, opt_name, lr, fine_tune=fine_tune)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3)
    early_stopping = EarlyStopping(patience=patience)
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc, best_preds, best_labels = 0, None, None
    
    scaler = torch.cuda.amp.GradScaler() if (use_amp and device.type == 'cuda') else None
    
    for epoch in range(epochs):
        t_loss, t_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler)
        v_loss, v_acc, v_preds, v_labels = validate(model, val_loader, criterion, device)
        scheduler.step(v_acc)
        for k, v in zip(history.keys(), [t_loss, t_acc, v_loss, v_acc]): history[k].append(v)
        if v_acc > best_acc: best_acc, best_preds, best_labels = v_acc, v_preds, v_labels
        early_stopping(v_acc, model)
        if early_stopping.early_stop: break
    early_stopping.load_best_model(model)
    return {'history': history, 'best_val_acc': best_acc, 'best_preds': best_preds, 'best_labels': best_labels, 'model_state': model.state_dict(), 'epochs_trained': len(history['train_loss'])}

def run_cross_validation(dataset, n_folds, lr, bs, opt_name, epochs, device, patience=7, verbose=True, fine_tune=False, use_amp=True):
    labels = dataset.get_labels()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=Config.RANDOM_SEED)
    fold_results, all_preds, all_labels, all_applied = [], [], [], []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        if verbose: print(f"\nFold {fold+1}/{n_folds}")
        
        train_ds = RockDataset(dataset.root_dir, dataset.class_mapping, get_train_transforms(), dataset.exclude_folders)
        val_ds = RockDataset(dataset.root_dir, dataset.class_mapping, get_val_transforms(), dataset.exclude_folders)
        
        train_sub, val_sub = Subset(train_ds, train_idx), Subset(val_ds, val_idx)
        
        # Balanced Sampling
        sub_samples = [train_ds.samples[i] for i in train_idx]
        sub_weights = torch.DoubleTensor([1.0 / len([s for s in sub_samples if s['label'] == x['label'] and s['is_applied'] == x['is_applied']]) for x in sub_samples])
        sampler = torch.utils.data.WeightedRandomSampler(sub_weights, len(sub_weights))
        
        train_loader = DataLoader(
            train_sub, 
            batch_size=bs, 
            sampler=sampler, 
            num_workers=8, 
            pin_memory=True if device.type == 'cuda' else False
        )
        val_loader = DataLoader(
            val_sub, 
            batch_size=bs, 
            shuffle=False, 
            num_workers=8, 
            pin_memory=True if device.type == 'cuda' else False
        )
        
        res = train_fold(train_loader, val_loader, len(dataset.classes), get_class_weights(labels, len(dataset.classes)), lr, opt_name, epochs, device, patience, fine_tune=fine_tune, use_amp=use_amp)
        fold_results.append(res)
        all_preds.extend(res['best_preds'])
        all_labels.extend(res['best_labels'])
        all_applied.extend([dataset.samples[i]['is_applied'] for i in val_idx])
        
        if verbose: print(f"Best Val Acc: {res['best_val_acc']:.4f}")
        
    return {'fold_results': fold_results, 'mean_accuracy': np.mean([r['best_val_acc'] for r in fold_results]), 'std_accuracy': np.std([r['best_val_acc'] for r in fold_results]), 'all_preds': np.array(all_preds), 'all_labels': np.array(all_labels), 'all_is_applied': np.array(all_applied)}


# ============================================================================
# RESULTS & MAIN
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion Matrix')
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close()

def plot_learning_curves(fold_results, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, res in enumerate(fold_results):
        h = res['history']
        axes[0].plot(h['train_loss'], '--', alpha=0.3); axes[0].plot(h['val_loss'], '-', alpha=0.6)
        axes[1].plot(h['train_acc'], '--', alpha=0.3); axes[1].plot(h['val_acc'], '-', alpha=0.6)
    axes[0].set_title('Loss'); axes[1].set_title('Accuracy')
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close()

def generate_classification_report(y_true, y_pred, y_applied, class_mapping, idx_to_class, save_path):
    target_names = [class_mapping[idx_to_class[i]] for i in range(len(class_mapping))]
    lab_acc = accuracy_score(y_true[~y_applied], y_pred[~y_applied]) if any(~y_applied) else 0
    app_acc = accuracy_score(y_true[y_applied], y_pred[y_applied]) if any(y_applied) else 0
    
    report = f"""
================================================================================
CLASSIFICATION REPORT - BALANCED TRAINING
================================================================================
Accuracy (Lab):     {lab_acc:.4f} ({sum(~y_applied)} samples)
Accuracy (Applied): {app_acc:.4f} ({sum(y_applied)} samples)
Overall Accuracy:   {accuracy_score(y_true, y_pred):.4f}
Kappa Score:        {cohen_kappa_score(y_true, y_pred):.4f}

DETAILED REPORT:
{classification_report(y_true, y_pred, target_names=target_names, digits=4)}
"""
    with open(save_path, 'w', encoding='utf-8') as f: f.write(report)
    print(f"Report saved: {save_path}")

def train_final_model(dataset, params, epochs, device, save_path, fine_tune=False, use_amp=True):
    print("\nTraining Final Balanced Model...")
    ds = RockDataset(dataset.root_dir, dataset.class_mapping, get_train_transforms(), dataset.exclude_folders)
    sampler = torch.utils.data.WeightedRandomSampler(ds.get_sample_weights(), len(ds))
    loader = DataLoader(ds, batch_size=params['batch_size'], sampler=sampler)
    model = RockClassifier(len(dataset.classes), freeze_backbone=not fine_tune).to(device)
    criterion = nn.CrossEntropyLoss(weight=get_class_weights(dataset.get_labels(), len(dataset.classes)).to(device))
    optimizer = get_optimizer(model, params['optimizer'], params['learning_rate'], fine_tune=fine_tune)
    
    scaler = torch.cuda.amp.GradScaler() if (use_amp and device.type == 'cuda') else None
    best_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        l_sum, total = 0, 0
        for x, y in tqdm(loader, desc=f"Epoch {epoch+1}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            if scaler is not None and device.type == 'cuda':
                with torch.cuda.amp.autocast():
                    out = model(x)
                    loss = criterion(out, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                
            l_sum += loss.item() * x.size(0)
            total += y.size(0)
        if (l_sum/total) < best_loss:
            best_loss = l_sum/total
            torch.save(model.state_dict(), save_path)
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default=str(Config.DATASET_PATH))
    parser.add_argument('--epochs', type=int, default=Config.DEFAULT_EPOCHS)
    parser.add_argument('--folds', type=int, default=Config.DEFAULT_N_FOLDS)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--fine-tune', action='store_true', help='Enable backbone fine-tuning during training')
    parser.add_argument('--no-amp', action='store_true', help='Disable Automatic Mixed Precision (AMP)')
    args = parser.parse_args()
    
    use_amp = not args.no_amp
    fine_tune = args.fine_tune
    
    print("=" * 60)
    print("ROCK IMAGE CLASSIFICATION - TRAINING PIPELINE")
    print("=" * 60)
    print(f"Device: {Config.DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"Dataset path: {args.data_dir}")
    print(f"Fine-Tuning: {fine_tune}")
    print(f"AMP (Precisao Mista): {use_amp}")
    
    results_dir = Path(args.data_dir) / "results"; results_dir.mkdir(exist_ok=True)
    dataset = RockDataset(Path(args.data_dir), Config.CLASS_MAPPING)
    
    dist = dataset.get_class_distribution()
    print("\nDataset Summary:")
    for k, v in dist.items(): 
        cls_display = Config.CLASS_MAPPING.get(k, k)
        print(f"  {cls_display}: {v['lab']} lab, {v['applied']} applied")
    
    params = {'learning_rate': 0.001, 'batch_size': 16, 'optimizer': 'Adam'}
    if args.dry_run: args.epochs, args.folds = 2, 2
    
    cv_res = run_cross_validation(dataset, args.folds, params['learning_rate'], params['batch_size'], params['optimizer'], args.epochs, Config.DEVICE, fine_tune=fine_tune, use_amp=use_amp)
    
    print(f"\nMean Accuracy: {cv_res['mean_accuracy']:.4f}")
    plot_confusion_matrix(cv_res['all_labels'], cv_res['all_preds'], [Config.CLASS_MAPPING[dataset.idx_to_class[i]] for i in range(len(dataset.classes))], results_dir / 'confusion_matrix.png')
    plot_learning_curves(cv_res['fold_results'], results_dir / 'learning_curves.png')
    generate_classification_report(cv_res['all_labels'], cv_res['all_preds'], cv_res['all_is_applied'], Config.CLASS_MAPPING, dataset.idx_to_class, results_dir / 'classification_report.txt')
    
    train_final_model(dataset, params, args.epochs, Config.DEVICE, results_dir / 'best_model.pth', fine_tune=fine_tune, use_amp=use_amp)
    print("\nTraining Complete! Results in:", results_dir)

if __name__ == '__main__': main()
