# -*- coding: utf-8 -*-
"""
Calibrate Threshold & Generate Multi-Prototype Centroids
=========================================================
Fases 1 e 2 do Plano de Ação para Detecção OOD do StoneScan:

- Fase 1: Calibra o threshold de similaridade de cosseno com base no
          Percentil 5 (TPR 95%) dos dados reais de validação/treino.
- Fase 2: Gera múltiplos protótipos por classe (K-Means, k=3) para cobrir
          a variabilidade intra-classe das texturas de rochas ornamentais.

Gera o arquivo rock_centroids.json atualizado e pronto para o app mobile.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.cluster import KMeans

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')


# ============================================================================
# MODEL DEFINITION (Compatível com RockClassifier)
# ============================================================================

class RockClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super(RockClassifier, self).__init__()
        self.backbone = models.resnet18(weights=None)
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


# ============================================================================
# DATASET COM BATCHING
# ============================================================================

class ImageDataset(Dataset):
    def __init__(self, image_paths: List[Path], transform: transforms.Compose):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            img = Image.open(path).convert('RGB')
            return self.transform(img), str(path), True
        except Exception:
            # Retorna tensor zerado caso imagem esteja corrompida
            return torch.zeros((3, 224, 224), dtype=torch.float32), str(path), False


def get_val_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


# ============================================================================
# FEATURE EXTRACTOR
# ============================================================================

class FeatureExtractor:
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.eval().to(device)
        self.device = device
        self._features = None
        self.model.backbone.avgpool.register_forward_hook(self._hook)

    def _hook(self, module, input, output):
        # output shape: (batch_size, 512, 1, 1)
        self._features = output.detach().squeeze(-1).squeeze(-1)

    @torch.no_grad()
    def extract_batch(self, batch_tensor: torch.Tensor) -> np.ndarray:
        batch_tensor = batch_tensor.to(self.device)
        self.model(batch_tensor)
        return self._features.cpu().numpy()  # (batch_size, 512)


def l2_normalize(arr: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / (norm + eps)


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Calibrate threshold and generate multi-prototypes")
    parser.add_argument('--k-prototypes', type=int, default=3,
                        help='Number of prototypes per class (default: 3)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for feature extraction (default: 32)')
    parser.add_argument('--percentile', type=float, default=5.0,
                        help='Percentile to calibrate threshold (default: 5.0 for 95%% TPR)')
    args = parser.parse_args()

    project_dir = Path(__file__).parent.parent  # StoneScan-Python
    classes_json_path = project_dir / "classes.json"

    with open(classes_json_path, 'r', encoding='utf-8') as f:
        class_mapping: Dict[str, str] = json.load(f)

    class_folders = list(class_mapping.keys())
    class_names = list(class_mapping.values())
    num_classes = len(class_mapping)

    print("=" * 70)
    print("STONESCAN: CALIBRAÇÃO DE THRESHOLD E MÚLTIPLOS PROTÓTIPOS (FASES 1 & 2)")
    print("=" * 70)
    print(f"Classes cadastradas ({num_classes}): {class_names}")

    # Encontrar modelo
    model_candidates = [
        project_dir.parent / "resultado treinamento 08.26" / "results" / "best_model.pth",
        project_dir / "dataset" / "results" / "best_model.pth",
    ]
    model_path = next((p for p in model_candidates if p.exists()), None)
    if not model_path:
        print("[ERRO] best_model.pth nao encontrado.")
        sys.exit(1)
    print(f"[OK] Modelo carregado de: {model_path}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[OK] Dispositivo: {device}")

    model = RockClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    extractor = FeatureExtractor(model, device)
    transform = get_val_transform()

    dataset_dir = project_dir / "dataset"
    IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    ignore_dirs = {'results', 'venv', '.git', '__pycache__', 'latex',
                   'saved_model', '_amostras', 'assets', 'backup_originals'}

    # Agrupar imagens por classe base
    class_images: Dict[str, List[Path]] = {folder: [] for folder in class_folders}

    for folder in sorted(dataset_dir.iterdir()):
        if not folder.is_dir() or folder.name in ignore_dirs:
            continue
        folder_name = folder.name
        base_class = folder_name[:-2] if folder_name.endswith("-a") else folder_name
        if base_class in class_images:
            images = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
            class_images[base_class].extend(images)

    # Extrair embeddings por classe
    class_embeddings: Dict[str, np.ndarray] = {}
    total_imgs = sum(len(imgs) for imgs in class_images.values())
    print(f"\nExtraindo embeddings 512-d de {total_imgs} imagens em lotes de {args.batch_size}...")

    for folder, name in zip(class_folders, class_names):
        imgs = class_images[folder]
        if not imgs:
            print(f"[AVISO] Sem imagens para {name}")
            continue

        dataset = ImageDataset(imgs, transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

        embs_list = []
        for batch_tensors, _, valids in tqdm(loader, desc=f"  {name}", leave=False):
            mask = valids.numpy()
            if not np.any(mask):
                continue
            feats = extractor.extract_batch(batch_tensors[mask])
            embs_list.append(feats)

        if embs_list:
            all_embs = np.vstack(embs_list)
            # L2 normalização de todos os embeddings
            norm_embs = l2_normalize(all_embs)
            class_embeddings[folder] = norm_embs
            print(f"  [OK] {name}: {len(norm_embs)} embeddings extraídos e normalizados.")

    # ========================================================================
    # FASE 2: GERAÇÃO DE MÚLTIPLOS PROTÓTIPOS VIA K-MEANS
    # ========================================================================
    print("\n" + "=" * 70)
    print(f"FASE 2: GERANDO MÚLTIPLOS PROTÓTIPOS (k={args.k_prototypes}) VIA K-MEANS")
    print("=" * 70)

    multi_prototypes: List[List[List[float]]] = []
    single_centroids: List[List[float]] = []

    # Similaridades para cada imagem contra sua classe
    single_sims_per_class: Dict[str, List[float]] = {}
    multi_sims_per_class: Dict[str, List[float]] = {}

    for folder, name in zip(class_folders, class_names):
        embs = class_embeddings.get(folder)
        if embs is None or len(embs) == 0:
            continue

        # 1. Centroide Único (Baseline)
        single_mean = np.mean(embs, axis=0, keepdims=True)
        single_mean = l2_normalize(single_mean)[0]
        single_centroids.append(single_mean.tolist())

        # Cosseno das amostras com o centroide único: (N, 512) @ (512,) = (N,)
        sims_single = np.dot(embs, single_mean)
        single_sims_per_class[name] = sims_single.tolist()

        # 2. Múltiplos Protótipos (K-Means)
        k = min(args.k_prototypes, len(embs))
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(embs)
        prototypes = kmeans.cluster_centers_  # shape: (k, 512)
        prototypes = l2_normalize(prototypes)  # normalizar cada protótipo

        multi_prototypes.append(prototypes.tolist())

        # Cosseno das amostras com os protótipos: (N, 512) @ (k, 512).T = (N, k)
        sim_matrix = np.dot(embs, prototypes.T)
        max_sims_multi = np.max(sim_matrix, axis=1)  # (N,)
        multi_sims_per_class[name] = max_sims_multi.tolist()

        print(f"  {name}:")
        print(f"    Centroide Unico    -> Media: {np.mean(sims_single):.4f} | Min: {np.min(sims_single):.4f} | P5: {np.percentile(sims_single, 5):.4f}")
        print(f"    Múltiplos Protos   -> Media: {np.mean(max_sims_multi):.4f} | Min: {np.min(max_sims_multi):.4f} | P5: {np.percentile(max_sims_multi, 5):.4f}")

    # ========================================================================
    # FASE 1: CALIBRAÇÃO DO THRESHOLD (PERCENTIL DOS DADOS REAIS)
    # ========================================================================
    print("\n" + "=" * 70)
    print(f"FASE 1: CALIBRAÇÃO DO THRESHOLD DE OOD (PERCENTIL {args.percentile}%)")
    print("=" * 70)

    all_single_sims = np.concatenate([np.array(v) for v in single_sims_per_class.values()])
    all_multi_sims = np.concatenate([np.array(v) for v in multi_sims_per_class.values()])

    def calc_stats(arr: np.ndarray) -> Dict[str, float]:
        return {
            "min": float(np.min(arr)),
            "p1": float(np.percentile(arr, 1.0)),
            "p3": float(np.percentile(arr, 3.0)),
            "p5": float(np.percentile(arr, 5.0)),
            "p10": float(np.percentile(arr, 10.0)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "max": float(np.max(arr))
        }

    stats_single = calc_stats(all_single_sims)
    stats_multi = calc_stats(all_multi_sims)

    print(f"\nDistribuicao de Similaridades de Cosseno (Total = {len(all_multi_sims)} amostras):")
    print("-" * 70)
    print(f"{'Métrica':<15} | {'Centroide Único (Antes)':<25} | {'Múltiplos Protótipos (Fase 2)':<25}")
    print("-" * 70)
    print(f"{'Mínimo':<15} | {stats_single['min']:<25.4f} | {stats_multi['min']:<25.4f}")
    print(f"{'Percentil 1%':<15} | {stats_single['p1']:<25.4f} | {stats_multi['p1']:<25.4f}")
    print(f"{'Percentil 5%':<15} | {stats_single['p5']:<25.4f} | {stats_multi['p5']:<25.4f}  <-- Threshold TPR 95%")
    print(f"{'Percentil 10%':<15} | {stats_single['p10']:<25.4f} | {stats_multi['p10']:<25.4f}")
    print(f"{'Média':<15} | {stats_single['mean']:<25.4f} | {stats_multi['mean']:<25.4f}")
    print(f"{'Mediana':<15} | {stats_single['median']:<25.4f} | {stats_multi['median']:<25.4f}")
    print(f"{'Desvio Padrão':<15} | {stats_single['std']:<25.4f} | {stats_multi['std']:<25.4f}")
    print("-" * 70)

    # Threshold calibrado com base no Percentil 5 da abordagem multi-protótipos
    calibrated_threshold = round(stats_multi[f"p{int(args.percentile)}"], 3)
    print(f"\n>>> THRESHOLD CALIBRADO RECOMENDADO: {calibrated_threshold} (Percentil {args.percentile}%, 95% de aceitação ID)")

    # Comparar com o threshold antigo de 0.75
    old_thresh = 0.75
    rejection_rate_old = np.mean(all_single_sims < old_thresh) * 100
    rejection_rate_new = np.mean(all_multi_sims < calibrated_threshold) * 100

    print(f"\nComparação de Rejeição Falsa de Amostras In-Domain:")
    print(f"  - Configuração Anterior (Centroide Único, thresh=0.75): {rejection_rate_old:.2f}% de fotos legítimas rejeitadas")
    print(f"  - Nova Configuração (Múltiplos Protótipos, thresh={calibrated_threshold}): {rejection_rate_new:.2f}% de fotos legítimas rejeitadas")

    # ========================================================================
    # SALVAR ARQUIVO JSON
    # ========================================================================
    output_data = {
        "classes": class_names,
        "embedding_dim": 512,
        "n_prototypes_per_class": args.k_prototypes,
        "threshold": calibrated_threshold,
        "calibration_info": {
            "metric": "cosine_similarity",
            "percentile_used": args.percentile,
            "tpr_target": f"{100 - args.percentile:.1f}%",
            "total_samples": int(len(all_multi_sims)),
            "stats": stats_multi
        },
        "centroids": multi_prototypes  # cada item é uma lista de k vetores de 512-d
    }

    # Salva no React Native e no Python assets
    rn_assets_dir = project_dir.parent / "StoneScan-ReactNative" / "assets"
    rn_assets_dir.mkdir(parents=True, exist_ok=True)
    rn_output_file = rn_assets_dir / "rock_centroids.json"

    with open(rn_output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)

    py_assets_dir = project_dir / "assets"
    py_assets_dir.mkdir(parents=True, exist_ok=True)
    py_output_file = py_assets_dir / "rock_centroids.json"

    with open(py_output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n[OK] Arquivo JSON gerado com sucesso!")
    print(f"     -> {rn_output_file} ({rn_output_file.stat().st_size / 1024:.1f} KB)")
    print(f"     -> {py_output_file} ({py_output_file.stat().st_size / 1024:.1f} KB)")
    print("=" * 70)


if __name__ == '__main__':
    main()
