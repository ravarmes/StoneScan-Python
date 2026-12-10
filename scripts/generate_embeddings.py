# -*- coding: utf-8 -*-
"""
Generate Rock Embedding Centroids
==================================

Loads the trained RockClassifier, extracts 512-d embeddings from the
penultimate layer (avgpool) of the ResNet18 backbone, computes per-class
centroid means, and saves them as JSON for use in the mobile app's
out-of-domain detection.

Usage:
    python scripts/generate_embeddings.py
    python scripts/generate_embeddings.py --model-path path/to/best_model.pth
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

# Fix Windows stdout encoding
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================================
# MODEL (must match training architecture exactly)
# ============================================================================

class RockClassifier(nn.Module):
    def __init__(self, num_classes: int, freeze_backbone: bool = True):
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
# EMBEDDING EXTRACTION
# ============================================================================

class EmbeddingExtractor:
    """Extracts 512-d embeddings from the avgpool layer of the ResNet backbone."""

    def __init__(self, model: RockClassifier, device: torch.device):
        self.model = model.eval().to(device)
        self.device = device
        self._embedding = None
        # Register forward hook on avgpool to capture its output
        self.model.backbone.avgpool.register_forward_hook(self._hook)

    def _hook(self, module, input, output):
        self._embedding = output.detach()

    @torch.no_grad()
    def extract(self, image_tensor: torch.Tensor) -> np.ndarray:
        """Run forward pass and return the 512-d embedding vector."""
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        self.model(image_tensor)  # triggers the hook
        embedding = self._embedding.squeeze().cpu().numpy()  # (512,)
        return embedding


# ============================================================================
# MAIN
# ============================================================================

def get_val_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def main():
    parser = argparse.ArgumentParser(description="Generate rock embedding centroids")
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to best_model.pth')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON path (default: assets/rock_centroids.json in RN project)')
    parser.add_argument('--threshold', type=float, default=0.75,
                        help='Cosine similarity threshold for OOD detection')
    args = parser.parse_args()

    script_dir = Path(__file__).parent.parent  # StoneScan-Python/

    # ---- Load classes ----
    classes_json = script_dir / "classes.json"
    if classes_json.exists():
        with open(classes_json, 'r', encoding='utf-8') as f:
            class_mapping = json.load(f)
        print(f"[OK] {len(class_mapping)} classes carregadas de classes.json")
    else:
        print("[ERRO] classes.json nao encontrado.")
        sys.exit(1)

    num_classes = len(class_mapping)
    class_folders = list(class_mapping.keys())
    class_names = list(class_mapping.values())

    # ---- Find model ----
    if args.model_path:
        model_path = Path(args.model_path)
    else:
        candidates = [
            script_dir / "results" / "best_model.pth",
            script_dir.parent / "resultado treinamento 08.26" / "results" / "best_model.pth",
            script_dir / "dataset" / "results" / "best_model.pth",
        ]
        model_path = next((p for p in candidates if p.exists()), None)

    if not model_path or not model_path.exists():
        print("[ERRO] best_model.pth nao encontrado.")
        sys.exit(1)

    print(f"[OK] Modelo: {model_path}")

    # ---- Load model ----
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RockClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"[OK] Modelo carregado no dispositivo: {device}")

    extractor = EmbeddingExtractor(model, device)
    transform = get_val_transform()

    # ---- Find dataset ----
    dataset_dir = script_dir / "dataset"
    if not dataset_dir.exists():
        print(f"[ERRO] Dataset nao encontrado em {dataset_dir}")
        sys.exit(1)

    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    ignore_dirs = {'results', 'venv', '.git', '__pycache__', 'latex',
                   'saved_model', '_amostras', 'assets', 'backup_originals'}

    # ---- Extract embeddings per class ----
    class_embeddings = {folder: [] for folder in class_folders}

    for folder in sorted(dataset_dir.iterdir()):
        if not folder.is_dir() or folder.name in ignore_dirs:
            continue

        folder_name = folder.name
        base_class = folder_name[:-2] if folder_name.endswith("-a") else folder_name

        if base_class not in class_embeddings:
            continue

        images = [f for f in folder.iterdir()
                  if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]

        if not images:
            continue

        print(f"  Processando {folder_name} ({len(images)} imagens)...")
        for img_path in tqdm(images, desc=f"    {folder_name}", leave=False):
            try:
                img = Image.open(img_path).convert('RGB')
                tensor = transform(img)
                embedding = extractor.extract(tensor)
                class_embeddings[base_class].append(embedding)
            except Exception as e:
                print(f"    [AVISO] Erro em {img_path.name}: {e}")

    # ---- Compute centroids ----
    centroids = []
    valid_classes = []
    for folder, name in zip(class_folders, class_names):
        embs = class_embeddings[folder]
        if not embs:
            print(f"  [AVISO] Nenhum embedding para {name} — pulando.")
            continue
        centroid = np.mean(embs, axis=0)
        # L2 normalize
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        centroids.append(centroid.tolist())
        valid_classes.append(name)
        print(f"  {name}: {len(embs)} embeddings → centroide calculado")

    # ---- Save ----
    output_data = {
        "threshold": args.threshold,
        "embedding_dim": 512,
        "classes": valid_classes,
        "centroids": centroids
    }

    if args.output:
        output_path = Path(args.output)
    else:
        # Save to React Native assets folder
        rn_assets = script_dir.parent / "StoneScan-ReactNative" / "assets"
        rn_assets.mkdir(parents=True, exist_ok=True)
        output_path = rn_assets / "rock_centroids.json"

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n[OK] Centróides salvos em: {output_path}")
    print(f"     Classes: {len(valid_classes)}")
    print(f"     Threshold: {args.threshold}")
    print(f"     Tamanho: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == '__main__':
    main()
