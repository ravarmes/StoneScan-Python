import torch
import torch.nn as nn
from torchvision import models
import os
import sys
import json
import subprocess
from pathlib import Path

# Fix for Windows stdout encoding issues during ONNX export
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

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


class DualOutputWrapper(nn.Module):
    """Wraps a RockClassifier to output both the 512-d embedding and logits.

    The output is a single concatenated tensor [embedding(512) | logits(N)]
    so that TFLite conversion stays simple (single output tensor).
    In the mobile app, slice output[:512] for the embedding and
    output[512:] for classification logits.
    """

    def __init__(self, rock_classifier: RockClassifier):
        super(DualOutputWrapper, self).__init__()
        # Copy the full backbone (ResNet18 with custom fc)
        self.backbone = rock_classifier.backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ---- Feature extraction (everything before fc) ----
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        embedding = torch.flatten(x, 1)          # [B, 512]

        # ---- Classification head ----
        logits = self.backbone.fc(embedding)      # [B, num_classes]

        # ---- Concatenate into single tensor ----
        return torch.cat([embedding, logits], dim=1)  # [B, 512 + num_classes]


# Encontra a raiz do projeto (onde esta o classes.json)
script_dir = Path(__file__).parent.parent
classes_json_path = script_dir / "classes.json"

if classes_json_path.exists():
    try:
        with open(classes_json_path, 'r', encoding='utf-8') as f:
            classes = json.load(f)
            NUM_CLASSES = len(classes)
            print(f"[OK] Carregadas {NUM_CLASSES} classes dinamicamente do classes.json")
    except Exception as e:
        print(f"[AVISO] Erro ao abrir classes.json ({e}). Usando fallback de 5 classes.")
        NUM_CLASSES = 5
else:
    print("[INFO] classes.json nao encontrado. Usando fallback de 5 classes.")
    NUM_CLASSES = 5

# Procura o modelo na pasta de resultados especificada ou na dataset
possible_model_paths = [
    script_dir / "results" / "best_model.pth",
    script_dir.parent / "resultado treinamento 08.26" / "results" / "best_model.pth",
    script_dir / 'dataset' / 'results' / 'best_model.pth'
]

caminho_modelo = None
for p in possible_model_paths:
    if p.exists():
        caminho_modelo = str(p)
        break

if not caminho_modelo:
    print("ERRO: best_model.pth não encontrado.")
    sys.exit(1)

print(f"Carregando pesos do modelo: {caminho_modelo}")
base_model = RockClassifier(num_classes=NUM_CLASSES) 

base_model.load_state_dict(torch.load(caminho_modelo, map_location=torch.device('cpu')))
base_model.eval()

# Wrap into dual-output model
model = DualOutputWrapper(base_model)
model.eval()

EMBEDDING_DIM = 512
print(f"[OK] Modelo dual-output criado. Saida: [{EMBEDDING_DIM} embedding + {NUM_CLASSES} logits] = {EMBEDDING_DIM + NUM_CLASSES} valores")

dummy_input = torch.randn(1, 3, 224, 224)

# Validate output shape
with torch.no_grad():
    test_output = model(dummy_input)
    assert test_output.shape == (1, EMBEDDING_DIM + NUM_CLASSES), \
        f"Shape inesperado: {test_output.shape}"
    print(f"[OK] Validacao do shape: {test_output.shape}")

onnx_path = str(script_dir / "best_model.onnx")
import torch.onnx.utils
torch.onnx.utils.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=14,
    input_names=['input'],
    output_names=['output']
)
print("Iniciando a conversao de ONNX para TFLite usando API do onnx2tf")
import numpy as np
_old_load = np.load
def safe_load(*a, **kw):
    try:
        return _old_load(*a, allow_pickle=True, **kw)
    except Exception:
        return np.zeros((1, 3, 224, 224), dtype=np.float32)
np.load = safe_load

try:
    import onnx2tf
    onnx2tf.convert(
        input_onnx_file_path=onnx_path,
        output_folder_path=str(script_dir / 'modelo_mobile'),
        non_verbose=True
    )
    print("Arquivo gerado na pasta modelo_mobile")
except Exception as e:
    print(f"Erro na conversão onnx2tf: {e}")