import torch
import torch.nn as nn
from torchvision import models
import os
import json
from pathlib import Path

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

caminho_modelo = str(script_dir / 'dataset' / 'results' / 'best_model.pth')

print(f"Carregando pesos do modelo: {caminho_modelo}")
model = RockClassifier(num_classes=NUM_CLASSES) 

model.load_state_dict(torch.load(caminho_modelo, map_location=torch.device('cpu')))
model.eval()
dummy_input = torch.randn(1, 3, 224, 224)

onnx_path = str(script_dir / "best_model.onnx")
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=18,
    input_names=['input'],
    output_names=['output']
)
print("Iniciando a conversao de ONNX para TFLite")
comando = f"onnx2tf -i {onnx_path} -o {str(script_dir / 'modelo_mobile')}"
os.system(comando)
print("Arquivo gerado")