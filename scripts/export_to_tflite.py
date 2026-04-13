import torch
import torch.nn as nn
from torchvision import models
import os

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


NUM_CLASSES = 5 
caminho_modelo = 'dataset/results/best_model.pth'

model = RockClassifier(num_classes=NUM_CLASSES) 

model.load_state_dict(torch.load(caminho_modelo, map_location=torch.device('cpu')))
model.eval()
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "best_model.onnx",
    export_params=True,
    opset_version=18,
    input_names=['input'],
    output_names=['output']
)
print("Iniciando a conversão de ONNX para TFLite")
comando = "onnx2tf -i best_model.onnx -o modelo_mobile"
os.system(comando)
print("Arquivo gerado")