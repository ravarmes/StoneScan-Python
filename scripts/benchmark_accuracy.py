import os
import time
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from torchvision import models, transforms
import tensorflow as tf
from tqdm import tqdm
import json

# ============================================================================
# CONFIGURAÇÃO E CARREGAMENTO
# ============================================================================

# Encontra a raiz do projeto (onde esta o classes.json)
script_dir = Path(__file__).parent.parent
classes_json_path = script_dir / "classes.json"

def load_class_mapping():
    if classes_json_path.exists():
        try:
            with open(classes_json_path, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
                print(f"[OK] Carregadas {len(mapping)} classes do classes.json para o benchmark")
                return mapping
        except Exception as e:
            print(f"[AVISO] Erro ao carregar classes.json ({e}). Usando fallback.")
    return {
        'g-03': 'Granito Branco Itaúnas',
        'm-02': 'Mármore Matarazzo',
        'q-01': 'Quartzito Perla',
        'q-02': 'Quartzito Wakanda',
        'q-03': 'Quartzito Verde Gaya'
    }

CLASS_MAPPING = load_class_mapping()
CLASSES = list(CLASS_MAPPING.keys())

PYTORCH_MODEL_PATH = str(script_dir / 'dataset' / 'results' / 'best_model.pth')
TFLITE_MODEL_PATH = str(script_dir / 'modelo_mobile' / 'best_model_float16.tflite')

IMAGE_SIZE = 224
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


class RockClassifier(torch.nn.Module):
    def __init__(self, num_classes: int):
        super(RockClassifier, self).__init__()
        self.backbone = models.resnet18(weights=None)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = torch.nn.Sequential(
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(num_features, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.3),
            torch.nn.Linear(256, num_classes)
        )
    def forward(self, x): return self.backbone(x)


def test_pytorch(model, image_paths, labels):
    print("\n[PyTorch] Iniciando inferência...")
    model.eval()
    correct = 0
    latencies = []
    
    with torch.no_grad():
        for img_path, label in tqdm(zip(image_paths, labels), total=len(labels)):
            try:
                img = Image.open(img_path).convert('RGB')
                img_tensor = preprocess(img).unsqueeze(0)
                
                start_time = time.time()
                output = model(img_tensor)
                latencies.append(time.time() - start_time)
                
                pred = torch.argmax(output, dim=1).item()
                if pred == label:
                    correct += 1
            except Exception as e:
                continue
                
    acc = (correct / len(labels)) * 100 if labels else 0
    avg_lat = np.mean(latencies) * 1000 if latencies else 0
    return acc, avg_lat

def test_tflite(tflite_path, image_paths, labels):
    if not os.path.exists(tflite_path):
        print(f"Aviso: Modelo TFLite não encontrado em {tflite_path}")
        return 0, 0

    print(f"\n[TFLite] Testando: {tflite_path}")
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    correct = 0
    latencies = []
    
    for img_path, label in tqdm(zip(image_paths, labels), total=len(labels)):
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = preprocess(img).unsqueeze(0).numpy()
            input_data = img_tensor.astype(np.float32)
            
            start_time = time.time()
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])
            latencies.append(time.time() - start_time)
            
            pred = np.argmax(output_data)
            if pred == label:
                correct += 1
        except Exception as e:
            continue
            
    acc = (correct / len(labels)) * 100 if labels else 0
    avg_lat = np.mean(latencies) * 1000 if latencies else 0
    return acc, avg_lat

# ============================================================================
# EXECUÇÃO PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    dataset_root = Path("dataset")
    image_paths = []
    labels = []
    
    # Busca recursiva para incluir as pastas '-a' (aplicadas)
    for idx, class_name in enumerate(CLASSES):
        # Procura tanto na pasta normal quanto na aplicada (-a)
        for folder in [dataset_root / class_name, dataset_root / f"{class_name}-a"]:
            if not folder.exists(): continue
            for img_file in folder.glob("*"):
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    image_paths.append(img_file)
                    labels.append(idx)

    if not image_paths:
        print("Erro: Nenhuma imagem encontrada. Verifique se a pasta 'dataset' contém as subpastas das classes.")
        exit()

    print(f"Total de imagens para teste: {len(image_paths)}")

    #Benchmark PyTorch
    print("Carregando modelo PyTorch...")
    pt_model = RockClassifier(len(CLASSES))
    if os.path.exists(PYTORCH_MODEL_PATH):
        pt_model.load_state_dict(torch.load(PYTORCH_MODEL_PATH, map_location='cpu'))
        pt_acc, pt_lat = test_pytorch(pt_model, image_paths, labels)
        pt_size = os.path.getsize(PYTORCH_MODEL_PATH) / (1024*1024)
    else:
        print(f"Modelo PyTorch não encontrado em {PYTORCH_MODEL_PATH}")
        pt_acc, pt_lat, pt_size = 0, 0, 0

    #Benchmark TFLite 
    tflite_results = []
    tflite_files = list(Path("modelo_mobile").rglob("*.tflite"))
    
    if not tflite_files:
        print("Aviso: Nenhum modelo TFLite encontrado na pasta 'modelo_mobile'.")
    
    for tflite_path in tflite_files:
        path_str = str(tflite_path)
        tf_acc, tf_lat = test_tflite(path_str, image_paths, labels)
        tf_size = os.path.getsize(path_str) / (1024*1024)
        tflite_results.append({
            'name': tflite_path.name,
            'acc': tf_acc,
            'lat': tf_lat,
            'size': tf_size
        })

    print("\n" + "="*75)
    print(f"{'MODELO':<35} | {'ACC (%)':<10} | {'LAT (ms)':<10} | {'TAM (MB)':<10}")
    print("-" * 75)
    

    if pt_acc > 0:
        print(f"{'PyTorch (Original FP32)':<35} | {pt_acc:<10.2f} | {pt_lat:<10.2f} | {pt_size:<10.2f}")
    
    for res in tflite_results:
        print(f"{res['name']:<35} | {res['acc']:<10.2f} | {res['lat']:<10.2f} | {res['size']:<10.2f}")
    print("="*75)
    
    for res in tflite_results:
        loss = pt_acc - res['acc']
        print(f"Perda de Precisão [{res['name']}]: {loss:.2f}%")
