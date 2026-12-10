<h1 align="center">
    <img alt="Fapes" src="assets/logo-fapes.png" width="300" />
    <img alt="Granimaster" src="assets/logo-granimaster.png" width="300" />
</h1>

<h3 align="center">
  StoneScan: Identificação Inteligente de Rochas Ornamentais
</h3>

<p align="center">Aplicativo de reconhecimento de rochas ornamentais utilizando inteligência artificial e visão computacional.</p>

<p align="center">
  <img alt="GitHub language count" src="https://img.shields.io/github/languages/count/ravarmes/StoneScan-Python?color=%2304D361">

  <a href="http://www.linkedin.com/in/rafael-vargas-mesquita">
    <img alt="Made by Rafael Vargas Mesquita" src="https://img.shields.io/badge/made%20by-Rafael%20Vargas%20Mesquita-%2304D361">
  </a>

  <img alt="License" src="https://img.shields.io/badge/license-MIT-%2304D361">

  <a href="https://github.com/ravarmes/StoneScan-Python/stargazers">
    <img alt="Stargazers" src="https://img.shields.io/github/stars/ravarmes/StoneScan-Python?style=social">
  </a>
</p>

## :page_with_curl: Sobre o Projeto <a name="-about"/></a>

O StoneScan é um aplicativo inovador que utiliza inteligência artificial para identificar rochas ornamentais através de fotografias tiradas por smartphones. Desenvolvido para atender tanto profissionais do setor quanto consumidores finais, o aplicativo emprega redes neurais avançadas para reconhecer e classificar diferentes tipos de rochas, como granitos e mármores, a partir de imagens de superfícies como pias, pisos e paredes.

O projeto é resultado de uma colaboração multidisciplinar entre estudantes de Sistemas de Informação e Técnico em Mineração, sob orientação docente. As informações sobre as rochas são baseadas em fontes autorizadas, incluindo o manual de rochas ornamentais do SindRochas e dados fornecidos por empresas parceiras do setor.

## :rock: Classes de Rochas <a name="-classes"/></a>

O modelo suporta mapeamento dinâmico de classes através do arquivo `classes.json`. As seguintes 8 classes de rochas ornamentais estão pré-mapeadas no projeto:

| Código da Pasta | Nome Comercial |
|-----------------|----------------|
| g-01            | Granito Cinza Castelo |
| g-03            | Granito Branco Itaúnas |
| g-04            | Granito Preto Via Láctea |
| m-01            | Mármore Arabescato Super White |
| m-02            | Mármore Matarazzo |
| q-01            | Quartzito Perla |
| q-02            | Quartzito Wakanda |
| q-03            | Quartzito Verde Gaya |

## :notebook_with_decorative_cover: Arquitetura do Sistema <a name="-architecture"/></a>

<img src="assets/architecture.png" width="700">

## :file_folder: Estrutura do Projeto <a name="-structure"/></a>

```
StoneScan-Python/
├── _amostras/                  # Pequeno conjunto de imagens de referência
├── assets/                     # Logos, figuras e centróides OOD
├── latex/                      # Fontes e figuras do artigo
├── modelo_mobile/              # Saída local da conversão (não versionada)
├── scripts/
│   ├── benchmark_accuracy.py
│   ├── export_to_tflite.py
│   ├── generate_embeddings.py
│   └── evaluation/
│       └── avaliar_teste_app.py
├── classes.json                # Mapeamento de pastas para classes
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── train_rock_classifier.py    # Script principal de treinamento
```

`dataset/`, `results/` e `venv/` são diretórios locais ignorados pelo Git. O dataset deve ser baixado separadamente; os resultados são gerados pelo treinamento e pela avaliação.

Após o treinamento, `scripts/export_to_tflite.py` procura primeiro `results/best_model.pth`, gera um ONNX intermediário na raiz e exporta os modelos TFLite para `modelo_mobile/`. O ONNX e a pasta de exportação são ignorados pelo Git. O benchmark depende desses arquivos gerados localmente.

## :gear: Características Técnicas <a name="-features"/></a>

### Modelo de Deep Learning
- **Arquitetura**: ResNet18 com Transfer Learning (pré-treinado no ImageNet)
- **Framework**: PyTorch
- **Validação**: K-Fold Cross-Validation estratificada (5 folds por padrão)
- **Otimização de Hiperparâmetros**: Grid Search

### Data Augmentation
- Random Resize Crop
- Flips horizontais e verticais
- Rotação aleatória
- Color Jitter (brilho, contraste, saturação)
- Affine transformations
- Gaussian Blur

### Métricas de Avaliação
- Acurácia
- Precisão, Recall e F1-Score
- Matriz de Confusão
- Cohen's Kappa

## :computer: Requisitos do Sistema <a name="-requirements"/></a>

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+
- NumPy, Pandas, Pillow e pillow-heif
- scikit-learn
- Matplotlib, Seaborn
- tqdm
- TensorFlow para executar e converter modelos TFLite

GPU com suporte CUDA é recomendada para treinamento mais rápido.

## :rocket: Como Executar <a name="-how-to-run"/></a>

### 1. Clone o repositório:
```bash
git clone https://github.com/ravarmes/StoneScan-Python.git
cd StoneScan-Python
```

### 2. Crie um ambiente virtual (recomendado):
```bash
python -m venv venv
```

No Windows PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

No macOS/Linux:
```bash
source venv/bin/activate
```

### 3. Instale as dependências:
```bash
python -m pip install -r requirements.txt
```

### 4. Baixe o dataset do Kaggle:

O dataset de imagens está hospedado no Kaggle. Você pode baixá-lo de duas formas:

**Opção A - Via Kaggle API (recomendado):**
```bash
# Instale a API do Kaggle (se ainda não tiver)
pip install kaggle

# Configure suas credenciais do Kaggle (~/.kaggle/kaggle.json)
# Veja: https://github.com/Kaggle/kaggle-api#api-credentials

# Baixe e extraia o dataset
kaggle datasets download -d ravarmes2/stonescan -p dataset/ --unzip
```

**Opção B - Download manual:**
1. Acesse: https://www.kaggle.com/datasets/ravarmes2/stonescan
2. Clique em "Download"
3. Extraia o conteúdo para a pasta `dataset/`

Após o download, a estrutura deve ficar:
```
dataset/
├── g-03/   # imagens de Granito Branco Itaúnas
├── m-02/   # imagens de Mármore Matarazzo
├── q-01/   # imagens de Quartzito Perla
├── q-02/   # imagens de Quartzito Wakanda
└── q-03/   # imagens de Quartzito Verde Gaya
```

### 5. Execute o treinamento:
```bash
# Treinamento padrão com validação cruzada
python train_rock_classifier.py

# Treinamento com Fine-Tuning do backbone (recomendado para melhor precisão)
python train_rock_classifier.py --fine-tune

# Sem Precisão Mista (AMP) se não possuir suporte
python train_rock_classifier.py --no-amp

# Especificando parâmetros customizados
python train_rock_classifier.py --epochs 50 --batch-size 32 --learning-rate 0.0005
```

### 6. Exportar e comparar os modelos móveis

Após o treinamento, gere os modelos TFLite e execute o benchmark:

```bash
python scripts/export_to_tflite.py
python scripts/benchmark_accuracy.py
```

### Avaliar o modelo do aplicativo

O script `scripts/evaluation/avaliar_teste_app.py` compara as predições do modelo TFLite e do detector OOD com imagens organizadas em subpastas por classe. As imagens de teste não fazem parte deste repositório.

No workspace local, o script usa por padrão as pastas `Teste app/` e `StoneScan-ReactNative/` como irmãs de `StoneScan-Python/`. Para informar caminhos diferentes:

```bash
python scripts/evaluation/avaliar_teste_app.py \
  --test-dir "../Teste app" \
  --model-path "../StoneScan-ReactNative/assets/best_model_float16.tflite" \
  --centroids-path "../StoneScan-ReactNative/assets/rock_centroids.json"
```

Esse exemplo usa continuações de linha do Bash. No PowerShell, execute em uma linha:

```powershell
python scripts/evaluation/avaliar_teste_app.py --test-dir "..\Teste app" --model-path "..\StoneScan-ReactNative\assets\best_model_float16.tflite" --centroids-path "..\StoneScan-ReactNative\assets\rock_centroids.json"
```

O diretório de imagens de teste não é distribuído no repositório. Os caminhos também podem ser informados com `--test-dir`, `--model-path` e `--centroids-path` quando os repositórios não estiverem lado a lado. Os relatórios são gravados em `results/app-test/` por padrão, dentro do diretório local ignorado pelo Git.

## :whale: Execução via Docker Compose (Recomendado) <a name="-docker"/></a>

Para garantir um ambiente de treinamento reproduzível e evitar incompatibilidades de comandos entre Windows e Linux, utilize o Docker Compose:

### 1. Construir a Imagem:
```bash
docker compose build
```

### 2. Rodar o Container:
O comando mapeia a sua pasta atual para dentro do contêiner e configura o acesso à GPU/CPU de forma idêntica no Windows e no Linux:

*   **Computadores com GPU**:
    ```bash
    docker compose run --rm train
    ```
*   **Computadores sem GPU**:
    ```bash
    docker compose run --rm train-cpu
    ```

Após entrar no console do contêiner, você poderá rodar o treinamento e a conversão normalmente:
```bash
# Para testar o ambiente
python train_rock_classifier.py --dry-run

# Para treinar
python train_rock_classifier.py --fine-tune
```

## :bar_chart: Resultados <a name="-results"/></a>


Após o treinamento, os seguintes arquivos são gerados na pasta `results/`:

| Arquivo | Descrição |
|---------|-----------|
| `confusion_matrix.png` | Matriz de confusão do modelo |
| `learning_curves.png` | Gráficos de loss e acurácia por época |
| `classification_report.txt` | Relatório detalhado com métricas por classe |
| `best_model.pth` | Pesos do melhor modelo treinado |
| `training_config.json` | Configurações utilizadas no treinamento |
| `grid_search_results.csv` | Resultados do Grid Search (se executado) |

## :page_facing_up: Licença <a name="-license"/></a>

Este projeto está sob a licença MIT. Consulte o arquivo [LICENSE](LICENSE) para mais detalhes.

---

<p align="center">
  Feito com :purple_heart: por Rafael Vargas Mesquita
</p>