# -*- coding: utf-8 -*-
"""
Script de Avaliação de Imagens de Teste (Teste app)
===================================================

Avalia as imagens da pasta 'Teste app' utilizando o modelo TFLite e a
camada de detecção Out-of-Domain (OOD) utilizados no aplicativo Stone Scan.

Gera:
- Matriz de confusão (valores absolutos e normalizada)
- Matriz do pipeline completo do app (incluindo 'Fora do domínio')
- Relatório estatístico detalhado (Acurácia, Precisão, Recall, F1-Score, Kappa)
- Gráfico da distribuição de similaridades de cosseno por classe vs threshold
- Exportação completa das predições em CSV e relatório em TXT
"""

import argparse
import sys
import csv
import json
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pillow_heif

# Suporte a imagens HEIC/HEIF
pillow_heif.register_heif_opener()

# Configuração de encoding no Windows
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ============================================================================
# CONFIGURAÇÕES E CONSTANTES
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent

DEFAULT_TEST_DIR = WORKSPACE_ROOT / "Teste app"
DEFAULT_TFLITE_PATH = (
    WORKSPACE_ROOT
    / "StoneScan-ReactNative"
    / "assets"
    / "best_model_float16.tflite"
)
DEFAULT_CENTROIDS_PATH = (
    WORKSPACE_ROOT
    / "StoneScan-ReactNative"
    / "assets"
    / "rock_centroids.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "app-test"

IMAGE_EXTENSIONS = {'.heic', '.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}

# Mapeamento do nome da pasta em 'Teste app' para a classe oficial do modelo
FOLDER_TO_CLASS = {
    'CINZA CASTELO': 'Granito Cinza Castelo',
    'ITAUNAS': 'Granito Branco Itaúnas',
    'GRANITO PRETO VIA LÁCTEA_': 'Granito Preto Via Láctea',
    'MATARAZZO': 'Mármore Matarazzo',
    'MÁRMORE ARABESCATO': 'Mármore Arabescato Super White',
    'PERLA': 'Quartzito Perla',
    'QUARTZITO CINZA WAKANDA': 'Quartzito Wakanda',
    'VERDE GAYA': 'Quartzito Verde Gaya',
    'CRISTAL': 'Cristal (Não cadastrada)'
}

# ============================================================================
# FUNÇÕES DE PROCESSAMENTO E DOMÍNIO
# ============================================================================

def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))

class DomainChecker:
    """Implementa a exata lógica de verificação de domínio do embeddingService.js do app."""
    def __init__(self, centroids_data: dict):
        self.threshold = float(centroids_data.get('threshold', 0.78))
        self.classes = centroids_data.get('classes', [])
        self.centroids = centroids_data.get('centroids', [])

    def check(self, embedding: np.ndarray):
        emb_norm = l2_normalize(embedding)
        max_similarity = -1.0
        best_class_idx = 0

        for i, class_entry in enumerate(self.centroids):
            c_arr = np.array(class_entry, dtype=np.float32)
            if c_arr.ndim == 2:
                # Múltiplos protótipos por classe
                for proto in c_arr:
                    sim = cosine_similarity(emb_norm, proto)
                    if sim > max_similarity:
                        max_similarity = sim
                        best_class_idx = i
            else:
                sim = cosine_similarity(emb_norm, c_arr)
                if sim > max_similarity:
                    max_similarity = sim
                    best_class_idx = i

        return {
            'in_domain': max_similarity >= self.threshold,
            'max_similarity': max_similarity,
            'best_class': self.classes[best_class_idx] if best_class_idx < len(self.classes) else "Desconhecida",
            'threshold': self.threshold
        }

def preprocess_image(image_path: Path, image_size: int = 224) -> np.ndarray:
    """Preserva a proporção, redimensiona o menor lado para 256 e recorta ao centro."""
    img = Image.open(image_path).convert('RGB')
    width, height = img.size
    resize_scale = 256 / min(width, height)
    resized_width = 256 if width <= height else int(width * resize_scale)
    resized_height = 256 if height <= width else int(height * resize_scale)
    img = img.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    left = round((resized_width - image_size) / 2)
    top = round((resized_height - image_size) / 2)
    img = img.crop((left, top, left + image_size, top + image_size))
    data = np.array(img, dtype=np.float32) / 255.0
    
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = (data - mean) / std
    return np.expand_dims(normalized, axis=0).astype(np.float32)

# ============================================================================
# FUNÇÕES DE PLOTAGEM COM MATPLOTLIB PURO
# ============================================================================

def plot_heatmap(matrix, row_labels, col_labels, title, xlabel, ylabel, output_path, fmt='d', cmap='Blues', cbar_label=''):
    fig, ax = plt.subplots(figsize=(max(8.5, len(col_labels) * 1.15), max(6.5, len(row_labels) * 0.95)))
    im = ax.imshow(matrix, cmap=cmap, aspect='auto')
    
    cbar = fig.colorbar(im, ax=ax)
    if cbar_label:
        cbar.set_label(cbar_label, rotation=90, labelpad=12, fontweight='bold')
    
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=9, fontweight='medium')
    ax.set_yticklabels(row_labels, fontsize=9, fontweight='medium')
    
    max_val = matrix.max() if matrix.size > 0 else 1.0
    thresh = max_val / 2.0 if max_val > 0 else 1.0

    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            val = matrix[i, j]
            text_str = f"{val:.1f}%" if fmt == '.1f' else str(int(val))
            color = "white" if val > thresh else "black"
            ax.text(j, i, text_str, ha="center", va="center", color=color, fontsize=10, fontweight='bold')
            
    ax.set_title(title, fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel(xlabel, fontsize=10, fontweight='bold', labelpad=8)
    ax.set_ylabel(ylabel, fontsize=10, fontweight='bold', labelpad=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

def plot_boxplot(sim_data, labels, threshold, title, output_path):
    fig, ax = plt.subplots(figsize=(11, 6))
    data_list = [sim_data[lbl] for lbl in labels]
    bp = ax.boxplot(data_list, patch_artist=True, tick_labels=labels)
    
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(labels), 1)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.axhline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold OOD ({threshold})')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=15)
    ax.set_ylabel('Similaridade de Cosseno', fontsize=10, fontweight='bold')
    ax.set_xlabel('Material', fontsize=10, fontweight='bold')
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.grid(axis='y', linestyle=':', alpha=0.7)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

# ============================================================================
# EXECUÇÃO DO TESTE
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Avalia o modelo do app com imagens organizadas por classe."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=DEFAULT_TEST_DIR,
        help="Pasta local com subpastas de imagens por classe.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_TFLITE_PATH,
        help="Caminho para o modelo TFLite do aplicativo.",
    )
    parser.add_argument(
        "--centroids-path",
        type=Path,
        default=DEFAULT_CENTROIDS_PATH,
        help="Caminho para o JSON de centróides OOD do aplicativo.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Pasta onde os relatórios serão gravados.",
    )
    return parser.parse_args()


def run_evaluation(
    test_dir: Path,
    model_path: Path,
    centroids_path: Path,
    output_dir: Path,
) -> None:
    print("=" * 80)
    print("   STONE SCAN - AVALIAÇÃO DE IMAGENS DE TESTE DO MODELO DO APP")
    print("=" * 80)

    # 1. Carregar Modelo TFLite
    if not model_path.is_file():
        print(f"[ERRO] Modelo TFLite não encontrado em: {model_path}")
        sys.exit(1)
    
    print(f"[1/4] Carregando modelo TFLite: {model_path.name}")
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
    except Exception:
        from ai_edge_litert.interpreter import Interpreter
        interpreter = Interpreter(model_path=str(model_path))

    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    in_idx = input_details[0]['index']
    out_idx = output_details[0]['index']

    # 2. Carregar Centróides OOD
    if not centroids_path.is_file():
        print(f"[ERRO] Arquivo de centróides não encontrado em: {centroids_path}")
        sys.exit(1)

    print(f"[2/4] Carregando base de centróides OOD: {centroids_path.name}")
    with open(centroids_path, 'r', encoding='utf-8') as f:
        centroids_data = json.load(f)
    
    domain_checker = DomainChecker(centroids_data)
    model_classes = centroids_data.get('classes', [
        'Granito Cinza Castelo',
        'Granito Branco Itaúnas',
        'Granito Preto Via Láctea',
        'Mármore Arabescato Super White',
        'Mármore Matarazzo',
        'Quartzito Perla',
        'Quartzito Wakanda',
        'Quartzito Verde Gaya'
    ])
    print(f"      Classes registradas no modelo ({len(model_classes)}): {', '.join(model_classes)}")
    print(f"      Limiar de detecção OOD: {domain_checker.threshold}")

    # 3. Localizar imagens em 'Teste app'
    if not test_dir.is_dir():
        print(f"[ERRO] Pasta de imagens de teste não encontrada em: {test_dir}")
        sys.exit(1)

    print(f"\n[3/4] Mapeando arquivos em '{test_dir.name}'...")
    all_files = []
    skipped_prints = 0
    empty_folders = []

    for folder in sorted(test_dir.iterdir()):
        if not folder.is_dir():
            continue
        folder_name = folder.name
        expected_class = FOLDER_TO_CLASS.get(folder_name, folder_name)
        folder_files = []

        for file_path in folder.rglob('*'):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                if 'PS-TESTE' in str(file_path).upper() or 'PÓS-TESTE' in str(file_path).upper() or file_path.name.upper().startswith('PRINT'):
                    skipped_prints += 1
                    continue
                folder_files.append((folder_name, expected_class, file_path))

        if not folder_files:
            empty_folders.append(folder_name)
        else:
            all_files.extend(folder_files)

    print(f"      Total de imagens de rochas encontradas: {len(all_files)}")
    if not all_files:
        print(f"[ERRO] Nenhuma imagem compatível encontrada em: {test_dir}")
        sys.exit(1)
    if skipped_prints > 0:
        print(f"      Capturas de tela / prints do app ignorados: {skipped_prints}")
    if empty_folders:
        print(f"      Pastas sem imagens nesta rodada (0 imagens): {', '.join(empty_folders)}")

    # 4. Inferência
    print(f"\n[4/4] Executando inferência e análise das {len(all_files)} imagens...")
    records = []
    
    for folder_name, expected_class, img_path in all_files:
        try:
            tensor = preprocess_image(img_path)
            interpreter.set_tensor(in_idx, tensor)
            interpreter.invoke()
            output_tensor = interpreter.get_tensor(out_idx)[0] # Shape (520,)

            # Dual-Output: 512 embeddings + 8 logits
            embedding = output_tensor[:512]
            logits = output_tensor[512:]

            # Checagem de Domínio
            domain_res = domain_checker.check(embedding)
            in_domain = domain_res['in_domain']
            sim = domain_res['max_similarity']

            # Softmax
            exp_scores = np.exp(logits - np.max(logits))
            probs = exp_scores / np.sum(exp_scores)
            pred_idx = int(np.argmax(logits))
            pred_class = model_classes[pred_idx] if pred_idx < len(model_classes) else "Desconhecida"
            confidence = float(probs[pred_idx]) * 100.0

            # Predição final do app (se fora do domínio, o app barra e exibe "Fora do domínio")
            app_result = pred_class if in_domain else "Fora do domínio"

            # Avaliação de acerto
            if expected_class == 'Cristal (Não cadastrada)':
                is_correct_raw = False
                is_correct_app = (app_result == "Fora do domínio")  # App acertou ao rejeitar
            else:
                is_correct_raw = (pred_class == expected_class)
                is_correct_app = (app_result == expected_class)

            records.append({
                'arquivo': img_path.name,
                'caminho_relativo': str(img_path.relative_to(test_dir)),
                'pasta_origem': folder_name,
                'classe_real': expected_class,
                'classe_predita_bruta': pred_class,
                'confianca_bruta_pct': round(confidence, 2),
                'similaridade_cosseno': round(sim, 4),
                'status_dominio': 'Dentro do Domínio' if in_domain else 'Fora do Domínio',
                'resultado_final_app': app_result,
                'acerto_classificacao_bruta': 'SIM' if is_correct_raw else 'NAO',
                'acerto_pipeline_app': 'CORRETO' if is_correct_app else ('REJEITADA_OOD' if not in_domain and expected_class != 'Cristal (Não cadastrada)' else 'ERRO')
            })
        except Exception as e:
            print(f"      [AVISO] Falha ao processar {img_path.name}: {e}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Salva CSV com os detalhes usando o módulo csv nativo
    csv_path = output_dir / "detalhamento_predicoes.csv"
    if records:
        fieldnames = list(records[0].keys())
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    print(f"\n[OK] Detalhamento salvo em CSV: {csv_path}")

    # ========================================================================
    # RELATÓRIOS E MATRIZES DE CONFUSÃO
    # ========================================================================
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, cohen_kappa_score

    # Filtrar apenas as classes cadastradas no treinamento (exclui Cristal para a matriz clássica)
    known_records = [r for r in records if r['classe_real'] != 'Cristal (Não cadastrada)']
    y_true = [r['classe_real'] for r in known_records]
    y_pred = [r['classe_predita_bruta'] for r in known_records]

    # Classes testadas e preditas (preservando a ordem oficial do modelo)
    tested_classes = [c for c in model_classes if c in set(y_true)]
    eval_labels = [c for c in model_classes if (c in set(y_true) or c in set(y_pred))]

    cm = confusion_matrix(y_true, y_pred, labels=eval_labels)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_norm = np.where(cm.sum(axis=1)[:, np.newaxis] > 0,
                           cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100.0,
                           0.0)

    acc_raw = accuracy_score(y_true, y_pred) * 100.0 if y_true else 0.0
    kappa_raw = cohen_kappa_score(y_true, y_pred) if y_true else 0.0
    clf_rep_txt = classification_report(y_true, y_pred, labels=tested_classes, zero_division=0)

    # Plot 1: Matriz de Confusão Pura (Absoluta)
    cm_path = output_dir / "matriz_confusao.png"
    plot_heatmap(
        matrix=cm,
        row_labels=eval_labels,
        col_labels=eval_labels,
        title=f'Matriz de Confusão - Classificação Pura (TFLite)\nAcurácia: {acc_raw:.2f}% | Kappa: {kappa_raw:.4f}',
        xlabel='Classe Predita pelo Modelo',
        ylabel='Classe Real (Pasta de Teste)',
        output_path=cm_path,
        fmt='d',
        cmap='Blues',
        cbar_label='Número de Amostras'
    )

    # Plot 2: Matriz Normalizada (%)
    cm_norm_path = output_dir / "matriz_confusao_normalizada.png"
    plot_heatmap(
        matrix=cm_norm,
        row_labels=eval_labels,
        col_labels=eval_labels,
        title=f'Matriz de Confusão Normalizada (%) - Classificação Pura\nAcurácia Geral: {acc_raw:.2f}%',
        xlabel='Classe Predita pelo Modelo',
        ylabel='Classe Real (Pasta de Teste)',
        output_path=cm_norm_path,
        fmt='.1f',
        cmap='Greens',
        cbar_label='Recall / Sensibilidade (%)'
    )

    # Plot 3: Matriz Completa do Pipeline do App (com Fora do Domínio e Cristal)
    real_classes = {r['classe_real'] for r in records}
    all_rows = [name for name in model_classes if name in real_classes]
    all_rows.extend(sorted(real_classes.difference(model_classes)))
    all_cols = list(model_classes) + ['Fora do domínio']
    
    cm_app = np.zeros((len(all_rows), len(all_cols)), dtype=int)
    row_map = {name: i for i, name in enumerate(all_rows)}
    col_map = {name: j for j, name in enumerate(all_cols)}

    for r in records:
        i = row_map[r['classe_real']]
        j = col_map[r['resultado_final_app']]
        cm_app[i, j] += 1

    cm_app_path = output_dir / "matriz_confusao_pipeline_app.png"
    plot_heatmap(
        matrix=cm_app,
        row_labels=all_rows,
        col_labels=all_cols,
        title='Matriz de Confusão Completa - Pipeline do Aplicativo\n(Com Detector Out-of-Domain / Rejeição Ativado)',
        xlabel='Resultado Exibido pelo Aplicativo',
        ylabel='Classe Real / Material',
        output_path=cm_app_path,
        fmt='d',
        cmap='YlGnBu',
        cbar_label='Número de Amostras'
    )

    # Plot 4: Distribuição de Similaridades de Cosseno (OOD)
    sim_data = defaultdict(list)
    for r in records:
        sim_data[r['classe_real']].append(r['similaridade_cosseno'])

    sim_path = output_dir / "distribuicao_similaridade_ood.png"
    plot_boxplot(
        sim_data=sim_data,
        labels=all_rows,
        threshold=domain_checker.threshold,
        title='Distribuição da Similaridade de Cosseno com Centróides por Material\n(Abaixo da linha vermelha = Fora do Domínio)',
        output_path=sim_path
    )

    # 4. Geração de Relatório Textual
    rep_lines = []
    rep_lines.append("=" * 80)
    rep_lines.append("RELATÓRIO DE AVALIAÇÃO - STONE SCAN (TESTE APP)")
    rep_lines.append("=" * 80)
    rep_lines.append(f"Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    rep_lines.append(f"Modelo TFLite: {model_path.name}")
    rep_lines.append(f"Limiar de Domínio OOD: {domain_checker.threshold}")
    rep_lines.append(f"Total de Amostras de Imagem Testadas: {len(records)}")
    if skipped_prints > 0:
        rep_lines.append(f"Capturas de Tela (Prints do App) Ignoradas: {skipped_prints}")
    if empty_folders:
        rep_lines.append(f"Pastas sem imagens nesta rodada: {', '.join(empty_folders)}")
    rep_lines.append("")
    rep_lines.append("1. RESULTADOS GERAIS (CLASSES CADASTRADAS NO TREINAMENTO)")
    rep_lines.append("-" * 80)
    rep_lines.append(f"Total de Amostras: {len(known_records)}")
    n_correct = sum(1 for r in known_records if r['acerto_classificacao_bruta'] == 'SIM')
    rep_lines.append(f"Acurácia Geral:    {acc_raw:.2f}% ({n_correct}/{len(known_records)} corretas)")
    rep_lines.append(f"Índice Kappa:      {kappa_raw:.4f}")
    rep_lines.append("")
    rep_lines.append("Detalhamento por Classe (Classification Report):")
    rep_lines.append(clf_rep_txt)
    rep_lines.append("")
    rep_lines.append("2. ANÁLISE DO PIPELINE DO APP (COM FILTRO OUT-OF-DOMAIN ATIVADO)")
    rep_lines.append("-" * 80)
    rep_lines.append(f"{'Material':<32} | {'Amostras':<8} | {'Dentro Dom.':<11} | {'Fora Dom.':<10} | {'Sim. Média':<10}")
    rep_lines.append("-" * 80)

    for mat in all_rows:
        sub = [r for r in records if r['classe_real'] == mat]
        n_tot = len(sub)
        n_in = sum(1 for r in sub if r['status_dominio'] == 'Dentro do Domínio')
        n_out = sum(1 for r in sub if r['status_dominio'] == 'Fora do Domínio')
        sim_avg = np.mean([r['similaridade_cosseno'] for r in sub]) if sub else 0.0
        rep_lines.append(f"{mat:<32} | {n_tot:<8} | {n_in:<11} | {n_out:<10} | {sim_avg:<10.3f}")

    rep_lines.append("-" * 80)
    rep_lines.append("")
    rep_lines.append("3. OBSERVAÇÃO SOBRE A ROCHA 'CRISTAL'")
    rep_lines.append("-" * 80)
    cristal_sub = [r for r in records if r['classe_real'] == 'Cristal (Não cadastrada)']
    if cristal_sub:
        c_in = sum(1 for r in cristal_sub if r['status_dominio'] == 'Dentro do Domínio')
        c_out = sum(1 for r in cristal_sub if r['status_dominio'] == 'Fora do Domínio')
        rep_lines.append(f"Total de amostras de Cristal: {len(cristal_sub)}")
        rep_lines.append(f"- Bloqueadas pelo detector OOD (Fora do domínio): {c_out} ({c_out/len(cristal_sub)*100:.1f}%)")
        rep_lines.append(f"- Que passaram pelo limiar OOD: {c_in} ({c_in/len(cristal_sub)*100:.1f}%)")
        rep_lines.append("  Destas que passaram, as predições forçadas do modelo foram:")
        cristal_preds = defaultdict(int)
        for r in cristal_sub:
            if r['status_dominio'] == 'Dentro do Domínio':
                cristal_preds[r['classe_predita_bruta']] += 1
        for pred, count in sorted(cristal_preds.items(), key=lambda x: -x[1]):
            rep_lines.append(f"    * {pred}: {count} amostras")
        rep_lines.append("\nNota: O material 'Cristal' não faz parte das 8 classes em que o modelo foi treinado.")
        rep_lines.append("O aplicativo corretamente classifica grande parte como 'Fora do domínio'.")

    rep_content = "\n".join(rep_lines)
    txt_path = output_dir / "relatorio_metricas.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(rep_content)

    print(f"[OK] Relatório completo em texto salvo em: {txt_path}")
    print(f"[OK] Imagens salvas em:")
    print(f"     - {cm_path}")
    print(f"     - {cm_norm_path}")
    print(f"     - {cm_app_path}")
    print(f"     - {sim_path}")

    # Exibe resumo no console
    print("\n" + rep_content)

if __name__ == '__main__':
    args = parse_args()
    run_evaluation(
        test_dir=args.test_dir.expanduser().resolve(),
        model_path=args.model_path.expanduser().resolve(),
        centroids_path=args.centroids_path.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
    )
