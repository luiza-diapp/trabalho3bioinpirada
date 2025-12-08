import os
import re
import pandas as pd
import numpy as np
from pathlib import Path

def parse_result_file(filepath):
    """Extrai métricas de TODAS as execuções em um arquivo concatenado."""
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Extrai número de detectores e raio do nome do arquivo
    filename = os.path.basename(filepath)
    match = re.search(r'nsa-det(\d+)-radius([\d.]+)\.txt', filename)
    if not match:
        return []
    
    num_detectors = int(match.group(1))
    self_radius = float(match.group(2))
    
    # Divide o conteúdo em execuções individuais
    # Cada execução começa com "Initial dataset info:" ou "[NSA] Self samples"
    # e termina antes da próxima ou no final do arquivo
    
    # Busca por padrões que indicam início de uma nova execução
    execution_pattern = r'\[NSA\] Self samples'
    splits = re.split(f'(?={execution_pattern})', content)
    
    executions = []
    for execution_text in splits:
        if not execution_text.strip():
            continue
            
        metrics = {}
        metrics['num_detectors'] = num_detectors
        metrics['self_radius'] = self_radius
        
        # Extrai número de detectores gerados
        match = re.search(r'\[NSA\] Total detectors generated: (\d+)', execution_text)
        if match:
            metrics['detectors_generated'] = int(match.group(1))
        
        # Extrai estatísticas de raio dos detectores
        match = re.search(r'Radius stats -> mean: ([\d.]+), min: ([\d.]+), max: ([\d.]+)', execution_text)
        if match:
            metrics['radius_mean'] = float(match.group(1))
            metrics['radius_min'] = float(match.group(2))
            metrics['radius_max'] = float(match.group(3))
        
        # Extrai matriz de confusão
        cm_match = re.search(r'\[NSA\] Confusion Matrix.*?\n\[\[\s*(\d+)\s+(\d+)\]\s*\[\s*(\d+)\s+(\d+)\]\]', execution_text, re.DOTALL)
        if cm_match:
            tn, fp, fn, tp = map(int, cm_match.groups())
            metrics['TN'] = tn
            metrics['FP'] = fp
            metrics['FN'] = fn
            metrics['TP'] = tp
            
            # Calcula métricas derivadas
            total = tn + fp + fn + tp
            metrics['accuracy'] = (tp + tn) / total if total > 0 else 0
            metrics['precision_class0'] = tn / (tn + fn) if (tn + fn) > 0 else 0
            metrics['recall_class0'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['precision_class1'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            metrics['recall_class1'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics['f1_class0'] = 2 * metrics['precision_class0'] * metrics['recall_class0'] / (metrics['precision_class0'] + metrics['recall_class0']) if (metrics['precision_class0'] + metrics['recall_class0']) > 0 else 0
            metrics['f1_class1'] = 2 * metrics['precision_class1'] * metrics['recall_class1'] / (metrics['precision_class1'] + metrics['recall_class1']) if (metrics['precision_class1'] + metrics['recall_class1']) > 0 else 0
            metrics['FPR'] = fp / (fp + tn) if (fp + tn) > 0 else 0
            metrics['TPR'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Extrai tempo total
        time_match = re.search(r'\[NSA\] Total time taken: ([\d.]+) seconds', execution_text)
        if time_match:
            metrics['time_seconds'] = float(time_match.group(1))
        
        # Só adiciona se tiver pelo menos as métricas principais
        if 'accuracy' in metrics and 'time_seconds' in metrics:
            executions.append(metrics)
    
    return executions

def aggregate_results(results_dir='results', output_csv='aggregated_results.csv'):
    """Agrega resultados de múltiplas execuções e calcula média/desvio."""
    
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"Diretório {results_dir} não encontrado!")
        return
    
    # Lista todos os arquivos de resultado
    result_files = list(results_path.glob('nsa-det*.txt'))
    print(f"Encontrados {len(result_files)} arquivos de resultado")
    
    # Extrai métricas de cada arquivo (que pode conter múltiplas execuções)
    all_metrics = []
    for filepath in result_files:
        try:
            executions = parse_result_file(filepath)
            if executions:
                all_metrics.extend(executions)
                print(f"{filepath.name}: {len(executions)} execuções encontradas")
            else:
                print(f"{filepath.name}: AVISO - nenhuma execução completa encontrada")
        except Exception as e:
            print(f"Erro ao processar {filepath}: {e}")
    
    if not all_metrics:
        print("Nenhuma métrica extraída!")
        return
    
    print(f"\nTotal de execuções individuais extraídas: {len(all_metrics)}")
    
    # Cria DataFrame com todos os resultados
    df = pd.DataFrame(all_metrics)
    
    # Adiciona ID de execução por configuração
    df['run_id'] = df.groupby(['num_detectors', 'self_radius']).cumcount() + 1
    
    # Salva resultados individuais primeiro
    df.to_csv('individual_results.csv', index=False, float_format='%.6f')
    print(f"Resultados individuais salvos em: individual_results.csv")
    
    # Verifica quantas execuções cada configuração tem
    run_counts = df.groupby(['num_detectors', 'self_radius']).size().reset_index(name='actual_runs')
    print("\nNúmero de execuções por configuração:")
    print(run_counts.to_string(index=False))
    
    # Agrupa por configuração (num_detectors, self_radius) e calcula estatísticas
    group_cols = ['num_detectors', 'self_radius']
    
    # Colunas para agregar
    agg_cols = [col for col in df.columns if col not in group_cols + ['run_id']]
    
    # Calcula média e desvio padrão
    agg_dict = {}
    for col in agg_cols:
        if col in df.columns:
            agg_dict[f'{col}_mean'] = (col, 'mean')
            agg_dict[f'{col}_std'] = (col, 'std')
            agg_dict[f'{col}_min'] = (col, 'min')
            agg_dict[f'{col}_max'] = (col, 'max')
    
    df_agg = df.groupby(group_cols).agg(**agg_dict).reset_index()
    
    # Adiciona contagem de execuções por configuração
    df_counts = df.groupby(group_cols).size().reset_index(name='num_runs')
    df_final = df_agg.merge(df_counts, on=group_cols)
    
    # Reordena colunas
    first_cols = ['num_detectors', 'self_radius', 'num_runs']
    other_cols = [col for col in df_final.columns if col not in first_cols]
    df_final = df_final[first_cols + sorted(other_cols)]
    
    # Salva CSV agregado
    df_final.to_csv(output_csv, index=False, float_format='%.6f')
    print(f"\nResultados agregados salvos em: {output_csv}")
    print(f"Total de configurações: {len(df_final)}")
    
    # Imprime resumo detalhado
    print("\n" + "="*100)
    print("RESUMO DOS RESULTADOS")
    print("="*100)
    
    summary_cols = ['num_detectors', 'self_radius', 'num_runs', 
                    'accuracy_mean', 'accuracy_std',
                    'precision_class1_mean', 'precision_class1_std',
                    'recall_class1_mean', 'recall_class1_std',
                    'f1_class1_mean', 'f1_class1_std',
                    'time_seconds_mean', 'time_seconds_std']
    
    # Filtra apenas colunas que existem
    summary_cols = [col for col in summary_cols if col in df_final.columns]
    
    print(df_final[summary_cols].to_string(index=False))
    
    # Estatísticas gerais
    print("\n" + "="*100)
    print("ESTATÍSTICAS GERAIS")
    print("="*100)
    print(f"Melhor acurácia: {df_final['accuracy_mean'].max():.4f} (detectores={df_final.loc[df_final['accuracy_mean'].idxmax(), 'num_detectors']:.0f}, raio={df_final.loc[df_final['accuracy_mean'].idxmax(), 'self_radius']:.2f})")
    print(f"Melhor F1 (classe 1): {df_final['f1_class1_mean'].max():.4f} (detectores={df_final.loc[df_final['f1_class1_mean'].idxmax(), 'num_detectors']:.0f}, raio={df_final.loc[df_final['f1_class1_mean'].idxmax(), 'self_radius']:.2f})")
    print(f"Melhor recall (classe 1): {df_final['recall_class1_mean'].max():.4f} (detectores={df_final.loc[df_final['recall_class1_mean'].idxmax(), 'num_detectors']:.0f}, raio={df_final.loc[df_final['recall_class1_mean'].idxmax(), 'self_radius']:.2f})")
    print(f"Tempo médio mínimo: {df_final['time_seconds_mean'].min():.2f}s (detectores={df_final.loc[df_final['time_seconds_mean'].idxmin(), 'num_detectors']:.0f}, raio={df_final.loc[df_final['time_seconds_mean'].idxmin(), 'self_radius']:.2f})")
    print(f"Tempo médio máximo: {df_final['time_seconds_mean'].max():.2f}s (detectores={df_final.loc[df_final['time_seconds_mean'].idxmax(), 'num_detectors']:.0f}, raio={df_final.loc[df_final['time_seconds_mean'].idxmax(), 'self_radius']:.2f})")
    
    return df_final

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Agrega resultados de experimentos NSA")
    parser.add_argument("--results-dir", default="results", help="Diretório com arquivos de resultado")
    parser.add_argument("--output", default="aggregated_results.csv", help="Nome do arquivo CSV de saída")
    args = parser.parse_args()
    
    aggregate_results(args.results_dir, args.output)