import pandas as pd
import numpy as np
import time as time
import argparse

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report

# Importações do Numba
from numba import njit, prange

start = time.time()

# carregamos os datasets para treino e teste
TRAIN_PATH = "KDDTrain+.txt"
TEST_PATH  = "KDDTest+.txt"

# os datasets não contem o cabeçalho, então definimos os nomes das colunas
COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'attack', 'level'
]

# Versão paralelizada da geração de detectores
@njit(parallel=True)
def generate_vdetectors_numba(self_samples: np.ndarray, num_detectors: int, 
                              min_vals: np.ndarray, max_vals: np.ndarray, 
                              self_radius: float, max_tries: int):
    """
    Versão paralelizada com Numba para gerar detectores.
    Retorna dois arrays: centers e radii.
    """
    n_self = self_samples.shape[0]
    dim = self_samples.shape[1]
    
    # Arrays para armazenar os detectores
    centers = np.empty((num_detectors, dim), dtype=np.float64)
    radii = np.empty(num_detectors, dtype=np.float64)
    
    detector_count = 0
    tries = 0
    
    # Seed para garantir reprodutibilidade
    np.random.seed(42)
    
    # Usamos prange para paralelizar as tentativas
    for attempt in prange(max_tries):
        if detector_count >= num_detectors:
            break
            
        # Gera candidato aleatório
        candidate = np.random.uniform(min_vals, max_vals)
        
        # Calcula distâncias (versão vetorizada)
        min_dist = np.inf
        for i in range(n_self):
            dist = 0.0
            for j in range(dim):
                dist += np.abs(self_samples[i, j] - candidate[j])
            if dist < min_dist:
                min_dist = dist
                if min_dist <= self_radius:
                    break
        
        # Regra de seleção negativa
        if min_dist > self_radius:
            # Encontra slot livre (precisamos de sincronização aqui)
            # Como prange não permite escrita concorrente facilmente,
            # vamos usar uma abordagem diferente
            pass
    
    # Para a geração de detectores, é melhor paralelizar de forma diferente
    # Vamos manter a versão original e paralelizar apenas a classificação
    
    return centers[:detector_count], radii[:detector_count]

# Versão paralelizada da classificação
@njit(parallel=True)
def classify_with_detectors_numba(X: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """
    Versão paralelizada com Numba para classificação.
    
    Parâmetros:
    X: array 2D de amostras (n_amostras, n_caracteristicas)
    centers: array 2D de centros dos detectores (n_detectors, n_caracteristicas)
    radii: array 1D de raios dos detectores (n_detectors,)
    
    Retorna:
    Array de rótulos: 0 = normal, 1 = anomalia
    """
    n_samples = X.shape[0]
    n_detectors = centers.shape[0]
    n_features = X.shape[1]
    
    y_pred = np.zeros(n_samples, dtype=np.int32)
    
    # Paraleliza o loop sobre as amostras
    for i in prange(n_samples):
        x = X[i]
        
        # Verifica cada detector
        for j in range(n_detectors):
            # Distância Manhattan
            dist = 0.0
            for k in range(n_features):
                dist += np.abs(x[k] - centers[j, k])
            
            if dist <= radii[j]:
                y_pred[i] = 1
                break  # Uma vez classificado como ataque, para
    
    return y_pred

# Função wrapper para manter compatibilidade
def classify_with_detectors(X: np.ndarray, detectors: list) -> np.ndarray:
    """
    Wrapper para a função Numba.
    Converte lista de dicionários para arrays e chama a versão paralelizada.
    """
    if len(detectors) == 0:
        return np.zeros(X.shape[0], dtype=int)
    
    # Converte detectores para arrays
    centers = np.array([d["center"] for d in detectors])
    radii = np.array([d["radius"] for d in detectors])
    
    # Chama versão paralelizada
    return classify_with_detectors_numba(X.astype(np.float64), 
                                         centers.astype(np.float64), 
                                         radii.astype(np.float64))

# algoritmo de Seleção Negativa (NSA) inspirado no sistema imunológico
# Versão otimizada mas ainda serial (geração é difícil de paralelizar completamente)
def generate_vdetectors(self_samples: np.ndarray, num_detectors: int, min_vals: np.ndarray,
                        max_vals: np.ndarray, self_radius: float, max_tries: int):
    
    detectors = []
    dim = self_samples.shape[1]
    tries = 0

    # Converte para arrays do Numba para melhor performance
    self_samples_np = self_samples.astype(np.float64)
    min_vals_np = min_vals.astype(np.float64)
    max_vals_np = max_vals.astype(np.float64)
    
    # Pré-aloca array de distâncias
    dists = np.empty(self_samples.shape[0], dtype=np.float64)

    while len(detectors) < num_detectors and tries < max_tries:
        tries += 1

        candidate = np.random.uniform(min_vals_np, max_vals_np)

        # Computa distância Manhattan (L1) - versão vetorizada otimizada
        # Usamos um loop explícito para melhor performance com Numba
        # Mas para manter compatibilidade, usamos numpy
        diff = np.abs(self_samples_np - candidate)
        dists = np.sum(diff, axis=1)
        min_dist = np.min(dists)

        # Regra de seleção negativa
        if min_dist > self_radius:
            detector_radius = float(min_dist)
            detectors.append({
                "center": candidate.copy(),
                "radius": detector_radius
            })

    print(f"[NSA] Detectors generated: {len(detectors)} (tries: {tries})")
    return detectors

# Função para configurar número de threads
def set_numba_threads(nthreads: int = None):
    """Configura número de threads para Numba"""
    import numba
    if nthreads is not None:
        numba.set_num_threads(nthreads)
        print(f"[NSA] Numba threads set to: {nthreads}")
    else:
        # Usa todos os cores disponíveis
        import os
        nthreads = len(os.sched_getaffinity(0))
        numba.set_num_threads(nthreads)
        print(f"[NSA] Numba threads set to: {nthreads} (auto)")

def run(num_detectors: int, self_radius: float, nthreads: int = None):
    
    start = time.time()
    
    # Configura threads do Numba
    set_numba_threads(nthreads)
    
    # ... (resto do seu código permanece igual até a geração de detectores) ...
    
    # transformamos os datasets em dataframes pandas
    df_train = pd.read_csv(TRAIN_PATH, names=COLUMNS, sep=",")
    df_test  = pd.read_csv(TEST_PATH,  names=COLUMNS, sep=",")

    def print_dataset_info(df_train=pd.DataFrame, df_test=pd.DataFrame):
        print(f"Train shape: {df_train.shape}")
        print(f"Test  shape: {df_test.shape}")
        print(f"X_train columns: {df_train.columns}")
        print()

    # criamos uma coluna binária de rótulos
    df_train["binary_label"] = df_train["attack"].apply(lambda x: 0 if x == "normal" else 1)
    df_test["binary_label"] = df_test["attack"].apply(lambda x: 0 if x == "normal" else 1)

    # dividimos o dataframes
    DROP_COLS = ["attack", "level"]
    X_train = df_train.drop(columns=DROP_COLS + ["binary_label"])
    y_train = df_train["binary_label"]
    X_test  = df_test.drop(columns=DROP_COLS + ["binary_label"])
    y_test  = df_test["binary_label"]

    print("Initial dataset info:")
    print_dataset_info(X_train, X_test)

    # classifica as colunas
    EMBED_COLS = ["protocol_type", "service", "flag"]
    BINARY_PASS_COLS = ['land', 'logged_in', 'root_shell', 'su_attempted','is_host_login', 'is_guest_login']

    # funcao para reduzir o numero de categorias na coluna 'service'
    def reduce_col_service(df: pd.DataFrame, n: int) -> pd.DataFrame:
        top_services = df['service'].value_counts().index[:n]
        df = df.copy()
        df['service'] = df['service'].apply(lambda x: x if x in top_services else 'other')
        return df

    X_train_reduced = reduce_col_service(X_train, n=10)
    X_test_reduced  = reduce_col_service(X_test,  n=10)

    print("After reducing 'service' categories:")
    print_dataset_info(X_train_reduced, X_test_reduced)

    # funcao para codificar/criar embeddings
    def embed_categorical(train_df: pd.DataFrame,test_df: pd.DataFrame,col: str):
        freq = train_df[col].value_counts(normalize=True)
        freq = (freq - freq.min()) / (freq.max() - freq.min() + 1e-9)

        train_emb = train_df[col].map(freq).fillna(0.0)
        test_emb  = test_df[col].map(freq).fillna(0.0)

        return train_emb, test_emb

    for col in EMBED_COLS:
        print(f"Embedding column: {col}")
        train_emb, test_emb = embed_categorical(X_train_reduced, X_test_reduced, col)

        X_train_reduced[col + "_emb"] = train_emb
        X_test_reduced[col + "_emb"]  = test_emb

    # remove colunas categoricas originais
    DROP_EMBED_COLS = EMBED_COLS + BINARY_PASS_COLS
    X_train_embed = X_train_reduced.drop(columns=DROP_EMBED_COLS)
    X_test_embed  = X_test_reduced.drop(columns=DROP_EMBED_COLS)

    print("After embedding categorical columns:")
    print_dataset_info(X_train_embed, X_test_embed)

    # redefinimos as colunas embutidas
    EMBEDDED_COLS = ['protocol_type_emb', 'service_emb', 'flag_emb']
    EXCLUDE_FROM_SCALING = BINARY_PASS_COLS + EMBEDDED_COLS
    NUMERIC_COLS = [col for col in X_train_embed.columns if col not in EXCLUDE_FROM_SCALING]

    # normaliza colunas numericas
    def process_numerical(X_train: pd.DataFrame, X_test: pd.DataFrame, numeric_cols: list):
        scaler = MinMaxScaler()

        X_train_num = scaler.fit_transform(X_train[numeric_cols])
        X_test_num  = scaler.transform(X_test[numeric_cols])

        X_train_num = pd.DataFrame(X_train_num, columns=numeric_cols, index=X_train.index)
        X_test_num = pd.DataFrame(X_test_num, columns=numeric_cols, index=X_test.index)

        return X_train_num, X_test_num

    X_train_norm, X_test_norm = process_numerical(X_train_embed, X_test_embed, NUMERIC_COLS)

    print("After normalizing numerical columns:")
    print_dataset_info(X_train_norm, X_test_norm)

    # constroi matrizes finais
    X_train_final = pd.concat([
            X_train_norm,
            X_train_embed.drop(columns=NUMERIC_COLS)
        ],axis=1)

    X_test_final = pd.concat([
            X_test_norm,
            X_test_embed.drop(columns=NUMERIC_COLS)
        ],axis=1)

    print("Final dataset info:")
    print_dataset_info(X_train_final, X_test_final)

    # cria mascara booleana para amostras normais
    self_mask = (y_train == 0)
    self_samples = X_train_final[self_mask].values

    print(f"[NSA] Self samples (normal): {self_samples.shape[0]} samples,"
        f" {self_samples.shape[1]} dimensions.")

    # calcula estatísticas
    min_vals = X_train_final.min(axis=0).values
    max_vals = X_train_final.max(axis=0).values
    mean_vals = X_train_final.mean(axis=0).values
    median_vals = X_train_final.median(axis=0).values

    print("[NSA] min_vals (first 10):", min_vals[:10])
    print("[NSA] max_vals (first 10):", max_vals[:10])
    print("[NSA] mean_vals (first 10):", mean_vals[:10])
    print("[NSA] median_vals (first 10):", median_vals[:10])
    print()

    # geração dos V-Detectors
    detectors = generate_vdetectors(
        self_samples=self_samples,
        num_detectors=num_detectors,
        min_vals=min_vals,
        max_vals=max_vals,
        self_radius=self_radius,
        max_tries=160000
    )

    print(f"[NSA] Total detectors asked: {num_detectors}")
    print(f"[NSA] Self Radius: {self_radius}")
    print(f"[NSA] Total detectors generated: {len(detectors)}")
    if len(detectors) > 0:
        radii = [d["radius"] for d in detectors]
        print(f"[NSA] Radius stats -> mean: {np.mean(radii):.4f},"
            f" min: {np.min(radii):.4f}, max: {np.max(radii):.4f}")
    print()

    # classificação usando versão paralelizada
    X_test_array = X_test_final.values
    
    # Mede tempo apenas da classificação
    classify_start = time.time()
    y_pred = classify_with_detectors(X_test_array, detectors)
    classify_end = time.time()
    
    print(f"[NSA] Classification time: {classify_end - classify_start:.3f} seconds")

    # matriz de confusão
    print("\n[NSA] Confusion Matrix (y_test vs y_pred):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # relatório detalhado
    print("\n[NSA] Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    end = time.time()
    print(f"[NSA] Total time taken: {end - start:.3f} seconds")
    
    return y_pred, cm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rodar o NSA com um numero configuravel de detectores e tamanho do raio")
    parser.add_argument("--num-detectors", type=int, required=True, help="number of V-detectors to generate")
    parser.add_argument("--self-radius", type=float, required=True, help="self radius threshold")
    parser.add_argument("--nthreads", type=int, default=None, help="number of threads for Numba (default: all cores)")
    args = parser.parse_args()

    run(num_detectors=args.num_detectors, self_radius=args.self_radius, nthreads=args.nthreads)