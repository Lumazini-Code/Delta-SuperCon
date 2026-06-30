"""
=====================================================================
SISTEMA DE PREDIÇÃO - HIGH-Tc SUPERCONDUCTORS
Otimizado para inferência em CPU (100% dos núcleos)
Compatível com modelos v3, v4, v5 e v6 (main.py)
=====================================================================
"""

import gc
import warnings
import multiprocessing
import numpy as np
import pandas as pd
import torch
import joblib
from torch import nn
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

# ============================================================
# CLASSE DE CALIBRAÇÃO (NECESSÁRIA PARA O JOBLIB CARREGAR)
# ============================================================
class SegmentedCalibrator(BaseEstimator, RegressorMixin):
    """
    Calibração em duas etapas: Isotônica global + Correção linear residual 
    para altas temperaturas (onde o viés é mais severo).
    """
    def __init__(self, high_tc_threshold=30.0, smoothing_factor=0.8, max_tc=300.0):
        self.high_tc_threshold = high_tc_threshold
        self.smoothing_factor = smoothing_factor
        self.max_tc = max_tc
        self.iso_global = IsotonicRegression(out_of_bounds="clip")
        self.lr_residual = None
        
    def fit(self, pred_val, true_val):
        self.iso_global.fit(pred_val, true_val)
        iso_pred_val = self.iso_global.predict(pred_val)
        residual_val = true_val - iso_pred_val
        mask = pred_val > self.high_tc_threshold
        if mask.sum() > 50:
            self.lr_residual = LinearRegression()
            self.lr_residual.fit(pred_val[mask].reshape(-1, 1), residual_val[mask])
        else:
            self.lr_residual = None
        return self
    
    def predict(self, X):
        X_flat = X.flatten()
        pred_cal = self.iso_global.predict(X_flat)
        if self.lr_residual is not None:
            correction = self.lr_residual.predict(X_flat.reshape(-1, 1))
            high_mask = pred_cal > self.high_tc_threshold
            pred_cal[high_mask] += correction[high_mask] * self.smoothing_factor
        return np.clip(pred_cal, 0, self.max_tc)

# ============================================================
# CONFIGURAÇÃO
# ============================================================
PARQUET_FILE   = "mp_database.parquet"   # <-- ALTERE SE NECESSÁRIO

# Detecção automática de versão dos arquivos salvos
MODEL_FILE    = "superconductor_model_v6.pt"
SCALER_X_FILE = "scaler_X_v6.pkl"
SCALER_Y_FILE = "scaler_y_v6.pkl"
FEAT_FILE     = "feature_names_v6.pkl"
CALIB_FILE    = "isotonic_calibrator_v6.pkl"  # <-- NOVO: Arquivo do calibrador
MODEL_VERSION = 6                             # <-- ATUALIZADO: v6

CHUNK_SIZE     = 8000    # Lotes maiores → melhor utilização de cache L3
TOP_N          = 25      # Quantos candidatos exibir no ranking final
TC_MIN_DISPLAY = 0.0     # Filtro mínimo de Tc para salvar no CSV (K)

# Filtros físicos de pré-seleção (ajuste conforme necessidade)
FILTER_METAL      = True   # Exigir mp_is_metal == True
FILTER_E_HULL_MAX = 0.05   # eV/atom — estabilidade termodinâmica
FILTER_BAND_GAP   = 0.001  # eV — condição de metal

# ============================================================
# OTIMIZAÇÃO CPU
# ============================================================
NUM_CORES = multiprocessing.cpu_count()
torch.set_num_threads(NUM_CORES)
torch.set_num_interop_threads(max(1, NUM_CORES // 2))

DEVICE = torch.device("cpu")

# ============================================================
# ARQUITETURAS DE REDE (v3, v4, v5 e v6)
# ============================================================
class SuperconductorNetV3(nn.Module):
    """Arquitetura gerada pelo main.py (v3) — skip connection única."""
    def __init__(self, input_size, hidden=(2048, 1536, 1024, 512)):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], hidden[2])
        self.fc4 = nn.Linear(hidden[2], hidden[3])
        self.fc5 = nn.Linear(hidden[3], 1)
        self.bn1 = nn.BatchNorm1d(hidden[0])
        self.bn2 = nn.BatchNorm1d(hidden[1])
        self.bn3 = nn.BatchNorm1d(hidden[2])
        self.bn4 = nn.BatchNorm1d(hidden[3])
        self.dropout = nn.Dropout(p=0.3)
        self.relu = nn.LeakyReLU(0.01)
        self.skip = nn.Linear(input_size, hidden[2]) if input_size != hidden[2] else None

    def forward(self, x):
        x1 = self.dropout(self.bn1(self.relu(self.fc1(x))))
        x2 = self.dropout(self.bn2(self.relu(self.fc2(x1))))
        x3 = self.bn3(self.relu(self.fc3(x2)))
        if self.skip is not None:
            x3 = x3 + self.skip(x)
        x4 = self.dropout(self.bn4(self.relu(self.fc4(x3))))
        return self.fc5(x4)


class SuperconductorNetV4(nn.Module):
    """Arquitetura v4/v6 — DUAS skip connections (skip1 + skip2) + SiLU."""
    def __init__(self, input_size, hidden=(2048, 1536, 1024, 512),
                 skip1_out=None, skip2_in=None, skip2_out=None):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], hidden[2])
        self.fc4 = nn.Linear(hidden[2], hidden[3])
        self.fc5 = nn.Linear(hidden[3], 1)
        self.bn1 = nn.BatchNorm1d(hidden[0])
        self.bn2 = nn.BatchNorm1d(hidden[1])
        self.bn3 = nn.BatchNorm1d(hidden[2])
        self.bn4 = nn.BatchNorm1d(hidden[3])
        
        # v6 usa SiLU e Dropouts diferentes, mas os pesos são os mesmos
        self.act = nn.SiLU() 
        self.drop1 = nn.Dropout(0.35)
        self.drop2 = nn.Dropout(0.30)
        self.drop4 = nn.Dropout(0.25)
        
        self.skip1 = nn.Linear(input_size, skip1_out if skip1_out else hidden[2])
        self.skip2 = nn.Linear(
            skip2_in if skip2_in else hidden[1],
            skip2_out if skip2_out else hidden[3]
        )

    def forward(self, x):
        x1 = self.drop1(self.bn1(self.act(self.fc1(x))))   # → 2048
        x2 = self.drop2(self.bn2(self.act(self.fc2(x1))))  # → 1536
        x3 = self.bn3(self.act(self.fc3(x2)))               # → 1024
        
        if self.skip1.out_features == x3.shape[1]:
            x3 = x3 + self.skip1(x)
        
        x4 = self.drop4(self.bn4(self.act(self.fc4(x3))))  # → 512
        
        if self.skip2.out_features == x4.shape[1]:
            x4 = x4 + self.skip2(x1)
        
        return self.fc5(x4)


class SuperconductorNetV5(nn.Module):
    """Arquitetura legada v5 — sem skip connection."""
    def __init__(self, input_size, hidden=(2048, 1536, 1024, 512, 128)):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden:
            layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.01), nn.Dropout(0.4)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ============================================================
# FEATURIZAÇÃO (com cache de objetos pesados)
# ============================================================
def build_featurizer():
    featurizer = ElementProperty.from_preset("magpie")
    rename_map = {
        c: c.replace("MagpieData ", "magpie_")
             .replace("weighted ", "wtd_")
             .replace(" ", "_")
             .lower()
        for c in featurizer.feature_labels()
    }
    return featurizer, rename_map


def get_element_fractions(comp) -> dict:
    if not comp:
        return {}
    frac = comp.get_el_amt_dict()
    total = sum(frac.values())
    return {f"frac_{k}": v / total for k, v in frac.items()}

def safe_comp(formula: str):
    try:
        return Composition(str(formula))
    except Exception:
        return None


# ============================================================
# CARREGAMENTO E NORMALIZAÇÃO DO PARQUET
# ============================================================
MP_INFERENCE_COLS = {
    "formula_pretty": "formula", "pretty_formula": "formula", "formula": "formula",
    "energy_above_hull": "mp_e_hull", "e_above_hull": "mp_e_hull",
    "formation_energy_per_atom": "mp_formation_energy",
    "band_gap": "mp_band_gap", "gap": "mp_band_gap",
    "is_metal": "mp_is_metal", "metal": "mp_is_metal",
    "density": "mp_density", "density_atomic": "mp_density_atomic",
    "volume": "mp_volume", "nsites": "mp_nsites",
    "total_magnetization": "mp_total_magnetization", "num_magnetic_sites": "mp_num_magnetic_sites",
    "bulk_modulus": "mp_bulk_modulus", "shear_modulus": "mp_shear_modulus",
    "universal_anisotropy": "mp_anisotropy", "homogeneous_poisson": "mp_poisson",
    "nelements": "mp_nelements", "theoretical": "mp_theoretical",
}

def load_and_filter_parquet(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    rename_dict = {k: v for k, v in MP_INFERENCE_COLS.items() if k in df.columns}
    df = df.rename(columns=rename_dict)

    if "mp_is_metal" not in df.columns:
        df["mp_is_metal"] = df["mp_band_gap"] < FILTER_BAND_GAP if "mp_band_gap" in df.columns else False
    if "mp_e_hull" not in df.columns: df["mp_e_hull"] = 0.0
    if "mp_band_gap" not in df.columns: df["mp_band_gap"] = 0.0
    if "mp_density" not in df.columns: df["mp_density"] = 5.0
    if "formula" not in df.columns:
        raise SystemExit("❌ Coluna de fórmula não encontrada no Parquet!")

    keep_cols = ["formula"] + [c for c in df.columns if c.startswith("mp_")]
    df = df[[c for c in keep_cols if c in df.columns]].copy()
    
    print(f"   → Total inicial: {len(df):,} materiais ({len(keep_cols)-1} colunas MP)")

    mask = pd.Series(True, index=df.index)
    if FILTER_METAL:
        mask &= (df["mp_is_metal"] == True)
    mask &= (df["mp_band_gap"] < FILTER_BAND_GAP)
    mask &= (df["mp_e_hull"] < FILTER_E_HULL_MAX)

    df = df[mask].drop_duplicates(subset=["formula"]).reset_index(drop=True)
    print(f"   → Após filtros físicos: {len(df):,} candidatos")
    return df


# ============================================================
# INFERÊNCIA EM LOTE — NÚCLEO OTIMIZADO
# ============================================================
def process_chunk(df_chunk: pd.DataFrame,
                  featurizer,
                  rename_map: dict,
                  feature_names: list,
                  scaler_X,
                  scaler_y: dict,
                  model: nn.Module,
                  calibrator,      # <-- NOVO PARÂMETRO
                  include_fractions: bool) -> pd.DataFrame:
    df_chunk = df_chunk.copy()
    df_chunk["composition"] = df_chunk["formula"].apply(safe_comp)
    df_chunk = df_chunk.dropna(subset=["composition"]).reset_index(drop=True)
    if df_chunk.empty:
        return pd.DataFrame()

    # Featurização Matminer
    df_feat = featurizer.featurize_dataframe(
        df_chunk, "composition", ignore_errors=True, pbar=False
    ).rename(columns=rename_map)

    # Frações elementares
    if include_fractions:
        df_frac = (
            df_feat["composition"]
            .apply(get_element_fractions)
            .apply(pd.Series)
            .fillna(0)
        )
        df_feat = pd.concat([df_feat, df_frac], axis=1)

    # Colunas MP
    for col in df_feat.columns:
        if col.startswith("mp_"):
            df_feat[col] = pd.to_numeric(df_feat[col], errors="coerce").fillna(0)
            
    # Features Físicas Derivadas
    df_feat, _ = calc_physics_features(df_feat)

    # Montar matriz X alinhada com feature_names
    cols_present = set(df_feat.columns)
    X = np.column_stack([
        pd.to_numeric(df_feat[f], errors="coerce").fillna(0).values
        if f in cols_present else np.zeros(len(df_feat))
        for f in feature_names
    ]).astype(np.float32)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Escala + inferência (sem gradientes, modo eval)
    X_scaled = scaler_X.transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(X_scaled)).numpy().flatten()

    preds_scaled = np.nan_to_num(preds_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    # Desnormalizar: scaled → log1p(Tc) → Tc
    preds_log = preds_scaled * scaler_y["y_std"] + scaler_y["y_mean"]
    preds_log = np.clip(preds_log, -20, 20)
    preds_tc  = np.expm1(preds_log)
    preds_tc  = np.clip(preds_tc, 0.0, 300.0)
    preds_tc  = np.nan_to_num(preds_tc, nan=0.0)
    
    # ✅ APLICAR CALIBRADOR SEGMENTADO (Isotônica + Correção Linear)
    if calibrator is not None:
        preds_tc = calibrator.predict(preds_tc)
    
    return pd.DataFrame({
        "formula":     df_feat["formula"].values,
        "Tc_predito":  preds_tc,
        "mp_e_hull":   df_feat["mp_e_hull"].values,
        "mp_density":  df_feat["mp_density"].values,
        "mp_band_gap": df_feat["mp_band_gap"].values,
    })


# ============================================================
# FEATURES FÍSICAS DERIVADAS (Espelhado do main.py)
# ============================================================
D_ELECTRONS = {
    'Sc':1,'Ti':2,'V':3,'Cr':4,'Mn':5,'Fe':6,'Co':7,'Ni':8,'Cu':9,'Zn':10,
    'Y':1,'Zr':2,'Nb':3,'Mo':4,'Tc':5,'Ru':6,'Rh':7,'Pd':8,'Ag':9,'Cd':10,
    'Hf':2,'Ta':3,'W':4,'Re':5,'Os':6,'Ir':7,'Pt':8,'Au':9,'Hg':10,
    'La':1,'Ce':1,'Pr':2,'Nd':3,'Pm':4,'Sm':5,'Eu':6,'Gd':7,'Tb':8,
    'Dy':9,'Ho':10,'Er':11,'Tm':12,'Yb':13,'Lu':14,
}

def calc_physics_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    from pymatgen.core.periodic_table import Element
    zero_dict = {f"phys_{k}": 0.0 for k in ["vec","d_count","chi_range","n_elements","max_frac"]}
    zero_dict.update({f"fam_{k}": 0.0 for k in ["cuprate","iron_pnictide","hydride","high_hydride","mgb2","carbide_nitride"]})

    results = []
    error_count = 0
    
    for comp in df["composition"]:
        if not comp:
            results.append(zero_dict)
            continue
        try:
            elem_frac = comp.get_el_amt_dict()
            elems_str = set()
            fracs = []
            for el, frac in elem_frac.items():
                el_str = str(el)
                _ = Element(el_str) 
                elems_str.add(el_str)
                fracs.append(frac)
                
            vec = sum(Element(str(el)).Z * frac for el, frac in elem_frac.items()) / sum(fracs)
            d_count = sum(D_ELECTRONS.get(str(el), 0) * frac for el, frac in elem_frac.items())
            chis = [Element(str(el)).X * frac for el, frac in elem_frac.items()]
            chi_range = max(chis) - min(chis) if len(chis) > 1 else 0.0
            n_elements = float(len(elems_str))
            max_frac = max(fracs)
            
            has_cu, has_o = 'Cu' in elems_str, 'O' in elems_str
            has_fe = 'Fe' in elems_str
            has_h = 'H' in elems_str
            h_frac = sum(frac for el, frac in elem_frac.items() if str(el) == 'H')
            
            is_cuprate = float(has_cu and has_o and sum(frac for el, frac in elem_frac.items() if str(el) == 'Cu') < 0.5)
            is_iron_pnictide = float(has_fe and ('As' in elems_str or 'P' in elems_str))
            is_hydride = float(has_h and h_frac > 0.5)
            is_high_hydride = float(has_h and h_frac > 0.75)
            is_mgb2 = float('Mg' in elems_str and 'B' in elems_str and abs(sum(frac for el, frac in elem_frac.items() if str(el) == 'Mg') - 1/3) < 0.1)
            is_carbide_nitride = float(('C' in elems_str or 'N' in elems_str) and 
                                       any(t in elems_str for t in ['Mo','W','Nb','Ta','V','Ti','Zr','Hf']))
            
            results.append({
                "phys_vec": vec, "phys_d_count": d_count, "phys_chi_range": chi_range,
                "phys_n_elements": n_elements, "phys_max_frac": max_frac,
                "fam_cuprate": is_cuprate, "fam_iron_pnictide": is_iron_pnictide,
                "fam_hydride": is_hydride, "fam_high_hydride": is_high_hydride,
                "fam_mgb2": is_mgb2, "fam_carbide_nitride": is_carbide_nitride
            })
        except Exception:
            error_count += 1
            results.append(zero_dict)
        
    df_phys = pd.DataFrame(results, index=df.index)
    df = pd.concat([df, df_phys], axis=1)
    phys_cols = list(df_phys.columns)
    
    if error_count > 0:
        print(f"   ⚠️  {error_count} fórmulas com elementos inválidos receberam features zeradas")
    print(f"   ✓ {len(phys_cols)} features físicas/família adicionadas")
    return df, phys_cols


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================
def main():
    print("=" * 70)
    print(f"🤖 SISTEMA DE PREDIÇÃO HIGH-Tc  (Modelo v{MODEL_VERSION})")
    print(f"🖥️  CPU: {NUM_CORES} núcleos | Torch threads: {torch.get_num_threads()}")
    print("=" * 70)

    # 1. Carregar artefatos do modelo
    print(f"\n[1/4] 🧠 Carregando modelo e artefatos ({MODEL_FILE})...")
    feature_names: list = joblib.load(FEAT_FILE)
    scaler_X              = joblib.load(SCALER_X_FILE)
    scaler_y: dict        = joblib.load(SCALER_Y_FILE)
    
    # ✅ CARREGAR CALIBRADOR
    calibrator = None
    try:
        calibrator = joblib.load(CALIB_FILE)
        print(f"   ✓ Calibrador segmentado carregado de: {CALIB_FILE}")
    except FileNotFoundError:
        print(f"   ⚠️ Calibrador ({CALIB_FILE}) não encontrado. Usando predição bruta.")

    n_feat = len(feature_names)
    state = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=False)
    
    # Inferir versão real do modelo pela estrutura do state_dict
    has_skip  = "skip.weight" in state
    has_skip1 = "skip1.weight" in state
    has_skip2 = "skip2.weight" in state
    
    # Atualização: V6 usa a mesma arquitetura de pesos do V4 (skip1 + skip2), mas com ativação SiLU
    if has_skip1 and has_skip2:
        skip1_out = state["skip1.weight"].shape[0]
        skip2_in  = state["skip2.weight"].shape[1]
        skip2_out = state["skip2.weight"].shape[0]
        model = SuperconductorNetV4(n_feat, skip1_out=skip1_out, 
                                     skip2_in=skip2_in, skip2_out=skip2_out)
        print(f"   ✓ Detectado modelo v4/v6 (skip1 + skip2)")
    elif has_skip:
        model = SuperconductorNetV3(n_feat)
        print("   ✓ Detectado modelo v3 (skip única)")
    else:
        model = SuperconductorNetV5(n_feat)
        print("   ✓ Detectado modelo v5 (sem skip)")

    model.load_state_dict(state)
    model.eval()

    include_fractions = True  
    print(f"   ✓ {n_feat} features | Device: {DEVICE}")

    # 2. Configurar featurizador
    print("\n[2/4] ⚗️  Configurando Matminer (Magpie)...")
    featurizer, rename_map = build_featurizer()
    print(f"   ✓ {len(rename_map)} descritores Magpie mapeados")

    # 3. Carregar e filtrar banco MP
    print(f"\n[3/4] 🔬 Lendo e filtrando: {PARQUET_FILE}")
    df_mp = load_and_filter_parquet(PARQUET_FILE)

    if df_mp.empty:
        print("⚠️  Nenhum candidato após filtros. Ajuste FILTER_* no topo do script.")
        return

    # 4. Inferência em lotes
    print(f"\n[4/4] 🔄 Inferindo em lotes de {CHUNK_SIZE:,}...")
    chunks = np.array_split(df_mp, max(1, len(df_mp) // CHUNK_SIZE))
    results = []

    pbar = tqdm(chunks, desc="Lotes", unit="lote", dynamic_ncols=True)
    for chunk in pbar:
        df_result = process_chunk(
            chunk, featurizer, rename_map,
            feature_names, scaler_X, scaler_y,
            model, calibrator, include_fractions  # <-- PASSAR CALIBRADOR AQUI
        )
        if not df_result.empty:
            results.append(df_result)
        gc.collect()

    if not results:
        print("⚠️  Nenhum resultado gerado. Verifique os dados de entrada.")
        return

    # 5. Ranking e saída
    print("\n[5/5] 📊 Compilando resultados...")
    df_final = pd.concat(results, ignore_index=True)
    df_sorted = df_final.sort_values("Tc_predito", ascending=False).reset_index(drop=True)

    print(f"\n{'='*70}")
    print(f"🏆 TOP {TOP_N} CANDIDATOS A SUPERCONDUTOR\n")
    print(f"{'Fórmula':<35} {'Tc (K)':>8}  {'E_hull (eV)':>12}  {'ρ (g/cm³)':>10}  {'Gap (eV)':>9}")
    print("-" * 80)
    for _, row in df_sorted.head(TOP_N).iterrows():
        print(
            f"{row['formula']:<35} "
            f"{row['Tc_predito']:>8.2f}  "
            f"{row['mp_e_hull']:>12.4f}  "
            f"{row['mp_density']:>10.2f}  "
            f"{row['mp_band_gap']:>9.4f}"
        )

    print(f"\n{'='*70}")
    print("📈 ESTATÍSTICAS GERAIS:")
    total    = len(df_sorted)
    above_77 = (df_sorted["Tc_predito"] > 77).sum()
    above_30 = (df_sorted["Tc_predito"] > 30).sum()
    above_10 = (df_sorted["Tc_predito"] > 10).sum()
    print(f"   • Compostos avaliados   : {total:,}")
    print(f"   • Tc mínima / máxima    : {df_sorted['Tc_predito'].min():.2f} K / {df_sorted['Tc_predito'].max():.2f} K")
    print(f"   • Tc média (mediana)    : {df_sorted['Tc_predito'].mean():.2f} K ({df_sorted['Tc_predito'].median():.2f} K)")
    print(f"   • Acima de 77 K (N₂ lq): {above_77:,}  ({100*above_77/total:.1f}%)")
    print(f"   • Acima de 30 K         : {above_30:,}  ({100*above_30/total:.1f}%)")
    print(f"   • Acima de 10 K         : {above_10:,}  ({100*above_10/total:.1f}%)")

    out_csv = f"ranking_hightc_v{MODEL_VERSION}.csv"
    df_sorted[df_sorted["Tc_predito"] >= TC_MIN_DISPLAY].to_csv(out_csv, index=False)
    print(f"\n💾 Ranking completo salvo: {out_csv}")
    print("✅ PREDIÇÃO CONCLUÍDA!")


if __name__ == "__main__":
    main()