import os, gc, json, warnings, multiprocessing, requests, re, math
import numpy as np
import pandas as pd
import torch, joblib
from joblib import Parallel, delayed
import hashlib
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler  # mantido p/ compat; train_single agora usa sampler manual
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.isotonic import IsotonicRegression
from pymatgen.core import Composition
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
import torch.nn.functional as F 


# ============================================================
# CONFIGURAÇÃO GLOBAL
# ============================================================
CONFIG = {
    "EPOCHS":        400,
    "BATCH_SIZE":    1024,
    "LEARNING_RATE": 5e-4,
    "WEIGHT_DECAY":  1e-5,
    "PATIENCE":      50,
    "T0":            50,
    "T_MULT":        2,
    "TEST_SIZE":     0.15,
    "VAL_SIZE":      0.10,
    "RANDOM_SEED":   42,
    "KNN_K":         10,
    "TC_MAX_TRAIN":  300,
    "MP_PARQUET":    "mp_database.parquet",
    "USE_JARVIS":    True,
    "USE_SUPERCON":  True,
    "SUPERCON_CSV":  "supercon_clean_dataset.csv",
    "USE_STANEV":    True,
    "STANEV_CSV":    "supercon_data.csv",
    "CACHE_DIR":     "./materials_cache",
    "VERSION":       "v6",
}

os.makedirs(CONFIG["CACHE_DIR"], exist_ok=True)
np.random.seed(CONFIG["RANDOM_SEED"])

DEVICE    = torch.device("cpu")
NUM_CORES = multiprocessing.cpu_count()
torch.set_num_threads(NUM_CORES)
torch.set_num_interop_threads(1)  # treino é sequencial (1 modelo por vez); maximiza threads intra-op

print(f"🖥️  Dispositivo : {DEVICE}")
print(f"🧠 CPU threads  : {torch.get_num_threads()} / {NUM_CORES} núcleos")

# ============================================================
# MÓDULO 0: CACHE LOCAL
# ============================================================
class LocalCache:
    def __init__(self, name):
        self.path = os.path.join(CONFIG["CACHE_DIR"], f"{name}.json")
        self.data = {}
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        print(f"   💾 Cache '{name}': {len(self.data)} entradas")

    def get(self, key):        return self.data.get(str(key))
    def put(self, key, value): self.data[str(key)] = value
    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False)

# ============================================================
# MÓDULO 1: KAGGLE
# ============================================================
def load_kaggle() -> pd.DataFrame:
    print("\n📊 [1/7] Carregando Kaggle Superconductivity Dataset...")
    local_train = next((n for n in ["train.csv", "superconductor_data.csv", "superconductor.csv"] if os.path.exists(n)), None)
    cache_train = os.path.join(CONFIG["CACHE_DIR"], "kaggle_train.csv")
    if not local_train:
        if not os.path.exists(cache_train):
            for url in ["https://raw.githubusercontent.com/tunguz/superconductivty-data-data-set/main/train.csv",
                        "https://raw.githubusercontent.com/tunguz/superconductivty-data-data-set/master/train.csv"]:
                try:
                    r = requests.get(url, timeout=30)
                    if r.status_code == 200 and "number_of_elements" in r.text:
                        with open(cache_train, "wb") as f: f.write(r.content)
                        break
                except Exception: continue
            else: raise SystemExit("❌ Não foi possível baixar train.csv.")
        local_train = cache_train

    local_mat = next((n for n in ["unique_m.csv"] if os.path.exists(n)), None)
    cache_mat = os.path.join(CONFIG["CACHE_DIR"], "kaggle_unique_m.csv")
    if not local_mat:
        if not os.path.exists(cache_mat):
            for url in ["https://raw.githubusercontent.com/tunguz/superconductivty-data-data-set/main/unique_m.csv",
                        "https://raw.githubusercontent.com/tunguz/superconductivty-data-data-set/master/unique_m.csv"]:
                try:
                    r = requests.get(url, timeout=30)
                    if r.status_code == 200: 
                        with open(cache_mat, "wb") as f: f.write(r.content)
                        break
                except Exception: continue
            else: raise SystemExit("❌ Não foi possível baixar unique_m.csv.")
        local_mat = cache_mat

    df_train = pd.read_csv(local_train)
    df_mat   = pd.read_csv(local_mat)
    df_train.columns = df_train.columns.str.strip().str.replace('"', '')
    df_mat.columns   = df_mat.columns.str.strip().str.replace('"', '')

    formula_col = next((c for c in ["formula", "material", "composition", "compound"] if c in df_mat.columns), None)
    if formula_col:
        df_train["formula"] = df_mat[formula_col].astype(str).str.strip()
    else:
        el_cols = [c for c in df_mat.columns if c != "critical_temp"]
        def _build(row): return "".join(f"{el}{int(v) if v == int(v) else v}" for el in el_cols if (v := row[el]) > 0)
        df_train["formula"] = df_mat.apply(_build, axis=1)

    df_train["source"] = "kaggle"
    print(f"   ✓ {len(df_train):,} amostras Kaggle")
    return df_train

# ============================================================
# MÓDULO 2: NIMS SuperCon (LIMPO - SEM ESTRUTURA)
# ============================================================
def load_supercon() -> pd.DataFrame:
    if not CONFIG["USE_SUPERCON"]: return pd.DataFrame(columns=["formula", "critical_temp"])
    print("\n🇯🇵 [2/7] Carregando NIMS SuperCon...")
    csv_path = CONFIG["SUPERCON_CSV"]
    if not os.path.exists(csv_path): csv_path = os.path.join(CONFIG["CACHE_DIR"], os.path.basename(csv_path))
    if not os.path.exists(csv_path):
        print(f"   ⚠️ '{CONFIG['SUPERCON_CSV']}' não encontrado — pulando.")
        return pd.DataFrame(columns=["formula", "critical_temp"])

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()
    if "tc" in df.columns and "critical_temp" not in df.columns: df = df.rename(columns={"tc": "critical_temp"})
    
    df["source"] = "supercon_nims"
    print(f"   ✓ {len(df):,} amostras SuperCon NIMS")
    return df

# ============================================================
# MÓDULO 3: ICSD-Superconductors (Stanev 2018)
# ============================================================
STANEV_URLS = [
    "https://raw.githubusercontent.com/vstanev1/Superconductor/master/data.csv",
    "https://raw.githubusercontent.com/vstanev1/Superconductor/main/data.csv",
    "https://zenodo.org/records/3520966/files/supercon_stanev.csv",
]

def load_stanev() -> pd.DataFrame:
    if not CONFIG["USE_STANEV"]: return pd.DataFrame(columns=["formula", "critical_temp"])
    print("\n🔬 [3/7] Carregando ICSD-Superconductors (Stanev 2018)...")
    csv_path = CONFIG["STANEV_CSV"]
    if not os.path.exists(csv_path): csv_path = os.path.join(CONFIG["CACHE_DIR"], os.path.basename(csv_path))

    if not os.path.exists(csv_path):
        print("   → Baixando dataset Stanev 2018...")
        downloaded = False
        for url in STANEV_URLS:
            try:
                r = requests.get(url, timeout=45)
                if r.status_code == 200 and len(r.content) > 5000:
                    with open(csv_path, "wb") as f: f.write(r.content)
                    downloaded = True; break
            except Exception: continue
        if not downloaded:
            print("   ⚠️  Stanev 2018 não disponível."); return pd.DataFrame(columns=["formula", "critical_temp"])

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()
    col_map = {"material": "formula", "composition": "formula", "name": "formula", "tc": "critical_temp", "critical_temp_k": "critical_temp", "supercon": "critical_temp", "critical temperature": "critical_temp"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    if "formula" not in df.columns or "critical_temp" not in df.columns: return pd.DataFrame(columns=["formula", "critical_temp"])
    
    df["critical_temp"] = pd.to_numeric(df["critical_temp"], errors="coerce").fillna(0)
    df["formula"] = df["formula"].astype(str).str.strip()
    df = df[df["formula"].str.len() > 1].reset_index(drop=True)
    df["source"] = "stanev2018"
    print(f"   ✓ {len(df):,} compostos Stanev 2018 ({(df['critical_temp']>0).sum():,} supercondutores, {(df['critical_temp']==0).sum():,} não-supercondutores)")
    return df

# ============================================================
# MÓDULO 4: Materials Project (LIMPO - APENAS DFT/ELETRÔNICA)
# ============================================================
MP_COL_MAP = {
    "formula_pretty": "formula", "pretty_formula": "formula", "formula": "formula",
    "energy_above_hull": "mp_e_hull", "e_above_hull": "mp_e_hull",
    "formation_energy_per_atom": "mp_formation_energy", "band_gap": "mp_band_gap", "gap": "mp_band_gap",
    "is_metal": "mp_is_metal", "metal": "mp_is_metal", "density": "mp_density", "density_atomic": "mp_density_atomic",
    "volume": "mp_volume", "nsites": "mp_nsites", "total_magnetization": "mp_total_magnetization",
    "num_magnetic_sites": "mp_num_magnetic_sites", "is_magnetic": "mp_is_magnetic",
    "bulk_modulus": "mp_bulk_modulus", "shear_modulus": "mp_shear_modulus",
    "universal_anisotropy": "mp_anisotropy", "homogeneous_poisson": "mp_poisson",
    "theoretical": "mp_theoretical", "nelements": "mp_nelements",
}

MP_NUMERIC_DEFAULTS = {
    "mp_e_hull": 1.0, "mp_band_gap": 1.0, "mp_density": 5.0, "mp_density_atomic": 0.0, "mp_is_metal": 0.0,
    "mp_total_magnetization": 0.0, "mp_num_magnetic_sites": 0.0, "mp_is_magnetic": 0.0, "mp_volume": 0.0, 
    "mp_nsites": 1.0, "mp_formation_energy": 0.0, "mp_theoretical": 0.0, "mp_bulk_modulus": 0.0, 
    "mp_shear_modulus": 0.0, "mp_anisotropy": 0.0, "mp_poisson": 0.0, "mp_nelements": 1.0, "mp_site_density": 0.0,
}

def normalize_formula(formula: str) -> str:
    try: return Composition(str(formula)).reduced_formula
    except Exception: return str(formula).strip()

def enrich_with_mp(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    print(f"\n🪨  [4/7] Materials Project — Parquet local [{CONFIG['MP_PARQUET']}]...")
    mp_cols = list(MP_NUMERIC_DEFAULTS.keys())
    if not os.path.exists(CONFIG["MP_PARQUET"]):
        print("   ⚠️ Parquet não encontrado — pulando.")
        for col in mp_cols: df[col] = MP_NUMERIC_DEFAULTS[col]
        return df, mp_cols

    try: import pyarrow.parquet as pq
    except ImportError: raise SystemExit("❌ pyarrow não instalado: pip install pyarrow")

    df["formula_norm"] = df["formula"].apply(normalize_formula)
    target_formulas = set(df["formula_norm"].dropna())
    pf = pq.ParquetFile(CONFIG["MP_PARQUET"])
    n_groups = pf.metadata.num_row_groups
    print(f"   → {pf.metadata.num_rows:,} linhas | {n_groups} row-groups")

    parquet_cols = set(pf.schema_arrow.names)
    src_cols = [k for k in MP_COL_MAP if k in parquet_cols]
    formula_src = next((k for k in ("formula", "formula_pretty", "pretty_formula") if k in parquet_cols), None)
    if not formula_src: raise SystemExit("❌ Coluna de fórmula não encontrada no Parquet MP!")

    cols_to_read = list(set([formula_src] + src_cols))
    accumulated, found_so_far = [], set()

    for i in range(n_groups):
        if found_so_far >= target_formulas: break
        chunk = pf.read_row_group(i, columns=cols_to_read).to_pandas()
        chunk = chunk.rename(columns={k: v for k, v in MP_COL_MAP.items() if k in chunk.columns})
        if "formula" not in chunk.columns: continue
        chunk["formula_norm"] = chunk["formula"].astype(str).apply(normalize_formula)
        chunk = chunk[chunk["formula_norm"].isin(target_formulas - found_so_far)]
        if chunk.empty: continue

        for col in mp_cols:
            if col not in chunk.columns: chunk[col] = MP_NUMERIC_DEFAULTS[col]
            else: chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(MP_NUMERIC_DEFAULTS[col])
            
        chunk["mp_site_density"] = chunk["mp_nsites"] / (chunk["mp_volume"] + 1e-9)
        accumulated.append(chunk[["formula_norm"] + [c for c in mp_cols if c in chunk.columns]])
        found_so_far.update(chunk["formula_norm"].tolist())
        print(f"   · Grupo {i+1:3d}/{n_groups} | acumulado: {len(found_so_far):,}", end="\r")
        del chunk; gc.collect()

    print()
    if not accumulated:
        for col in mp_cols: df[col] = MP_NUMERIC_DEFAULTS[col]
        return df, mp_cols

    df_mp = pd.concat(accumulated, ignore_index=True).sort_values("mp_e_hull").drop_duplicates(subset=["formula_norm"])
    df = df.merge(df_mp, on="formula_norm", how="left").drop(columns=["formula_norm"])
    for col in mp_cols:
        if col in df.columns: df[col] = df[col].fillna(MP_NUMERIC_DEFAULTS.get(col, 0.0))

    print(f"   ✓ {(df['mp_e_hull'] != MP_NUMERIC_DEFAULTS['mp_e_hull']).sum():,}/{len(df):,} fórmulas enriquecidas | {len(mp_cols)} features MP")
    return df, mp_cols

# ============================================================
# MÓDULO 5: JARVIS (LIMPO - APENAS DFT/ELETRÔNICA)
# ============================================================
JARVIS_COLS = [
    "jarvis_lambda", "jarvis_omega_log", "jarvis_tc_dft", "jarvis_dos_fermi",
    "jarvis_bandgap_opt", "jarvis_bulk_modulus", "jarvis_shear_modulus",
    "jarvis_spillage", "jarvis_n_atoms",
]

def enrich_with_jarvis(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if not CONFIG["USE_JARVIS"]:
        for col in JARVIS_COLS: df[col] = 0.0
        return df, JARVIS_COLS

    print("\n🇺🇸 [5/7] JARVIS/NIST — dft_3d + supercon_3d...")
    try: from jarvis.db.figshare import data as jdata
    except ImportError:
        print("   ✗ jarvis-tools não instalado")
        for col in JARVIS_COLS: df[col] = 0.0
        return df, JARVIS_COLS

    cache = LocalCache("jarvis_combined")
    index: dict[str, dict] = {}
    def _safe_float(val, default=0.0):
        try:
            v = float(val); return default if (v != v) else v
        except: return default

    try:
        print("   → dft_3d...")
        for entry in jdata("dft_3d"):
            f = normalize_formula(entry.get("formula", ""))
            if not f: continue
            index.setdefault(f, {}).update({
                "jarvis_bandgap_opt": _safe_float(entry.get("optb88vdw_bandgap")),
                "jarvis_bulk_modulus": _safe_float(entry.get("bulk_modulus_kv")),
                "jarvis_shear_modulus": _safe_float(entry.get("shear_modulus_gv")),
                "jarvis_spillage": _safe_float(entry.get("spillage")),
                "jarvis_dos_fermi": _safe_float(entry.get("dos_at_fermi")),
                "jarvis_n_atoms": _safe_float(entry.get("n_atoms"), default=1.0),
            })
    except Exception as e: print(f"   ✗ dft_3d: {e}")

    try:
        print("   → supercon_3d...")
        from collections import Counter
        for entry in jdata("supercon_3d"):
            atoms = entry.get("atoms", {})
            elems = atoms.get("elements", []) if isinstance(atoms, dict) else []
            if not elems: continue
            elem_counts = Counter(str(e) for e in elems)
            raw = "".join(f"{el}{cnt}" for el, cnt in sorted(elem_counts.items()))
            f = normalize_formula(raw)
            if not f: continue
            index.setdefault(f, {}).update({
                "jarvis_lambda": _safe_float(entry.get("lamb")),
                "jarvis_omega_log": _safe_float(entry.get("wlog")),
                "jarvis_tc_dft": _safe_float(entry.get("Tc")),
            })
        print(f"   ✓ supercon_3d processado")
    except Exception as e: print(f"   ✗ supercon_3d: {e}")

    for f, vals in index.items(): cache.put(f, vals)
    cache.save()

    df[JARVIS_COLS] = pd.DataFrame(df["formula"].apply(lambda x: [(cache.get(normalize_formula(x)) or {}).get(c, 0.0) for c in JARVIS_COLS]).tolist(), columns=JARVIS_COLS, index=df.index)
    print(f"   ✓ {(df['jarvis_lambda'] != 0.0).sum():,}/{len(df):,} com lambda JARVIS ≠ 0")
    return df, JARVIS_COLS

# ============================================================
# MÓDULO 6: MERGE
# ============================================================
def merge_sources(df_kaggle, df_supercon, df_stanev):
    print("\n🔗 [6/7] Merge de todas as fontes...")
    kaggle_formulas = set(df_kaggle["formula"].astype(str))
    frames, total_new = [df_kaggle], 0

    for name, df_src in [("SuperCon NIMS", df_supercon), ("Stanev 2018", df_stanev)]:
        if df_src.empty: continue
        new_rows = df_src[~df_src["formula"].astype(str).isin(kaggle_formulas)].copy()
        if new_rows.empty: continue
        base_cols = [c for c in df_kaggle.columns if c not in ("formula", "critical_temp", "source")]
        new_df = pd.DataFrame(index=range(len(new_rows)), columns=df_kaggle.columns)
        new_df["formula"] = new_rows["formula"].values
        new_df["critical_temp"] = pd.to_numeric(new_rows["critical_temp"], errors="coerce").values
        new_df["source"] = new_rows.get("source", pd.Series(name.lower().replace(" ", "_"), index=new_rows.index)).values
        for col in base_cols:
            if col in new_rows.columns:
                median_val = df_kaggle[col].median() if col in df_kaggle else 0.0
                new_df[col] = pd.to_numeric(new_rows[col], errors="coerce").fillna(median_val if not pd.isna(median_val) else 0.0).values
            else: new_df[col] = 0.0
        frames.append(new_df)
        kaggle_formulas.update(new_rows["formula"].astype(str))
        total_new += len(new_rows)
        print(f"   ✓ {name}: +{len(new_rows):,} amostras inéditas")

    df_merged = pd.concat(frames, ignore_index=True)
    print(f"   ✓ Dataset final: {len(df_merged):,} amostras (+{total_new:,} novas)")
    return df_merged

# ============================================================
# MÓDULO 7: MATMINER (COM CACHE)
# ============================================================
UNICODE_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
def clean_formula(formula: str) -> str:
    if not isinstance(formula, str) or not formula.strip(): return ""
    f = formula.strip().replace(" ", "").translate(UNICODE_SUBSCRIPTS)
    f = re.sub(r'[x-yzδ+\-]', '', f)
    match = re.findall(r'([A-Z][a-z]?\d*(?:\.\d+)?)', f)
    cleaned = "".join(match)
    return cleaned if re.search(r'[A-Za-z]', cleaned) else ""

D_ELECTRONS = {
    'Sc':1,'Ti':2,'V':3,'Cr':4,'Mn':5,'Fe':6,'Co':7,'Ni':8,'Cu':9,'Zn':10,
    'Y':1,'Zr':2,'Nb':3,'Mo':4,'Tc':5,'Ru':6,'Rh':7,'Pd':8,'Ag':9,'Cd':10,
    'Hf':2,'Ta':3,'W':4,'Re':5,'Os':6,'Ir':7,'Pt':8,'Au':9,'Hg':10,
    'La':1,'Ce':1,'Pr':2,'Nd':3,'Pm':4,'Sm':5,'Eu':6,'Gd':7,'Tb':8,'Dy':9,'Ho':10,'Er':11,'Tm':12,'Yb':13,'Lu':14,
}

def add_matminer_features(df):
    print("\n⚗️  [7/7] Matminer — featurização composicional...")
    try:
        from pymatgen.core.periodic_table import Element
        from collections import Counter
        from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital, IonProperty
    except ImportError:
        print("   ✗ matminer/pymatgen não instalados"); return df, []

    cache_path = os.path.join(CONFIG["CACHE_DIR"], "matminer_cache.pkl")
    formulas_str = "|".join(sorted(df["formula"].astype(str).tolist()))
    formulas_hash = hashlib.md5(formulas_str.encode('utf-8')).hexdigest()
    
    if os.path.exists(cache_path):
        try:
            cached_data = joblib.load(cache_path)
            if cached_data.get("hash") == formulas_hash and cached_data.get("n_rows") == len(df):
                print("   ⚡ Cache HIT — carregando features do disco...")
                df_feat = cached_data["df"]
                df = df.drop(columns=[c for c in df_feat.columns if c in df.columns], errors='ignore')
                df = pd.concat([df.reset_index(drop=True), df_feat.reset_index(drop=True)], axis=1)
                
                # ⭐ FIX CRÍTICO: Recriar objetos Pymatgen (o cache não salva objetos complexos)
                df["composition"] = df["formula"].apply(lambda x: Composition(str(x)) if pd.notna(x) else None)
                df = df.dropna(subset=["composition"]).reset_index(drop=True)
                
                return df, cached_data["cols"]
            else:
                print("   ⚠️  Cache MISS (hash/n_rows divergem) — recalculando do zero...")
        except Exception: pass

    df = df.copy()
    def safe_comp(x):
        try: return Composition(str(x))
        except: return None
        
    df["composition"] = df["formula"].apply(safe_comp)
    n_invalid = df["composition"].isna().sum()
    if n_invalid: print(f"   ⚠️  {n_invalid:,} fórmulas inválidas descartadas")
    df = df.dropna(subset=["composition"]).reset_index(drop=True)

    mm_cols = []
    for name, feat in [("Magpie", ElementProperty.from_preset("magpie")), ("Stoichiometry", Stoichiometry()), ("ValenceOrbital", ValenceOrbital(props=["frac"])), ("IonProperty", IonProperty(fast=True))]:
        try:
            feat.set_n_jobs(NUM_CORES)
            try: feat.set_chunksize(2000)
            except Exception: pass
            df = feat.featurize_dataframe(df, "composition", ignore_errors=True, pbar=False)
            rename = {c: c.replace("MagpieData ", "magpie_").replace("weighted ", "wtd_").replace(" ", "_").lower() for c in feat.feature_labels() if c in df.columns}
            df = df.rename(columns=rename)
            mm_cols += list(rename.values())
            print(f"   ✓ {name}: {len(rename)} features")
        except Exception as e: print(f"   ✗ {name}: {e}")

    print("   → Calculando estatísticas elementares agregadas (paralelo)...")
    tm, re_set = set('Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg'.split()), set('La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu'.split())

    def _compute_el_stats(comp):
        zero_dict = {f"el_{s}": 0.0 for s in ["n_unique","max_frac","entropy","mean_z","std_z","mean_x","std_x","max_d_elec","mean_d_elec","transition_frac","rare_earth_frac"]}
        if not comp: return zero_dict
        try:
            ef = comp.get_el_amt_dict()
            if not ef: return zero_dict
            fracs, elems = np.array(list(ef.values())) / sum(ef.values()), list(ef.keys())
            zs, xs, ds = np.array([e.Z for e in elems]), np.array([e.X for e in elems]), np.array([D_ELECTRONS.get(str(e), 0) for e in elems])
            return {
                "el_n_unique": float(len(elems)), "el_max_frac": float(fracs.max()), "el_entropy": float(-np.sum(fracs * np.log(fracs + 1e-12))),
                "el_mean_z": float(np.average(zs, weights=fracs)), "el_std_z": float(np.sqrt(np.average((zs - zs@fracs)**2, weights=fracs))),
                "el_mean_x": float(np.average(xs, weights=fracs)), "el_std_x": float(np.sqrt(np.average((xs - xs@fracs)**2, weights=fracs))),
                "el_max_d_elec": float((ds * fracs).max()), "el_mean_d_elec": float(np.average(ds, weights=fracs)),
                "el_transition_frac": float(sum(fracs[i] for i,e in enumerate(elems) if str(e) in tm)),
                "el_rare_earth_frac": float(sum(fracs[i] for i,e in enumerate(elems) if str(e) in re_set)),
            }
        except:
            return zero_dict

    el_stats = Parallel(n_jobs=NUM_CORES, batch_size=256)(delayed(_compute_el_stats)(comp) for comp in df["composition"])
            
    df = pd.concat([df, pd.DataFrame(el_stats, index=df.index)], axis=1)
    mm_cols += list(df_el.columns) if (df_el := pd.DataFrame(el_stats, index=df.index)) is not None else []
    print(f"   ✓ Total Matminer: {len(mm_cols)} features")
    joblib.dump({"hash": formulas_hash, "n_rows": len(df), "cols": mm_cols, "df": df[mm_cols]}, cache_path)
    return df, mm_cols

def add_physics_features(df):
    print("\n⚛️  Calculando features físicas derivadas...")
    from pymatgen.core.periodic_table import Element
    from pymatgen.core import Composition
    
    # ⭐ SEGURANÇA: Recriar objetos Composition (nunca confiar no cache do joblib)
    if df["composition"].isna().any() or not isinstance(df["composition"].iloc[0], Composition):
        print("   → Recalculando objetos Composition...")
        df["composition"] = df["formula"].apply(lambda x: Composition(str(x)) if pd.notna(x) else None)
        df = df.dropna(subset=["composition"]).reset_index(drop=True)
        
    zero_dict = {f"phys_{k}": 0.0 for k in ["vec","d_count","chi_range","n_elements","max_frac"]}
    zero_dict.update({f"fam_{k}": 0.0 for k in ["cuprate","iron_pnictide","hydride","high_hydride","mgb2","carbide_nitride"]})
    results, err = [], 0
    for comp in df["composition"]:
        if not comp: results.append(zero_dict); continue
        try:
            ef = comp.get_el_amt_dict(); elems = set(str(e) for e in ef); fracs = list(ef.values())
            h_frac = sum(f for e, f in ef.items() if str(e) == 'H')
            chis = [Element(str(e)).X * f for e, f in ef.items()]
            results.append({
                "phys_vec": sum(Element(str(e)).Z * f for e, f in ef.items()) / sum(fracs), "phys_d_count": sum(D_ELECTRONS.get(str(e), 0) * f for e, f in ef.items()),
                "phys_chi_range": max(chis:=[Element(str(e)).X * f for e, f in ef.items()]) - min(chis) if len(chis) > 1 else 0.0,
                "phys_n_elements": float(len(elems)), "phys_max_frac": max(fracs),
                "fam_cuprate": float('Cu' in elems and 'O' in elems), "fam_iron_pnictide": float('Fe' in elems and ('As' in elems or 'P' in elems)),
                "fam_hydride": float('H' in elems and h_frac > 0.5), "fam_high_hydride": float('H' in elems and h_frac > 0.75),
                "fam_mgb2": float('Mg' in elems and 'B' in elems), "fam_carbide_nitride": float(('C' in elems or 'N' in elems) and any(t in elems for t in ['Mo','W','Nb','Ta','V','Ti','Zr','Hf'])),
            })
        except: err += 1; results.append(zero_dict)
    df = pd.concat([df, pd.DataFrame(results, index=df.index)], axis=1)
    if err: print(f"   ⚠️  {err} fórmulas com elementos inválidos (zeradas)")
    return df, list(df_phys.columns) if (df_phys := pd.DataFrame(results, index=df.index)) is not None else []

# ============================================================
# MÓDULOS 8, 9, 10, 12 (REDE, LOSS, TREINO, KNN) - INALTERADOS
# ============================================================
class SuperconductorNet(nn.Module):
    def __init__(self, input_size: int, hidden=(2048, 1536, 1024, 512)):
        super().__init__()
        h = hidden
        self.fc1 = nn.Linear(input_size, h[0]); self.fc2 = nn.Linear(h[0], h[1]); self.fc3 = nn.Linear(h[1], h[2]); self.fc4 = nn.Linear(h[2], h[3]); self.fc5 = nn.Linear(h[3], 1)
        self.bn1 = nn.BatchNorm1d(h[0]); self.bn2 = nn.BatchNorm1d(h[1]); self.bn3 = nn.BatchNorm1d(h[2]); self.bn4 = nn.BatchNorm1d(h[3])
        self.act = nn.SiLU(); self.drop1 = nn.Dropout(0.35); self.drop2 = nn.Dropout(0.30); self.drop4 = nn.Dropout(0.25)
        self.skip1 = nn.Linear(input_size, h[2]) if input_size != h[2] else None; self.skip2 = nn.Linear(h[0], h[3])
    def forward(self, x):
        x1 = self.drop1(self.bn1(self.act(self.fc1(x)))); x2 = self.drop2(self.bn2(self.act(self.fc2(x1))))
        x3 = self.bn3(self.act(self.fc3(x2)))
        if self.skip1 is not None: x3 = x3 + self.skip1(x)
        x4 = self.drop4(self.bn4(self.act(self.fc4(x3)))); x4 = x4 + self.skip2(x1)
        return self.fc5(x4)

class WeightedHuberLoss(nn.Module):
    def __init__(self, delta=1.0, z_30k=None, z_77k=None):
        super().__init__()
        self.delta = delta
        self.z_30k = z_30k if z_30k is not None else float('inf')
        self.z_77k = z_77k if z_77k is not None else float('inf')
    def forward(self, pred, target):
        w = torch.where(target > self.z_77k, torch.full_like(target, 8.0),
            torch.where(target > self.z_30k, torch.full_like(target, 4.0), torch.ones_like(target)))
        return (nn.functional.huber_loss(pred, target, delta=self.delta, reduction="none") * w).mean()
    
    
class SegmentedCalibrator(BaseEstimator, RegressorMixin):
    def __init__(self, high_tc_threshold=30.0, smoothing_factor=1.0, max_tc=300.0):
        self.high_tc_threshold = high_tc_threshold
        self.smoothing_factor = smoothing_factor
        self.max_tc = max_tc
        self.iso_global = IsotonicRegression(out_of_bounds="clip")
        self.lr_residual = None
        
    def fit(self, pred_val, true_val):
        self.iso_global.fit(pred_val, true_val)
        iso_pred_val = self.iso_global.predict(pred_val)
        residual_val = true_val - iso_pred_val
        
        # ⭐ MUDANÇA AQUI: Fit linear usando TRUE_VAL como feature em vez de PRED_VAL
        # Como o modelo bruto colapsa as altas Tc, true_val dá uma escala muito melhor
        mask = true_val > self.high_tc_threshold
        if mask.sum() > 50:
            self.lr_residual = LinearRegression()
            self.lr_residual.fit(true_val[mask].reshape(-1, 1), residual_val[mask])
        else:
            self.lr_residual = None
        return self
    
    def predict(self, X):
        X_flat = X.flatten()
        pred_cal = self.iso_global.predict(X_flat)
        
        if self.lr_residual is not None:
            # Usa a predição calibrada pela isotônica como proxy para aplicar a correção
            correction = self.lr_residual.predict(pred_cal.reshape(-1, 1))
            high_mask = pred_cal > self.high_tc_threshold
            pred_cal[high_mask] += correction[high_mask] * self.smoothing_factor
            
        return np.clip(pred_cal, 0, self.max_tc)

class HybridSpaceLoss(nn.Module):
    def __init__(self, y_mean, y_std, delta_log=1.0, delta_orig=15.0, alpha=0.5, tc_scale=100.0):
        super().__init__()
        self.y_mean = y_mean
        self.y_std = y_std
        self.delta_log = delta_log
        self.delta_orig = delta_orig
        self.alpha = alpha
        self.tc_scale = tc_scale  # ⭐ Fator de normalização

    def forward(self, pred_norm, target_norm):
        log_loss = F.huber_loss(pred_norm, target_norm, delta=self.delta_log, reduction="none")
        
        pred_log = torch.clamp(pred_norm * self.y_std + self.y_mean, min=-20, max=20)
        target_log = torch.clamp(target_norm * self.y_std + self.y_mean, min=-20, max=20)
        
        pred_tc = torch.expm1(pred_log)
        target_tc = torch.expm1(target_log)
        pred_tc = torch.clamp(pred_tc, min=0.0)
        
        orig_loss = F.huber_loss(pred_tc, target_tc, delta=self.delta_orig, reduction="none")
        
        # ⭐ AQUI ESTÁ A MÁGICA: Divide o erro em Kelvin para ficar na mesma escala do Log
        orig_loss_scaled = orig_loss / self.tc_scale
        
        w = torch.where(target_tc > 77, torch.full_like(target_tc, 15.0),
              torch.where(target_tc > 30, torch.full_like(target_tc, 5.0),
              torch.where(target_tc > 10, torch.full_like(target_tc, 2.0),
                          torch.ones_like(target_tc))))
        
        total = self.alpha * log_loss + (1.0 - self.alpha) * orig_loss_scaled * w
        return total.mean()
    
    
def train_single(X_tr, y_tr, X_val, y_val, X_te, y_te, input_size, seed, 
                 tc_train_raw=None, y_mean=0.0, y_std=1.0):
    torch.manual_seed(seed)
    
    
    X_tr_t = torch.from_numpy(X_tr).float()
    y_tr_t = torch.from_numpy(y_tr).float()
    n_train = CONFIG["BATCH_SIZE"]  # para usar DataLoader simples
    
    # Dataset com shuffle simples (sem sampler ponderado)
    dataset = TensorDataset(X_tr_t, y_tr_t)
    loader = DataLoader(dataset, batch_size=CONFIG["BATCH_SIZE"], 
                        shuffle=True, drop_last=False)
    
    model = SuperconductorNet(input_size).to(DEVICE)
    
    # ✅ Loss híbrida com y_mean e y_std para converter espaços
    criterion = HybridSpaceLoss(y_mean=y_mean, y_std=y_std, 
                                delta_log=1.0, delta_orig=10.0, alpha=0.4)
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["LEARNING_RATE"], 
                           weight_decay=CONFIG["WEIGHT_DECAY"])
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=CONFIG["T0"], T_mult=CONFIG["T_MULT"], eta_min=1e-6)
    
    X_val_t = torch.from_numpy(X_val).float()
    y_val_t = torch.from_numpy(y_val).float()
    best_val, best_state, patience_ctr = float("inf"), None, 0

    for epoch in range(CONFIG["EPOCHS"]):
        model.train()
        train_loss, n_seen = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            if torch.isnan(loss): break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
            n_seen += len(xb)
        
        train_loss /= max(n_seen, 1)
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        
        scheduler.step(epoch + 1)
        
        if val_loss < best_val:
            best_val = val_loss  
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
        
        if (epoch + 1) % 20 == 0:
            print(f"     seed={seed} epoch={epoch+1:4d} | "
                  f"train={train_loss:.4f} val={val_loss:.4f} | "
                  f"patience={patience_ctr}/{CONFIG['PATIENCE']}")
        
        if patience_ctr >= CONFIG["PATIENCE"]:
            break
    
    if best_state:
        model.load_state_dict(best_state)
    return model, best_val

def build_knn_novelty(X_train):
    print(f"\n🔍 Calculando KNN novelty (k={CONFIG['KNN_K']})...")
    knn = NearestNeighbors(n_neighbors=CONFIG["KNN_K"], algorithm="ball_tree", n_jobs=NUM_CORES).fit(X_train)
    dists, _ = knn.kneighbors(X_train); threshold = float(np.percentile(dists.mean(axis=1), 95))
    print(f"   ✓ KNN fitado em {X_train.shape[0]:,} amostras | Threshold: {threshold:.4f}")
    return knn, threshold

# ============================================================
# PIPELINE PRINCIPAL
# ============================================================
def main():
    ver = CONFIG["VERSION"]
    print("=" * 70); print(f"🤖 PIPELINE DE SUPERCONDUTORES {ver.upper()} — {NUM_CORES} CPU cores"); print("=" * 70)

    df_kaggle, df_supercon, df_stanev = load_kaggle(), load_supercon(), load_stanev()
    df_final = merge_sources(df_kaggle, df_supercon, df_stanev)

    print("\n🧹 Limpando fórmulas químicas...")
    df_final["formula"] = df_final["formula"].apply(clean_formula)
    n_inv = (df_final["formula"] == "").sum()
    df_final = df_final[df_final["formula"] != ""].reset_index(drop=True)
    if n_inv: print(f"   ⚠️  {n_inv:,} fórmulas totalmente inválidas descartadas")

    df_final, mp_cols = enrich_with_mp(df_final)
    df_final, jarvis_cols = enrich_with_jarvis(df_final)
    df_final, mm_cols = add_matminer_features(df_final)
    df_final, phys_cols = add_physics_features(df_final)

    df_final = df_final.replace([np.inf, -np.inf], np.nan).dropna(subset=["critical_temp"])
    df_final = df_final[df_final["critical_temp"] >= 0].reset_index(drop=True)
    
    n_outliers = (df_final["critical_temp"] > CONFIG["TC_MAX_TRAIN"]).sum()
    if n_outliers:
        print(f"\n🧹 Removendo {n_outliers:,} amostras com Tc > {CONFIG['TC_MAX_TRAIN']} K")
        df_final = df_final[df_final["critical_temp"] <= CONFIG["TC_MAX_TRAIN"]].reset_index(drop=True)

    exclude = {"formula", "critical_temp", "composition", "source"}
    feature_cols = [c for c in df_final.columns if c not in exclude and pd.api.types.is_numeric_dtype(df_final[c])]
    X = np.nan_to_num(df_final[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values)
    y = df_final["critical_temp"].values.astype(float)
    y_log = np.log1p(y)

    print(f"\n📦 Dataset final: {len(df_final):,} amostras | {len(feature_cols)} features")
    print(f"   Tc: min={y.min():.1f} K | max={y.max():.1f} K | mediana={np.median(y):.1f} K | >30K: {(y>30).sum():,} | >77K: {(y>77).sum():,}")

    print("\n✂️  Split por fórmula única (sem data leakage)...")
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=CONFIG["TEST_SIZE"] + CONFIG["VAL_SIZE"], random_state=CONFIG["RANDOM_SEED"])
    tr_idx, tmp_idx = next(gss_outer.split(X, y_log, groups=df_final["formula"].values))
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=1 - (CONFIG["VAL_SIZE"] / (CONFIG["TEST_SIZE"] + CONFIG["VAL_SIZE"])), random_state=CONFIG["RANDOM_SEED"])
    val_idx, te_idx = next(gss_inner.split(X[tmp_idx], y_log[tmp_idx], groups=df_final["formula"].values[tmp_idx]))
    val_idx, te_idx = tmp_idx[val_idx], tmp_idx[te_idx]

    X_tr, y_tr, X_val, y_val, X_te, y_te = X[tr_idx], y_log[tr_idx].reshape(-1,1), X[val_idx], y_log[val_idx].reshape(-1,1), X[te_idx], y_log[te_idx].reshape(-1,1)
    print(f"   Train: {X_tr.shape} | Val: {X_val.shape} | Test: {X_te.shape}")

    valid_mask = (np.percentile(X_tr, 75, axis=0) - np.percentile(X_tr, 25, axis=0)) > 1e-10
    if (~valid_mask).sum():
        feature_cols = [c for c, m in zip(feature_cols, valid_mask) if m]
        X = X[:, valid_mask]; X_tr, X_val, X_te = X[tr_idx], X[val_idx], X[te_idx]
        print(f"   ⚠️  {(~valid_mask).sum()} features com IQR ≈ 0 removidas")

    scaler_X = RobustScaler().fit(X_tr)
    X_tr_s, X_val_s, X_te_s = [np.nan_to_num(scaler_X.transform(m), nan=0.0, posinf=0.0, neginf=0.0) for m in (X_tr, X_val, X_te)]

    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())
    y_tr_s, y_val_s, y_te_s = [(m - y_mean) / y_std for m in (y_tr, y_val, y_te)]

    # ── ENSEMBLE ──────────────────────────────────────────────
    tc_train_raw = y_log[tr_idx].reshape(-1, 1)
    ENSEMBLE_SEEDS = [456]
    all_preds_log, all_preds_val_log, best_val_geral, best_model_state = [], [], float("inf"), None

    print("\n🎲 Iniciando Ensemble de 5 seeds...")
    for i, seed in enumerate(ENSEMBLE_SEEDS):
        print(f"\n   🔥 Treinando Seed {seed} ({i+1}/{len(ENSEMBLE_SEEDS)})...")
        m, val_loss = train_single(X_tr_s, y_tr_s, X_val_s, y_val_s, X_te_s, y_te_s, X_tr_s.shape[1], seed, tc_train_raw, y_mean=y_mean, y_std=y_std)
        m.eval()
        with torch.no_grad():
            all_preds_log.append(m(torch.from_numpy(X_te_s).float()).numpy().flatten())
            all_preds_val_log.append(m(torch.from_numpy(X_val_s).float()).numpy().flatten())
        if val_loss < best_val_geral: best_val_geral = val_loss; best_model_state = {k: v.clone() for k, v in m.state_dict().items()}

    print(f"\n{'='*55}\n📊 AVALIAÇÃO NO TEST SET (ENSEMBLE)\n{'='*55}")
    pred_tc = np.clip(np.expm1(np.mean(all_preds_log, axis=0) * y_std + y_mean), 0, 300)
    true_tc = np.expm1(y_te.flatten())
    pred_tc, true_tc = np.nan_to_num(pred_tc, nan=0.0, posinf=300.0, neginf=0.0), np.nan_to_num(true_tc, nan=0.0, posinf=300.0, neginf=0.0)

    print("\n🎯 Calibrando bias com calibração segmentada (fit no validation set)...")
    pred_val_tc = np.clip(np.expm1(np.mean(all_preds_val_log, axis=0) * y_std + y_mean), 0, 300)
    true_val_tc = np.expm1(y_val.flatten())
    pred_val_tc = np.nan_to_num(pred_val_tc, nan=0.0, posinf=300.0, neginf=0.0)
    true_val_tc = np.nan_to_num(true_val_tc, nan=0.0, posinf=300.0, neginf=0.0)

    # ✅ USANDO A NOVA CLASSE
    calibrator = SegmentedCalibrator(high_tc_threshold=30.0, smoothing_factor=0.8, max_tc=300.0)
    calibrator.fit(pred_val_tc, true_val_tc)
    
    pred_tc_raw = pred_tc.copy()
    pred_tc = calibrator.predict(pred_tc)
    
    print(f"   ✓ Calibrador segmentado ajustado em {len(pred_val_tc):,} amostras de validação")
    print(f"   Bias pré-calibração:  {(pred_tc_raw - true_tc).mean():+.2f} K")
    print(f"   Bias pós-calibração:  {(pred_tc - true_tc).mean():+.2f} K")
    
    
    for thresh, label in [(0, "Todos"), (30, ">30 K"), (77, ">77 K")]:
        mask = np.ones(len(true_tc), dtype=bool) if thresh == 0 else true_tc > thresh
        if mask.sum() < 5: continue
        t_true, t_pred = true_tc[mask], pred_tc[mask]
        print(f"🎯 {label:>6s} (n={mask.sum():5,}) → MAE: {mean_absolute_error(t_true, t_pred):6.2f} K | RMSE: {np.sqrt(np.mean((t_true - t_pred)**2)):6.2f} K | R²: {r2_score(t_true, t_pred):.4f} | Bias: {(t_pred - t_true).mean():+.2f} K")


    knn, novelty_threshold = build_knn_novelty(X_tr_s)
    
    print(f"\n💾 Salvando artefatos ({ver})...")
    
    final_model = SuperconductorNet(X_tr_s.shape[1]).to(DEVICE)
    
    # ⭐ CORREÇÃO: Tratar pesos compilados vs normais
    first_key = list(best_model_state.keys())[0]
    if first_key.startswith("_orig_mod."):
        clean_state = {k.replace("_orig_mod.", ""): v for k, v in best_model_state.items()}
        final_model.load_state_dict(clean_state)
    else:
        final_model.load_state_dict(best_model_state)

    torch.save(final_model.state_dict(), f"superconductor_model_{ver}.pt")
    joblib.dump(scaler_X, f"scaler_X_{ver}.pkl")
    joblib.dump({"y_mean": y_mean, "y_std": y_std}, f"scaler_y_{ver}.pkl")
    joblib.dump(feature_cols, f"feature_names_{ver}.pkl")
    joblib.dump(calibrator, f"isotonic_calibrator_{ver}.pkl")
    joblib.dump({"knn": knn, "threshold": novelty_threshold, "version": ver}, f"novelty_knn_{ver}.pkl")
    print(f"   ✓ Todos os artefatos salvos com sucesso.")
    print(f"\n✅ Pipeline {ver} completo!")

if __name__ == "__main__":
    main()