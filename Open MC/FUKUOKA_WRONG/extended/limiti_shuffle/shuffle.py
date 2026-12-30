import pandas as pd
import papermill as pm
import os
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="papermill")

# ==========================================
# PARAMETRI CONFIGURABILI DALL'UTENTE
# ==========================================
TARGET_PITCHES = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]

# Arricchimento fissato sull'anello di riferimento (es. 0.00711 = 0.711% Uranio Naturale, 0.05 = 5%)
BASE_ENRICHMENT = 0.00711  

# Limiti fisici sugli arricchimenti (0.1% min, 100% max)
ENRICH_MIN_BOUND = 0.001   # 0.1%
ENRICH_MAX_BOUND = 1.000   # 100.0%

# Tolleranza di convergenza su k_eff (15 pcm = 0.00015)
K_TOLERANCE = 0.00015      

# Soglia deviazione standard per distinguere punti ad alta statistica dal low-stat
HIGHSTAT_STD_MAX = 0.00025

# Parametri operativi e percorsi file
WATER_PERC = 0.15
BASE_PITCH_CM = 3.55075
NOTEBOOK_AUTO = 'auto.ipynb'
KMAX_FILE = 'k_max.txt'
HISTORICAL_FILE_1 = "result_auto_lowstat.txt"
HISTORICAL_FILE_2 = "result_auto.txt"
OUTPUT_FINAL = "result_final.txt"


# ==========================================
# FUNZIONI DI SUPPORTO E PARSING
# ==========================================
def clamp_enrichment(val):
    """Forza l'arricchimento dentro [ENRICH_MIN_BOUND, ENRICH_MAX_BOUND]."""
    return float(np.clip(val, ENRICH_MIN_BOUND, ENRICH_MAX_BOUND))

def parse_kmax_file(filename):
    data = []
    with open(filename, 'r') as file:
        lines = file.readlines()
        
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        cols = [col.strip() for col in line.split('|')]
        if len(cols) == 4:
            pressione = float(cols[0])
            pitch = float(cols[1])
            k_max, sigma_k = map(float, cols[2].split('+/-'))
            delta_rho, err_rho = map(float, cols[3].split('+/-'))
            data.append([pressione, pitch, k_max, sigma_k, delta_rho, err_rho])
            
    columns = ['Pressione_atm', 'Pitch', 'k_max', 'sigma_k', 'Delta_rho_pcm', 'err_rho_pcm']
    return pd.DataFrame(data, columns=columns)

def parse_result_auto(filename):
    data = []
    if not os.path.exists(filename):
        return pd.DataFrame()
        
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('-') or line.startswith('=') or \
               'intensità' in line or 'Arricchimento' in line or \
               'Target' in line or 'Settings' in line or 'Pres [Pa]' in line or \
               'PITCH [cm]' in line:
                continue
            cols = line.split()
            if len(cols) == 12:
                try:
                    vals = list(map(float, cols))
                    if vals[0] > 1000:
                        data.append(vals)
                except ValueError:
                    continue
                    
    columns = ['Pres_Pa', 'Pitch_cm', 'Perc_water', 'arricchimento_int', 'arricchimento_ext', 
               'T_water_K', 'T_fuel_K', 'k_eff', 'std_dev', 'k_max', 'k_max_std', 'compatibility']
    return pd.DataFrame(data, columns=columns)

def get_completed_configs(filename, base_enrich_frac, target_water):
    """
    Legge result_final.txt e restituisce una lista di tuple (pitch, fixed_ring)
    già convergenti e salvate, per evitare di rilanciarle.
    """
    completed = []
    if not os.path.exists(filename):
        return completed

    base_pct = base_enrich_frac * 100.0
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('-') or line.startswith('=') or 'Pres' in line:
                continue
            cols = line.split()
            if len(cols) == 12:
                try:
                    pitch_val = float(cols[1])
                    water_val = float(cols[2])
                    a_int_pct = float(cols[3])
                    a_ext_pct = float(cols[4])
                    if not np.isclose(water_val, target_water, atol=1e-3):
                        continue
                    if np.isclose(a_ext_pct, base_pct, atol=0.02):
                        completed.append((pitch_val, 'EXT'))
                    if np.isclose(a_int_pct, base_pct, atol=0.02):
                        completed.append((pitch_val, 'INT'))
                except ValueError:
                    continue
    return completed

def is_already_completed(completed_list, m_val, fixed_ring):
    return any(np.isclose(m_val, p_done, atol=1e-4) and r_done == fixed_ring for p_done, r_done in completed_list)

def get_historical_points(df_hist, m_val, target_water, fixed_ring, fixed_enrich_frac):
    """
    Recupera dallo storico eventuali simulazioni già fatte per lo stesso pitch,
    percentuale d'acqua e arricchimento fissato sull'anello scelto ('INT' o 'EXT').
    Restituisce:
      - k_dict_all: tutti i punti pesati (lowstat + highstat)
      - k_dict_highstat: SOLO i punti già simulati ad alta statistica (std_dev <= HIGHSTAT_STD_MAX)
      - sub: DataFrame filtrato
    """
    if df_hist.empty:
        return {}, {}, pd.DataFrame()

    pitch_cm_expected = m_val * BASE_PITCH_CM
    sub = df_hist[
        (
            np.isclose(df_hist['Pitch_cm'], pitch_cm_expected, atol=0.02) |
            np.isclose(df_hist['Pitch_cm'], m_val, atol=0.01)
        ) &
        np.isclose(df_hist['Perc_water'], target_water, atol=1e-3)
    ].copy()

    if sub.empty:
        return {}, {}, pd.DataFrame()

    fixed_pct = fixed_enrich_frac * 100.0
    if fixed_ring == 'EXT':
        sub = sub[np.isclose(sub['arricchimento_ext'], fixed_pct, atol=0.02)].copy()
        free_col = 'arricchimento_int'
    else:
        sub = sub[np.isclose(sub['arricchimento_int'], fixed_pct, atol=0.02)].copy()
        free_col = 'arricchimento_ext'

    if sub.empty:
        return {}, {}, pd.DataFrame()

    sub['free_round'] = sub[free_col].round(3)
    k_dict_all = {}
    for free_pct, group in sub.groupby('free_round'):
        free_frac = clamp_enrichment(free_pct / 100.0)
        weights = 1.0 / (group['std_dev'].values ** 2)
        k_weighted = np.sum(group['k_eff'].values * weights) / np.sum(weights)
        k_dict_all[free_frac] = float(k_weighted)

    sub_hs = sub[sub['std_dev'] <= HIGHSTAT_STD_MAX]
    k_dict_highstat = {}
    for free_pct, group in sub_hs.groupby('free_round'):
        free_frac = clamp_enrichment(free_pct / 100.0)
        weights = 1.0 / (group['std_dev'].values ** 2)
        k_weighted = np.sum(group['k_eff'].values * weights) / np.sum(weights)
        k_dict_highstat[free_frac] = float(k_weighted)

    return k_dict_all, k_dict_highstat, sub

def predict_next_enrichment(k_vals_dict, k_target):
    """
    Predice il prossimo arricchimento libero tramite bracketing stretto + fit pesato
    o estrapolazione lineare, filtrando il rumore statistico Monte Carlo.
    """
    if len(k_vals_dict) < 2:
        return None

    items = sorted(k_vals_dict.items(), key=lambda x: x[0])
    a_grouped, k_grouped = [], []
    cluster_a, cluster_k = [items[0][0]], [items[0][1]]

    for a_v, k_v in items[1:]:
        if abs(a_v - np.mean(cluster_a)) <= 2e-4:
            cluster_a.append(a_v)
            cluster_k.append(k_v)
        else:
            a_grouped.append(float(np.mean(cluster_a)))
            k_grouped.append(float(np.mean(cluster_k)))
            cluster_a, cluster_k = [a_v], [k_v]

    a_grouped.append(float(np.mean(cluster_a)))
    k_grouped.append(float(np.mean(cluster_k)))

    a_arr = np.array(a_grouped)
    k_arr = np.array(k_grouped)

    sort_idx = np.argsort(k_arr)
    k_arr = k_arr[sort_idx]
    a_arr = a_arr[sort_idx]

    if len(k_arr) < 2:
        return None

    # Caso interpolazione (bracketing)
    if k_arr[0] <= k_target <= k_arr[-1]:
        idx_high = int(np.searchsorted(k_arr, k_target))
        idx_high = min(max(idx_high, 1), len(k_arr) - 1)
        idx_low = idx_high - 1

        k_low, k_high = k_arr[idx_low], k_arr[idx_high]
        a_low, a_high = a_arr[idx_low], a_arr[idx_high]

        if (k_high - k_low) > 3e-4:
            a_secant = a_low + (a_high - a_low) * (k_target - k_low) / (k_high - k_low)
        else:
            a_secant = 0.5 * (a_low + a_high)

        near_mask = np.abs(k_arr - k_target) <= 0.025
        if np.sum(near_mask) >= 3 and (k_arr[near_mask][-1] - k_arr[near_mask][0]) > 1e-3:
            weights = 1.0 / (np.abs(k_arr[near_mask] - k_target) + 5e-4)
            m_lin, q_lin = np.polyfit(k_arr[near_mask], a_arr[near_mask], deg=1, w=weights)
            a_fit = m_lin * k_target + q_lin
            lo, hi = min(a_low, a_high), max(a_low, a_high)
            margin = 0.05 * (hi - lo)
            a_new = float(np.clip(a_fit, lo + margin, hi - margin))
        else:
            a_new = a_secant

    # Caso estrapolazione verso il basso
    elif k_target < k_arr[0]:
        idx_ref = next((i for i in range(1, len(k_arr)) if (k_arr[i] - k_arr[0]) >= 0.003), len(k_arr) - 1)
        slope = (a_arr[idx_ref] - a_arr[0]) / max(k_arr[idx_ref] - k_arr[0], 1e-5)
        a_new = a_arr[0] + slope * (k_target - k_arr[0])
    # Caso estrapolazione verso l'alto
    else:
        idx_ref = next((i for i in range(len(k_arr) - 2, -1, -1) if (k_arr[-1] - k_arr[i]) >= 0.003), 0)
        slope = (a_arr[-1] - a_arr[idx_ref]) / max(k_arr[-1] - k_arr[idx_ref], 1e-5)
        a_new = a_arr[-1] + slope * (k_target - k_arr[-1])

    return clamp_enrichment(a_new)


# ==========================================
# RICERCA ARRICCHIMENTO CON CONTROLLI DI SICUREZZA
# ==========================================
def find_matching_enrichment(m, p, w, k_target, std_k_max, iter_kmax, fixed_ring, fixed_enrich, df_history, is_first_flag):
    """
    Cerca l'arricchimento sull'anello libero affinché k_eff = k_target entro K_TOLERANCE (15 pcm).
    Recupera eventuali punti già simulati ad alta statistica per ripartire esattamente da dove
    ci si era fermati, usando lo storico a bassa statistica solo per il punto di partenza.
    """
    label = f"BASE_{fixed_ring}_{fixed_enrich*100:.3f}%"
    print(f"\n   >>> Ricerca configurazione [{label}] (fissato anello {fixed_ring} = {fixed_enrich*100:.3f}%) <<<")

    k_vals_hist, k_vals_highstat, sub_hist = get_historical_points(df_history, m, w, fixed_ring, fixed_enrich)

    # 0. CONTROLLO MATCH STORICO AD ALTA STATISTICA A ZERO SIMULAZIONI
    if not sub_hist.empty:
        sub_hist['delta_k'] = np.abs(sub_hist['k_eff'] - k_target)
        best_row = sub_hist.loc[sub_hist['delta_k'].idxmin()]
        if best_row['delta_k'] <= K_TOLERANCE and best_row['std_dev'] <= HIGHSTAT_STD_MAX:
            record = {
                'pressione_atm': p,
                'moltiplicatore': m,
                'perc_water': w,
                'arricch_INT': float(best_row['arricchimento_int']),
                'arricch_EXT': float(best_row['arricchimento_ext']),
                't_water': float(best_row['T_water_K']),
                't_fuel': float(best_row['T_fuel_K']),
                'k_max': k_target,
                'std_k_max': std_k_max,
                'k_auto': float(best_row['k_eff']),
                'std_k_auto': float(best_row['std_dev']),
                'compatibilita': float(best_row['compatibility'])
            }
            print(f"   -> [MATCH STORICO IMMEDIATO] Trovata a 0 run! a_INT={record['arricch_INT']:.3f}%, a_EXT={record['arricch_EXT']:.3f}% (scarto {best_row['delta_k']*1e5:.1f} pcm)")
            return True, record, is_first_flag

    # 1. CONTROLLO PREVENTIVO DI IMPOSSIBILITÀ DALLO STORICO
    if k_vals_hist:
        max_a_hist = max(k_vals_hist.keys())
        if max_a_hist >= 0.995 and k_vals_hist[max_a_hist] < k_target - 0.002:
            print(f"   -> [SKIP STORICO - IMPOSSIBILE] Già noto dallo storico che al {max_a_hist*100:.1f}% k={k_vals_hist[max_a_hist]:.5f} < target ({k_target:.5f}).")
            return False, None, is_first_flag

    # 2. CODA INIZIALE DI ESPLORAZIONE (dà priorità ai punti ad alta statistica solo se ben separati!)
    if len(k_vals_highstat) >= 2:
        k_span = max(k_vals_highstat.values()) - min(k_vals_highstat.values())
        if k_span >= 0.0005:
            print(f"   [RESUME HIGH-STAT] Recuperati {len(k_vals_highstat)} punti ad alta statistica (span sufficiente).")
            a_pred = predict_next_enrichment(k_vals_highstat, k_target)
        else:
            print(f"   [RESUME HIGH-STAT + STORICO] Recuperati {len(k_vals_highstat)} punti ad alta statistica troppo vicini (span={k_span*1e5:.1f} pcm): integro con storico.")
            filtered_hist = {
                ah: kh for ah, kh in k_vals_hist.items()
                if all(abs(ah - a_hs) > 0.005 for a_hs in k_vals_highstat.keys())
            }
            a_pred = predict_next_enrichment({**filtered_hist, **k_vals_highstat}, k_target)
        a_queue = [a_pred] if a_pred is not None else [ENRICH_MAX_BOUND]
    elif len(k_vals_highstat) == 1:
        print(f"   [RESUME HIGH-STAT] Recuperato 1 punto ad alta statistica + storico.")
        a_hs = list(k_vals_highstat.keys())[0]
        filtered_hist = {ah: kh for ah, kh in k_vals_hist.items() if abs(ah - a_hs) > 0.005}
        merged = {**filtered_hist, **k_vals_highstat}
        a_pred = predict_next_enrichment(merged, k_target)
        a_queue = [a_pred] if a_pred is not None else [ENRICH_MAX_BOUND]
    elif len(k_vals_hist) >= 2:
        print(f"   [WARM-START] Recuperati {len(k_vals_hist)} punti storici per il punto di partenza.")
        a_pred = predict_next_enrichment(k_vals_hist, k_target)
        a_queue = [a_pred] if a_pred is not None else [ENRICH_MAX_BOUND]
    elif len(k_vals_hist) == 1:
        print(f"   [WARM-START] Recuperato 1 punto storico.")
        existing_a = list(k_vals_hist.keys())[0]
        second_a = ENRICH_MAX_BOUND if k_vals_hist[existing_a] < k_target else ENRICH_MIN_BOUND
        a_queue = [second_a]
    else:
        a_queue = [ENRICH_MAX_BOUND]

    iter_count = 0
    max_iters = 20
    best_record = None
    best_delta_k = np.inf

    while iter_count < max_iters and a_queue:
        a_free = clamp_enrichment(a_queue.pop(0))

        # Evita duplicati rispetto ai punti già simulati ad alta statistica (passo fine 0.005%)
        if any(np.isclose(a_free, old_a, atol=2e-5) for old_a in k_vals_highstat.keys()):
            closest_a = min(k_vals_highstat.keys(), key=lambda x: abs(x - a_free))
            direction = 1.0 if k_vals_highstat[closest_a] < k_target else -1.0
            found_free = False
            for mult in [1, 2, 3, 4]:
                cand = clamp_enrichment(closest_a + direction * mult * 5e-5)
                if not any(np.isclose(cand, old_a, atol=2e-5) for old_a in k_vals_highstat.keys()):
                    a_free = cand
                    found_free = True
                    break
            if not found_free:
                print(f"   [STOP] Risoluzione massima raggiunta senza convergenza entro {K_TOLERANCE*1e5:.0f} pcm.")
                break

        if fixed_ring == 'EXT':
            a_ext, a_int = fixed_enrich, a_free
        else:
            a_int, a_ext = fixed_enrich, a_free

        print(f"   [TEST {iter_count+1}/{max_iters}] Pitch={m:.2f} | a_INT={a_int*100:.3f}% | a_EXT={a_ext*100:.3f}%")
        pm.execute_notebook(
            NOTEBOOK_AUTO, os.devnull,
            cwd=os.getcwd(),
            parameters=dict(
                moltiplicatore=m,
                pressione=p,
                water_perc=w,
                enrich_min=a_ext,
                enrich_max=a_int,
                is_first_run=is_first_flag,
                iter=iter_kmax
            )
        )
        is_first_flag = False

        df_res = parse_result_auto('result_auto.txt')
        idx = len(df_res) - 1
        k_auto = float(df_res['k_eff'].iloc[idx])
        std_k_auto = float(df_res['std_dev'].iloc[idx])
        T_water = float(df_res['T_water_K'].iloc[idx])
        T_fuel = float(df_res['T_fuel_K'].iloc[idx])
        sigma = float(df_res['compatibility'].iloc[idx])

        k_vals_highstat[a_free] = k_auto
        delta_k_abs = abs(k_target - k_auto)

        record = {
            'pressione_atm': p,
            'moltiplicatore': m,
            'perc_water': w,
            'arricch_INT': a_int * 100.0,
            'arricch_EXT': a_ext * 100.0,
            't_water': T_water,
            't_fuel': T_fuel,
            'k_max': k_target,
            'std_k_max': std_k_max,
            'k_auto': k_auto,
            'std_k_auto': std_k_auto,
            'compatibilita': sigma
        }

        if delta_k_abs < best_delta_k:
            best_delta_k = delta_k_abs
            best_record = record

        # 1. CONTROLLO CONVERGENZA (15 pcm)
        if delta_k_abs <= K_TOLERANCE:
            print(f"   -> [CONVERGENZA] Match trovato! a_INT={a_int*100:.3f}%, a_EXT={a_ext*100:.3f}% | k={k_auto:.5f} +/- {std_k_auto:.5f} (scarto {delta_k_abs*1e5:.1f} pcm)")
            return True, record, is_first_flag

        # 2. CONTROLLO DI SICUREZZA LIMITE SUPERIORE
        if np.isclose(a_free, ENRICH_MAX_BOUND, atol=1e-4) and k_auto < k_target - K_TOLERANCE:
            print(f"   -> [SICUREZZA - IMPOSSIBILE] Anche al {ENRICH_MAX_BOUND*100:.1f}% sull'anello libero, k={k_auto:.5f} < target ({k_target:.5f}). Configurazione fisicamente irrealizzabile!")
            return False, best_record, is_first_flag

        # 3. CONTROLLO DI SICUREZZA LIMITE INFERIORE
        if np.isclose(a_free, ENRICH_MIN_BOUND, atol=1e-4) and k_auto > k_target + K_TOLERANCE:
            print(f"   -> [SICUREZZA - SOVRAREATTIVO] Anche al {ENRICH_MIN_BOUND*100:.1f}% sull'anello libero, k={k_auto:.5f} > target ({k_target:.5f}). Configurazione troppo reattiva!")
            return False, best_record, is_first_flag

        # Se partivamo da 0 punti storici e il 100% è sopra target, aggiungiamo 0.1%
        if iter_count == 0 and not k_vals_hist and len(k_vals_highstat) == 1 and k_auto > k_target:
            a_queue.append(ENRICH_MIN_BOUND)

        iter_count += 1

        # 4. PREDIZIONE DEL PROSSIMO PUNTO
        if not a_queue and iter_count < max_iters:
            if len(k_vals_highstat) >= 2:
                k_span = max(k_vals_highstat.values()) - min(k_vals_highstat.values())
                if k_span >= 0.0005:
                    a_new = predict_next_enrichment(k_vals_highstat, k_target)
                else:
                    filtered_hist = {
                        ah: kh for ah, kh in k_vals_hist.items()
                        if all(abs(ah - a_hs) > 0.005 for a_hs in k_vals_highstat.keys())
                    }
                    a_new = predict_next_enrichment({**filtered_hist, **k_vals_highstat}, k_target)
            elif len(k_vals_highstat) == 1 and k_vals_hist:
                filtered_hist = {
                    ah: kh for ah, kh in k_vals_hist.items()
                    if abs(ah - a_free) > 0.005
                }
                merged = {**filtered_hist, **k_vals_highstat}
                a_new = predict_next_enrichment(merged, k_target)
            else:
                a_new = None

            # --- QUESTE RIGHE MANCAVANO ---
            if a_new is None:
                break
            if (np.isclose(a_new, ENRICH_MAX_BOUND, atol=1e-4) and np.isclose(a_free, ENRICH_MAX_BOUND, atol=1e-4)) or \
               (np.isclose(a_new, ENRICH_MIN_BOUND, atol=1e-4) and np.isclose(a_free, ENRICH_MIN_BOUND, atol=1e-4)):
                print(f"   -> [SICUREZZA - SATURAZIONE] Il modello satura al limite ({a_new*100:.2f}%). Interrompo ricerca.")
                break
            a_queue.append(a_new)

    print(f"   -> [NON CONVERGENTE] Scarto minimo raggiunto: {best_delta_k*1e5:.1f} pcm (> {K_TOLERANCE*1e5:.0f} pcm). Configurazione non salvata in {OUTPUT_FINAL}.")
    return False, best_record, is_first_flag


# ==========================================
# MAIN LOOP SUI PITCH
# ==========================================
def main():
    df_hist_old = pd.concat(
        [parse_result_auto(HISTORICAL_FILE_1), parse_result_auto(HISTORICAL_FILE_2)],
        ignore_index=True
    ).drop_duplicates(
        subset=['Pitch_cm', 'Perc_water', 'arricchimento_int', 'arricchimento_ext', 'k_eff']
    ).reset_index(drop=True)
    
    df_hist_curr = parse_result_auto("result_auto.txt")
    df_history = pd.concat([df_hist_old, df_hist_curr], ignore_index=True)
    if not df_history.empty:
        df_history = df_history.drop_duplicates(
            subset=['Pitch_cm', 'Perc_water', 'arricchimento_int', 'arricchimento_ext', 'k_eff']
        ).reset_index(drop=True)
    print(f">>> Storico caricato: {len(df_history)} righe utili.")

    # Controlla quali configurazioni (Pitch, EXT/INT) sono già presenti in result_final.txt
    completed_configs = get_completed_configs(OUTPUT_FINAL, BASE_ENRICHMENT, WATER_PERC)
    if completed_configs:
        print(f">>> Configurazioni già convergenti in {OUTPUT_FINAL}: {completed_configs}")

    df_kmax = parse_kmax_file(KMAX_FILE)
    # Se result_auto.txt esiste già, NON sovrascriverlo col primo run
    is_first = not os.path.exists("result_auto.txt")

    now = datetime.now()
    timestamp = now.strftime("\n\n------ SIMULAZIONE DOPPIO SLOPE DEL %d/%m/%Y ALLE ORE %H:%M (BASE_ENRICH = {:.3f}%) ------\n".format(BASE_ENRICHMENT * 100))
    header = (
        f"{'Pres [Atm]':<12} {'moltiplicatore':<15} {'PERC_water':<12} "
        f"{'Arricch. INT':<12} {'Arricch. EXT':<12} {'T_WATER [K]':<12} "
        f"{'T_FUEL [K]':<12} {'K_max':<12} {'std_k_max':<12} "
        f"{'K_auto':<12} {'std_k_auto':<12} {'Compatibilità':<12}\n"
    )

    with open(OUTPUT_FINAL, "a") as f_out:
        f_out.write(timestamp)
        f_out.write("=== PARAMETRI CONVERGENTI (PRONTI PER RUN_POT) ===\n")
        f_out.write(header)

    for m in TARGET_PITCHES:
        done_ext = is_already_completed(completed_configs, m, 'EXT')
        done_int = is_already_completed(completed_configs, m, 'INT')

        if done_ext and done_int:
            print(f"\n-> Pitch {m:.2f}: entrambe le configurazioni (BASE_EXT e BASE_INT) già presenti in {OUTPUT_FINAL}. Salto.")
            continue

        row_idx_array = df_kmax.index[np.isclose(df_kmax['Pitch'], m, atol=1e-4)].tolist()
        if not row_idx_array:
            print(f"\n[ERRORE] Pitch {m} non presente in {KMAX_FILE}. Salto.")
            continue

        iter_kmax = row_idx_array[0]
        k_target = float(df_kmax['k_max'].iloc[iter_kmax])
        std_k_max = float(df_kmax['sigma_k'].iloc[iter_kmax])
        p = float(df_kmax['Pressione_atm'].iloc[iter_kmax])

        print(f"\n=====================================================================")
        print(f"ANALISI PITCH = {m:.2f} | P = {p:.0f} Atm | k_target = {k_target:.5f} +/- {std_k_max:.5f}")
        print(f"Arricchimento di riferimento (BASE_ENRICHMENT) = {BASE_ENRICHMENT*100:.3f}%")
        print(f"=====================================================================")

        # --- CONFIGURAZIONE 1: BASE_ENRICHMENT sull'ultimo anello (EXT), libero sul primo (INT) ---
        if done_ext:
            print(f"\n   -> Configurazione BASE_EXT già presente in {OUTPUT_FINAL}. Salto.")
            conv_ext, rec_ext = False, None
        else:
            conv_ext, rec_ext, is_first = find_matching_enrichment(
                m, p, WATER_PERC, k_target, std_k_max, iter_kmax,
                fixed_ring='EXT', fixed_enrich=BASE_ENRICHMENT,
                df_history=df_history, is_first_flag=is_first
            )

        # --- CONFIGURAZIONE 2: BASE_ENRICHMENT sul primo anello (INT), libero sull'ultimo (EXT) ---
        if done_int:
            print(f"\n   -> Configurazione BASE_INT già presente in {OUTPUT_FINAL}. Salto.")
            conv_int, rec_int = False, None
        else:
            conv_int, rec_int, is_first = find_matching_enrichment(
                m, p, WATER_PERC, k_target, std_k_max, iter_kmax,
                fixed_ring='INT', fixed_enrich=BASE_ENRICHMENT,
                df_history=df_history, is_first_flag=is_first
            )

        # --- SALVATAGGIO IN result_final.txt SOLO DELLE NUOVE CONFIGURAZIONI CONVERGENTI ---
        for conv, rec, label, already_done in [
            (conv_ext, rec_ext, "BASE_EXT", done_ext),
            (conv_int, rec_int, "BASE_INT", done_int)
        ]:
            if already_done:
                continue
            if conv and rec is not None:
                line = (
                    f"{rec['pressione_atm']:<12.0f} {rec['moltiplicatore']:<15.3f} {rec['perc_water']:<12.2f} "
                    f"{rec['arricch_INT']:<12.3f} {rec['arricch_EXT']:<12.3f} {rec['t_water']:<12.0f} "
                    f"{rec['t_fuel']:<12.0f} {rec['k_max']:<12.5f} {rec['std_k_max']:<12.5f} "
                    f"{rec['k_auto']:<12.5f} {rec['std_k_auto']:<12.5f} {rec['compatibilita']:<12.5f}\n"
                )
                with open(OUTPUT_FINAL, "a") as f_out:
                    f_out.write(line)
                print(f"   -> [SALVATO] Configurazione {label} scritta in {OUTPUT_FINAL}.")
            else:
                print(f"   -> [OMESSO] Configurazione {label} per Pitch {m:.2f} non salvata (nessun match con k_target).")

        # Pulizia file temporanei ad ogni pitch
        os.system("rm -f *.h5 *.xml *.out *.png 2>/dev/null")

    print(f"\n>>> RICERCA COMPLETATA. Ora puoi lanciare direttamente run_pot.py su {OUTPUT_FINAL} <<<")

if __name__ == "__main__":
    main()