import pandas as pd
import papermill as pm
import os
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="papermill")

# ==========================================
# VINCOLI FISICI SUGLI ARRICCHIMENTI
# ==========================================
ENRICH_MIN_BOUND = 0.001   # 0.1%
ENRICH_MAX_BOUND = 0.999   # 99.9%

# Ordinati dai valori bassi/medi verso gli estremi
EXT_CANDIDATES = [0.05]
                    # 0.02, 0.01, 0.005, 0.001, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 0.95

BASE_PITCH_CM = 3.55075  

def clamp_enrichment(val):
    """Forza l'arricchimento strettamente dentro [0.1%, 99.9%]."""
    return float(np.clip(val, ENRICH_MIN_BOUND, ENRICH_MAX_BOUND))


# ==========================================
# FUNZIONI DI PARSING
# ==========================================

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

def get_historical_data_grouped_by_ext(df_hist, m_val, k_target, target_water):
    """
    Raggruppa tutti i punti storici validi per valore di Arricch_EXT,
    indipendentemente dal vecchio k_max target.
    """
    if df_hist.empty:
        return {}, None

    pitch_cm_expected = m_val * BASE_PITCH_CM
        
    sub = df_hist[
        (
            np.isclose(df_hist['Pitch_cm'], pitch_cm_expected, atol=0.02) |
            np.isclose(df_hist['Pitch_cm'], m_val, atol=0.01)
        ) &
        np.isclose(df_hist['Perc_water'], target_water, atol=1e-3)
    ].copy()

    if sub.empty:
        return {}, None

    valid_mask = (
        (sub['arricchimento_int'] > 0.005) & (sub['arricchimento_int'] < 99.995) &
        (sub['arricchimento_ext'] > 0.005) & (sub['arricchimento_ext'] < 99.995)
    )
    sub = sub[valid_mask].copy()
    
    if sub.empty:
        return {}, None

    sub['a_ext_round'] = sub['arricchimento_ext'].round(3)
    sub['a_int_round'] = sub['arricchimento_int'].round(3)
    
    hist_by_ext = {}
    for a_ext_pct, ext_group in sub.groupby('a_ext_round'):
        a_ext_frac = clamp_enrichment(a_ext_pct / 100.0)
        hist_by_ext[a_ext_frac] = {}
        
        for a_int_pct, int_group in ext_group.groupby('a_int_round'):
            a_int_frac = clamp_enrichment(a_int_pct / 100.0)
            weights = 1.0 / (int_group['std_dev'].values ** 2)
            k_weighted = np.sum(int_group['k_eff'].values * weights) / np.sum(weights)
            hist_by_ext[a_ext_frac][a_int_frac] = float(k_weighted)

    sub['delta_k'] = np.abs(sub['k_eff'] - k_target)
    best_row = sub.loc[sub['delta_k'].idxmin()]
    
    return hist_by_ext, best_row

def predict_next_enrichment(k_vals_dict, k_target):
    """
    Predice il prossimo arricchimento con bracketing garantito e aggregazione
    dei punti vicini per filtrare il rumore statistico Monte Carlo.
    """
    if len(k_vals_dict) < 2:
        return None

    # 1. Ordina per arricchimento e aggrega punti entro 0.02% (2e-4)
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

    # 2. Caso interno: bracketing stretto [a_low, a_high]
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

    # 3. Caso estrapolazione
    elif k_target < k_arr[0]:
        idx_ref = next((i for i in range(1, len(k_arr)) if (k_arr[i] - k_arr[0]) >= 0.003), len(k_arr) - 1)
        slope = (a_arr[idx_ref] - a_arr[0]) / max(k_arr[idx_ref] - k_arr[0], 1e-5)
        a_new = a_arr[0] + slope * (k_target - k_arr[0])
    else:
        idx_ref = next((i for i in range(len(k_arr) - 2, -1, -1) if (k_arr[-1] - k_arr[i]) >= 0.003), 0)
        slope = (a_arr[-1] - a_arr[idx_ref]) / max(k_arr[-1] - k_arr[idx_ref], 1e-5)
        a_new = a_arr[-1] + slope * (k_target - k_arr[-1])

    return clamp_enrichment(a_new)


# ==========================================
# FASE 1: RICERCA CONFIGURAZIONE VALIDA (INT + EXT)
# ==========================================

w = 0.15         
notebook_auto = 'auto/auto.ipynb'
output_final = "result_final.txt"
historical_file = "../reattore_9_50PCM/result_auto.txt"

df_hist_old = parse_result_auto(historical_file)
df_hist_curr = parse_result_auto("result_auto.txt")
df_history = pd.concat([df_hist_old, df_hist_curr], ignore_index=True)
df_history = df_history.drop_duplicates(
    subset=['Pitch_cm', 'Perc_water', 'arricchimento_int', 'arricchimento_ext', 'k_eff']
).reset_index(drop=True)
print(f">>> Storico totale caricato: {len(df_history)} righe utili (vecchie + correnti).")

completed_pitches = []
if os.path.exists(output_final):
    with open(output_final, 'r') as f_read:
        for line in f_read:
            line = line.strip()
            if not line or line.startswith('-') or line.startswith('=') or 'Pres' in line or 'SIMULAZIONE' in line or '$' in line:
                continue
            cols = line.split()
            if len(cols) >= 2:
                try:
                    completed_pitches.append(float(cols[1]))
                except ValueError:
                    pass

now = datetime.now()
timestamp = now.strftime("\n\n------ SIMULAZIONE DEL %d/%m/%Y ALLE ORE %H:%M ------\n")
header = f"{'Pres [Atm]':<12} {'moltiplicatore':<15} {'PERC_water':<12} {'Arricch. INT':<12} {'Arricch. EXT':<12}{'T_WATER [K]':<12} {'T_FUEL [K]':<12} {'K_max':<12} {'std_k_max':<12} {'K_auto':<12} {'std_k_auto':<12} {'Compatibilità':<12}\n"

with open(output_final, "a") as f_out:
    f_out.write(timestamp)
    f_out.write("=== PARAMETRI CONVERGENTI / MIGLIORI ===\n")
    f_out.write(header)

df_kmax = parse_kmax_file('../../FUKUOKA/Feedback/reattore_4/k_max.txt')
is_first = True

print(">>> INIZIO RICERCA CONFIGURAZIONE VALIDA (QUASI-LIBERA SU INT & EXT) <<<")

list_i = [p for p in df_kmax['Pitch'].unique() if 0.31 < p < 4.1][::-1]

for m in list_i:
    if any(np.isclose(m, cp, atol=1e-4) for cp in completed_pitches):
        print(f"-> Pitch {m} già elaborato e presente in {output_final}. Salto.")
        continue

    row_idx_array = df_kmax.index[np.isclose(df_kmax['Pitch'], m, atol=1e-4)].tolist()
    if not row_idx_array:
        print(f"-> ATTENZIONE: Pitch {m} non trovato nel file k_max.txt. Salto.")
        continue
    
    iter_kmax = row_idx_array[0]
    k_target = df_kmax['k_max'].iloc[iter_kmax]
    std_k_max = df_kmax['sigma_k'].iloc[iter_kmax]
    p = df_kmax['Pressione_atm'].iloc[iter_kmax]
    
    print(f"\n=======================================================")
    print(f"--- Analisi Pitch: {m} | k_max target: {k_target:.5f} ---")

    hist_by_ext, best_hist_row = get_historical_data_grouped_by_ext(df_history, m, k_target, w)

    # 1. CONTROLLO MATCH A ZERO SIMULAZIONI
    if best_hist_row is not None:
        delta_hist = abs(k_target - best_hist_row['k_eff'])
        if delta_hist <= 0.00015:
            a_int_ok = best_hist_row['arricchimento_int']
            a_ext_ok = best_hist_row['arricchimento_ext']
            line_ok = (
                f"{p:<12.0f} {m:<15.3f} {w:<12.2f} {a_int_ok:<12.3f} {a_ext_ok:<12.3f}"
                f"{best_hist_row['T_water_K']:<12.0f} {best_hist_row['T_fuel_K']:<12.0f} "
                f"{k_target:<12.5f} {std_k_max:<12.5f} {best_hist_row['k_eff']:<12.5f} "
                f"{best_hist_row['std_dev']:<12.5f} {best_hist_row['compatibility']:<12.5f}\n"
            )
            with open(output_final, "a") as f_out:
                f_out.write(line_ok)
            print(f"-> [MATCH STORICO IMMEDIATO] Trovata configurazione valida a 0 run!")
            print(f"   a_int={a_int_ok:.3f}%, a_ext={a_ext_ok:.3f}% | scarto={delta_hist*1e5:.1f} pcm")
            continue

    # 2. Coda ordinata degli Arricch_EXT da provare
    ext_queue = []
    if hist_by_ext:
        ext_scores = []
        for ext_val, int_dict in hist_by_ext.items():
            min_dist = min(abs(k_val - k_target) for k_val in int_dict.values())
            ext_scores.append((min_dist, ext_val))
        ext_scores.sort(key=lambda x: x[0])
        ext_queue.extend([ext_val for _, ext_val in ext_scores])

    for cand in EXT_CANDIDATES:
        cand_clamped = clamp_enrichment(cand)
        if not any(np.isclose(cand_clamped, existing, atol=1e-3) for existing in ext_queue):
            ext_queue.append(cand_clamped)

    converged = False
    global_best_delta_k = np.inf
    global_best_line = ""
    max_feasible_a_ext = 1.0  # Limite superiore fisico su a_ext scoperto dinamicamente

    # 3. CICLO ESTERNO SU a_ext
    for a_ext in ext_queue:
        if converged:
            break

        # Taglio fisico: se sappiamo già che un a_ext minore è già troppo reattivo al minimo (0.1%), saltiamo
        if a_ext >= max_feasible_a_ext - 1e-4:
            continue

        k_vals_dict = dict(hist_by_ext.get(a_ext, {}))

        # Controllo preventivo sullo storico: se per questo a_ext anche il minimo a_int dà k > k_target + 200 pcm, scartalo subito
        if k_vals_dict:
            min_a_hist = min(k_vals_dict.keys())
            if min_a_hist <= 0.002 and k_vals_dict[min_a_hist] > k_target + 0.002:
                max_feasible_a_ext = min(max_feasible_a_ext, a_ext)
                print(f"-> [SKIP FISICO] a_ext={a_ext*100:.2f}% già troppo reattivo nello storico (k={k_vals_dict[min_a_hist]:.5f}).")
                continue

        a_queue = []
        if len(k_vals_dict) >= 2:
            print(f"[WARM-START] a_ext={a_ext*100:.2f}%: trovati {len(k_vals_dict)} punti storici.")
            a_pred = predict_next_enrichment(k_vals_dict, k_target)
            a_queue = [a_pred] if a_pred is not None else [ENRICH_MIN_BOUND, clamp_enrichment(0.25)]
        elif len(k_vals_dict) == 1:
            existing_a = list(k_vals_dict.keys())[0]
            second_a = clamp_enrichment(0.25 if existing_a < 0.05 else ENRICH_MIN_BOUND)
            a_queue = [second_a]
        else:
            # Parti sempre dal minimo ENRICH_MIN_BOUND (0.1%): se è già sopra k_target, scarti a_ext in 1 solo run!
            a_queue = [ENRICH_MIN_BOUND, clamp_enrichment(0.25)]

        iter_count = 0
        max_iters_per_ext = 20

        while iter_count < max_iters_per_ext and a_queue:
            a_test = clamp_enrichment(a_queue.pop(0))
            
            # Se a_test cade troppo vicino a un punto già simulato, spostalo leggermente nella direzione utile invece di fare break
            if any(np.isclose(a_test, old_a, atol=1e-4) for old_a in k_vals_dict.keys()):
                closest_a = min(k_vals_dict.keys(), key=lambda x: abs(x - a_test))
                step = 0.0002 if k_vals_dict[closest_a] < k_target else -0.0002
                a_test = clamp_enrichment(closest_a + step)
                if any(np.isclose(a_test, old_a, atol=1e-4) for old_a in k_vals_dict.keys()):
                    print(f"-> Risoluzione massima raggiunta su a_ext={a_ext*100:.2f}%. Passo al prossimo a_ext.")
                    break

            print(f"[TEST] Pitch={m:.3f} | a_ext={a_ext*100:.2f}% | Valuto a_int={a_test*100:.4f}% (iter {iter_count+1}/{max_iters_per_ext})")
            pm.execute_notebook(
                notebook_auto, os.devnull,
                cwd=os.getcwd(),
                parameters=dict(
                    moltiplicatore=m, 
                    pressione=p, 
                    water_perc=w, 
                    enrich_min=a_ext, 
                    enrich_max=a_test, 
                    is_first_run=is_first, 
                    iter=iter_kmax
                )
            )
            is_first = False
            
            df_res = parse_result_auto('result_auto.txt')
            idx = len(df_res) - 1
            k_auto = df_res['k_eff'].iloc[idx]
            std_k_auto = df_res['std_dev'].iloc[idx]
            T_water = df_res['T_water_K'].iloc[idx]
            T_fuel = df_res['T_fuel_K'].iloc[idx]
            sigma = df_res['compatibility'].iloc[idx]
            
            k_vals_dict[a_test] = k_auto
            
            delta_k_abs = np.abs(k_target - k_auto)
            current_line = f"{p:<12.0f} {m:<15.3f} {w:<12.2f} {a_test*100:<12.3f} {a_ext*100:<12.3f} {T_water:<12.0f} {T_fuel:<12.0f} {k_target:<12.5f} {std_k_max:<12.5f} {k_auto:<12.5f} {std_k_auto:<12.5f} {sigma:<12.5f}\n"
            
            if delta_k_abs < global_best_delta_k:
                global_best_delta_k = delta_k_abs
                global_best_line = current_line

            # Condizione di convergenza (15 pcm = 0.00015)
            if delta_k_abs <= 0.00015:
                converged = True
                with open(output_final, "a") as f_out:
                    f_out.write(current_line)
                print(f"-> CONVERGENZA RAGGIUNTA! a_int={a_test*100:.4f}%, a_ext={a_ext*100:.2f}% (scarto {delta_k_abs*1e5:.1f} pcm)")
                break

            # TAGLIO FISICO IMMEDIATO: se al minimo arricchimento interno (0.1%) k_auto è già oltre k_target + 200 pcm,
            # questo a_ext (e ogni a_ext maggiore) è fisicamente troppo reattivo!
            if np.isclose(a_test, ENRICH_MIN_BOUND, atol=1e-4) and k_auto > k_target + 0.002:
                max_feasible_a_ext = min(max_feasible_a_ext, a_ext)
                print(f"-> [TAGLIO FISICO] Anche con a_int=0.10%, k={k_auto:.5f} > target ({k_target:.5f}). Escludo a_ext >= {a_ext*100:.2f}%.")
                break
                
            iter_count += 1
            
            if not a_queue and not converged and iter_count < max_iters_per_ext:
                a_new = predict_next_enrichment(k_vals_dict, k_target)
                if a_new is None:
                    break

                if (np.isclose(a_new, ENRICH_MAX_BOUND, atol=1e-4) and np.isclose(a_test, ENRICH_MAX_BOUND, atol=1e-4)) or \
                   (np.isclose(a_new, ENRICH_MIN_BOUND, atol=1e-4) and np.isclose(a_test, ENRICH_MIN_BOUND, atol=1e-4)):
                    print(f"-> Saturazione ai limiti su a_ext={a_ext*100:.2f}% (a_int={a_new*100:.4f}%). Passo a un altro a_ext.")
                    break
                    
                a_queue.append(a_new)
                print(f"[SURROGATO] Modello su {len(k_vals_dict)} punti -> Suggerisce a_int={a_new*100:.4f}%")

    if not converged:
        print(f"-> Tolleranza 15 pcm non raggiunta per Pitch {m}. Salvato miglior setup globale (scarto: {global_best_delta_k*1e5:.1f} pcm).")
        if global_best_line:
            with open(output_final, "a") as f_out:
                f_out.write(global_best_line)
            
os.system("rm -f *.h5 *.xml *.out *.png")
print("\n>>> FASE ARRICCHIMENTI COMPLETATA <<<")