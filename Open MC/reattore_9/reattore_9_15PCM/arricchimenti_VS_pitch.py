import pandas as pd
import papermill as pm
import os
import numpy as np
from datetime import datetime
import warnings
from scipy.interpolate import PchipInterpolator

warnings.filterwarnings("ignore", category=UserWarning, module="papermill")

# ==========================================
# VINCOLI FISICI SUGLI ARRICCHIMENTI
# ==========================================
# Impedisce che l'arricchimento sia mai 0% (0.0) o 100% (1.0)
ENRICH_MIN_BOUND = 0.001   # 0.1% (limite inferiore stretto > 0%)
ENRICH_MAX_BOUND = 0.999   # 99.9% (limite superiore stretto < 100%)

def clamp_enrichment(val):
    """Forza l'arricchimento strettamente dentro (0, 1)."""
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
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('-') or line.startswith('=') or \
               'intensità' in line or 'Arricchimento' in line or \
               'Target' in line or 'Settings' in line or 'Pres [Pa]' in line:
                continue
            cols = line.split()
            if len(cols) == 12:
                try:
                    data.append(list(map(float, cols)))
                except ValueError:
                    continue
                    
    columns = ['Pres_Pa', 'Pitch_cm', 'Perc_water', 'arricchimento_max', 'arricchimento_min', 
               'T_water_K', 'T_fuel_K', 'k_eff', 'std_dev', 'k_max', 'k_max_std', 'compatibility']
    return pd.DataFrame(data, columns=columns)


# ==========================================
# FASE 1: RICERCA ARRICCHIMENTO (SURROGATE MODELING - PCHIP)
# ==========================================

# Applicazione del vincolo anche all'arricchimento esterno fisso (a_m)
a_m = clamp_enrichment(0.05)
w = 0.15         

notebook_auto = 'auto/auto.ipynb'
output_final = "result_final.txt"

# --- LETTURA DATI GIA' ELABORATI ---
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

df_kmax = parse_kmax_file('../../reattore_5/auto/k_max.txt')
is_first = True

print(">>> INIZIO FASE 1: RICERCA ARRICCHIMENTO INTERNO <<<")

list_i = [p for p in df_kmax['Pitch'].unique() if 0.31 < p < 4.1][::-1]

for m in list_i:
    # --- CONTROLLO SALTO ITERAZIONE ---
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
    
    # Punti di partenza vincolati strettamente dentro (0, 1)
    a_vals = [clamp_enrichment(0.10), clamp_enrichment(0.25)]
    k_vals_dict = {}
    converged = False
    best_delta_k = np.inf
    best_line = ""

    print(f"\n--- Analisi Pitch: {m} | k_max target: {k_target:.5f} ---")

    # --- FASE DI CAMPIONAMENTO ---
    iter_count = 0
    max_iters = 20
    a_queue = list(a_vals)
    
    while iter_count < max_iters and a_queue:
        a_test = clamp_enrichment(a_queue.pop(0))
        
        print(f"[TEST] Pitch={m:.3f} | Valuto a_int={a_test*100:.2f}% (iter {iter_count + 1}/{max_iters})")
        pm.execute_notebook(
            notebook_auto, os.devnull,
            parameters=dict(
                moltiplicatore=m, 
                pressione=p, 
                water_perc=w, 
                enrich_min=a_m, 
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
        
        # Salva risultato nel dizionario della storia
        k_vals_dict[a_test] = k_auto
        
        delta_k_abs = np.abs(k_target - k_auto)
        current_line = f"{p:<12.0f} {m:<15.3f} {w:<12.2f} {a_test*100:<12.3f} {a_m*100:<12.3f} {T_water:<12.0f} {T_fuel:<12.0f} {k_target:<12.5f} {std_k_max:<12.5f} {k_auto:<12.5f} {std_k_auto:<12.5f} {sigma:<12.5f}\n"
        
        if delta_k_abs < best_delta_k:
            best_delta_k = delta_k_abs
            best_line = current_line

        # Condizione di convergenza (15 pcm = 0.00015)
        if delta_k_abs <= 0.00015:
            converged = True
            with open(output_final, "a") as f_out:
                f_out.write(current_line)
            print(f"-> CONVERGENZA RAGGIUNTA: a_int = {a_test*100:.3f}% con scarto {delta_k_abs:.5f}")
            break
            
        iter_count += 1
        
        # --- AGGIORNAMENTO DEL MODELLO SURROGATO ---
        if not a_queue and not converged and iter_count < max_iters:
            k_arr = np.array(list(k_vals_dict.values()))
            a_arr = np.array(list(k_vals_dict.keys()))
            
            # Ordiniamo rispetto a k_eff e rimuoviamo eventuali k identici (dovuti a arrotondamenti/rumore MC)
            sort_idx = np.argsort(k_arr)
            k_sorted = k_arr[sort_idx]
            a_sorted = a_arr[sort_idx]
            
            unique_mask = np.concatenate(([True], np.diff(k_sorted) > 1e-7))
            k_unique = k_sorted[unique_mask]
            a_unique = a_sorted[unique_mask]
            
            if len(k_unique) < 2:
                print("-> ERRORE: Punti distinti insufficienti per l'interpolazione (rumore statistico dominante).")
                break

            try:
                # Se k_target è dentro il range campionato, usiamo PCHIP senza estrapolazione
                if k_unique[0] <= k_target <= k_unique[-1]:
                    interp_func = PchipInterpolator(k_unique, a_unique, extrapolate=False)
                    a_new = float(interp_func(k_target))
                else:
                    # Se k_target è fuori range, usiamo una retta sui 2 punti estremi più vicini
                    # per evitare le oscillazioni cubiche di PCHIP in estrapolazione
                    if k_target < k_unique[0]:
                        slope = (a_unique[1] - a_unique[0]) / (k_unique[1] - k_unique[0])
                        a_new = a_unique[0] + slope * (k_target - k_unique[0])
                    else:
                        slope = (a_unique[-1] - a_unique[-2]) / (k_unique[-1] - k_unique[-2])
                        a_new = a_unique[-1] + slope * (k_target - k_unique[-1])
                
                # Vincolo fisico stretto sull'arricchimento: mai 0% né 100%
                a_new = clamp_enrichment(a_new)
                
                # Prevenzione di stallo: se l'algoritmo ripropone un punto già calcolato
                if any(abs(a_new - a_old) < 1.5e-5 for a_old in a_arr):
                    print(f"-> STALLO NUMERICO: Convergenza ai limiti del fit o del dominio su a_int={a_new*100:.3f}%.")
                    break
                    
                a_queue.append(a_new)
                print(f"[SURROGATO] Modello su {len(k_unique)} punti -> Suggerisce a_int={a_new*100:.3f}%")
                
            except ValueError as e:
                print(f"-> ERRORE interpolazione: {e}")
                break

    if not converged:
        print(f"-> Tolleranza non raggiunta per Pitch {m}. Salvato miglior setup (scarto: {best_delta_k:.5f}).")
        if best_line:
            with open(output_final, "a") as f_out:
                f_out.write(best_line)
            
os.system("rm -f *.h5 *.xml *.out *.png")
print("\n>>> FASE ARRICCHIMENTI COMPLETATA <<<")