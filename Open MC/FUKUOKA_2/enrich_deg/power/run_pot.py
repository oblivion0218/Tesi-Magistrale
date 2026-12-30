import os
import pandas as pd
import papermill as pm


def parse_result_final(filename):
    data = []
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            # Salta intestazioni e righe vuote
            if (
                not line
                or line.startswith('-')
                or line.startswith('=')
                or 'Pres [Atm]' in line
            ):
                continue
            cols = line.split()
            if len(cols) == 12:
                try:
                    data.append([float(x) for x in cols])
                except ValueError:
                    continue

    columns = [
        'pressione_atm', 'moltiplicatore', 'perc_water',
        'arricch_INT', 'arricch_EXT', 't_water', 't_fuel',
        'k_max', 'std_k_max', 'k_auto', 'std_k_auto', 'compatibilita'
    ]
    return pd.DataFrame(data, columns=columns)


result_path = '../result_final.txt'
notebook_in = 'fixed.ipynb'
cwd_dir = 'statepoints'
riga_partenza = 0

os.makedirs(cwd_dir, exist_ok=True)
df_results = parse_result_final(result_path)

if df_results.empty:
    raise ValueError(f"Nessuna riga valida trovata in {result_path}")

for idx, row in df_results.iloc[riga_partenza:].iterrows():
    arr_int = float(row['arricch_INT'])
    arr_ext = float(row['arricch_EXT'])
    pitch_mult = float(row['moltiplicatore'])

    # Condizione di skip se arricch_INT è 0
    if arr_int == 0.0:
        print(f"Skipping simulazione alla riga {idx}: arricch_INT è 0.")
        continue

    # ID univoco per il salvataggio dei file (evita collisioni tra righe)
    run_id = (
        f"arr_ext_{arr_ext:.2f}_arr_int_{arr_int:.2f}"
        f"_pitch_{pitch_mult:.2f}_idx_{idx}"
    )
    out_nb = os.path.join(cwd_dir, f"fixed_{idx:03d}.ipynb")

    print(f"Avvio simulazione fixed: {run_id} ...")

    pm.execute_notebook(
        notebook_in,
        out_nb,
        cwd=cwd_dir,
        parameters=dict(
            pressione_atm=float(row['pressione_atm']),
            moltiplicatore=pitch_mult,
            perc_water=float(row['perc_water']),
            arricch_int=arr_int,
            arricch_ext=arr_ext,
            t_water=float(row['t_water']),
            t_fuel=float(row['t_fuel']),
            run_id=run_id
        )
    )

print("Tutte le simulazioni completate.")