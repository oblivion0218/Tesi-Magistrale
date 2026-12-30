import os
import pandas as pd
import papermill as pm


def parse_result_final(filename, only_last_run=False):
    """Legge result_final.txt e restituisce un DataFrame con le righe di simulazione."""
    blocks = []
    current_block = []

    with open(filename, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()

            if line.startswith("------ SIMULAZIONE"):
                if current_block:
                    blocks.append(current_block)
                    current_block = []
                continue

            if (
                not line
                or line.startswith("===")
                or line.startswith("---")
                or line.startswith("Pres [Atm]")
            ):
                continue

            cols = line.split()
            if len(cols) == 12:
                try:
                    current_block.append([float(x) for x in cols])
                except ValueError:
                    continue

    if current_block:
        blocks.append(current_block)

    if not blocks:
        return pd.DataFrame()

    rows = blocks[-1] if only_last_run else [r for blk in blocks for r in blk]

    columns = [
        "Pres_atm",
        "moltiplicatore",
        "PERC_water",
        "Arricch_INT_pct",
        "Arricch_EXT_pct",
        "T_WATER_K",
        "T_FUEL_K",
        "K_max",
        "std_k_max",
        "K_auto",
        "std_k_auto",
        "Compatibilita",
    ]
    return pd.DataFrame(rows, columns=columns)


def run_auto_from_result_final(
    result_file,
    notebook_in,
    out_dir,
    only_last_run=False,
    dry_run=False,  ):

    """Legge tutte le righe di result_final.txt ed esegue auto.ipynb con Papermill."""
    df = parse_result_final(result_file, only_last_run=only_last_run)
    if df.empty:
        raise ValueError(f"Nessuna riga valida trovata in {result_file}")

    os.makedirs(out_dir, exist_ok=True)
    is_first = True

    for idx, row in df.iterrows():
        params = dict(
            moltiplicatore=float(row["moltiplicatore"]),
            pressione=float(row["Pres_atm"]),
            water_perc=float(row["PERC_water"]),
            enrich_int=float(row["Arricch_INT_pct"]) / 100.0,
            enrich_ext=float(row["Arricch_EXT_pct"]) / 100.0,
            is_first_run=is_first,
            iter=int(idx),
        )
        out_nb = os.path.join(out_dir, f"auto_replay_{idx:03d}.ipynb")

        print(
            f"[{idx + 1}/{len(df)}] p={params['pressione']:.0f} atm, "
            f"m={params['moltiplicatore']:.3f}, w={params['water_perc']:.2f}, "
            f"enrich_int={params['enrich_int']:.4f}, enrich_ext={params['enrich_ext']:.4f}"
        )

        if not dry_run:
            pm.execute_notebook(notebook_in, out_nb, parameters=params)

        is_first = False

    return df


# Esempio d'uso:
df_loaded = run_auto_from_result_final(
    result_file="../match_k/result_final.txt",
    notebook_in="fixed.ipynb",
    out_dir="replay_runs",
    only_last_run=False,  # True se vuoi solo l'ultimo blocco temporale
    dry_run=False,        # True per verificare i parametri senza lanciare OpenMC
)