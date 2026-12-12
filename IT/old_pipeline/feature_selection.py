from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI E PARAMETRI
# ------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
TARGET = "IT_bev_share_diff1"
ALPHA = 0.05

TEST_A_FILENAME = f"diebold_mariano_test_A_{TARGET}.csv"
TEST_B_FILENAME = f"diebold_mariano_test_B_{TARGET}.csv"
OUTPUT_CSV = SCRIPT_DIR / f"esito_incrocio_test_A_B_{TARGET}.csv"


def find_file_in_tree(root_dir: Path, filename: str) -> Path:
    direct = root_dir / filename
    if direct.exists():
        return direct

    matches = list(root_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"File '{filename}' non trovato in '{root_dir}' né nelle sue sottocartelle."
        )
    return matches[0]


# ------------------------------------------------------------------------------
# MATRICE DECISIONALE A 4 CASI (INCROCIO TEST A E TEST B)
# ------------------------------------------------------------------------------
def evaluate_matrix(sig_a: bool, sig_b: bool) -> tuple[str, str]:
    if sig_a and sig_b:
        return (
            "Driver forte e indipendente",
            "Mantieni",
        )
    if (not sig_a) and sig_b:
        return (
            "Effetto congiunto / di soppressione",
            "Mantieni",
        )
    if sig_a and (not sig_b):
        return (
            "Ridondanza / Collinearità",
            "Mantieni una sola tra le variabili collineari (quella con errore/BIC inferiore)",
        )
    return (
        "Variabile irrilevante",
        "Scarta",
    )


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
def main() -> None:
    path_test_a = find_file_in_tree(SCRIPT_DIR, TEST_A_FILENAME)
    path_test_b = find_file_in_tree(SCRIPT_DIR, TEST_B_FILENAME)

    df_a = pd.read_csv(path_test_a)
    df_b = pd.read_csv(path_test_b)

    df_merged = pd.merge(
        df_a,
        df_b,
        left_on="feature",
        right_on="removed_feature",
        suffixes=("_A", "_B"),
        how="outer",
    )

    if df_merged["feature"].isna().any() or df_merged["removed_feature"].isna().any():
        raise ValueError(
            "Le feature presenti nei file Test A e Test B non coincidono."
        )

    output_rows = []
    for _, row in df_merged.iterrows():
        p_a_mse = float(row["p_value_one_sided_mse_A"])
        p_a_mae = float(row["p_value_one_sided_mae_A"])
        sig_a = (p_a_mse < ALPHA) or (p_a_mae < ALPHA)

        p_b_mse = float(row["p_value_one_sided_mse_B"])
        p_b_mae = float(row["p_value_one_sided_mae_B"])
        sig_b = (p_b_mse < ALPHA) or (p_b_mae < ALPHA)

        esito_dm_a = (
            f"Significativo (p < 0.05) [p_mse={p_a_mse:.4f}, p_mae={p_a_mae:.4f}]"
            if sig_a
            else f"Non significativo (p >= 0.05) [p_mse={p_a_mse:.4f}, p_mae={p_a_mae:.4f}]"
        )

        esito_dm_b = (
            f"Significativo (p < 0.05) [p_mse={p_b_mse:.4f}, p_mae={p_b_mae:.4f}]"
            if sig_b
            else f"Non significativo (p >= 0.05) [p_mse={p_b_mse:.4f}, p_mae={p_b_mae:.4f}]"
        )

        interpretazione, esito_finale = evaluate_matrix(sig_a, sig_b)

        output_rows.append(
            {
                "feature": row["feature"],
                "esito_test_diebold_mariano_test_A": esito_dm_a,
                "esito_test_diebold_mariano_test_B": esito_dm_b,
                "interpretazione_economica_statistica": interpretazione,
                "esito_finale": esito_finale,
                "p_value_mse_test_A": round(p_a_mse, 6),
                "p_value_mae_test_A": round(p_a_mae, 6),
                "p_value_mse_test_B": round(p_b_mse, 6),
                "p_value_mae_test_B": round(p_b_mae, 6),
            }
        )

    df_result = pd.DataFrame(output_rows)

    # Ordina mettendo in cima le feature da mantenere/verificare e poi per p-value minimo
    order_map = {
        "Mantieni": 0,
        "Mantieni una sola tra le variabili collineari (quella con errore/BIC inferiore)": 1,
        "Scarta": 2,
    }
    df_result["_rank"] = df_result["esito_finale"].map(order_map)
    df_result["_min_p"] = df_result[
        [
            "p_value_mse_test_A",
            "p_value_mae_test_A",
            "p_value_mse_test_B",
            "p_value_mae_test_B",
        ]
    ].min(axis=1)

    df_result = (
        df_result.sort_values(["_rank", "_min_p"])
        .drop(columns=["_rank", "_min_p"])
        .reset_index(drop=True)
    )

    df_result.to_csv(OUTPUT_CSV, index=False)

    print(f"Test A letto da: {path_test_a}")
    print(f"Test B letto da: {path_test_b}")
    print(f"CSV finale salvato in: {OUTPUT_CSV}\n")
    print(
        df_result[
            [
                "feature",
                "esito_test_diebold_mariano_test_A",
                "esito_test_diebold_mariano_test_B",
                "esito_finale",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()