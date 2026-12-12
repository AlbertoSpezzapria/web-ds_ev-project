from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI
# ------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent

LINEAR_SUMMARY_CSV = (
    SCRIPT_DIR
    / "LINEAR_TEST"
    / "granger_linear_results"
    / "wald_test_summary_all_targets.csv"
)

NONLINEAR_SUMMARY_CSV = (
    SCRIPT_DIR
    / "NON_LINEAR_TEST"
    / "granger_nonlinear_results"
    / "permutation_test_summary_all_targets.csv"
)

OUTPUT_MATRIX_CSV = SCRIPT_DIR / "selected_features_matrix_by_target.csv"
OUTPUT_LIST_CSV = SCRIPT_DIR / "selected_features_summary_list.csv"

TARGETS = [
    "IT_bev_share_diff1",
    "IT_hev_share_diff1",
    "IT_phev_share_diff1",
]


def classify_relationship(is_linear: bool, is_nonlinear: bool) -> str:
    if is_linear and is_nonlinear:
        return "lineare e non lineare"
    if is_linear:
        return "lineare"
    if is_nonlinear:
        return "non lineare"
    return "non utile"


def main() -> None:
    if not LINEAR_SUMMARY_CSV.exists():
        raise FileNotFoundError(f"File test lineare non trovato: {LINEAR_SUMMARY_CSV}")
    if not NONLINEAR_SUMMARY_CSV.exists():
        raise FileNotFoundError(
            f"File test non lineare non trovato: {NONLINEAR_SUMMARY_CSV}"
        )

    df_lin = pd.read_csv(LINEAR_SUMMARY_CSV)[
        ["target", "feature", "wald_f_pvalue", "granger_linear_significant_005"]
    ]
    df_nonlin = pd.read_csv(NONLINEAR_SUMMARY_CSV)[
        ["target", "feature", "p_value", "nonlinear_significant_005"]
    ].rename(columns={"p_value": "perm_pvalue"})

    # Unisce i risultati dei due test per coppia (target, feature)
    df_merged = pd.merge(df_lin, df_nonlin, on=["target", "feature"], how="outer")
    df_merged["granger_linear_significant_005"] = df_merged[
        "granger_linear_significant_005"
    ].fillna(False)
    df_merged["nonlinear_significant_005"] = df_merged[
        "nonlinear_significant_005"
    ].fillna(False)

    df_merged["natura_relazione"] = df_merged.apply(
        lambda row: classify_relationship(
            bool(row["granger_linear_significant_005"]),
            bool(row["nonlinear_significant_005"]),
        ),
        axis=1,
    )

    # 1. COSTRUZIONE MATRICE (RIGHE = TARGET, COLONNE = FEATURE)
    all_features = sorted(df_merged["feature"].unique())
    matrix_rows = []

    for target in TARGETS:
        row_dict = {"target": target}
        sub_target = df_merged[df_merged["target"] == target].set_index("feature")
        for feat in all_features:
            if feat == target:
                row_dict[feat] = "N/A (target)"
            elif feat in sub_target.index:
                row_dict[feat] = sub_target.loc[feat, "natura_relazione"]
            else:
                row_dict[feat] = "non testata"
        matrix_rows.append(row_dict)

    df_matrix = pd.DataFrame(matrix_rows)
    df_matrix.to_csv(OUTPUT_MATRIX_CSV, index=False)

    # 2. COSTRUZIONE RIEPILOGO COMPATTO DELLE SOLE FEATURE UTILI PER TARGET
    summary_rows = []
    for target in TARGETS:
        useful = df_merged[
            (df_merged["target"] == target)
            & (df_merged["natura_relazione"] != "non utile")
        ].sort_values(["natura_relazione", "feature"])

        formatted_items = [
            f"{r['feature']} ({r['natura_relazione']})" for _, r in useful.iterrows()
        ]
        summary_rows.append(
            {
                "target": target,
                "n_feature_utili": len(useful),
                "feature_utili_e_natura": (
                    "; ".join(formatted_items) if formatted_items else "nessuna"
                ),
            }
        )

    df_summary_list = pd.DataFrame(summary_rows)
    df_summary_list.to_csv(OUTPUT_LIST_CSV, index=False)

    print(f"Matrice salvata in: {OUTPUT_MATRIX_CSV}")
    print(f"Riepilogo salvato in: {OUTPUT_LIST_CSV}\n")
    print("=== RIEPILOGO FEATURE UTILI PER TARGET ===")
    print(df_summary_list.to_string(index=False))


if __name__ == "__main__":
    main()