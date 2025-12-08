import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_per_detector(df, out_dir):
    """Gera um gráfico por valor de num_detectors: self_radius vs accuracy_mean (+/- std)."""
    for n_det, g in df.groupby("num_detectors"):
        g_sorted = g.sort_values("self_radius")
        plt.figure(figsize=(6, 4))
        plt.errorbar(
            g_sorted["self_radius"],
            g_sorted["accuracy_mean"],
            yerr=g_sorted.get("accuracy_std", None),
            fmt="o-",
            capsize=4,
            label=f"{n_det} detectores",
        )
        plt.xlabel("Raio (self_radius)")
        plt.ylabel("Acurácia (média)")
        plt.title(f"Acurácia vs Raio — {n_det} detectores")
        plt.grid(True, alpha=0.3)
        plt.ylim(0.6, 0.9)
        plt.tight_layout()
        out_path = out_dir / f"accuracy_vs_radius_det{n_det}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Salvo: {out_path}")


def plot_combined(df, out_dir, detectors=None):
    """Gera um gráfico combinado com curvas de acurácia vs raio para múltiplos num_detectors."""
    plt.figure(figsize=(7, 5))
    for n_det, g in df.groupby("num_detectors"):
        if detectors and n_det not in detectors:
            continue
        g_sorted = g.sort_values("self_radius")
        plt.plot(
            g_sorted["self_radius"],
            g_sorted["accuracy_mean"],
            marker="o",
            label=f"{n_det} det",
        )
    plt.xlabel("Raio (self_radius)")
    plt.ylabel("Acurácia (média)")
    plt.title("Acurácia vs Raio por número de detectores")
    plt.grid(True, alpha=0.3)
    plt.ylim(0.6, 0.9)
    plt.legend()
    plt.tight_layout()
    out_path = out_dir / "accuracy_vs_radius_combined.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Salvo: {out_path}")


def plot_fixed_radius(df, out_dir, radius):
    """Para um raio fixo, plota num_detectors vs acurácia_mean (+/- std)."""
    g = df[df["self_radius"] == radius].sort_values("num_detectors")
    if g.empty:
        print(f"Nenhuma entrada encontrada para self_radius={radius}")
        return
    plt.figure(figsize=(6, 4))
    plt.errorbar(
        g["num_detectors"],
        g["accuracy_mean"],
        yerr=g.get("accuracy_std", None),
        fmt="o-",
        capsize=4,
        label=f"raio {radius}",
    )
    plt.xlabel("Número de detectores")
    plt.ylabel("Acurácia (média)")
    plt.title(f"Acurácia vs Nº detectores — raio {radius}")
    plt.grid(True, alpha=0.3)
    plt.ylim(0.6, 0.9)
    plt.tight_layout()
    out_path = out_dir / f"accuracy_vs_det_radius{radius}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Salvo: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plota raio x acurácia para NSA")
    parser.add_argument("--csv", default="aggregated_results.csv", help="Caminho do CSV agregado")
    parser.add_argument("--out-dir", default="plots", help="Diretório de saída dos gráficos")
    parser.add_argument(
        "--detectors",
        default=None,
        help="Lista de num_detectors separados por vírgula (ex: 1000,2000). Se vazio, usa todos.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=None,
        help="Se fornecido, gera também gráfico num_detectors x acurácia para esse raio.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "accuracy_mean" not in df.columns:
        raise ValueError("CSV não contém a coluna accuracy_mean.")

    detectors = None
    if args.detectors:
        detectors = {int(x.strip()) for x in args.detectors.split(",") if x.strip().isdigit()}
        df = df[df["num_detectors"].isin(detectors)]

    # Gráficos
    plot_per_detector(df, out_dir)
    plot_combined(df, out_dir, detectors)
    plot_fixed_radius(df, out_dir, radius=0.1)

    if args.radius is not None:
        plot_fixed_radius(df, out_dir, args.radius)

    print("Concluído.")


if __name__ == "__main__":
    main()