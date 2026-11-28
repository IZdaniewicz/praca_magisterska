"""Analiza wyników blunder_predictor_pipelines.py dla wskazanej daty.

Przykład:
    python blunder_predictions/results_analysys.py --date 14112026 --top-n 10
    python blunder_predictions/results_analysys.py --date 14112026 --metric roc_auc_approx

Ranking jest liczony na zbiorze testowym. Próg klasyfikacji pozostaje wybrany
wcześniej na walidacji przez pipeline treningowy.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = ("f1", "roc_auc_approx", "balanced_accuracy", "precision", "recall", "loss")
METRIC_LABELS = {
    "f1": "F1",
    "roc_auc_approx": "ROC AUC (przybliżone)",
    "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "loss": "Loss",
}
PARAMETERS = ("pw", "lhd", "lr", "wd", "dropout")
RANK_SPLIT = "test"
NAME_PATTERN = re.compile(r"^dt-(?P<date>\d{8})[-_](?P<body>.+)_predictor_results$", re.I)
PARAM_PATTERN = re.compile(r"(?:^|_)(PW|LHD|LR|WD|DROPOUT)-([^_]+)", re.I)


def finite_number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def parse_directory_name(name: str, date: str) -> dict | None:
    match = NAME_PATTERN.fullmatch(name)
    if not match or match.group("date") != date:
        return None
    body = match.group("body")
    first_param = PARAM_PATTERN.search(body)
    model = body[: first_param.start()].strip("_- ") if first_param else body
    if not model:
        return None
    params = {key: None for key in PARAMETERS}
    if first_param:
        for part in PARAM_PATTERN.finditer(body):
            key = part.group(1).lower()
            raw = part.group(2)
            params[key] = ("None" if key == "dropout" else None) if raw.lower() == "none" else finite_number(raw)
            if raw.lower() != "none" and params[key] is None:
                raise ValueError(f"Niepoprawna wartość {key}={raw} w nazwie {name}")
    return {"model": model.lower(), **params}


def load_experiments(data_dir: Path, date: str) -> tuple[list[dict], list[str]]:
    experiments = []
    warnings = []
    for directory in sorted(data_dir.iterdir()):
        if not directory.is_dir():
            continue
        try:
            params = parse_directory_name(directory.name, date)
        except ValueError as exc:
            warnings.append(str(exc))
            continue
        if params is None:
            continue
        metrics_path = directory / "metrics.json"
        if not metrics_path.is_file():
            warnings.append(f"Pominięto {directory.name}: brak metrics.json")
            continue
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not all(
                isinstance(data.get(split), dict) for split in ("validation", "test")
            ):
                raise ValueError("brak słownika validation lub test")
        except (OSError, ValueError) as exc:
            warnings.append(f"Pominięto {directory.name}: {exc}")
            continue
        experiments.append({"name": directory.name, "path": metrics_path, **params, "data": data})
    return experiments, warnings


def metric_value(experiment: dict, split: str, metric: str) -> float | None:
    return finite_number(experiment["data"].get(split, {}).get(metric))


def ranked(experiments: list[dict], metric: str) -> list[dict]:
    """Pierwsza metryka i remisy pochodzą ze zbioru testowego."""
    def sort_key(experiment):
        primary = metric_value(experiment, RANK_SPLIT, metric)
        f1 = metric_value(experiment, RANK_SPLIT, "f1")
        auc = metric_value(experiment, RANK_SPLIT, "roc_auc_approx")
        loss = metric_value(experiment, RANK_SPLIT, "loss")
        if primary is None:
            return (1, 0, 0, 0, 0, experiment["name"])
        main = primary if metric == "loss" else -primary
        return (0, main, -(f1 if f1 is not None else -1),
                -(auc if auc is not None else -1),
                loss if loss is not None else math.inf, experiment["name"])

    return sorted(experiments, key=sort_key)


def display_number(value, digits=4) -> str:
    number = finite_number(value)
    return f"{number:.{digits}f}" if number is not None else "—"


def display_param(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return f"{value:g}"


def flat_row(experiment: dict) -> dict:
    data = experiment["data"]
    row = {"directory": experiment["name"], "model": experiment["model"]}
    row.update({param: experiment[param] for param in PARAMETERS})
    row.update({key: data.get(key) for key in ("best_epoch", "epochs_run", "threshold")})
    row["embedding_dim"] = data.get("embedding_dim")
    for split in ("validation", "test"):
        for metric in METRICS:
            row[f"{split}_{metric}"] = metric_value(experiment, split, metric)
        for count in ("count", "positive", "negative", "tp", "fp", "fn", "tn"):
            row[f"{split}_{count}"] = data[split].get(count)
    return row


def write_csv(path: Path, experiments: list[dict]) -> None:
    rows = [flat_row(experiment) for experiment in experiments]
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_ranking(top: list[dict], metric: str, path: Path) -> None:
    if not top:
        return
    fig, ax = plt.subplots(figsize=(10, max(4.5, len(top) * 0.55 + 1.5)))
    y = np.arange(len(top))
    validation = [metric_value(item, "validation", metric) for item in top]
    test = [metric_value(item, "test", metric) for item in top]
    labels = []
    for i, item in enumerate(top, 1):
        details = ", ".join(f"{param.upper()}={display_param(item[param])}" for param in PARAMETERS
                            if item[param] is not None)
        labels.append(f"{i}. {item['model']}  {details}")
    for index, (val, tst) in enumerate(zip(validation, test)):
        if val is not None and tst is not None:
            ax.plot([val, tst], [index, index], color="#888888", linewidth=1.5, zorder=1)
    ax.scatter([v if v is not None else np.nan for v in validation], y,
               label="Walidacja", color="#2364aa", s=65, zorder=2)
    ax.scatter([v if v is not None else np.nan for v in test], y,
               label="Test", color="#f28e2b", marker="D", s=52, zorder=2)
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(METRIC_LABELS[metric])
    ax.set_title(f"Top {len(top)} wg testowej metryki {METRIC_LABELS[metric]}")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, path)


def plot_tradeoff(experiments: list[dict], top: list[dict], path: Path) -> None:
    points = [(item, metric_value(item, RANK_SPLIT, "f1"),
               metric_value(item, RANK_SPLIT, "roc_auc_approx")) for item in experiments]
    points = [(item, f1, auc) for item, f1, auc in points if f1 is not None and auc is not None]
    if not points:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    models = sorted({item["model"] for item, _, _ in points})
    colors = plt.get_cmap("tab10", max(1, len(models)))
    for index, model in enumerate(models):
        subset = [(f1, auc) for item, f1, auc in points if item["model"] == model]
        ax.scatter([p[0] for p in subset], [p[1] for p in subset],
                   label=model, alpha=0.7, s=45, color=colors(index))
    top_names = {item["name"] for item in top}
    for item, f1, auc in points:
        if item["name"] in top_names:
            ax.scatter(f1, auc, facecolors="none", edgecolors="black", s=145, linewidths=1.2)
    ax.set(xlabel="F1 na teście", ylabel="Przybliżone ROC AUC na teście",
           title="Jakość modeli: F1 i ROC AUC (okrąg = top N)")
    ax.grid(alpha=0.25)
    ax.legend(title="Model", fontsize=8)
    fig.tight_layout()
    save_figure(fig, path)


def plot_heatmaps(experiments: list[dict], metric: str, output_dir: Path) -> int:
    """Komórka to najlepszy wynik testowy dla pary LHD/LR; n oznacza liczbę prób."""
    eligible = [item for item in experiments if item["lhd"] is not None and item["lr"] is not None
                and metric_value(item, RANK_SPLIT, metric) is not None]
    count = 0
    for model in sorted({item["model"] for item in eligible}):
        subset = [item for item in eligible if item["model"] == model]
        dims = sorted({item["lhd"] for item in subset})
        rates = sorted({item["lr"] for item in subset})
        grid = np.full((len(dims), len(rates)), np.nan)
        trials = np.zeros_like(grid, dtype=int)
        cells = defaultdict(list)
        for item in subset:
            cells[item["lhd"], item["lr"]].append(metric_value(item, RANK_SPLIT, metric))
        for i, dim in enumerate(dims):
            for j, rate in enumerate(rates):
                values = cells[dim, rate]
                if values:
                    grid[i, j] = min(values) if metric == "loss" else max(values)
                    trials[i, j] = len(values)
        fig, ax = plt.subplots(figsize=(max(6, 1.15 * len(rates) + 2), max(4, 0.85 * len(dims) + 2)))
        image = ax.imshow(np.ma.masked_invalid(grid), cmap="viridis_r" if metric == "loss" else "viridis",
                          aspect="auto")
        fig.colorbar(image, ax=ax, label=METRIC_LABELS[metric])
        ax.set_xticks(range(len(rates)), [f"{value:g}" for value in rates])
        ax.set_yticks(range(len(dims)), [f"{value:g}" for value in dims])
        ax.set(xlabel="Learning rate", ylabel="Liczba neuronów warstwy ukrytej (LHD)",
               title=f"{model}: najlepsze {METRIC_LABELS[metric]} na teście\n"
                     "w każdej parze LHD/LR (n = liczba konfiguracji)")
        for i in range(len(dims)):
            for j in range(len(rates)):
                if trials[i, j]:
                    ax.text(j, i, f"{grid[i, j]:.3f}\nn={trials[i, j]}",
                            ha="center", va="center", color="white" if grid[i, j] < np.nanmean(grid) else "black",
                            fontsize=9)
        fig.tight_layout()
        save_figure(fig, output_dir / f"heatmap_{metric}_{model}")
        count += 1
    return count


def plot_hyperparameter_effects(experiments: list[dict], metric: str, path: Path) -> bool:
    """Rozkłady wyników dla wartości każdego parametru, bez założenia przyczynowości."""
    specs = [("model", "Architektura"), ("pw", "PW"), ("lhd", "LHD"),
             ("lr", "Learning rate"), ("wd", "Weight decay"),
             ("dropout", "Dropout")]
    panels = []
    for key, title in specs:
        groups = defaultdict(list)
        for item in experiments:
            value = item[key]
            score = metric_value(item, RANK_SPLIT, metric)
            if value is not None and score is not None:
                groups[value].append(score)
        if len(groups) > 1:
            panels.append((key, title, groups))
    if not panels:
        return False
    columns = 2
    rows = math.ceil(len(panels) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(14, rows * 4.2), squeeze=False)
    for axis, (key, title, groups) in zip(axes.flat, panels):
        values = sorted(groups, key=lambda value: (isinstance(value, str), value))
        for index, value in enumerate(values):
            scores = groups[value]
            # Stały rozrzut punktów pozwala zobaczyć liczbę prób bez losowości.
            offsets = np.linspace(-0.16, 0.16, len(scores)) if len(scores) > 1 else [0]
            axis.scatter(np.asarray(offsets) + index, scores, color="#2364aa", s=22, alpha=0.55)
            axis.plot([index - 0.22, index + 0.22], [np.median(scores)] * 2,
                      color="#d1495b", linewidth=3)
        axis.set_xticks(range(len(values)),
                        [f"{display_param(value)}\nn={len(groups[value])}" for value in values], fontsize=9)
        if key == "model":
            axis.tick_params(axis="x", labelrotation=40)
            for label in axis.get_xticklabels():
                label.set_ha("right")
        axis.set_title(title)
        axis.set_ylabel(METRIC_LABELS[metric])
        axis.grid(axis="y", alpha=0.25)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    fig.suptitle(f"Hiperparametry i {METRIC_LABELS[metric]} na teście\n"
                 "Punkty = eksperymenty, czerwona linia = mediana; pozostałe parametry mogą się różnić")
    fig.tight_layout()
    save_figure(fig, path)
    return True


def plot_thresholds(top: list[dict], path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = 0
    for rank, item in enumerate(top, 1):
        thresholds = item["data"].get("validation_by_threshold") or {}
        points = sorted((float(key), finite_number(value.get("f1")))
                        for key, value in thresholds.items() if isinstance(value, dict))
        points = [(x, y) for x, y in points if y is not None]
        if points:
            ax.plot([x for x, _ in points], [y for _, y in points], marker="o",
                    label=f"#{rank} {item['model']}")
            plotted += 1
    if not plotted:
        plt.close(fig)
        return False
    ax.set(xlabel="Próg klasyfikacji", ylabel="F1 na walidacji",
           title="Wpływ progu klasyfikacji na F1 (modele top N)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, path)
    return True


def plot_history(top: list[dict], path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = 0
    for rank, item in enumerate(top, 1):
        history = item["data"].get("history") or []
        points = [(finite_number(epoch.get("epoch")), finite_number(epoch.get("validation", {}).get("loss")))
                  for epoch in history if isinstance(epoch, dict)]
        points = [(x, y) for x, y in points if x is not None and y is not None]
        if points:
            ax.plot([x for x, _ in points], [y for _, y in points], marker=".",
                    label=f"#{rank} {item['model']}")
            plotted += 1
    if not plotted:
        plt.close(fig)
        return False
    ax.set(xlabel="Epoka", ylabel="Loss na walidacji",
           title="Przebieg uczenia (modele top N)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, path)
    return True


def write_report(path: Path, date: str, experiments: list[dict], top: list[dict],
                 metric: str, warnings: list[str], heatmaps: int, effects: int) -> None:
    lines = [f"# Analiza eksperymentów dt-{date}", "",
             f"Liczba poprawnie odczytanych modeli: **{len(experiments)}**. "
             f"Ranking top {len(top)} według **{METRIC_LABELS[metric]} na teście**.", "",
             "Próg klasyfikacji dobrano wcześniej na walidacji. Ranking na teście "
             "opisuje te konkretne eksperymenty; wielokrotne wybieranie konfiguracji "
             "na podstawie testu sprawia, że przestaje on być niezależnym pomiarem jakości "
             "ostatecznie wybranego modelu. "
             "ROC AUC w pipeline jest przybliżone (histogram 2048 koszyków). "
             "F1 zależy od progu wybranego na walidacji. "
             "Loss może zależeć od wagi klasy dodatniej (PW). "
             "Znak `—` przy parametrze oznacza brak wartości liczbowej w nazwie katalogu.", "",
             "| # | Model | PW | LHD | LR | WD | Dropout | Próg | Val F1 | Test F1 | Val ROC AUC | Test ROC AUC |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rank, item in enumerate(top, 1):
        cells = [str(rank), item["model"],
                 *(display_param(item[p]) for p in PARAMETERS),
                 display_number(item["data"].get("threshold"), 2),
                 *(display_number(metric_value(item, split, field))
                   for field in ("f1", "roc_auc_approx") for split in ("validation", "test"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Pliki", "",
              "- `all_results.csv`: wszystkie modele i metryki.",
              "- `top_results.csv`: wybrane modele w kolejności rankingu.",
              "- `ranking_f1.csv`, `ranking_roc_auc_approx.csv`: osobne rankingi testowe.",
              "- `ranking_*.png/svg`: porównanie walidacji z testem.",
              "- `f1_vs_roc_auc.png/svg`: kompromis F1 i ROC AUC; okręgi oznaczają top N."]
    if heatmaps:
        lines.append("- `heatmap_*.png/svg`: najlepszy wynik w parze LHD/LR w obrębie modelu; "
                     "inne hiperparametry mogą się różnić, a `n` pokazuje liczbę konfiguracji.")
    if effects:
        lines.append("- `hyperparameters_*.png/svg`: rozkład wyników dla wartości hiperparametrów; "
                     "czerwona kreska oznacza medianę, a pozostałe parametry mogą się różnić.")
    if any(item["data"].get("validation_by_threshold") for item in top):
        lines.append("- `threshold_f1.png/svg`: F1 dla sprawdzonych progów na walidacji.")
    if any(item["data"].get("history") for item in top):
        lines.append("- `learning_curves.png/svg`: loss walidacyjny w kolejnych epokach.")
    if warnings:
        lines += ["", "## Pominięte katalogi", ""] + [f"- {warning}" for warning in warnings]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="Data z nazwy katalogu, DDMMYYYY, np. 14112026")
    parser.add_argument("--top-n", type=int, default=10, help="Liczba najlepszych modeli (domyślnie 10)")
    parser.add_argument("--metric", choices=METRICS, default="f1",
                        help="Metryka rankingu na teście (domyślnie f1)")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Katalog zawierający foldery dt-..._predictor_results")
    parser.add_argument("--output-dir", type=Path, help="Katalog wynikowy")
    args = parser.parse_args(argv)
    try:
        datetime.strptime(args.date, "%d%m%Y")
        if len(args.date) != 8 or not args.date.isdigit():
            raise ValueError
    except ValueError:
        parser.error("--date musi mieć format DDMMYYYY")
    if args.top_n < 1:
        parser.error("--top-n musi być większe od zera")
    if not args.data_dir.is_dir():
        parser.error(f"Nie ma katalogu: {args.data_dir}")
    experiments, warnings = load_experiments(args.data_dir, args.date)
    if not experiments:
        parser.error(f"Nie znaleziono poprawnych metrics.json dla daty {args.date}")
    if not any(metric_value(item, RANK_SPLIT, args.metric) is not None for item in experiments):
        parser.error(f"Brak metryki {args.metric} na teście")
    output_dir = args.output_dir or args.data_dir / "results_analysis" / f"dt-{args.date}"
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = ranked(experiments, args.metric)
    top = [item for item in selected if metric_value(item, RANK_SPLIT, args.metric) is not None][:args.top_n]
    write_csv(output_dir / "all_results.csv", selected)
    write_csv(output_dir / "top_results.csv", top)
    for ranking_metric in ("f1", "roc_auc_approx"):
        order = [item for item in ranked(experiments, ranking_metric)
                 if metric_value(item, RANK_SPLIT, ranking_metric) is not None]
        write_csv(output_dir / f"ranking_{ranking_metric}.csv", order)
        plot_ranking(order[:args.top_n], ranking_metric, output_dir / f"ranking_{ranking_metric}")
    plot_tradeoff(experiments, top, output_dir / "f1_vs_roc_auc")
    heatmaps = sum(plot_heatmaps(experiments, metric, output_dir)
                   for metric in ("f1", "roc_auc_approx"))
    effects = sum(plot_hyperparameter_effects(experiments, metric,
                                             output_dir / f"hyperparameters_{metric}")
                  for metric in ("f1", "roc_auc_approx"))
    plot_thresholds(top, output_dir / "threshold_f1")
    plot_history(top, output_dir / "learning_curves")
    write_report(output_dir / "report.md", args.date, experiments, top, args.metric,
                 warnings, heatmaps, effects)
    print(f"Przeanalizowano {len(experiments)} modeli. Wyniki: {output_dir}")
    for index, item in enumerate(top, 1):
        print(f"{index:>2}. {item['name']} | test {METRIC_LABELS[args.metric]}="
              f"{display_number(metric_value(item, 'test', args.metric))} | "
              f"val={display_number(metric_value(item, 'validation', args.metric))}")
    for warning in warnings:
        print(f"Uwaga: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
