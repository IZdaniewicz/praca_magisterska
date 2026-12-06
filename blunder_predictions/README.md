# Predyktory błędów

## Nowe porównanie architektur (06122026)

```bash
python sandbox_architectures.py --dry-run
python sandbox_architectures.py --device cuda:1
```

Z katalogu głównego projektu: 12 treningów (baseline, residual MLP, gated attention,
kontrola projekcji, CNN i Transformer; każdy bez/z embeddingiem gracza). Stałe Elo 1500 w MAIA,
pozostałe ustawienia jak w aktywnej części `sandbox.py`. Wybór architektury po
walidacji, checkpointy pozostają zapisane. Uzasadnienie naukowe, ograniczenia,
parametry i kolejne eksperymenty: [ARCHITECTURE_EXPERIMENTS.md](ARCHITECTURE_EXPERIMENTS.md).

## Starsze eksperymenty

Po instalacji zależności uruchom z katalogu projektu:

```powershell
python -m blunder_predictions.blunder_predictor_pipelines
```

Domyślny przebieg używa próbek z `position_samples/enriched-10112026`, modelu MAIA3 79M i spersonalizowanego predyktora z embeddingiem gracza o wymiarze 64. Trenuje do 100 epok, zapisuje cache etykiet Stockfisha i wyniki w katalogu `dt-15112026_*_predictor_results`. Po zakończeniu usuwa plik `probe.pt`, pozostawiając metryki. Pozostałe warianty eksperymentów są dostępne jako funkcje `main_10112026`, `main_14112026` i `main_15112026` w module pipeline.

Wspólny cache `evaluation_cache/stockfish_depth12_cpl100.pkl` mapuje `(FEN, move_uci)` na etykietę błędu. Jest wczytywany przed przygotowaniem próbek i zapisywany atomowo co 10 000 nowych ewaluacji lub przygotowanych wejść oraz na końcu przygotowania. Nazwa cache uwzględnia głębokość Stockfisha i próg centipawn loss.

Każde wejście zawiera numer półruchu, bazowy czas partii i inkrement w sekundach oraz czas pozostały graczowi przed ruchem. Ten ostatni pochodzi ze stanu zegara po poprzednim ruchu gracza, a przy pierwszym ruchu z bazowego czasu partii. Wszystkie cztery wartości są cechami głowicy każdego predyktora. Backbone MAIA3 pozostaje zamrożony.

## Analiza wyników eksperymentów

```powershell
python -m blunder_predictions.results_analysys --date 14112026 --top-n 10
python -m blunder_predictions.results_analysys --date 14112026 --top-n 5 --metric roc_auc_approx
```

Skrypt wymaga `matplotlib` i `numpy`. Sam wyszukuje katalogi z podaną datą, odczytuje parametry z nazw i zapisuje raport, rankingi CSV oraz wykresy PNG/SVG w `blunder_predictions/results_analysis/dt-<data>/`. Ranking, heatmapy i wykresy hiperparametrów bazują na zbiorze testowym; próg klasyfikacji i wykres przebiegu uczenia pochodzą z walidacji. Parametry `--data-dir` i `--output-dir` pozwalają wskazać inne katalogi.
