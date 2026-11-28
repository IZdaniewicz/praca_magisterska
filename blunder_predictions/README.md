# Predyktory błędów

Uruchom z katalogu projektu:

```powershell
python blunder_predictions/blunder_predictor_pipelines.py
```

Pipeline używa próbek z `position_samples/868064a9-7926-452a-b6d5-beaff1ff0088` i trenuje kolejno model prosty oraz modele z embeddingami graczy o wymiarach 32 i 64. Przygotowane tensory są współdzielone w pamięci między trzema treningami. Na dysku zapisywane są cache etykiet Stockfisha oraz wyniki (`probe.pt`, `metrics.json` w katalogach `dt-10112026-*_predictor_results`).

Wspólny cache `evaluation_cache/stockfish_depth12_cpl100.pkl` mapuje `(FEN, move_uci)` na etykietę błędu. Jest wczytywany przed przygotowaniem próbek i zapisywany atomowo co 10 000 nowych ewaluacji lub przygotowanych wejść oraz na końcu przygotowania. Nazwa cache uwzględnia głębokość Stockfisha i próg centipawn loss.

Każde wejście zawiera numer półruchu, bazowy czas partii i inkrement w sekundach oraz czas pozostały graczowi przed ruchem. Ten ostatni pochodzi ze stanu zegara po poprzednim ruchu gracza, a przy pierwszym ruchu z bazowego czasu partii. Wszystkie cztery wartości są cechami głowicy każdego predyktora. Backbone MAIA3 pozostaje zamrożony.

## Analiza wyników eksperymentów

```powershell
python blunder_predictions/results_analysys.py --date 14112026 --top-n 10
python blunder_predictions/results_analysys.py --date 14112026 --top-n 5 --metric roc_auc_approx
```

Skrypt wymaga `matplotlib` i `numpy`. Sam wyszukuje katalogi z podaną datą, odczytuje parametry z nazw i zapisuje raport, rankingi CSV oraz wykresy PNG/SVG w `blunder_predictions/results_analysis/dt-<data>/`. Ranking, heatmapy i wykresy hiperparametrów bazują na zbiorze testowym; próg klasyfikacji i wykres przebiegu uczenia pochodzą z walidacji. Parametry `--data-dir` i `--output-dir` pozwalają wskazać inne katalogi.
