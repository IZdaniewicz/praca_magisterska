# Predyktory błędów

Po instalacji zależności uruchom z katalogu projektu:

```powershell
python -m blunder_predictions.blunder_predictor_pipelines
```

Domyślny przebieg używa próbek z `position_samples/enriched-10112026`, modelu MAIA3 79M i spersonalizowanego predyktora z embeddingiem gracza o wymiarze 64. Trenuje do 100 epok, zapisuje cache etykiet Stockfisha i wyniki w katalogu `dt-15112026_*_predictor_results`. Po zakończeniu usuwa plik `probe.pt`, pozostawiając metryki. Pozostałe warianty eksperymentów są dostępne jako funkcje `main_10112026`, `main_14112026` i `main_15112026` w module pipeline.

Wspólny cache `evaluation_cache/stockfish_depth12_cpl100.pkl` mapuje `(FEN, move_uci)` na etykietę błędu. Jest wczytywany przed przygotowaniem próbek i zapisywany atomowo co 10 000 nowych ewaluacji lub przygotowanych wejść oraz na końcu przygotowania. Nazwa cache uwzględnia głębokość Stockfisha i próg centipawn loss.

Każde wejście zawiera numer półruchu, bazowy czas partii i inkrement w sekundach oraz czas pozostały graczowi przed ruchem. Dla danych z samplera v2 predyktor pobiera ten czas bezpośrednio z próbki. Dla starszych zbiorów odtwarza go z ostatniej próbki danego gracza w partii lub z czasu bazowego. Wszystkie cztery wartości są cechami głowicy każdego predyktora. Backbone MAIA3 pozostaje zamrożony.

Stockfish rozpoczyna ocenę pozycji przed ruchem oraz po ruchu z wyczyszczonym stanem wyszukiwania. Ocena jednej próbki ma domyślnie limit 10 sekund. Po przekroczeniu limitu proces silnika jest uruchamiany ponownie z jednym wątkiem i limitem 30 sekund, przy tej samej głębokości. Komunikat podaje FEN i ruch. Jeśli druga próba także zawiedzie, przygotowanie zapisuje ukończone etykiety i zgłasza błąd z numerem próbki oraz ID partii. Parametry `evaluation_timeout` i `retry_timeout` ustawia się w `StockfishEvaluatorEngine`.

Przed treningiem głowicy pipeline wylicza brakujące aktywacje MAIA. Domyślne `feature_batch_size=256` ogranicza wielkość porcji przekazywanej na GPU, a pojedynczy zapis cache obejmuje maksymalnie 64 MiB aktywacji. Postęp zawiera liczbę zapisanych pozycji, tempo oraz szacowany czas pozostały. Ukończone porcje są wykorzystywane po ponownym uruchomieniu. Domyślne `batch_size=1024` dotyczy treningu głowicy.

W notebooku ten sam parametr `device` należy przekazać do `get_model()` oraz `train_custom_predictor()`, np. `device="cuda:1"`. Model i batche korzystają z wybranego urządzenia. Budżet pamięci wynosi 6 GB dla jednej karty lub 5 GB na kartę podczas równoległej ekstrakcji. Przy obliczaniu dostępnej pamięci uwzględniane jest aktualne zajęcie VRAM. Aktualny extractor stosuje Elo 1500 dla obu stron, a cache aktywacji uwzględnia tę konfigurację.

## Wiele embeddingów gracza

`CustomBlunderPredictorWithEmbeddings` i `PersonalizedBlunderPredictor` przyjmują
`num_embeddings` (domyślnie `1`). `embedding_dim` oznacza wymiar pojedynczego
wektora. Każda tablica korzysta z tego samego indeksu gracza i ma osobne uczone
wagi. Liczba embeddingów i ich wymiar muszą być dodatnimi liczbami całkowitymi.

```python
from blunder_predictions.blunder_predictor import (
    CustomBlunderPredictorWithEmbeddings, PersonalizedBlunderPredictor,
)

predictor = CustomBlunderPredictorWithEmbeddings(
    maia, players, embedding_dim=8, num_embeddings=4,
)
personalized = PersonalizedBlunderPredictor(
    maia, players, variant="both", embedding_dim=8, num_embeddings=4,
)
```

W pierwszym modelu do cech pozycji i ruchu doklejany jest wektor o wymiarze
`num_embeddings * embedding_dim` (w przykładzie 32). W spersonalizowanych
wariantach `interaction` i `both` projektor kontekstu ma ten sam łączny wymiar;
iloczyn skalarny jest dzielony przez pierwiastek z tego wymiaru. Wariant `both`
zachowuje jeden dodatkowy bias na gracza. Wariant `bias` używa jednego skalara
w każdej tablicy i sumuje je — kilka takich biasów jest nadmiarowe względem
jednego, więc zwykle wystarcza `num_embeddings=1`.

Sama konkatenacja nie wymusza specjalizacji: `4 × 8` ma tę samą zdolność
reprezentacji co `1 × 32`. Aby embeddingi miały różne role, potrzebny byłby
dodatkowy mechanizm, np. wybór zależny od fazy gry. Większy łączny wymiar oznacza
więcej parametrów; jakość trzeba sprawdzić na walidacji przy porównywalnym
łącznym wymiarze. Listę `players` twórz wyłącznie z graczy zbioru treningowego.
Nieznany gracz ma indeks `0` i zerowy wkład ze wszystkich embeddingów i biasu.

Model przenoś przez `.to(device)`, a do optymalizatora przekazuj
`trainable_parameters()`. Wszystkie tablice są rejestrowane i zapisywane
w checkpointach. Pierwsza zachowuje nazwę `player_embedding`, co umożliwia
wczytywanie wcześniejszych checkpointów z jednym embeddingiem przy
`num_embeddings=1`. Wagi tablic przechowywanych wcześniej w zwykłej liście
Pythona nie trafiały do `state_dict`, więc takich wag nie da się odzyskać
z tamtych checkpointów.

Pipeline zapisuje w `metrics.json` pola `embedding_dim`, `num_embeddings`
i `total_embedding_dim`. Przy odtwarzaniu modelu użyj zapisanej konfiguracji
i mapowania `player_to_idx`; dla starszych metryk brak `num_embeddings` oznacza
`1`. W nazwach katalogów nowych eksperymentów uwzględnij liczbę embeddingów,
aby mechanizm pomijania istniejących wyników nie pominął innej konfiguracji.

## Próbki z Hugging Face

Konfigurację dla 250 graczy Rapid o Elo 800–1600 uruchom z katalogu projektu.

~~~bash
python -m blunder_predictions.advanced_sampler_prepare
~~~

Skrypt szuka 700 ruchów treningowych na gracza od stycznia do maja 2026. Po 300 ruchów walidacyjnych i testowych losuje bez zwracania z czerwca i lipca. Ruch identyfikuje para (ID partii, ply). Dwa różne ruchy tej samej partii mogą trafić do walidacji i testu. Datą próbki jest data rozpoczęcia partii w UTC. Skrypt sprawdza dostępność wszystkich wskazanych miesięcy przed odczytem plików Parquet.

Tryb simple wymaga adnotacji zegara przy ruchu oraz znanego czasu gracza przed nim. Przy pierwszym ruchu danego koloru sampler przyjmuje czas bazowy, przy kolejnych odczytuje zegar po poprzednim ruchu tego koloru. Tryb advanced dodatkowo wymaga domyślnie ply ≥ 6 i przynajmniej 10 sekund przed ruchem. Pierwszy ruch białych ma ply = 0.

Opcja --output wskazuje katalog na trzy pliki JSONL, pełne partie w games.pgn i manifest.json z rewizją danych i ziarnem losowania. Wszystkie daty, kwoty i progi można zmienić z wiersza poleceń. Do małej próby służą --max-files-per-month i --max-games-per-file. Dostępne opcje wyświetla polecenie poniżej.

~~~bash
python -m blunder_predictions.positions_sampler_v2 --help
~~~

## Analiza wyników eksperymentów

```powershell
python -m blunder_predictions.results_analysys --date 14112026 --top-n 10
python -m blunder_predictions.results_analysys --date 14112026 --top-n 5 --metric roc_auc_approx
```

Skrypt wymaga `matplotlib` i `numpy`. Sam wyszukuje katalogi z podaną datą, odczytuje parametry z nazw i zapisuje raport, rankingi CSV oraz wykresy PNG/SVG w `blunder_predictions/results_analysis/dt-<data>/`. Ranking, heatmapy i wykresy hiperparametrów bazują na zbiorze testowym; próg klasyfikacji i wykres przebiegu uczenia pochodzą z walidacji. Parametry `--data-dir` i `--output-dir` pozwalają wskazać inne katalogi.
