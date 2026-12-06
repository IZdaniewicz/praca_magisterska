# Porównanie głowic predykcji blunderów — 6 grudnia 2026

## Cel i zakres

Sprawdzamy, czy ograniczeniem jest klasyfikator albo agregacja 64 reprezentacji pól,
przy zamrożonym ekstraktorze pierwszych 7 bloków MAIA3. To **hipoteza eksperymentalna**:
większy model może także pogorszyć generalizację. Nie mamy jeszcze wyników treningu
nowych głowic na właściwym zbiorze. F1 0.36–0.38 zgłoszone przez autora projektu nie
jest wystarczającą informacją, żeby rozstrzygnąć, co stanowi ograniczenie.

Domyślna konfiguracja istniejących klas zachowuje dotychczasowe MLP i sposób
przekazywania Elo. **Nowy zestaw eksperymentów ustawia obydwu graczom 1500 Elo
w backbone**, zgodnie z decyzją autora projektu. Ranking nie trafia osobno do
nowych głowic simple/embedding/personalized. Rzeczywiste Elo pozostaje w danych;
opcja `--actual-backbone-elo` pozwala wykonać osobną ablację.

## Co uzasadnia literatura, a co jest naszą adaptacją

| Wariant | Co zmieniamy | Podstawa i ograniczenie |
|---|---|---|
| `baseline` | Nic: liniowy attention pooling + obecny MLP | Aktualny punkt odniesienia; kod ma już **dwie warstwy ukryte i warstwę wyjściową**, a nie tylko dwie warstwy Linear. |
| `residual_mlp` | MLP z dwoma blokami residual, szerokość 512 | Gorishniy i in. [1], §3.2: mocny punkt odniesienia na danych tabelarycznych. U nas LayerNorm/GELU zamiast BatchNorm/ReLU; cechy pochodzą z MAIA. To test głębokości i połączeń residual, nie reprodukcja FT-Transformer. |
| `gated_attention` | Nieliniowe bramkowane wagi pól; obecny MLP pozostaje | Ilse i in. [2], równanie 9: `softmax(wᵀ(tanh(Vh) ⊙ sigmoid(Uh)))`. Przenosimy operator agregacji; nie zakładamy, że błąd jest logiczną alternatywą błędów pojedynczych pól. |
| `token_projection` | LayerNorm, projekcja 512→64 i LayerNorm, bez mieszania pól | Własna kontrola eksperymentalna: oddziela efekt kompresji/normalizacji od dodatkowych warstw przestrzennych. |
| `cnn` | Projekcja kanałów do 64, dwa bloki residual z konwolucjami 3×3 na 8×8, pooling, obecny MLP | McIlroy-Young i in. [3], §7.3, stosowali residual CNN do predykcji blunderów. Tam wejściem były surowe płaszczyzny planszy, a sieć miała 6 bloków; u nas są to kontekstowe aktywacje MAIA, 2 bloki i GroupNorm. |
| `transformer` | Projekcja do 64, embeddingi pól, dwa bloki pre-norm, 4 głowy, FFN 128, pooling, obecny MLP | Chessformer [4] uzasadnia reprezentację pól jako tokenów oraz modelowanie ich relacji. Nasza mała głowica ma zwykłe absolutne embeddingi pól, **nie GAB**, i uczy predykcji błędu. Publikacja nie dowodzi poprawy po dołożeniu tych bloków do zamrożonej MAIA. |

CNN i Transformer działają **przed poolingiem**, na `[B, 64, D]`. Transformacja
już uśrednionego wektora nie odtworzyłaby utraconych różnic między polami.
Kolejność MAIA to a1, b1, …, h8 po odwróceniu perspektywy dla czarnych;
reshape CNN zachowuje rzędy i kolumny. Konwolucje sprawdzają lokalne wzorce;
samodzielnie nie odzwierciedlają wszystkich relacji dalekiego zasięgu w szachach.
Ich wejście już zawiera jednak kontekst z transformera MAIA.

Rokach i Shapira [5] badali zamrożony ekstraktor CNN, dwie reprezentacje gracza
i interakcję gracz–plansza. W repozytorium istnieje już adaptacja `RokachBlunderPredictor`.
Nie nazywamy nowego Transformera reprodukcją tej pracy. Wartość AUC 0.801 z ich
publikacji nie jest oczekiwanym wynikiem tutaj: dane, udział klasy dodatniej,
etykiety i protokół są inne. To samo dotyczy porównania ich AUC-PR z naszym AP.

## Jak uruchomić

Z katalogu głównego projektu, po instalacji jego zależności:

```bash
python sandbox_architectures.py --dry-run
python sandbox_architectures.py --device cuda:1
```

Pierwsze polecenie wypisuje konfiguracje bez wczytywania próbek, Stockfisha i wag.
Drugie uruchamia **12 treningów**: 6 konfiguracji × `simple` / `embedding25`.
Jeśli masz jedną kartę, użyj `--device cuda:0`. Ścieżkę próbek można wskazać przez
`--samples /sciezka/do/zbioru`; wymagane są `manifest.json` i trzy pliki JSONL.
Domyślny katalog próbek odpowiada aktywnemu fragmentowi `sandbox.py` i nie jest
obecny w samym repozytorium.

Mniejszy pierwszy etap:

```bash
python sandbox_architectures.py --device cuda:1 --architectures baseline gated_attention residual_mlp
```

Następnie test relacji przestrzennych:

```bash
python sandbox_architectures.py --device cuda:1 --architectures baseline token_projection cnn transformer
```

Identyczna, ukończona konfiguracja baseline zostanie pominięta. Dla architektur
wybranych **na walidacji** powtórz porównanie na kilku seedach, np.:

```bash
python sandbox_architectures.py --device cuda:1 --architectures baseline gated_attention --seeds 313151 313152 313153
```

`gated_attention` w tym przykładzie jest nazwą do zastąpienia wybranym wariantem,
nie deklaracją zwycięzcy. Opcjonalne `--families simple embedding personalized`
dodaje istniejącą personalizację `both` z embeddingiem 25. Nie łącz jej wyników
z prostą konkatenacją pod wspólną nazwą „embedding”.

## Ustawienia i ocena

| Parametr | Wartość domyślna nowego zestawu |
|---|---|
| MAIA | `maia3-23m`, pierwsze 7 bloków, zamrożona, eval |
| Elo w backbone | 1500 / 1500 we wszystkich wariantach |
| Learning rate / optymalizator | `1e-3` / AdamW |
| Weight decay / dropout | `1e-4` / `None` |
| Szerokość klasyfikatora | 512 |
| Embedding gracza | 25; słownik wyłącznie z train; nieznany gracz ma indeks 0 |
| Strata / pos_weight | BCEWithLogits / `0.85 / 0.15` |
| Batch / epoki / patience | 4048 / maks. 50 / 5 |
| Checkpoint | Najmniejsza `validation.loss`, dotychczasowa tolerancja `1e-4` |
| Próg decyzji | Maks. F1 walidacji, siatka 0.05, 0.10, …, 0.95 |
| Ranking eksperymentów | `validation.f1` |
| Seed pierwszego etapu | 313151, reset przed każdym modelem i przed treningiem |

Ustawienia treningu pochodzą z **końcowego, aktywnego fragmentu** `sandbox.py`,
nie z wcześniejszych zmiennych później nadpisywanych w tym pliku. Zmieniają się
architektury i jawnie ustalone Elo; nie zmieniamy splitów, etykiet, optymalizatora,
ważenia klas ani zasad wyboru checkpointu. Małe kodery 64-kanałowe ograniczają
koszt obliczeniowy; 512 nadal oznacza szerokość końcowego klasyfikatora.

Dla `simple` liczby uczonych parametrów wynoszą: baseline 397 826,
residual MLP 1 319 426, gated attention 463 041, CNN 350 210,
Transformer 273 026. Mniejsze przestrzenne głowice ograniczają liczbę parametrów
przez kompresję cech; nie muszą być szybsze, bo przetwarzają 64 tokeny.
Kontrola `token_projection` sprawdza samą kompresję i normalizację bez interakcji pól.

Modele mają różną liczbę parametrów — jest zapisywana w wynikach. To porównanie
praktycznych konfiguracji, **nie kontrola przy identycznej pojemności**. W razie
poprawy kolejnym eksperymentem powinien być MLP o zbliżonej liczbie parametrów.
Większy CNN/Transformer może wymagać mniejszego batcha. Jeśli 4048 nie mieści się
w VRAM, uruchom **całe porównanie** z tym samym `--batch-size`, np. 512.
Nie ma automatycznej zmiany batcha, LR ani precyzji, która ukrywałaby tę różnicę.
`--learning-rate` umożliwia późniejszy osobny test, np. `1e-4` dla wszystkich
porównywanych modeli, gdy trening przy `1e-3` jest niestabilny.

Wyniki są w `dt-06122026-architectures/`. Każdy trening zapisuje `experiment.json`,
`metrics.json` i `probe.pt`. Konfiguracja zawiera hash danych, kodu, wersję PyTorch
i urządzenie; ukończone wyniki są ponownie używane tylko przy zgodnej konfiguracji.
`summary.json` jest aktualizowany po każdym treningu, sortowany po walidacji.
Checkpoint odtwarza się tą samą klasą i parametrami architektury; próg oraz mapę
graczy należy odczytać z `metrics.json`.

Oprócz dotychczasowych metryk zapisujemy `average_precision_approx`, liczone
schodkowo z istniejącego histogramu 2048 przedziałów. To przybliżone **AP**, a nie
trapezowe PR-AUC. Nie wpływa na trening ani wybór modelu. Czytaj F1 łącznie
z precision, recall, AP i ROC-AUC; częstotliwość blunderów wyznacza punkt
odniesienia dla AP. Nie wybieraj architektury ani seeda po wyniku testowym.
Zmiany mniejsze niż rozrzut pomiędzy seedami nie uzasadniają tezy o poprawie.
Dla końcowego porównania przydatny będzie sparowany bootstrap po partiach
lub graczach, ponieważ ruchy z jednej partii nie są niezależnymi obserwacjami.

## Użycie istniejących klas

```python
predictor = CustomBlunderPredictorWithEmbeddings(
    maia, players, embedding_dim=25,
    head_architecture="transformer", head_depth=2,
    token_dim=64, attention_heads=4,
    pooling_method="attention", fixed_backbone_elo=1500,
    linear_hidden_dim=512, learning_rate=1e-3, dropout=None,
    pos_weight=pos_weight,
)
```

Takie same opcje obsługują `CustomBlunderPredictor` i `PersonalizedBlunderPredictor`.
Gated pooling wybiera się przez `pooling_method="gated_attention"`.
W `RokachBlunderPredictor` CNN/Transformer mogą przetworzyć tokeny przed jego
własną głowicą DeepFM; `residual_mlp` jest odrzucany, żeby nie ignorować żądanej
opcji. Warianty Rokacha pozostają w istniejącym eksperymencie `main06122026`.
Domyślny MLP zachowuje klucze wag, kolejność warstw i obsługę starych checkpointów.

## Naprawy wymagane przez stan brancha

W bazowym commicie `b5471ef` importy wskazywały nieistniejące `board_cache`,
`cuda_training`, `feature_cache` i klasę `PreMoveClockSample`. Były też dwie
definicje `train_custom_predictor`; aktywna była druga, bez cache aktywacji.
Dodano brakujący kompaktowy encoder planszy i typ próbki, usunięto przesłoniętą
definicję i jej nieużywane importy. **Aktywna pętla treningu pozostaje taka sama**.
Nie dodano cache aktywacji ani uczenia wielokartowego.

Loader respektuje teraz znacznik `clock_seconds: before_move` z manifestu
samplera v2. Wcześniej takie dane były wczytywane jako próbki z zegarem po ruchu,
co prowadziłoby do ponownego przesunięcia czasu. Starszy format zachowuje swoją
obsługę. Wersja cache wejść została zwiększona, aby nie użyć starych, błędnie
przygotowanych zegarów. Porównuj z **ponownie wytrenowanym baseline**, a nie
wyłącznie z historycznym F1 — poprawka wejść może sama zmienić wynik.

Pobieranie tokenów do `_batch_logits` używa teraz istniejącego `token_batch`:
dekoduje tylko bieżący batch zamiast całego skompresowanego splitu przy każdym
kroku. Wartości wejść są identyczne; sprawdzają to testy dla obu kolorów,
historii 1/8 i obecności/braku informacji o czasie.

## Kolejne pomysły, jeśli głowice nie pomogą

1. **Rzeczywista historia pozycji.** Kod obecnie powiela pojedynczą planszę we
   wszystkich slotach historii. Chessformer [4], §4.3, wykazał korzyść z historii
   w predykcji ruchów. To uzasadnia osobną ablację dla blunderów, nie gwarantuje
   zysku. Wymaga zmiany przygotowania danych, więc nie wchodzi do tego zadania.
2. **Warstwa reprezentacji.** Porównaj tę samą zwycięską głowicę na kilku warstwach,
   z wyborem na walidacji. Warstwa 7 jest obecną decyzją projektu, nie dowiedzionym
   optimum dla etykiety blundera. To nasza hipoteza diagnostyczna.
3. **Personalizacja przy małej liczbie błędów na gracza.** Maia4All [6] uzasadnia
   wykorzystanie wcześniejszych zachowań i prototypów do inicjalizacji reprezentacji.
   Samo losowe `nn.Embedding`, uczone tylko z rzadkiej etykiety binarnej, nie
   odtwarza ich metody. Najpierw porównaj `simple`, konkatenację i istniejące `both`
   przy tej samej głowicy i policz liczbę pozytywnych przykładów na gracza.
4. **Warunki pozycji i niepewność ruchu.** Osobny eksperyment może dodać rozkład
   legalnych ruchów MAIA i informacje o jakości dostępnych ruchów z silnika.
   Związek modelowania ruchów z przewidywaniem błędów omawia [3]. To propozycja
   rozszerzenia cech, nie zweryfikowany wynik dla tego modelu. Cechy muszą być
   dostępne przed ruchem; nie wolno podać jakości faktycznie wybranego ruchu,
   bo praktycznie ujawniłaby etykietę.

Attention może wskazać interesujące pola do dalszej analizy XAI, ale sama waga
attention nie dowodzi wpływu przyczynowego ani „słabości gracza”. Jain i Wallace
[7] pokazali ograniczenia takiej interpretacji w NLP. Tutaj potrzebne będą
osobne testy wierności, ablacje i ocena profilu na późniejszych partiach.

## Źródła pierwotne

Przegląd wykonano 2026-12-06. Wyników publikacji nie przenosimy liczbowo na ten zbiór.

1. Gorishniy i in., *Revisiting Deep Learning Models for Tabular Data*, NeurIPS 2021,
   [§3.2–3.3](https://papers.neurips.cc/paper_files/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf).
2. Ilse, Tomczak, Welling, *Attention-based Deep Multiple Instance Learning*, ICML 2018,
   [równanie 9](https://proceedings.mlr.press/v80/ilse18a/ilse18a.pdf).
3. McIlroy-Young i in., *Aligning Superhuman AI with Human Behavior: Chess as a Model System*,
   KDD 2020, [§7.3 i tabela 5](https://arxiv.org/pdf/2006.01855).
4. Monroe i in., *Chessformer: A Unified Architecture for Chess Modeling*, ICLR 2026,
   [pełny tekst](https://arxiv.org/html/2605.19091v1).
5. Rokach, Shapira, *Blunder prediction in chess*, Applied Intelligence 56, 92 (2026),
   [§3.1, §4–5](https://doi.org/10.1007/s10489-026-07131-2).
6. Tang i in., *Learning to Imitate with Less: Efficient Individual Behavior Modeling in Chess*,
   [Maia4All, pełny tekst](https://arxiv.org/html/2507.21488v1).
7. Jain, Wallace, *Attention is not Explanation*, NAACL 2019,
   [publikacja](https://aclanthology.org/N19-1357/).

## Weryfikacja implementacji

```bash
python -m unittest blunder_predictions.test_personalized_predictor blunder_predictions.test_rokach_predictor blunder_predictions.test_predictor_heads
```

Testy obejmują propagację gradientów i kompletność parametrów optymalizatora,
różne poolingi i rodziny personalizacji, nieznanych graczy, batch wielkości 1,
zapis/odtworzenie checkpointu, kompatybilność MLP, kodowanie planszy i zegarów,
metrykę AP oraz prawdziwą implementację MAIA z małą losową konfiguracją 7 bloków.
To weryfikacja działania kodu, **nie pomiar jakości na docelowych danych**.
