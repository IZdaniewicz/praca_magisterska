# Analiza eksperymentów dt-29112026

Liczba poprawnie odczytanych modeli: **96**. Ranking top 20 według **F1 na teście**.

Próg klasyfikacji dobrano wcześniej na walidacji. Ranking na teście opisuje te konkretne eksperymenty; wielokrotne wybieranie konfiguracji na podstawie testu sprawia, że przestaje on być niezależnym pomiarem jakości ostatecznie wybranego modelu. ROC AUC w pipeline jest przybliżone (histogram 2048 koszyków). F1 zależy od progu wybranego na walidacji. Loss może zależeć od wagi klasy dodatniej (PW). Znak `—` przy parametrze oznacza brak wartości liczbowej w nazwie katalogu.

| # | Model | PW | LHD | LR | WD | Dropout | Próg | Val F1 | Test F1 | Val ROC AUC | Test ROC AUC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | adv128 | 5.667 | 512 | 0.001 | 0.0001 | None | 0.50 | 0.3156 | 0.3178 | 0.7631 | 0.7622 |
| 2 | simple | 5.667 | 512 | 0.001 | 0.001 | None | 0.50 | 0.3150 | 0.3172 | 0.7597 | 0.7613 |
| 3 | adv128 | 5.667 | 256 | 0.001 | 0.001 | None | 0.50 | 0.3162 | 0.3161 | 0.7621 | 0.7618 |
| 4 | adv512 | 5.667 | 256 | 0.001 | 0.0001 | None | 0.50 | 0.3161 | 0.3158 | 0.7593 | 0.7580 |
| 5 | simple | 5.667 | 512 | 0.001 | 0.0001 | None | 0.50 | 0.3125 | 0.3149 | 0.7613 | 0.7621 |
| 6 | adv128 | 5.667 | 256 | 0.001 | 0.0001 | None | 0.50 | 0.3167 | 0.3131 | 0.7611 | 0.7579 |
| 7 | adv1024 | 5.667 | 256 | 0.001 | 0.001 | None | 0.50 | 0.3128 | 0.3127 | 0.7584 | 0.7566 |
| 8 | adv1024 | 5.667 | 512 | 0.001 | 0.001 | None | 0.50 | 0.3080 | 0.3125 | 0.7575 | 0.7571 |
| 9 | adv128 | 5.667 | 512 | 0.001 | 0.001 | None | 0.50 | 0.3120 | 0.3116 | 0.7570 | 0.7570 |
| 10 | simple | 5.667 | 256 | 0.001 | 0.001 | None | 0.50 | 0.3080 | 0.3108 | 0.7558 | 0.7557 |
| 11 | simple | 5.667 | 256 | 0.001 | 0.0001 | None | 0.50 | 0.3089 | 0.3102 | 0.7611 | 0.7614 |
| 12 | adv512 | 5.667 | 256 | 0.001 | 0.001 | None | 0.50 | 0.3063 | 0.3098 | 0.7612 | 0.7615 |
| 13 | adv1024 | 5.667 | 512 | 0.001 | 0.0001 | None | 0.50 | 0.3117 | 0.3088 | 0.7611 | 0.7601 |
| 14 | adv512 | 5.667 | 512 | 0.001 | 0.001 | None | 0.50 | 0.3058 | 0.3086 | 0.7589 | 0.7583 |
| 15 | adv512 | 5.667 | 512 | 0.001 | 0.0001 | None | 0.50 | 0.3098 | 0.3084 | 0.7599 | 0.7592 |
| 16 | adv1024 | 5.667 | 256 | 0.001 | 0.0001 | None | 0.50 | 0.3060 | 0.3068 | 0.7542 | 0.7511 |
| 17 | simple | 5.667 | 256 | 0.01 | 0.001 | None | 0.50 | 0.3022 | 0.3063 | 0.7476 | 0.7498 |
| 18 | simple | 5.667 | 512 | 0.01 | 0.0001 | None | 0.50 | 0.3024 | 0.3028 | 0.7485 | 0.7489 |
| 19 | simple | 5.667 | 256 | 0.01 | 0.0001 | None | 0.50 | 0.2975 | 0.3002 | 0.7409 | 0.7431 |
| 20 | simple | 5.667 | 512 | 0.01 | 0.001 | None | 0.50 | 0.3001 | 0.2996 | 0.7483 | 0.7477 |

## Pliki

- `all_results.csv`: wszystkie modele i metryki.
- `top_results.csv`: wybrane modele w kolejności rankingu.
- `ranking_f1.csv`, `ranking_roc_auc_approx.csv`: osobne rankingi testowe.
- `ranking_*.png/svg`: porównanie walidacji z testem.
- `f1_vs_roc_auc.png/svg`: kompromis F1 i ROC AUC; okręgi oznaczają top N.
- `heatmap_*.png/svg`: najlepszy wynik w parze LHD/LR w obrębie modelu; inne hiperparametry mogą się różnić, a `n` pokazuje liczbę konfiguracji.
- `hyperparameters_*.png/svg`: rozkład wyników dla wartości hiperparametrów; czerwona kreska oznacza medianę, a pozostałe parametry mogą się różnić.
- `threshold_f1.png/svg`: F1 dla sprawdzonych progów na walidacji.
- `learning_curves.png/svg`: loss walidacyjny w kolejnych epokach.
