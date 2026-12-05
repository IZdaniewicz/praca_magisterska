# Analiza eksperymentów dt-04122026

Liczba poprawnie odczytanych modeli: **24**. Ranking top 20 według **F1 na teście**.

Próg klasyfikacji dobrano wcześniej na walidacji. Ranking na teście opisuje te konkretne eksperymenty; wielokrotne wybieranie konfiguracji na podstawie testu sprawia, że przestaje on być niezależnym pomiarem jakości ostatecznie wybranego modelu. ROC AUC w pipeline jest przybliżone (histogram 2048 koszyków). F1 zależy od progu wybranego na walidacji. Loss może zależeć od wagi klasy dodatniej (PW). Znak `—` przy parametrze oznacza brak wartości liczbowej w nazwie katalogu.

| # | Model | PW | LHD | LR | WD | Dropout | Próg | Val F1 | Test F1 | Val ROC AUC | Test ROC AUC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | simple_embd_4 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3731 | 0.3743 | 0.7580 | 0.7613 |
| 2 | adv512_embd_1 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3701 | 0.3727 | 0.7572 | 0.7602 |
| 3 | simple_embd_32 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3706 | 0.3726 | 0.7576 | 0.7611 |
| 4 | simple_embd_2 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3677 | 0.3697 | 0.7572 | 0.7615 |
| 5 | adv128_embd_2 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3705 | 0.3694 | 0.7596 | 0.7633 |
| 6 | adv128_embd_32 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3717 | 0.3684 | 0.7577 | 0.7580 |
| 7 | adv128_embd_1 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3675 | 0.3668 | 0.7588 | 0.7619 |
| 8 | adv512_embd_2 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3635 | 0.3661 | 0.7540 | 0.7571 |
| 9 | simple_embd_1 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3649 | 0.3651 | 0.7581 | 0.7605 |
| 10 | adv512_embd_32 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3602 | 0.3626 | 0.7487 | 0.7524 |
| 11 | adv128_embd_1 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3615 | 0.3618 | 0.7585 | 0.7616 |
| 12 | adv512_embd_4 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3618 | 0.3617 | 0.7552 | 0.7579 |
| 13 | adv128_embd_4 | 6.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3590 | 0.3608 | 0.7571 | 0.7612 |
| 14 | adv512_embd_1 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3586 | 0.3608 | 0.7595 | 0.7633 |
| 15 | adv128_embd_32 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3560 | 0.3593 | 0.7536 | 0.7585 |
| 16 | adv128_embd_2 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3567 | 0.3562 | 0.7611 | 0.7645 |
| 17 | simple_embd_4 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3497 | 0.3500 | 0.7596 | 0.7637 |
| 18 | simple_embd_32 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3500 | 0.3499 | 0.7588 | 0.7630 |
| 19 | adv128_embd_4 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3490 | 0.3491 | 0.7593 | 0.7619 |
| 20 | simple_embd_2 | 8.5 | 1024 | 0.001 | 0.001 | None | 0.50 | 0.3488 | 0.3486 | 0.7566 | 0.7594 |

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
