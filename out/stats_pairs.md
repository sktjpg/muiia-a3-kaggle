| A                                           | B                                           |   particiones |   F1_A |   F1_B |   F1_B_menos_A |   t_corregido |      p | B_gana_en   |
|:--------------------------------------------|:--------------------------------------------|--------------:|-------:|-------:|---------------:|--------------:|-------:|:------------|
| LDA ejemplo (umbral 0,5)                    | LDA ejemplo + umbral                        |            15 | 0.3347 | 0.5004 |         0.1657 |         14.48 | 0      | 15/15       |
| Regresión logística (variables originales)  | Regresión logística + variables nuevas      |            15 | 0.4942 | 0.5866 |         0.0924 |         11.08 | 0      | 15/15       |
| NB | gaussiano                              | NB | MDLP (Fayyad-Irani)                    |            15 | 0.49   | 0.5723 |         0.0823 |          9.98 | 0      | 15/15       |
| NB | igual frecuencia 10                    | NB | MDLP (Fayyad-Irani)                    |            15 | 0.5636 | 0.5723 |         0.0086 |          2.26 | 0.0405 | 13/15       |
| LGBM | mediana, originales                  | LGBM | sin imputar (NaN nativo), originales |            15 | 0.5958 | 0.603  |         0.0072 |          1.22 | 0.2413 | 12/15       |
| LGBM | sin imputar + indicadores + nuevas   | LGBM | sin imputar (NaN nativo), originales |            15 | 0.5986 | 0.603  |         0.0045 |          0.65 | 0.5254 | 9/15        |
| RL | completo con mediana                   | LGBM | sin imputar (NaN nativo), originales |            15 | 0.5913 | 0.603  |         0.0117 |          1.09 | 0.2948 | 9/15        |
| Random Forest                               | LGBM | sin imputar (NaN nativo), originales |            15 | 0.585  | 0.603  |         0.018  |          2    | 0.0648 | 13/15       |
| XGBoost                                     | LGBM | sin imputar (NaN nativo), originales |            15 | 0.5976 | 0.603  |         0.0054 |          0.83 | 0.4198 | 10/15       |
| Votación suave RL + LGBM + RF               | LGBM | sin imputar (NaN nativo), originales |            15 | 0.6008 | 0.603  |         0.0022 |          0.36 | 0.7227 | 9/15        |
| Votación suave LGBM + XGB + RF              | LGBM | sin imputar (NaN nativo), originales |            15 | 0.5987 | 0.603  |         0.0043 |          1.01 | 0.3299 | 12/15       |
| LGBM | sin variables de poco valor          | LGBM | todas                                |            15 | 0.6024 | 0.5986 |        -0.0038 |         -0.59 | 0.5639 | 5/15        |
| LGBM | sin imputar (NaN nativo), originales | LGBM ajustado (búsqueda anidada)            |             5 | 0.6072 | 0.6031 |        -0.0041 |         -0.51 | 0.6373 | 1/5         |
| Votación suave RL + LGBM + RF               | LGBM ajustado (búsqueda anidada)            |             5 | 0.6009 | 0.6031 |         0.0022 |          0.19 | 0.862  | 3/5         |
| RL | envolvente SFS forward                 | RL | + variables nuevas (completo)          |             5 | 0.5893 | 0.5894 |         0.0001 |          0.02 | 0.9826 | 2/5         |
| RL | iterativa + indicadores                | RL | + productos one-hot                    |            15 | 0.4963 | 0.5634 |         0.0672 |          9    | 0      | 15/15       |
| NB | igual amplitud 10                      | NB | MDLP (Fayyad-Irani)                    |            15 | 0.5667 | 0.5723 |         0.0055 |          0.9  | 0.3816 | 10/15       |
| NB | igual frecuencia 5                     | NB | MDLP (Fayyad-Irani)                    |            15 | 0.5642 | 0.5723 |         0.0081 |          1.14 | 0.2727 | 11/15       |
| XGBoost                                     | XGB | sin imputar (NaN nativo), originales  |            15 | 0.5976 | 0.6008 |         0.0032 |          0.49 | 0.6291 | 6/15        |
| XGB | sin imputar (NaN nativo), originales  | LGBM | sin imputar (NaN nativo), originales |            15 | 0.6008 | 0.603  |         0.0022 |          0.51 | 0.6176 | 9/15        |