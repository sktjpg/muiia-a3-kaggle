| modelo                                      |     F1 |   F1_sd |   precision |   recall |    AUC |   umbral |   segundos |
|:--------------------------------------------|-------:|--------:|------------:|---------:|-------:|---------:|-----------:|
| RL | mediana, originales                    | 0.4964 |  0.0163 |       0.421 |    0.607 | 0.7668 |    0.246 |         15 |
| RL | iterativa, originales                  | 0.4942 |  0.015  |       0.432 |    0.579 | 0.7668 |    0.258 |         19 |
| RL | iterativa + indicadores                | 0.4963 |  0.0147 |       0.419 |    0.61  | 0.7668 |    0.243 |         19 |
| RL | + productos one-hot                    | 0.5634 |  0.0152 |       0.502 |    0.643 | 0.8225 |    0.269 |         19 |
| RL | + variables nuevas (completo)          | 0.5866 |  0.0142 |       0.555 |    0.625 | 0.8367 |    0.286 |         21 |
| RL | completo con mediana                   | 0.5913 |  0.0158 |       0.568 |    0.618 | 0.8387 |    0.297 |         14 |
| LGBM | mediana, originales                  | 0.5958 |  0.0273 |       0.587 |    0.609 | 0.8501 |    0.316 |         32 |
| LGBM | sin imputar (NaN nativo), originales | 0.603  |  0.0229 |       0.587 |    0.623 | 0.8527 |    0.313 |         31 |
| LGBM | sin imputar + indicadores + nuevas   | 0.5986 |  0.0208 |       0.598 |    0.605 | 0.8493 |    0.325 |         35 |
| LGBM | iterativa + indicadores + nuevas     | 0.5931 |  0.0207 |       0.591 |    0.6   | 0.848  |    0.323 |         40 |
| XGB | sin imputar (NaN nativo), originales  | 0.6008 |  0.0239 |       0.583 |    0.623 | 0.8535 |    0.308 |         34 |
| NB | gaussiano                              | 0.49   |  0.0193 |       0.404 |    0.625 | 0.7428 |    0.216 |         18 |
| NB | igual amplitud 10                      | 0.5667 |  0.022  |       0.522 |    0.622 | 0.8293 |    0.232 |         22 |
| NB | igual frecuencia 10                    | 0.5636 |  0.0177 |       0.52  |    0.619 | 0.8235 |    0.242 |         21 |
| NB | igual frecuencia 5                     | 0.5642 |  0.0187 |       0.514 |    0.628 | 0.8266 |    0.229 |         20 |
| NB | MDLP (Fayyad-Irani)                    | 0.5723 |  0.0184 |       0.537 |    0.614 | 0.828  |    0.24  |         58 |