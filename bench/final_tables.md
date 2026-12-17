
### 2PFR-series  (referência: exato = 0.000300274833273)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 4.47 | 2.0e-10 | 165 |
| current(solve) | 1.37 | 2.0e-10 | 165 |
| slsqp-1start | 0.20 | 2.4e-09 | 23 |
| slsqp-ms3 | 0.78 | 2.4e-09 | 91 |
| trust-constr | 1.49 | 2.4e-09 | 163 |
| cobyqa | 0.59 | 1.3e-09 | 56 |
| cobyla | 0.71 | 2.9e-10 | 73 |
| shgo | 1.30 | 4.1e-09 | 166 |
| nelder-mead(penalty) | 2.20 | 1.5e-10 | 266 |
| DE-coarse+slsqp | 1.35 | 1.4e-10 | 171 |
| diff-evolution | 3.12 | 5.7e-09 | 413 |

### 2CSTR-series  (referência: exato = 0.000245671269848)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 7.40 | < 1e-12 | 176 |
| current(solve) | 6.41 | < 1e-12 | 176 |
| slsqp-1start | 0.72 | < 1e-12 | 19 |
| slsqp-ms3 | 2.93 | < 1e-12 | 78 |
| trust-constr | 5.36 | < 1e-12 | 142 |
| cobyqa | 2.04 | < 1e-12 | 51 |
| cobyla | 5.61 | < 1e-12 | 153 |
| shgo | 5.87 | < 1e-12 | 162 |
| nelder-mead(penalty) | 5.35 | < 1e-12 | 147 |
| DE-coarse+slsqp | 3.52 | < 1e-12 | 99 |
| diff-evolution | 16.07 | < 1e-12 | 433 |

### 3CSTR-eqsplit(spec)  (referência: exato = 34.633040701)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 1.87 | < 1e-12 | 346 |
| current(solve) | 0.97 | < 1e-12 | 346 |
| slsqp-1start | 0.11 | < 1e-12 | 37 |
| slsqp-ms3 | 0.51 | < 1e-12 | 176 |
| trust-constr | 0.66 | < 1e-12 | 188 |
| cobyqa | 0.88 | 5.6e-08 | 119 |
| cobyla | 0.81 | 7.2e-08 | 149 |
| shgo | 1.25 | < 1e-12 | 434 |
| nelder-mead(penalty) | 0.79 | 5.0e-02 | 269 |
| DE-coarse+slsqp | 0.59 | < 1e-12 | 205 |
| diff-evolution | 5.07 | < 1e-12 | 1681 |

### PFR+CSTR-constr  (referência: melhor encontrado = 0.000301600456505)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 7.41 | < 1e-12 | 290 |
| current(solve) | 4.68 | < 1e-12 | 290 |
| slsqp-1start | 1.02 | < 1e-12 | 66 |
| slsqp-ms3 | 4.05 | < 1e-12 | 249 |
| trust-constr | 4.83 | 4.7e-09 | 306 |
| cobyqa | 2.07 | < 1e-12 | 107 |
| cobyla | 10.01 | 1.9e-04 | 600 |
| shgo | 3.20 | < 1e-12 | 198 |
| nelder-mead(penalty) | 2.45 | < 1e-12 | 157 |
| DE-coarse+slsqp | 2.55 | < 1e-12 | 158 |
| diff-evolution | 8.39 | 2.9e-09 | 528 |

### PFR-recycle  (referência: melhor encontrado = 0.000301601957537)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 37.30 | 1.9e-10 | 225 |
| current(solve) | 14.08 | 1.9e-10 | 225 |
| slsqp-1start | 1.95 | 2.0e-10 | 32 |
| slsqp-ms3 | 7.30 | < 1e-12 | 114 |
| trust-constr | 7.14 | 4.0e-05 | 70 |
| cobyqa | 3.67 | 1.9e-10 | 55 |
| cobyla | 10.36 | 1.9e-10 | 143 |
| shgo | 3.79 | 1.9e-10 | 58 |
| nelder-mead(penalty) | 8.02 | 1.9e-10 | 123 |
| DE-coarse+slsqp | 9.38 | 1.9e-10 | 120 |
| diff-evolution | 55.01 | 2.0e-10 | 713 |

### PBR-gas-dP  (referência: melhor encontrado = 0.761583430472)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 1.29 | < 1e-12 | 24 |
| current(solve) | 0.15 | < 1e-12 | 24 |
| slsqp-1start | 0.04 | 2.7e-11 | 6 |
| slsqp-ms3 | 0.11 | 2.7e-11 | 15 |
| trust-constr | 0.36 | 3.1e-06 | 48 |
| cobyqa | 0.36 | 4.4e-11 | 34 |
| cobyla | 0.11 | 4.4e-11 | 9 |
| shgo | 0.19 | 4.4e-11 | 37 |
| nelder-mead(penalty) | 0.13 | 4.4e-11 | 23 |
| DE-coarse+slsqp | 0.60 | < 1e-12 | 114 |
| diff-evolution | 6.61 | 7.9e-10 | 1006 |

### CSTR+PFR-parallel  (referência: melhor encontrado = 0.000524743497719)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 4.10 | < 1e-12 | 101 |
| current(solve) | 2.38 | < 1e-12 | 101 |
| slsqp-1start | 0.14 | < 1e-12 | 6 |
| slsqp-ms3 | 2.52 | < 1e-12 | 104 |
| trust-constr | 2.04 | 1.3e-09 | 81 |
| cobyqa | 1.12 | < 1e-12 | 40 |
| cobyla | 0.28 | < 1e-12 | 9 |
| shgo | 0.63 | 2.9e-10 | 37 |
| nelder-mead(penalty) | 0.48 | < 1e-12 | 23 |
| DE-coarse+slsqp | 3.00 | < 1e-12 | 153 |
| diff-evolution | 13.32 | 1.5e-09 | 591 |

### 3CSTR-series-cost  (referência: exato = 0.000261539892951)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 17.52 | < 1e-12 | 336 |
| current(solve) | 16.79 | < 1e-12 | 336 |
| slsqp-1start | 1.14 | < 1e-12 | 22 |
| slsqp-ms3 | 9.50 | < 1e-12 | 189 |
| trust-constr | 2.39 | < 1e-12 | 48 |
| cobyqa | 3.53 | < 1e-12 | 68 |
| cobyla | 5.90 | < 1e-12 | 115 |
| shgo | 3.87 | < 1e-12 | 79 |
| nelder-mead(penalty) | 10.39 | < 1e-12 | 215 |
| DE-coarse+slsqp | 9.64 | < 1e-12 | 198 |
| diff-evolution | 40.07 | 2.8e-10 | 825 |

### adiabatic-CSTR-glycol  (referência: melhor encontrado = 0.922603473156)

| método | tempo mediano [s] | erro relativo máx. | simulações |
|---|---:|---:|---:|
| atual (hoje) | 49.90 | < 1e-12 | 102 |
| current(solve) | 49.14 | < 1e-12 | 102 |
| slsqp-1start | 10.30 | < 1e-12 | 21 |
| slsqp-ms3 | 27.14 | < 1e-12 | 56 |
| trust-constr | 51.56 | 4.0e-10 | 109 |
| cobyqa | 21.88 | < 1e-12 | 45 |
| cobyla | 33.24 | < 1e-12 | 69 |
| shgo | 22.20 | < 1e-12 | 46 |
| nelder-mead(penalty) | 55.77 | < 1e-12 | 118 |
| DE-coarse+slsqp | 36.53 | < 1e-12 | 76 |
| diff-evolution | estourou 180 s | — | 0 |

### Resumo (9 cenários)

| método | cenários com erro > 1e-6 ou falha | pior erro nos acertos | tempo total [s] |
|---|---:|---:|---:|
| atual (hoje) | 0/9 | 2.0e-10 | 131.3 |
| current(solve) | 0/9 | 2.0e-10 | 96.0 |
| slsqp-1start | 0/9 | 2.4e-09 | 15.6 |
| slsqp-ms3 | 0/9 | 2.4e-09 | 54.8 |
| trust-constr | 2/9 | 4.7e-09 | 75.8 |
| cobyqa | 0/9 | 5.6e-08 | 36.1 |
| cobyla | 1/9 | 7.2e-08 | 67.0 |
| shgo | 0/9 | 4.1e-09 | 42.3 |
| nelder-mead(penalty) | 1/9 | 1.9e-10 | 85.6 |
| DE-coarse+slsqp | 0/9 | 1.9e-10 | 67.2 |
| diff-evolution | 1/9 | 5.7e-09 | 327.6 |
