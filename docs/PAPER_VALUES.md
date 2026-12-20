# Paper values from this Python run

The ranks in Table I are numerical. The final column varies with the linear algebra library.

## Table I · Exponential anchor

| Readout | Rank | Last nonzero | Next |
| --- | --- | --- | --- |
| odd | 324 | 0.011706793 | 7.24e-17 |
| mean | 432 | 0.0026183806 | 2.69e-17 |
| joint | 432 | 0.017127228 | 4.87e-17 |

## Table II · Zero completion, Cayley anchor

| Readout | Size | mod 1009 | mod 1093 |
| --- | --- | --- | --- |
| odd | 324 | 686 | 1081 |
| mean | 432 | 901 | 158 |
| joint | 432 | 458 | 596 |

## Supplement §3 · Coupled witness

| Prime | Odd h | Mean h | Odd 2h | Mean 2h | Odd stack | Mean stack | det |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1009 | 423 | 432 | 423 | 432 | 432 | 441 | 340 |
| 1093 | 423 | 432 | 423 | 432 | 432 | 441 | 524 |

## Supplement §4 · Conditional readout

| Prime | t/h | Rank O | Rank C | det O | det C |
| --- | --- | --- | --- | --- | --- |
| 1009 | 1 | 648 | 108 | 365 | 90 |
| 1009 | 2 | 648 | 108 | 940 | 347 |
| 1093 | 1 | 648 | 108 | 581 | 815 |
| 1093 | 2 | 648 | 108 | 374 | 869 |

## Table III · One-sided threshold tests

| Case | p0 | p1 | n | k | Size | Power |
| --- | --- | --- | --- | --- | --- | --- |
| pi/2 | 7/27 | 11/27 | 385 | 145 | 2.826191e-07 | 0.90033 |
| pi | 5/27 | 13/27 | 91 | 38 | 2.475309e-07 | 0.90771 |
| pi/2,bound | 727/2700 | 1073/2700 | 523 | 194 | 2.440517e-07 | 0.90040 |
| pi,bound | 527/2700 | 1273/2700 | 104 | 43 | 2.734279e-07 | 0.90068 |

## Table IV · Conditional visibility

| Scenario | η | N at π/2 | n at π | Total at π |
| --- | --- | --- | --- | --- |
| Ideal | 1.0 | 285 | 143 | 286 |
| Optimistic | 0.910149 | 344 | 172 | 344 |
| Moderate | 0.764689 | 487 | 244 | 488 |
| Stress | 0.513371 | 1081 | 541 | 1082 |

Stacked Fréchet singular values range from 0.25152364 to 3.9380069.

## Supplement §5 · Sign-resolved synthetic inverse

| Scale | Shots per sign | σ min K | Hamiltonian error | Held-out RMSE |
| --- | --- | --- | --- | --- |
| 1 | noiseless | 0.57289411 | 1.5317909e-14 | 6.3775092e-16 |
| 1 | 1000000 | 0.57351763 | 0.01491441 | 0.00056793318 |
| 0.1 | noiseless | 0.059611824 | 8.4778647e-14 | 1.747591e-15 |
| 0.1 | 1000000 | 0.061243092 | 0.12770415 | 0.0022665954 |
| 0.01 | noiseless | 0.0059633981 | 8.1214226e-13 | 1.6511542e-14 |
| 0.01 | 1000000 | 0.0074666951 | 1.1656011 | 0.020631735 |
| 0 | noiseless | 2.5056712e-15 | rejected | rejected |

## Supplement §6 · Uniform shots within each selected set

| Design | Rows | Second time | Rank | Min eigenvalue | Mean inverse |
| --- | --- | --- | --- | --- | --- |
| all_2592 | 2592 | 1296 | 441 | 0.00011375232 | 1020.098 |
| modular_1009 | 441 | 9 | 441 | 3.249029e-12 | 7.1707689e+08 |
| modular_1093 | 441 | 9 | 441 | 3.249029e-12 | 7.1707689e+08 |
| qr_432_plus_9 | 441 | 9 | 441 | 2.8425037e-07 | 40570.309 |
| qr_unrestricted_441 | 441 | 301 | 441 | 8.5180716e-07 | 16456.779 |

## Supplement §8 · Channel simulation

| Parameters | π/2 gap factor | π gap factor | Shift for W− at π |
| --- | --- | --- | --- |
| g1=g2=phi=0.03 | 1.0320843 | 0.8778796 | 0.0180919 |
| g1=0.03,g2=0.06,phi=0.03 (r03 model) | 1.0995809 | 0.8650120 | 0.0199982 |
