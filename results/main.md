# Main comparison (Table 2): 200 turns, 10% accidents


## T1

| method | runs | unseen acc @200 | corrections to 80% |
|---|---|---|---|
| zeroshot | 36 | 28.8 [26.4, 31.3] | 38.6 |
| raw | 36 | 73.0 [71.0, 75.2] | 7.4 |
| summary | 36 | 63.9 [61.5, 66.3] | 8.9 |
| llmprog | 36 | 56.6 [52.9, 60.1] | 20.1 |
| rivest | 36 | 58.3 [56.2, 60.2] | 14.1 |
| hac | 36 | 75.8 [73.4, 78.0] | 5.7 |

Paired HaC - baseline, unseen acc @200:

| baseline | diff | wins/losses | sign-test p |
|---|---|---|---|
| zeroshot | 47.0 [43.4, 50.2] | 36/0 | 2.9e-11 |
| raw | 2.7 [0.8, 4.7] | 25/10 | 0.017 |
| summary | 11.9 [9.0, 14.8] | 34/2 | 1.9e-08 |
| llmprog | 19.1 [15.3, 22.9] | 35/0 | 5.8e-11 |
| rivest | 17.4 [15.6, 19.3] | 36/0 | 2.9e-11 |

## T2

| method | runs | unseen acc @200 | corrections to 80% |
|---|---|---|---|
| zeroshot | 72 | 12.0 [10.6, 13.5] | 50.2 |
| raw | 72 | 74.7 [71.7, 77.8] | 7.4 |
| summary | 72 | 53.1 [48.0, 57.8] | 11.2 |
| llmprog | 72 | 54.4 [49.1, 59.4] | 19.6 |
| rivest | 72 | 78.8 [76.2, 81.4] | 4.1 |
| hac | 72 | 82.9 [80.5, 85.5] | 3.8 |

Paired HaC - baseline, unseen acc @200:

| baseline | diff | wins/losses | sign-test p |
|---|---|---|---|
| zeroshot | 71.0 [68.0, 73.8] | 72/0 | 4.2e-22 |
| raw | 8.3 [6.2, 10.6] | 57/15 | 6.5e-07 |
| summary | 29.9 [25.5, 34.6] | 67/5 | 6.4e-15 |
| llmprog | 28.6 [24.8, 32.5] | 69/3 | 2.6e-17 |
| rivest | 4.1 [2.8, 5.6] | 51/16 | 2.2e-05 |

_648 test runs._
