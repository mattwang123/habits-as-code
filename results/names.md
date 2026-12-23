# What the LLM adds (Table 3): unseen acc @200

| method | object names only | true attributes |
|---|---|---|
| rivest | 54.3 [52.1, 56.0] | - |
| hac_nollm | 56.0 [53.7, 58.1] | 92.5 [91.0, 94.0] |
| hac_nodefine | 57.0 [55.0, 58.9] | - |
| hac | 76.7 [74.4, 78.7] | 93.9 [92.5, 95.1] |

hac_nollm = search only; hac_nodefine = LLM proposals without new concepts; hac = full method.

_216 test runs._
