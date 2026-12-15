# Dataset dictionary

The proposed teaching dataset is an anonymized credit-card transaction dataset commonly distributed with these fields; confirm the exact source/version and its terms before use.

| Field | Meaning |
|---|---|
| `Time` | Relative elapsed time value in the source dataset |
| `V1`–`V28` | Transformed/anonymized numerical features; original feature meanings are not available |
| `Amount` | Transaction amount |
| `Class` | Target label; commonly 1 = fraud and 0 = non-fraud in the commonly used version |

Do not assume these semantics for a different dataset variant without checking its documentation. Record source URL, version, license/terms, row/column counts, class distribution, and checksum in the project data notes. Raw data must not be committed.
