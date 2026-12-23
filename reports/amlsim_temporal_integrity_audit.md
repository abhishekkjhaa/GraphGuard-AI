# AMLSim temporal and transaction-integrity audit

**Audit date:** 2026-12-23
**Scope:** prepared project-owned copy of `20K_fanin200cycle200.tgz`; no training performed.

## Executive findings

- The prepared transaction table contains **120,558 transaction rows** across simulation steps **1–149**. These are relative integer steps; no calendar unit is established.
- There are **1,684 excess exact-duplicate rows** across **551 repeated full signatures**; the maximum exact-signature multiplicity is **5**. Exact duplicates remain intact.
- **905 ordered account pairs** repeat, contributing **3,217 rows after each pair's first row**. Of those pairs, **340** contain only one transaction signature repeated, while **565** contain multiple value/time signatures. Pair-level variation can coexist with exact repeats.
- The observed network grows over all 149 steps. Active accounts reach **19,980**; the remaining **20** account rows never appear on an edge. The largest weakly connected component among active accounts first reaches all active accounts at step **75** but temporarily splits again as new accounts arrive; it is one component continuously from step 100 onward.
- A topology-only fan-in-like structure (at least three distinct incoming counterparties) is first observable at step **8**; a directed 3-cycle is first observable at step **29**. These are structural motifs only. The available evidence does **not** establish the first appearance of a generated laundering pattern or a point-in-time fraud event.
- `isFraud` remains a retrospective, provisional account label. No authoritative archive-specific generator configuration or onset mapping was found. Consequently, **a temporally valid account-classification target is not presently established**.

## Data and integrity scope

The audit reads `data/processed/amlsim/20K_fanin200cycle200/nodes.csv` and `transactions.csv` and the existing graph/schema/quality artifacts. It does not write to these inputs, alter the source archive, change the existing preprocessing script, or train a model. The original archive SHA-256 observed during this audit is `f187bc5784223cdee137ac603164f7183fd58f114090f39e2a12543b6bf48319`.

The graph is directed (`sourceNodeId → targetNodeId`) and represented as a `MultiDiGraph`, so each input row remains a separate edge, including parallel rows and self-loops. `transaction_row` is a row locator, not a native transaction identifier. No transaction-level label exists in the transaction schema.

## Exact duplicates and repeated ordered pairs

An exact duplicate is defined from all observed transaction fields: identical `(sourceNodeId, targetNodeId, value, time)`. This is a row-signature definition, not proof that two rows are the same real-world event; the source provides no native transaction ID.

| Check | Observed result |
| --- | ---: |
| Exact signature groups with multiplicity >1 | 551 |
| Excess exact duplicate rows (copies beyond first) | 1,684 |
| Maximum multiplicity of an exact signature | 5 |
| Ordered pairs with >1 transaction row | 905 |
| Rows beyond first within repeated ordered pairs | 3,217 |
| Repeated pairs whose rows are all one exact signature | 340 |
| Repeated pairs with >1 distinct `(value,time)` signature | 565 |
| Pairs with value variation | 565 |
| Pairs with time variation | 464 |
| Pairs with any exact repeat | 545 |
| Maximum transaction rows for one ordered pair | 11 |

For the 565 pairs with differing signatures, 565 vary in value and 464 vary in time. These categories overlap. Exact repetition does not imply repeated pair records are otherwise identical: a pair can contain exact copies and also distinct transactions. There are 1,684 exact-copy rows and 1,533 additional distinct-signature rows beyond the first signature occurrence in repeated dyads, totaling the repeated-pair excess.

Exact-copy row distribution by 25-step ranges (counting copies beyond first):

| Simulation steps | Exact duplicate excess rows |
| --- | ---: |
| 1–25 | 15 |
| 26–50 | 133 |
| 51–75 | 380 |
| 76–100 | 495 |
| 101–125 | 499 |
| 126–150 | 162 |


Exact-copy excesses across affected ordered pairs (number of copies beyond the first row for each signature):

| Exact-copy excess rows on a pair | Affected ordered pairs |
| ---: | ---: |
| 1 | 100 |
| 2 | 68 |
| 3 | 66 |
| 4 | 309 |
| 6 | 1 |
| 8 | 1 |

Thus exact duplicate rows affect **545 ordered pairs. The value distribution of the 1,684 excess rows is:

| Transaction value range | Exact duplicate excess rows |
| --- | ---: |
| [0,5) | 264 |
| [5,10) | 0 |
| [10,15) | 828 |
| [15,20) | 592 |
| [20,+∞) | 0 |


Repeated exact-copy values range from **2.51 to 19.93**, with mean **12.949** and median **13.56**. All observed exact-copy rows have values below 20. This is descriptive only and does not establish why they repeat.

## Transaction time and graph growth

All integer steps 1–149 have at least one transaction. Per-step transaction counts range from **8** to **1,424** (mean 809.1, median 917.0). The lowest is step 1 and the highest is step 51. Counts taper late in the run, but every step remains populated. No duration, calendar date, or “days” interpretation is inferred.

The first-seen account count is cumulative: 1,357 by step 10; 5,432 by 20; 10,614 by 30; 14,398 by 40; 17,417 by 50; 18,974 by 60; 19,582 by 70; 19,733 by 75; 19,928 by 90; 19,965 by 100; and 19,980 by 123. There are zero newly observed accounts at step 101, but first appearances resume at step 102; step 123 is the last first appearance. Twenty listed accounts have no transaction endpoint at any step, and all twenty have `isFraud=0`.

Final incident transaction appearances (one endpoint appearance per edge endpoint; a self-loop contributes two) are: 54 accounts with 1; 200 with 2; 2,207 with 3–5; 8,640 with 6–10; 6,918 with 11–20; and 1,961 with >20, plus 20 isolates. Active-account incident-degree median is 10, p90 20, p95 26, p99 43, maximum 375. Directed event-row maximum out-degree is 209 and maximum in-degree is 173. Parallel and duplicate rows count as separate observed transaction rows in these measures.

### Per-step graph statistics

Weakly connected components are computed on the cumulative directed transaction graph after ignoring direction for component membership, and include only accounts that have appeared on an edge by that step. Degree is cumulative event-row incident degree, with a self-loop counted twice. “Repeated pair rows” are rows after the first occurrence of an ordered pair (regardless of amount/time). “Exact duplicate rows” are rows after the first occurrence of the full four-field signature.

| Step | Tx this step | Tx cumulative | New active accts | Active accts | New ordered pairs | Unique pairs cum. | Repeated pair rows this step | Repeated rows cum. | Exact duplicate rows this step | Exact dup rows cum. | Self-loops | Weak comps | Largest comp | Degree p50 | Degree p95 | Degree max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 8 | 16 | 16 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 8 | 2 | 1 | 1 | 1 |
| 2 | 19 | 27 | 38 | 54 | 19 | 27 | 0 | 0 | 0 | 0 | 0 | 27 | 2 | 1 | 1 | 1 |
| 3 | 29 | 56 | 58 | 112 | 29 | 56 | 0 | 0 | 0 | 0 | 0 | 56 | 2 | 1 | 1 | 1 |
| 4 | 38 | 94 | 76 | 188 | 38 | 94 | 0 | 0 | 0 | 0 | 0 | 94 | 2 | 1 | 1 | 1 |
| 5 | 56 | 150 | 110 | 298 | 56 | 150 | 0 | 0 | 0 | 0 | 0 | 148 | 3 | 1 | 1 | 2 |
| 6 | 83 | 233 | 162 | 460 | 83 | 233 | 0 | 0 | 0 | 0 | 0 | 227 | 3 | 1 | 1 | 2 |
| 7 | 92 | 325 | 177 | 637 | 92 | 325 | 0 | 0 | 0 | 0 | 0 | 312 | 3 | 1 | 1 | 2 |
| 8 | 120 | 445 | 224 | 861 | 120 | 445 | 0 | 0 | 0 | 0 | 0 | 416 | 4 | 1 | 1 | 3 |
| 9 | 145 | 590 | 262 | 1123 | 145 | 590 | 0 | 0 | 0 | 0 | 0 | 533 | 4 | 1 | 1 | 3 |
| 10 | 135 | 725 | 234 | 1357 | 135 | 725 | 0 | 0 | 0 | 0 | 0 | 632 | 7 | 1 | 2 | 5 |
| 11 | 148 | 873 | 255 | 1612 | 148 | 873 | 0 | 0 | 0 | 0 | 0 | 739 | 10 | 1 | 2 | 6 |
| 12 | 205 | 1078 | 341 | 1953 | 205 | 1078 | 0 | 0 | 0 | 0 | 0 | 875 | 10 | 1 | 2 | 6 |
| 13 | 213 | 1291 | 349 | 2302 | 213 | 1291 | 0 | 0 | 0 | 0 | 0 | 1011 | 11 | 1 | 2 | 7 |
| 14 | 201 | 1492 | 318 | 2620 | 201 | 1492 | 0 | 0 | 0 | 0 | 0 | 1128 | 11 | 1 | 2 | 7 |
| 15 | 254 | 1746 | 391 | 3011 | 254 | 1746 | 0 | 0 | 0 | 0 | 0 | 1265 | 13 | 1 | 2 | 7 |
| 16 | 316 | 2062 | 461 | 3472 | 316 | 2062 | 0 | 0 | 0 | 0 | 0 | 1410 | 15 | 1 | 2 | 8 |
| 17 | 337 | 2399 | 473 | 3945 | 337 | 2399 | 0 | 0 | 0 | 0 | 0 | 1546 | 17 | 1 | 2 | 9 |
| 18 | 325 | 2724 | 435 | 4380 | 325 | 2724 | 0 | 0 | 0 | 0 | 0 | 1656 | 20 | 1 | 2 | 9 |
| 19 | 389 | 3113 | 493 | 4873 | 389 | 3113 | 0 | 0 | 0 | 0 | 0 | 1760 | 21 | 1 | 2 | 10 |
| 20 | 447 | 3560 | 559 | 5432 | 446 | 3559 | 1 | 1 | 0 | 0 | 0 | 1873 | 31 | 1 | 3 | 14 |
| 21 | 466 | 4026 | 510 | 5942 | 466 | 4025 | 0 | 1 | 0 | 0 | 0 | 1917 | 34 | 1 | 3 | 15 |
| 22 | 528 | 4554 | 554 | 6496 | 520 | 4545 | 8 | 9 | 1 | 1 | 0 | 1951 | 54 | 1 | 3 | 18 |
| 23 | 542 | 5096 | 530 | 7026 | 537 | 5082 | 5 | 14 | 0 | 1 | 1 | 1945 | 65 | 1 | 3 | 21 |
| 24 | 607 | 5703 | 568 | 7594 | 598 | 5680 | 9 | 23 | 6 | 7 | 0 | 1915 | 113 | 1 | 3 | 22 |
| 25 | 738 | 6441 | 609 | 8203 | 730 | 6410 | 8 | 31 | 8 | 15 | 0 | 1795 | 665 | 1 | 3 | 26 |
| 26 | 759 | 7200 | 562 | 8765 | 754 | 7164 | 5 | 36 | 1 | 16 | 1 | 1635 | 2642 | 1 | 4 | 29 |
| 27 | 760 | 7960 | 523 | 9288 | 757 | 7921 | 3 | 39 | 0 | 16 | 0 | 1462 | 4281 | 1 | 4 | 32 |
| 28 | 761 | 8721 | 483 | 9771 | 757 | 8678 | 4 | 43 | 3 | 19 | 0 | 1307 | 5710 | 1 | 4 | 35 |
| 29 | 730 | 9451 | 414 | 10185 | 729 | 9407 | 1 | 44 | 0 | 19 | 0 | 1172 | 6704 | 1 | 4 | 38 |
| 30 | 765 | 10216 | 429 | 10614 | 763 | 10170 | 2 | 46 | 0 | 19 | 0 | 1051 | 7597 | 1 | 4 | 41 |
| 31 | 807 | 11023 | 456 | 11070 | 807 | 10977 | 0 | 46 | 0 | 19 | 0 | 955 | 8395 | 2 | 4 | 43 |
| 32 | 824 | 11847 | 444 | 11514 | 815 | 11792 | 9 | 55 | 6 | 25 | 0 | 888 | 9078 | 2 | 5 | 48 |
| 33 | 790 | 12637 | 379 | 11893 | 779 | 12571 | 11 | 66 | 8 | 33 | 0 | 811 | 9729 | 2 | 5 | 51 |
| 34 | 796 | 13433 | 379 | 12272 | 792 | 13363 | 4 | 70 | 4 | 37 | 1 | 738 | 10342 | 2 | 5 | 54 |
| 35 | 817 | 14250 | 360 | 12632 | 814 | 14177 | 3 | 73 | 0 | 37 | 0 | 685 | 10874 | 2 | 5 | 56 |
| 36 | 790 | 15040 | 365 | 12997 | 784 | 14961 | 6 | 79 | 4 | 41 | 0 | 634 | 11385 | 2 | 5 | 59 |
| 37 | 888 | 15928 | 379 | 13376 | 877 | 15838 | 11 | 90 | 5 | 46 | 0 | 574 | 11907 | 2 | 6 | 60 |
| 38 | 843 | 16771 | 334 | 13710 | 830 | 16668 | 13 | 103 | 5 | 51 | 0 | 512 | 12399 | 2 | 6 | 62 |
| 39 | 917 | 17688 | 357 | 14067 | 897 | 17565 | 20 | 123 | 8 | 59 | 0 | 465 | 12923 | 2 | 6 | 63 |
| 40 | 930 | 18618 | 331 | 14398 | 917 | 18482 | 13 | 136 | 3 | 62 | 0 | 399 | 13432 | 2 | 6 | 65 |
| 41 | 990 | 19608 | 356 | 14754 | 980 | 19462 | 10 | 146 | 8 | 70 | 0 | 364 | 13878 | 2 | 6 | 69 |
| 42 | 940 | 20548 | 306 | 15060 | 929 | 20391 | 11 | 157 | 8 | 78 | 0 | 335 | 14267 | 2 | 6 | 74 |
| 43 | 962 | 21510 | 311 | 15371 | 956 | 21347 | 6 | 163 | 2 | 80 | 0 | 300 | 14673 | 2 | 7 | 81 |
| 44 | 1003 | 22513 | 320 | 15691 | 999 | 22346 | 4 | 167 | 0 | 80 | 0 | 263 | 15076 | 2 | 7 | 82 |
| 45 | 1044 | 23557 | 303 | 15994 | 1025 | 23371 | 19 | 186 | 11 | 91 | 0 | 239 | 15439 | 2 | 7 | 85 |
| 46 | 1086 | 24643 | 318 | 16312 | 1074 | 24445 | 12 | 198 | 11 | 102 | 0 | 207 | 15841 | 2 | 7 | 88 |
| 47 | 1115 | 25758 | 290 | 16602 | 1101 | 25546 | 14 | 212 | 4 | 106 | 0 | 176 | 16204 | 2 | 7 | 90 |
| 48 | 1194 | 26952 | 291 | 16893 | 1170 | 26716 | 24 | 236 | 12 | 118 | 0 | 139 | 16582 | 2 | 8 | 91 |
| 49 | 1264 | 28216 | 248 | 17141 | 1253 | 27969 | 11 | 247 | 10 | 128 | 0 | 120 | 16877 | 3 | 8 | 97 |
| 50 | 1398 | 29614 | 276 | 17417 | 1377 | 29346 | 21 | 268 | 20 | 148 | 1 | 92 | 17216 | 3 | 8 | 99 |
| 51 | 1424 | 31038 | 254 | 17671 | 1390 | 30736 | 34 | 302 | 24 | 172 | 0 | 76 | 17505 | 3 | 8 | 101 |
| 52 | 1297 | 32335 | 177 | 17848 | 1293 | 32029 | 4 | 306 | 0 | 172 | 0 | 61 | 17719 | 3 | 9 | 105 |
| 53 | 1367 | 33702 | 207 | 18055 | 1347 | 33376 | 20 | 326 | 20 | 192 | 0 | 49 | 17950 | 3 | 9 | 109 |
| 54 | 1280 | 34982 | 166 | 18221 | 1250 | 34626 | 30 | 356 | 24 | 216 | 0 | 46 | 18126 | 3 | 9 | 112 |
| 55 | 1291 | 36273 | 149 | 18370 | 1275 | 35901 | 16 | 372 | 8 | 224 | 0 | 39 | 18289 | 3 | 9 | 114 |
| 56 | 1322 | 37595 | 153 | 18523 | 1300 | 37201 | 22 | 394 | 12 | 236 | 0 | 33 | 18455 | 3 | 10 | 121 |
| 57 | 1282 | 38877 | 124 | 18647 | 1258 | 38459 | 24 | 418 | 12 | 248 | 2 | 27 | 18592 | 3 | 10 | 123 |
| 58 | 1316 | 40193 | 121 | 18768 | 1295 | 39754 | 21 | 439 | 16 | 264 | 0 | 21 | 18726 | 3 | 10 | 124 |
| 59 | 1286 | 41479 | 114 | 18882 | 1244 | 40998 | 42 | 481 | 24 | 288 | 2 | 18 | 18847 | 3 | 10 | 126 |
| 60 | 1322 | 42801 | 92 | 18974 | 1284 | 42282 | 38 | 519 | 8 | 296 | 1 | 15 | 18945 | 3 | 11 | 128 |
| 61 | 1314 | 44115 | 77 | 19051 | 1274 | 43556 | 40 | 559 | 24 | 320 | 0 | 12 | 19028 | 4 | 11 | 133 |
| 62 | 1297 | 45412 | 85 | 19136 | 1262 | 44818 | 35 | 594 | 28 | 348 | 0 | 11 | 19115 | 4 | 11 | 136 |
| 63 | 1228 | 46640 | 80 | 19216 | 1172 | 45990 | 56 | 650 | 36 | 384 | 0 | 13 | 19191 | 4 | 12 | 138 |
| 64 | 1282 | 47922 | 57 | 19273 | 1252 | 47242 | 30 | 680 | 16 | 400 | 0 | 12 | 19250 | 4 | 12 | 139 |
| 65 | 1261 | 49183 | 70 | 19343 | 1231 | 48473 | 30 | 710 | 18 | 418 | 0 | 11 | 19322 | 4 | 12 | 141 |
| 66 | 1223 | 50406 | 69 | 19412 | 1196 | 49669 | 27 | 737 | 4 | 422 | 0 | 8 | 19398 | 4 | 12 | 144 |
| 67 | 1194 | 51600 | 57 | 19469 | 1179 | 50848 | 15 | 752 | 4 | 426 | 0 | 6 | 19459 | 4 | 12 | 145 |
| 68 | 1268 | 52868 | 47 | 19516 | 1250 | 52098 | 18 | 770 | 8 | 434 | 0 | 4 | 19510 | 4 | 13 | 146 |
| 69 | 1215 | 54083 | 34 | 19550 | 1190 | 53288 | 25 | 795 | 8 | 442 | 0 | 3 | 19546 | 4 | 13 | 148 |
| 70 | 1274 | 55357 | 32 | 19582 | 1231 | 54519 | 43 | 838 | 24 | 466 | 0 | 3 | 19578 | 4 | 13 | 150 |
| 71 | 1222 | 56579 | 31 | 19613 | 1207 | 55726 | 15 | 853 | 12 | 478 | 1 | 3 | 19609 | 5 | 13 | 151 |
| 72 | 1217 | 57796 | 28 | 19641 | 1201 | 56927 | 16 | 869 | 5 | 483 | 0 | 2 | 19639 | 5 | 14 | 152 |
| 73 | 1195 | 58991 | 32 | 19673 | 1181 | 58108 | 14 | 883 | 12 | 495 | 0 | 2 | 19671 | 5 | 14 | 153 |
| 74 | 1222 | 60213 | 41 | 19714 | 1190 | 59298 | 32 | 915 | 17 | 512 | 1 | 2 | 19712 | 5 | 14 | 154 |
| 75 | 1269 | 61482 | 19 | 19733 | 1234 | 60532 | 35 | 950 | 16 | 528 | 0 | 1 | 19733 | 5 | 14 | 157 |
| 76 | 1200 | 62682 | 24 | 19757 | 1158 | 61690 | 42 | 992 | 17 | 545 | 0 | 1 | 19757 | 5 | 15 | 158 |
| 77 | 1181 | 63863 | 18 | 19775 | 1154 | 62844 | 27 | 1019 | 9 | 554 | 0 | 1 | 19775 | 5 | 15 | 159 |
| 78 | 1213 | 65076 | 23 | 19798 | 1175 | 64019 | 38 | 1057 | 30 | 584 | 0 | 1 | 19798 | 5 | 15 | 161 |
| 79 | 1172 | 66248 | 22 | 19820 | 1157 | 65176 | 15 | 1072 | 12 | 596 | 0 | 2 | 19818 | 5 | 15 | 162 |
| 80 | 1202 | 67450 | 11 | 19831 | 1160 | 66336 | 42 | 1114 | 20 | 616 | 0 | 2 | 19829 | 5 | 16 | 164 |
| 81 | 1220 | 68670 | 18 | 19849 | 1184 | 67520 | 36 | 1150 | 20 | 636 | 0 | 2 | 19847 | 6 | 16 | 166 |
| 82 | 1191 | 69861 | 13 | 19862 | 1147 | 68667 | 44 | 1194 | 17 | 653 | 0 | 2 | 19860 | 6 | 16 | 170 |
| 83 | 1183 | 71044 | 12 | 19874 | 1150 | 69817 | 33 | 1227 | 28 | 681 | 0 | 2 | 19872 | 6 | 16 | 173 |
| 84 | 1187 | 72231 | 8 | 19882 | 1140 | 70957 | 47 | 1274 | 24 | 705 | 0 | 2 | 19880 | 6 | 16 | 176 |
| 85 | 1124 | 73355 | 12 | 19894 | 1092 | 72049 | 32 | 1306 | 10 | 715 | 0 | 2 | 19892 | 6 | 17 | 180 |
| 86 | 1168 | 74523 | 5 | 19899 | 1137 | 73186 | 31 | 1337 | 20 | 735 | 0 | 2 | 19897 | 6 | 17 | 183 |
| 87 | 1110 | 75633 | 8 | 19907 | 1082 | 74268 | 28 | 1365 | 24 | 759 | 0 | 2 | 19905 | 6 | 17 | 185 |
| 88 | 1092 | 76725 | 7 | 19914 | 1051 | 75319 | 41 | 1406 | 24 | 783 | 0 | 2 | 19912 | 6 | 17 | 189 |
| 89 | 1128 | 77853 | 10 | 19924 | 1107 | 76426 | 21 | 1427 | 16 | 799 | 0 | 2 | 19922 | 6 | 18 | 192 |
| 90 | 1087 | 78940 | 4 | 19928 | 1077 | 77503 | 10 | 1437 | 4 | 803 | 0 | 2 | 19926 | 6 | 18 | 195 |
| 91 | 1178 | 80118 | 6 | 19934 | 1141 | 78644 | 37 | 1474 | 28 | 831 | 1 | 2 | 19932 | 7 | 18 | 200 |
| 92 | 1090 | 81208 | 5 | 19939 | 1061 | 79705 | 29 | 1503 | 16 | 847 | 0 | 2 | 19937 | 7 | 18 | 207 |
| 93 | 1159 | 82367 | 3 | 19942 | 1123 | 80828 | 36 | 1539 | 13 | 860 | 0 | 2 | 19940 | 7 | 18 | 214 |
| 94 | 1148 | 83515 | 4 | 19946 | 1115 | 81943 | 33 | 1572 | 18 | 878 | 0 | 2 | 19944 | 7 | 18 | 217 |
| 95 | 1145 | 84660 | 5 | 19951 | 1113 | 83056 | 32 | 1604 | 20 | 898 | 0 | 2 | 19949 | 7 | 19 | 220 |
| 96 | 1170 | 85830 | 2 | 19953 | 1115 | 84171 | 55 | 1659 | 29 | 927 | 0 | 2 | 19951 | 7 | 19 | 225 |
| 97 | 1142 | 86972 | 3 | 19956 | 1105 | 85276 | 37 | 1696 | 8 | 935 | 0 | 2 | 19954 | 7 | 19 | 231 |
| 98 | 1110 | 88082 | 2 | 19958 | 1069 | 86345 | 41 | 1737 | 20 | 955 | 1 | 2 | 19956 | 7 | 19 | 236 |
| 99 | 1123 | 89205 | 2 | 19960 | 1085 | 87430 | 38 | 1775 | 24 | 979 | 0 | 2 | 19958 | 7 | 19 | 239 |
| 100 | 1144 | 90349 | 5 | 19965 | 1077 | 88507 | 67 | 1842 | 44 | 1023 | 0 | 1 | 19965 | 7 | 20 | 243 |
| 101 | 1088 | 91437 | 0 | 19965 | 1058 | 89565 | 30 | 1872 | 9 | 1032 | 0 | 1 | 19965 | 7 | 20 | 249 |
| 102 | 1154 | 92591 | 1 | 19966 | 1117 | 90682 | 37 | 1909 | 22 | 1054 | 0 | 1 | 19966 | 8 | 20 | 254 |
| 103 | 1100 | 93691 | 0 | 19966 | 1044 | 91726 | 56 | 1965 | 31 | 1085 | 0 | 1 | 19966 | 8 | 20 | 259 |
| 104 | 1088 | 94779 | 0 | 19966 | 1056 | 92782 | 32 | 1997 | 19 | 1104 | 0 | 1 | 19966 | 8 | 20 | 264 |
| 105 | 1052 | 95831 | 0 | 19966 | 1014 | 93796 | 38 | 2035 | 12 | 1116 | 1 | 1 | 19966 | 8 | 21 | 269 |
| 106 | 1072 | 96903 | 1 | 19967 | 1003 | 94799 | 69 | 2104 | 37 | 1153 | 0 | 1 | 19967 | 8 | 21 | 273 |
| 107 | 1040 | 97943 | 2 | 19969 | 996 | 95795 | 44 | 2148 | 24 | 1177 | 0 | 1 | 19969 | 8 | 21 | 279 |
| 108 | 1012 | 98955 | 2 | 19971 | 988 | 96783 | 24 | 2172 | 12 | 1189 | 0 | 1 | 19971 | 8 | 21 | 283 |
| 109 | 1006 | 99961 | 1 | 19972 | 975 | 97758 | 31 | 2203 | 19 | 1208 | 0 | 1 | 19972 | 8 | 21 | 289 |
| 110 | 1005 | 100966 | 0 | 19972 | 987 | 98745 | 18 | 2221 | 13 | 1221 | 0 | 1 | 19972 | 8 | 22 | 291 |
| 111 | 982 | 101948 | 0 | 19972 | 950 | 99695 | 32 | 2253 | 15 | 1236 | 0 | 1 | 19972 | 8 | 22 | 295 |
| 112 | 939 | 102887 | 0 | 19972 | 902 | 100597 | 37 | 2290 | 14 | 1250 | 0 | 1 | 19972 | 8 | 22 | 301 |
| 113 | 927 | 103814 | 1 | 19973 | 864 | 101461 | 63 | 2353 | 39 | 1289 | 0 | 1 | 19973 | 9 | 22 | 304 |
| 114 | 883 | 104697 | 1 | 19974 | 820 | 102281 | 63 | 2416 | 33 | 1322 | 0 | 1 | 19974 | 9 | 23 | 307 |
| 115 | 873 | 105570 | 0 | 19974 | 840 | 103121 | 33 | 2449 | 21 | 1343 | 0 | 1 | 19974 | 9 | 23 | 309 |
| 116 | 857 | 106427 | 0 | 19974 | 832 | 103953 | 25 | 2474 | 13 | 1356 | 0 | 1 | 19974 | 9 | 23 | 313 |
| 117 | 774 | 107201 | 2 | 19976 | 724 | 104677 | 50 | 2524 | 26 | 1382 | 0 | 1 | 19976 | 9 | 23 | 319 |
| 118 | 759 | 107960 | 0 | 19976 | 701 | 105378 | 58 | 2582 | 36 | 1418 | 0 | 1 | 19976 | 9 | 23 | 321 |
| 119 | 745 | 108705 | 1 | 19977 | 697 | 106075 | 48 | 2630 | 23 | 1441 | 0 | 1 | 19977 | 9 | 23 | 326 |
| 120 | 663 | 109368 | 2 | 19979 | 643 | 106718 | 20 | 2650 | 9 | 1450 | 0 | 1 | 19979 | 9 | 23 | 333 |
| 121 | 729 | 110097 | 0 | 19979 | 677 | 107395 | 52 | 2702 | 28 | 1478 | 0 | 1 | 19979 | 9 | 24 | 339 |
| 122 | 672 | 110769 | 0 | 19979 | 640 | 108035 | 32 | 2734 | 14 | 1492 | 1 | 1 | 19979 | 9 | 24 | 341 |
| 123 | 637 | 111406 | 1 | 19980 | 605 | 108640 | 32 | 2766 | 14 | 1506 | 0 | 1 | 19980 | 9 | 24 | 343 |
| 124 | 564 | 111970 | 0 | 19980 | 550 | 109190 | 14 | 2780 | 11 | 1517 | 0 | 1 | 19980 | 9 | 24 | 347 |
| 125 | 553 | 112523 | 0 | 19980 | 533 | 109723 | 20 | 2800 | 5 | 1522 | 0 | 1 | 19980 | 9 | 24 | 350 |
| 126 | 557 | 113080 | 0 | 19980 | 534 | 110257 | 23 | 2823 | 10 | 1532 | 0 | 1 | 19980 | 9 | 24 | 353 |
| 127 | 555 | 113635 | 0 | 19980 | 524 | 110781 | 31 | 2854 | 19 | 1551 | 0 | 1 | 19980 | 9 | 24 | 355 |
| 128 | 513 | 114148 | 0 | 19980 | 488 | 111269 | 25 | 2879 | 19 | 1570 | 0 | 1 | 19980 | 9 | 24 | 355 |
| 129 | 508 | 114656 | 0 | 19980 | 482 | 111751 | 26 | 2905 | 11 | 1581 | 0 | 1 | 19980 | 9 | 24 | 356 |
| 130 | 494 | 115150 | 0 | 19980 | 469 | 112220 | 25 | 2930 | 6 | 1587 | 0 | 1 | 19980 | 9 | 25 | 358 |
| 131 | 493 | 115643 | 0 | 19980 | 472 | 112692 | 21 | 2951 | 8 | 1595 | 0 | 1 | 19980 | 9 | 25 | 359 |
| 132 | 475 | 116118 | 0 | 19980 | 455 | 113147 | 20 | 2971 | 11 | 1606 | 0 | 1 | 19980 | 10 | 25 | 360 |
| 133 | 439 | 116557 | 0 | 19980 | 421 | 113568 | 18 | 2989 | 8 | 1614 | 0 | 1 | 19980 | 10 | 25 | 360 |
| 134 | 461 | 117018 | 0 | 19980 | 443 | 114011 | 18 | 3007 | 1 | 1615 | 0 | 1 | 19980 | 10 | 25 | 361 |
| 135 | 417 | 117435 | 0 | 19980 | 395 | 114406 | 22 | 3029 | 8 | 1623 | 0 | 1 | 19980 | 10 | 25 | 362 |
| 136 | 382 | 117817 | 0 | 19980 | 365 | 114771 | 17 | 3046 | 10 | 1633 | 0 | 1 | 19980 | 10 | 25 | 364 |
| 137 | 349 | 118166 | 0 | 19980 | 336 | 115107 | 13 | 3059 | 6 | 1639 | 0 | 1 | 19980 | 10 | 25 | 366 |
| 138 | 331 | 118497 | 0 | 19980 | 308 | 115415 | 23 | 3082 | 7 | 1646 | 0 | 1 | 19980 | 10 | 25 | 368 |
| 139 | 304 | 118801 | 0 | 19980 | 287 | 115702 | 17 | 3099 | 11 | 1657 | 0 | 1 | 19980 | 10 | 25 | 370 |
| 140 | 304 | 119105 | 0 | 19980 | 283 | 115985 | 21 | 3120 | 6 | 1663 | 0 | 1 | 19980 | 10 | 25 | 372 |
| 141 | 264 | 119369 | 0 | 19980 | 255 | 116240 | 9 | 3129 | 3 | 1666 | 0 | 1 | 19980 | 10 | 25 | 372 |
| 142 | 222 | 119591 | 0 | 19980 | 199 | 116439 | 23 | 3152 | 4 | 1670 | 0 | 1 | 19980 | 10 | 25 | 373 |
| 143 | 248 | 119839 | 0 | 19980 | 234 | 116673 | 14 | 3166 | 3 | 1673 | 0 | 1 | 19980 | 10 | 26 | 374 |
| 144 | 200 | 120039 | 0 | 19980 | 179 | 116852 | 21 | 3187 | 5 | 1678 | 0 | 1 | 19980 | 10 | 26 | 375 |
| 145 | 161 | 120200 | 0 | 19980 | 153 | 117005 | 8 | 3195 | 0 | 1678 | 0 | 1 | 19980 | 10 | 26 | 375 |
| 146 | 121 | 120321 | 0 | 19980 | 116 | 117121 | 5 | 3200 | 2 | 1680 | 0 | 1 | 19980 | 10 | 26 | 375 |
| 147 | 113 | 120434 | 0 | 19980 | 107 | 117228 | 6 | 3206 | 3 | 1683 | 0 | 1 | 19980 | 10 | 26 | 375 |
| 148 | 70 | 120504 | 0 | 19980 | 64 | 117292 | 6 | 3212 | 1 | 1684 | 0 | 1 | 19980 | 10 | 26 | 375 |
| 149 | 54 | 120558 | 0 | 19980 | 49 | 117341 | 5 | 3217 | 0 | 1684 | 0 | 1 | 19980 | 10 | 26 | 375 |

### When structural patterns become observable

A scan of the cumulative graph found the first account with at least three distinct incoming source accounts at step 8 (account `19920`), a simple fan-in-like topology criterion. A directed 3-cycle first appears at step 29 (`9992 → 9221 → 9985 → 9992`). These observations support only when those graph shapes are visible in this file. They do not identify the simulator’s injected pattern membership, suspiciousness, alert state, or fraud onset. No transaction/pattern identifier or event label links either motif to a generated AML typology. Therefore the earliest observable suspicious pattern is **not determinable** from current evidence.

## Label provenance and timing

The archive metadata states 1,803 fraud nodes while `nodes.csv` has 1,804 unique `isFraud=1` rows (18,196 zero labels). The +1 mismatch is unchanged and unexplained. Node IDs are unique, so duplicate node records do not explain it.

Official [AMLSim Alerts and SARs documentation](https://github.com/IBM-Labs/AMLSim/wiki/Alerts-and-SARs) describes SAR alerts as groups of accounts/transactions and marks accounts involved in SAR transactions. Current checked-out upstream master uses `isSAR`/`IS_SAR` terminology; see [`AMLSim.java`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/src/main/java/amlsim/AMLSim.java#L231) and [`convert_logs.py`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/scripts/convert_logs.py#L763-L803). This supports a general synthetic pattern/SAR membership concept, but does not establish the exact mapping of this older sample’s `isFraud` field. No sample-specific generation config or manifest was present. The old upstream obsolete generator has inconsistent `isFraud` handling and cannot resolve the sample lineage.

`fraudStep` is present only in raw account CSV among inspected artifacts; its meaning and timing were not located in checked upstream master or official docs. There are 898 positive accounts with non-negative values and 906 positive accounts with `-1`; every negative account has `-1`. It is excluded from graph and feature inputs and cannot be treated as an onset timestamp. Upstream README configuration describes `total_steps` and a `base_date` for step 0, but the archive-specific config and step interval are absent. Do not map this sample’s steps to dates or assume one step is one day.

## Leakage implications and recommendation

The final `isFraud` vector does not reveal when an account entered a positive pattern or when the label became available. A final-graph label can be evaluated as a **static transductive** target only if the label is held out from features/message passing and the resulting claim is explicitly static and exploratory. It cannot support early warning, “fraud by time t,” or future SAR membership without verified onset/label availability.

A conditional temporal design is recorded in [`docs/amlsim_prediction_task_specification.md`](../docs/amlsim_prediction_task_specification.md). It requires authoritative first pattern-entry labels and account observation/eligibility rules. Candidate cutoffs at 59/89/119 with subsequent 30-step horizons are relative-step proposals only, not validated labels or days. Use only edges at or before each cutoff; future-window edges and held-out labels must not enter node features, message passing, graph construction, or preprocessing. If authoritative event-onset targets cannot be recovered, do not run temporal account classification.

## Validation checks performed

| Validation | Result |
| --- | --- |
| Node row count and unique IDs | 20,000 rows, 20,000 unique IDs; no duplicate IDs |
| Transaction row count | 120,558 |
| Transaction endpoint integrity | 20 node-table accounts absent from edges (isolates); 0 transaction endpoint IDs absent from node table |
| Time values | Integer range 1–149; all 149 steps populated |
| Values | Numeric range 2.51–599.91; no value/time semantics beyond stored fields assumed |
| Exact signatures | 551 repeated signatures; 1,684 excess rows, retained |
| Ordered pair repetition | 905 pairs; 3,217 excess rows, retained |
| Self-loops | 15 rows; retained |
| Label counts | 18,196 zero; 1,804 one; metadata reports 1,803 positives, discrepancy +1 retained |
| Active account coverage | 19,980 accounts appear on edges; 20 isolated accounts |
| Graph structure | Directed multi-edge construction and cumulative per-step weak component/degree/unique-pair counts computed |
| Feature leakage boundary | Existing prepared graph/features do not contain `fraudStep`; target is stored separately in `node_labels.csv` |
| Source preservation | Archive and prepared inputs were read only; no dataset/script mutation, dependency installation, or model training |

### Evidence and unresolved items

Primary local evidence: archive member documentation previously recorded in [`docs/amlsim-label-semantics.md`](../docs/amlsim-label-semantics.md); prepared data-quality report [`reports/amlsim_data_quality.md`](amlsim_data_quality.md); original archive and project-owned prepared CSVs. Upstream documentation links above are authoritative for current AMLSim concepts but not archive-specific provenance.

Still unresolved: exact archive generator revision/config; explanation for the 1,803/1,804 discrepancy; exact semantics and availability of `isFraud` and `fraudStep`; mapping of step to calendar interval; pattern/account onset records; and whether exact duplicate rows are intended repeated events or export duplication. Preserve rows and labels as observed pending that evidence.
