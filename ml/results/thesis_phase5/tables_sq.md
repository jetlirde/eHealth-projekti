# Faza 5 · Testimi i brendshëm dhe mbulimi në FHIR

## 1. Performanca në të njëjtin grup testimi

| Modeli | ROC-AUC | Precizioni mesatar (AP) | Saktësia | Precizioni | Ndjeshmëria | F1 | Rezultati Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Platforma · 26 | 0.647376 | 0.208737 | 0.643941 | 0.172437 | 0.546127 | 0.262114 | 0.225603 |
| Eksperimental · 27 | 0.675416 | 0.231257 | 0.656488 | 0.184471 | 0.574848 | 0.279311 | 0.219156 |
| I plotë · 30 | 0.679424 | 0.234006 | 0.654472 | 0.185282 | 0.583986 | 0.281312 | 0.218960 |

## 2. Matricat e konfuzionit në pragun 0,50

| Veçori | Negativë të vërtetë | Pozitivë të rremë | Negativë të rremë | Pozitivë të vërtetë |
| --- | --- | --- | --- | --- |
| 26 | 11524 | 6023 | 1043 | 1255 |
| 27 | 11707 | 5840 | 977 | 1321 |
| 30 | 11646 | 5901 | 956 | 1342 |

## 3. ROC-AUC dhe intervalet e besimit

| Treguesi | Vlera | Kufiri i poshtëm (95%) | Kufiri i sipërm (95%) |
| --- | --- | --- | --- |
| Platforma · 26 | 0.647376 | 0.633390 | 0.661082 |
| Eksperimental · 27 | 0.675416 | 0.662403 | 0.688615 |
| I plotë · 30 | 0.679424 | 0.666408 | 0.692446 |
| 30 − 26 | 0.032048 | 0.025125 | 0.039185 |
| 27 − 26 | 0.028040 | 0.021467 | 0.034766 |

## 4. Dallimet e çiftuara për 27 kundrejt 26 veçorive

| Treguesi | Vlera | Kufiri i poshtëm (95%) | Kufiri i sipërm (95%) |
| --- | --- | --- | --- |
| ROC-AUC | 0.028040 | 0.021467 | 0.034766 |
| Precizioni mesatar (AP) | 0.022520 | 0.015766 | 0.029907 |
| Saktësia | 0.012547 | 0.007551 | 0.017528 |
| Precizioni | 0.012034 | 0.007359 | 0.016812 |
| Ndjeshmëria | 0.028721 | 0.013218 | 0.044751 |
| F1 | 0.017197 | 0.010169 | 0.024294 |
| Rezultati Brier | -0.006447 | -0.007283 | -0.005630 |

Rimostrimi ruajti të gjitha shtrimet e secilit pacient. Për Brier, vlerat më të ulëta janë më të mira.

## 5. Disponueshmëria në eksport për episodet e pranueshme

| Burimi | Episode | Me kod | Pa kod | Mbulimi (%) |
| --- | --- | --- | --- | --- |
| main_42 | 1881 | 141 | 1740 | 7.496 |
| main_43 | 1893 | 145 | 1748 | 7.660 |
| main_44 | 2105 | 148 | 1957 | 7.031 |
| main_45 | 1840 | 141 | 1699 | 7.663 |
| main_46 | 1991 | 132 | 1859 | 6.630 |
| check_A_p20_hist0_full | 124 | 5 | 119 | 4.032 |
| check_B_p20_hist0_noclaims_t2 | 124 | 5 | 119 | 4.032 |
| check_C_p20_hist0_full_t2 | 124 | 5 | 119 | 4.032 |
| check_D_p5_endfixed | 46 | 1 | 45 | 2.174 |
| superseded_42 | 1881 | 141 | 1740 | 7.496 |
| pilot_42 | 94 | 1 | 93 | 1.064 |
| sample_15 | 20 | 6 | 14 | 30.000 |
| main_total | 9710 | 707 | 9003 | 7.281 |

## 6. Krahasimi semantik i kodeve në pesë grupet kryesore

| Kodi FHIR | Të gjitha vizitat | Daljet e pranueshme | ID në UCI | Lidhja | Shënime |
| --- | --- | --- | --- | --- | --- |
| 01 | 1050 | 643 | 1 | Përputhje sipas kategorisë | Shtëpi ose vetëkujdes. Pa dëshmi për shërbim në shtëpi. |
| 1 | 152 | 6 | 1 | Përafrim | Variant pa zero. Interpretimi mbështetet te teksti për shtëpinë. |
| 02 | 68 | 0 | 2 | Përputhje sipas kategorisë | Transferim në një spital tjetër afatshkurtër. |
| 04 | 58 | 58 | 4? | E pasigurt | Kujdes mbështetës. Nuk dëshmon institucion ICF. Pa rikodim. |
| 41 | 42 | 0 | 20? | Përafrim, përjashtim | Vdekje në institucion. Kushtet Medicaid dhe hospice nuk verifikohen. |
| 50 | 36 | 0 | 13 | Përputhje, përjashtim | Hospice në shtëpi. |

## 7. Shtrimet përbërëse dhe koha e regjistrimit të Provenance për daljet me kod

| Burimi | Shtrime | Me kod | Mbulimi (%) | Dalje me kod | Deri në dalje | Pas daljes | Pa kohë |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main_42 | 1987 | 141 | 7.096 | 141 | 0 | 141 | 0 |
| main_43 | 2018 | 145 | 7.185 | 145 | 0 | 145 | 0 |
| main_44 | 2232 | 148 | 6.631 | 148 | 0 | 148 | 0 |
| main_45 | 1940 | 141 | 7.268 | 141 | 0 | 141 | 0 |
| main_46 | 2109 | 133 | 6.306 | 132 | 0 | 132 | 0 |
| check_A_p20_hist0_full | 132 | 5 | 3.788 | 5 | 0 | 5 | 0 |
| check_B_p20_hist0_noclaims_t2 | 132 | 5 | 3.788 | 5 | 0 | 5 | 0 |
| check_C_p20_hist0_full_t2 | 132 | 5 | 3.788 | 5 | 0 | 5 | 0 |
| check_D_p5_endfixed | 47 | 1 | 2.128 | 1 | 0 | 1 | 0 |
| superseded_42 | 1987 | 141 | 7.096 | 141 | 0 | 141 | 0 |
| pilot_42 | 96 | 1 | 1.042 | 1 | 0 | 1 | 0 |
| sample_15 | 23 | 6 | 26.087 | 6 | 0 | 6 | 0 |
| main_total | 10286 | 708 | 6.883 | 707 | 0 | 707 | 0 |

Vetëm main_total bashkon grupet 42–46. Prania në eksport nuk provon se kodi ishte regjistruar në çastin e daljes.
