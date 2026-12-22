# Assignment A17 — Geometria dei compartimenti batterici (*Escherichia coli*)

**Corso:** Strumenti Formali per la Bioinformatica — A.A. 2026/2027  
**Traccia:** `A17` — Geometria dei compartimenti batterici  
**Repository:** [https://github.com/Bcienz3/Assignment_A17_BioInfrattati](https://github.com/Bcienz3/Assignment_A17_BioInfrattati)

### Gruppo di lavoro

| Partecipante | Matricola |
| :--- | :--- |
| Vincenzo Vitale | `NF22500394` |
| Marco Battaglia | `NF22500432` |
| Giovanni Lavorato | `NF22500402` |
| Rosaria Cervino | `NF22500438` |

---

## Domanda di ricerca e obiettivi

> **Domanda di ricerca:** *Le proteine di E. coli con la stessa localizzazione sono vicine nello spazio dei descrittori?*

Lo studio analizza la struttura geometrica dei sette descrittori di sequenza del dataset **UCI *Ecoli*** ($N = 336$ proteine di *Escherichia coli*, $K = 8$ compartimenti cellulari, $M = 56.280$ coppie di proteine), adottando la **singola proteina** come unità di analisi indipendente. Il progetto persegue tre obiettivi operativi:

1. **Rappresentazione e PCA non supervisionata:** escludere identificativi (`Sequence Name`) ed etichette di localizzazione (`class`) dalla rappresentazione, standardizzare i descrittori (z-score) e visualizzarne la struttura tramite PCA non supervisionata (con controllo sui soli 5 descrittori continui), applicando le etichette esclusivamente *a posteriori*.
2. **Analisi delle distanze e robustezza:** quantificare e confrontare le distribuzioni delle distanze a coppie intra- e inter-classe (metrica primaria **euclidea $L_2$** nello spazio standardizzato 7D), verificandone la robustezza con metriche alternative (**Manhattan $L_1$**, **coseno**) e rappresentazioni di controllo (soli **5 descrittori continui** senza le binarie quasi-costanti `lip`/`chg`, e spazio grezzo non standardizzato).
3. **Test di permutazione, sbilanciamento e dipendenza tra coppie:** valutare la significatività della separazione tramite **test di permutazione a livello di proteina** ($B = 10.000$, seed fisso `42`), integrando statistiche bilanciate per classe ($\Delta_{\text{macro},5}$, $\Delta_{\text{macro},8}$, ANOSIM $R$, PERMANOVA pseudo-$F$/$R^2$), test stratificati per singolo compartimento con correzione **Benjamini-Hochberg (FDR)** e una simulazione Monte Carlo sotto $H_0$ ($R = 2.000$, seed `123`) sull'errore di I tipo dei test naïve sulle coppie.

---

## Sintesi dei risultati principali

- **Prossimità globale:** nello spazio standardizzato 7D le coppie intra-classe ($n = 15.202$) hanno distanza euclidea media dimezzata rispetto alle inter-classe ($n = 41.078$): **1,877** (mediana 1,714) contro **3,745** (mediana 3,521; rapporto **0,501**; $\Delta_{\text{media}} = 1{,}869$; $z = 20{,}56$; $p = 9{,}999 \times 10^{-5}$; ANOSIM $R = 0{,}780$; PERMANOVA $R^2 = 59{,}03\%$).
- **Controllo dello sbilanciamento:** la sola classe `cp` (42,56% delle proteine) genera il 66,79% delle coppie intra-classe; la statistica macro-bilanciata sulle 5 classi principali ($n \ge 20$) conferma pienamente la separazione ($\Delta_{\text{macro},5} = 1{,}634$; $z = 33{,}34$; $p = 9{,}999 \times 10^{-5}$).
- **Separabilità non uniforme tra compartimenti:** 6 compartimenti su 8 (`cp`, `im`, `pp`, `imU`, `om`, `omL`) sono significativamente coesi ($q_{\text{BH}} < 0{,}001$), ma persistono sovrapposizioni tra sottoclassi di membrana interna (`im`–`imU`–`imS`, con `imS` non significativo: $q_{\text{BH}} = 0{,}429$), mentre `imL` ($n = 2$) presenta $\Delta = -5{,}59$ a causa della standardizzazione z-score dell'attributo binario quasi-costante `chg` ($z = +18{,}30$ per la sola proteina `NLPA_ECOLI`).
- **Dipendenza tra coppie:** sotto $H_0$ ($R = 2.000$), trattare le 56.280 coppie come indipendenti sottostima l'errore standard di **5,03×** (inflazione della varianza **25,3×**) e produce **73,2%** (Welch $t$-test naïve) e **61,6%** (Mann-Whitney $U$ naïve) di falsi positivi a livello nominale $\alpha = 5\%$, contro il **4,85%** del test di permutazione a livello di proteina.

---

## Struttura del repository

```text
Assignment_A17_BioInfrattati/
├── README.md                  # Descrizione del progetto, dati e istruzioni di riproduzione
├── requirements.txt           # Dipendenze Python e versioni testate
├── data/
│   ├── README.md              # Provenienza e schema del dataset Ecoli
│   ├── download_data.py       # Script per scaricare i dati direttamente dal repository UCI
│   ├── ecoli.data             # Dataset completo (336 proteine, 9 colonne)
│   └── ecoli.names            # Documentazione originale UCI (Nakai & Horton, 1996)
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Caricamento, controlli di qualità e tabelle EDA
│   ├── geometry_analysis.py   # Standardizzazione, PCA, distanze, permutazioni, sensibilità e simulazione H0
│   ├── plotting.py            # Generazione delle 6 figure ad alta risoluzione (300 DPI)
│   └── run_all.py             # Entry-point unico e deterministico per riprodurre tabelle e figure
├── results/
│   ├── summary_metrics.json                       # Riepilogo completo in formato JSON
│   ├── table1_dataset_classes.csv                 # Tabella 1: distribuzione classi e quote di coppie
│   ├── table2_feature_stats.csv                   # Tabella 2: statistiche descrittive ed estremi z-score
│   ├── table3_pca_summary.csv                     # Tabella 3: autovalori, varianza spiegata e loading PCA
│   ├── table4_global_permutation.csv              # Tabella 4: test di permutazione globali e macro-bilanciati
│   ├── table5_per_class_permutation.csv           # Tabella 5: test stratificati per compartimento (FDR BH)
│   ├── table6_inter_compartment_distances.csv     # Tabella 6: matrice 8×8 delle distanze medie tra compartimenti
│   ├── table7_sensitivity_metrics.csv             # Tabella 7: sensibilità rispetto a metrica e spazio
│   ├── table8_dependence_type1_sim.csv            # Tabella 8: calibrazione errore di I tipo sotto H0
│   └── fig1_*.png ... fig6_*.png                  # Figure 1–6 incluse nella relazione
└── report.pdf                 # Relazione scientifica completa (12 pagine)
```

---

## Dati

Il dataset **Ecoli** proviene dall'[UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/) (curatore: Kenta Nakai; donatore: Paul Horton, settembre 1996; accesso: dicembre 2026). Il file `data/ecoli.data` (336 istanze, 0 valori mancanti, 0 duplicati) è già incluso nel repository e può essere riscaricato in qualsiasi momento con:

```bash
python data/download_data.py
```

---

## Istruzioni di esecuzione e riproducibilità

1. **Installare le dipendenze** (consigliato in un ambiente virtuale Python 3.10+):

```bash
pip install -r requirements.txt
```

2. **Eseguire l'intera pipeline sperimentale** dalla radice del repository:

```bash
python -m src.run_all
```

Lo script utilizza generatori deterministici (`np.random.default_rng`, seed `42` per i test di permutazione e `123` per la simulazione sull'errore di I tipo) e convenzione deterministica sul segno dei loading PCA. Al termine dell'esecuzione (~50 secondi), rigenera integralmente in `results/` tutte le **8 tabelle CSV**, il file `summary_metrics.json` e tutte le **6 figure PNG** riportate in `report.pdf`.
