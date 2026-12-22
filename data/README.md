# Dati — Dataset Ecoli (UCI Machine Learning Repository)

- **Fonte**: UCI Machine Learning Repository — *Ecoli (Protein Localization Sites)*
- **URL diretto**: `https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/ecoli.data`
- **Documentazione originale**: `ecoli.names` (Kenta Nakai & Paul Horton, settembre 1996)
- **Unità di analisi**: singola proteina di *Escherichia coli* ($N = 336$)
- **File inclusi**:
  - `ecoli.data`: 336 righe separate da spazi, 9 campi (identificativo SWISS-PROT, 7 descrittori numerici, classe di localizzazione).
  - `ecoli.names`: metadati e descrizione originale degli attributi.
  - `download_data.py`: script per riscaricare i file direttamente dal repository UCI.

## Riproduzione del download

```bash
python data/download_data.py
```
