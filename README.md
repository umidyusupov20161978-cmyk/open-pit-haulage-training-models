# Open-pit haulage training models

Code for the paper "Mathematical Models of Training Periodicity, Personnel Qualification Structure and Technical Availability of Open-Pit Haulage" (R. Ergashev, M. Boltaeva, U. Yusupov).

- `models.py` prints the calculated values of Tables 2-6 and of the text, including a transition matrix, the search for the smallest subgroup sizes and the heterogeneity analysis.
- `figures.py OUT_DIR` draws Figures 1-3.
- `results.txt` is the saved output of `models.py`.

All input values are set in the scripts. Python 3.13 was used.

```
pip install -r requirements.txt
python models.py
python figures.py figures
```

Decay, effectiveness and failure parameters are scenario assumptions, not measured company data.
