---
name: kaggle-setup
description: Prepara la competición utad-dl-2026-intenciones (fase F0). Ficha y reglas literales, descarga e inventario de datos, EDA, validación adversaria, folds congelados, suelos de la métrica y dudas para el profesor; todo a COMPETITION.md. Úsalo al empezar o si faltan datos o folds.
allowed-tools: Read, Write, Edit, Grep, Glob, WebFetch(domain:www.kaggle.com), Bash(kaggle competitions files *), Bash(kaggle competitions download *), Bash(unzip *), Bash(sha256sum *), Bash(uv run *)
---

# kaggle-setup

Prepara la competición `utad-dl-2026-intenciones`. Todo lo que averigües va a `COMPETITION.md`, en su sección.
Si una sección ya está completa, no la rehagas: compruébala y anota la fecha de la comprobación.

**Nunca leas credenciales**: ni `.env`, ni `~/.kaggle/`, ni variables `KAGGLE_*`. El CLI de Kaggle las usa sin que tú
las veas. Si el CLI devuelve `401` o `403`, para y dile al usuario qué tiene que hacer (`kaggle auth login` o aceptar
las reglas con el enlace de invitación).

## Procedimiento

1. **Ficha y reglas literales.** Abre <https://www.kaggle.com/competitions/utad-dl-2026-intenciones/rules> y la página
   de la competición. Copia las reglas **tal cual** en «Reglas literales», con el enlace y la fecha de la copia.
   Completa la ficha: plazo, envíos por día, envíos finales seleccionables, % público/privado. Si no puedes abrir la
   página, dilo y pide al usuario que pegue el texto: no lo resumas de memoria.

2. **Descarga.**
   ```bash
   kaggle competitions files utad-dl-2026-intenciones
   kaggle competitions download utad-dl-2026-intenciones -p data/kaggle/ --unzip
   ```
   Comprueba que existen `data/kaggle/train.csv`, `test.csv` y `sample_submission.csv`.

3. **Inventario.** Para cada fichero: filas, columnas y SHA-256 (`sha256sum data/kaggle/*.csv`). Lee siempre los
   CSV con `keep_default_na=False`. Tabla «Datos».

4. **EDA** (con `uv run python`, sin escribir en `data/kaggle/`):
   1. Reparto de intents en train: filas y % por intent; señala los 5 más y menos frecuentes.
   2. Longitudes en palabras de train y test: media, mediana, p95 y máximo.
   3. Frases repetidas (texto normalizado con `normalize()` de `src/intents/data.py`, si existe): dentro de train,
      entre train y test, y repetidas en train con intents distintos (cuántas, ejemplos).
   4. Pares de intents confundibles: por nombre parecido y por las confusiones de un TF-IDF + LR rápido con CV.

5. **Validación adversaria.** TF-IDF + LogisticRegression para distinguir train (0) de test (1), AUC con CV
   estratificada de 5 folds, media ± desviación. AUC ≈ 0,5: train y test se parecen y los folds imitan al LB. Si
   AUC > 0,6, lista las frases o rasgos que más delatan el test y avisa al usuario.

6. **Folds congelados.** Si `data/folds/manifest.json` existe, **no los regeneres**: comprueba su hash con
   `load_folds()` y anótalo. Si no existe, genéralos una sola vez con `save_folds()` de `src/intents/folds.py`
   (`StratifiedGroupKFold`, 5 folds, semilla 42, estratificado por `intent`, agrupado por texto normalizado).
   Anota hash, filas y filas por fold. Si `src/intents/folds.py` no existe todavía, para y dilo.

7. **Suelos de la métrica** (accuracy OOF con los folds congelados): clase mayoritaria, aleatorio estratificado y,
   si hay tiempo, TF-IDF + LR por defecto. Tabla «Métrica».

8. **Dudas para el profesor.** Todo lo que no esté claro en las reglas o en los datos (preentrenados, datos externos,
   frases repetidas entre train y test…) va a «Dudas para el profesor», con estado «abierta». Lo dudoso no entra en
   un envío.

9. **Cierre.** Marca en `ROADMAP.md` las casillas de F0 que estén hechas y comprobadas, y devuelve un resumen corto:
   reglas clave, filas de train y test, frases repetidas, AUC adversaria, hash de folds, suelos y dudas abiertas.
   Al final, pide al `leakage-auditor` que revise los folds.
