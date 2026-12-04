# EXPERIMENTS.md · utad-dl-2026-intenciones

Una fila por experimento, añadida por `/run-experiment`. Las filas no se borran ni se reescriben.

- **Exp:** nombre del experimento; coincide con `data/preds/<exp>/` y con `submissions/<exp>.csv`.
- **Folds:** hash de `data/folds/manifest.json`. Sólo son comparables las filas con el mismo hash.
- **CV OOF:** accuracy sobre todas las predicciones OOF.
- **Media ± desv.:** accuracy por fold.
- **Enviable:** «sí» sólo si cumple las reglas, usa preentrenados registrados y no tiene dudas abiertas.

| Fecha | Exp | Modelo / miembros | Hiperparámetros | Tiempo | Folds | CV OOF | Media ± desv. | Enviable | Notas |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04 | tfidf_lr_word | TF-IDF palabras 1-2 + LogisticRegression | TfidfVectorizer(word, ngram 1-2, sublinear_tf, token \b\w+\b); LR(C=10, max_iter=3000) | 152 s | 085938c55b80 | 0.8138 | 0.8138 ± 0.0046 | sí | Línea base F1. Folds 0,8125–0,8211. Auditado por leakage-auditor el 04-12-2026: sin fugas. Sin preentrenados ni `escenario`. `uv run python -m intents.train tfidf_lr_word` |
