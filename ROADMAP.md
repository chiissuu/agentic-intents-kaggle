# ROADMAP.md · utad-dl-2026-intenciones

Fases del proyecto. Plazo final: viernes 11-12-2026, 23:59 (hora de Madrid).
Se marca `[x]` sólo cuando la casilla está hecha y comprobada.

| Fase | Fecha objetivo | Estado |
|---|---|---|
| F0 · Preparar | | En curso: faltan reglas literales |
| F1 · Línea base | | En curso: falta el primer envío |
| F2 · Modelos distintos | | Pendiente |
| F3 · Ensemble | | Pendiente |
| F4 · Envíos finales | 11-12-2026 | Pendiente |

## F0 · Preparar

- [ ] Harness: `CLAUDE.md`, permisos, hook `guard_submit.py`, ficheros de estado, subagentes y skills.
- [x] Paquete Python con uv y `uv run pytest` en verde. (04-12-2026)
- [ ] Ficha y reglas literales en `COMPETITION.md`.
- [x] Datos descargados en `data/kaggle/`, con inventario y SHA-256. (04-12-2026)
- [x] EDA y validación adversaria. (04-12-2026)
- [x] Folds congelados en `data/folds/` con su hash. (04-12-2026)
- [x] Suelos de la métrica. (04-12-2026)

## F1 · Línea base

- [x] Primer modelo TF-IDF + LogisticRegression con CV OOF registrada. (04-12-2026)
- [x] Revisión del `leakage-auditor` sobre folds, entrenamiento y envío. (04-12-2026)
- [ ] Primer envío validado (con mi OK) y fila en `SUBMISSIONS.md`.

## F2 · Modelos distintos

- [ ] Variantes TF-IDF: palabras, caracteres, otros clasificadores.
- [ ] Embeddings de frase congelados + LogisticRegression.
- [ ] Preentrenados registrados en `COMPETITION.md`.
- [ ] Análisis de complementariedad del `ensembler`.

## F3 · Ensemble

- [ ] Media simple con CV anidada.
- [ ] Hill climbing con CV anidada.
- [ ] Stacking con CV anidada.
- [ ] Revisión del `leakage-auditor` si la CV sube más de un punto.

## F4 · Envíos finales

- [ ] Propuesta de 2 envíos finales: el mejor por CV y uno robusto y distinto.
- [ ] Envíos finales marcados en Kaggle (My Submissions → Select).
- [ ] Reproducibilidad comprobada con `uv sync` y los comandos de `EXPERIMENTS.md`.
- [ ] Repo privado con acceso para el profesor.
