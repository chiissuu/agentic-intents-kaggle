---
name: run-experiment
description: Entrena y registra un experimento con los folds congelados (un modelo del catálogo o un ensemble de experimentos ya hechos) y añade su fila a EXPERIMENTS.md. Úsalo para cualquier entrenamiento o ensemble.
argument-hint: "[modelo | ensemble exp1 exp2 ...]"
allowed-tools: Read, Edit, Grep, Glob, Bash(uv run *)
---

# run-experiment

Argumentos: `$ARGUMENTS`

Folds vigentes (`data/folds/manifest.json`):

!`cat data/folds/manifest.json 2>/dev/null || echo "NO HAY FOLDS: ejecuta /kaggle-setup antes de entrenar."`

Si arriba pone «NO HAY FOLDS», para aquí y díselo al usuario.

## Procedimiento

1. **Tests en verde.** `uv run pytest`. Si algo falla, para: no se entrena con tests en rojo.

2. **Preentrenado citado.** Si el modelo usa un preentrenado (embeddings, transformer), comprueba que su nombre
   exacto en Hugging Face, su licencia y su cita están en «Preentrenados» de `COMPETITION.md`. Si no están, para y
   propón añadirlos; si la licencia no es pública y gratuita, el modelo no se usa.

3. **Entrenar en los 5 folds.**
   - Un modelo: `uv run python -m intents.train <modelo>`.
   - Un ensemble: `uv run python -m intents.ensemble <exp1> <exp2> ...` (ver paso 5).
   Un trabajo pesado a la vez; el log largo va a fichero (`data/preds/<exp>/train.log`), no a la conversación.
   Comprueba que `data/preds/<exp>/meta.json` tiene el **mismo hash** que los folds vigentes.

4. **Comparar con el mejor anterior** (mismo hash de folds) de `EXPERIMENTS.md`:
   - CV OOF y media ± desviación por fold, con la diferencia.
   - Errores comunes: filas en que fallan los dos, y filas en que falla uno y acierta el otro.
   - Si el nuevo es peor pero se equivoca en sitios distintos, dilo: puede servir para el ensemble.

5. **Ensembles** (si el argumento empieza por `ensemble`): sólo con experimentos del mismo hash de folds. Prueba
   media simple, hill climbing de Caruana y stacking con LR, **todos con CV anidada**: los pesos o el juez que
   puntúan un fold no se ajustan con ese fold. Registra el mejor como experimento nuevo e indica los miembros.

6. **Fila en `EXPERIMENTS.md`**, al final de la tabla, sin tocar las anteriores:
   `| Fecha | Exp | Modelo / miembros | Hiperparámetros | Tiempo | Folds | CV OOF | Media ± desv. | Enviable | Notas |`
   - Folds: hash vigente. CV OOF y media ± desv. con 4 decimales.
   - Enviable: «sí» sólo si cumple las reglas, sus preentrenados están registrados y no depende de una duda abierta.

7. **Revisión de fugas.** Si la CV sube **más de un punto** sobre el mejor anterior, o el experimento toca folds,
   métrica, ensemble o envío, pide revisión al `leakage-auditor` antes de darlo por bueno. Hasta que la revise,
   pon «Enviable: pendiente de auditoría» en Notas.

8. **Resumen** al usuario: exp, CV OOF, diferencia con el mejor, errores comunes y siguiente paso propuesto.
