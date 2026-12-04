---
name: kaggle-submit
description: Prepara, valida y (con el OK del usuario) envía un experimento enviable a Kaggle, y lo registra en SUBMISSIONS.md.
argument-hint: "[exp] [commit]"
disable-model-invocation: true
allowed-tools: Read, Edit, Grep, Glob, Bash(uv run *), Bash(kaggle competitions submissions *), Bash(sha256sum *)
---

# kaggle-submit

Argumentos: `$ARGUMENTS` (experimento y hash corto del commit).

**El commit lo da el usuario**: el agente no ejecuta Git en este proyecto. Si falta, pídele que ejecute
`git rev-parse --short HEAD` (y `git status`, para confirmar que no hay cambios sin commit en `src/`) y que
te pase el resultado. Sin commit no se envía.

## Procedimiento

1. **Elegir el experimento.** Si no hay `exp`, propón el mejor de `EXPERIMENTS.md` con «Enviable: sí» y el hash de
   folds vigente. Sólo se envían experimentos **enviables con CV registrada**; si no lo es, para y explica por qué.

2. **Cumplimiento.** Consulta al `kaggle-strategist`: reglas, preentrenados registrados en `COMPETITION.md`, sin
   dudas abiertas que afecten al experimento. Si hay cualquier duda, no se envía.

3. **Generar y validar** `submissions/<exp>.csv` con `src/intents/submission.py` (`uv run python -m
   intents.submission <exp>` o equivalente). `validate_submission` debe pasar: columnas `id,intent`, mismos ids que
   `test.csv`, sin duplicados ni nulos, sólo intents de train.

4. **No repetir.** Calcula el SHA-256 del fichero (`sha256sum submissions/<exp>.csv`). Si ya está en
   `SUBMISSIONS.md`, para: ese fichero ya se envió.

5. **Envíos de hoy.** Cuenta los envíos del día UTC con `kaggle competitions submissions utad-dl-2026-intenciones`
   y `SUBMISSIONS.md`, y compáralos con el límite de `COMPETITION.md`. Si no quedan, para.

6. **Pedir OK al usuario**, con:
   - exp, CV OOF (media ± desv.) y commit;
   - diferencia de CV con el mejor envío anterior;
   - % de predicciones de test que cambian frente al mejor envío anterior;
   - envíos de hoy usados y restantes;
   - el comando exacto del paso 7.
   **Espera un OK explícito para este envío.** Un OK anterior no vale.

7. **Enviar** (Claude Code pedirá además permiso, y el hook `guard_submit.py` lo bloquea si falta algo):
   ```bash
   kaggle competitions submit -c utad-dl-2026-intenciones -f submissions/<exp>.csv -m "<exp> | CV <valor> | <commit>" --wait
   ```

8. **Registrar en `SUBMISSIONS.md`**, al final de la tabla: fecha (UTC), exp, commit, CV, LB público,
   LB − CV, LB privado (vacío hasta el final), SHA-256, Final (vacío) y notas. Si LB − CV se aleja del de envíos
   anteriores, señálalo.

9. **Proponer 2 finales.** Con el `kaggle-strategist`: el mejor por CV y uno robusto y distinto (otra familia o
   mezcla, con pocos errores comunes). Explica el porqué. **Decide el usuario** y los marca él en Kaggle
   (My Submissions → Select).
