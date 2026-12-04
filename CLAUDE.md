# CLAUDE.md · Intents (utad-dl-2026-intenciones)

## 1. Qué es

- Competición privada de Kaggle `utad-dl-2026-intenciones`: clasificar mensajes cortos en español dirigidos a un
  asistente de voz en **60 intents** (columna `intent`).
- **Métrica:** accuracy. Compito de forma **individual**.
- **Nota:** umbrales del LB privado: `base` → 6, `mid` → 8, `top` → 10. Por debajo de `base`, suspenso.
- **Objetivo:** superar `top` con un **ensemble** de modelos.
- **Estado vivo** en `COMPETITION.md`, `ROADMAP.md`, `EXPERIMENTS.md` y `SUBMISSIONS.md`.
  **Léelos antes de proponer nada.**

## 2. Entorno

- Python con **uv**: `uv add`, `uv sync`, `uv run`. Nada de `pip` suelto.
- Código en `src/intents/`; tests en `tests/`.
- Portátil **sin GPU**: primero lo que corre en CPU.
- **Un trabajo pesado a la vez** (entrenamiento, embeddings, ensemble). Logs largos a fichero, no a la conversación.

## 3. Reglas innegociables

1. **Folds congelados.** `StratifiedGroupKFold` de 5, semilla 42, estratificado por `intent` y agrupado por texto
   normalizado. Se generan **una vez** en `data/folds/` con su hash. Si el hash cambia, las filas previas de
   `EXPERIMENTS.md` dejan de ser comparables: márcalo y avísame.
2. **Decisiones por CV local**, nunca por el LB público (es sólo el 40 % del test).
3. **Nunca `kaggle competitions submit`** sin mi OK explícito para ese envío concreto. Un OK no vale para el siguiente.
4. **Prohibido** usar el dataset original (MASSIVE) o copias suyas, y buscar las etiquetas de test.
   Lo dudoso no se descarta: va a `COMPETITION.md` («Dudas para el profesor») y **no entra en un envío**.
5. **Preentrenados** sólo públicos y gratuitos, con nombre exacto en Hugging Face, licencia y cita en
   `COMPETITION.md` antes de usarlos.
6. **Secretos** sólo en `.env`: no se leen ni se imprimen. Tampoco `~/.kaggle/`.
   Datos (`data/`) y envíos (`submissions/`) fuera de git.
7. **Git:** commits locales sí; `git push` sólo con mi OK.

## 4. Invariantes técnicos

- **OOF limpias:** cada predicción OOF sale de un modelo que no vio esa fila. Todo ajuste (TF-IDF, escalado,
  pesos del ensemble, juez del stacking) se hace dentro del fold o con CV anidada.
- **Test = media de los 5 modelos de fold.**
- **Columnas de probabilidad en orden alfabético de `intent`** (el de `labels()`), en OOF y en test.
- **Envío:** columnas `id,intent`, con los ids de `test.csv` emparejados por `id` (no por posición).
- **Textos leídos con `keep_default_na=False`** (frases como «none» o «null» no son nulos).

## 5. Cómo trabajar

- Respóndeme **siempre en castellano**.
- **Skills:** `/kaggle-setup` (preparar), `/run-experiment <modelo>` (experimentar), `/kaggle-submit <exp>` (enviar).
- **Agentes:**
  - `kaggle-strategist`: antes de cualquier envío y para decidir el siguiente paso.
  - `leakage-auditor`: tras cambiar folds, métrica, ensemble o envío, y si la CV sube de golpe.
  - `ensembler`: cuando la CV se estanque o antes de decidir los envíos finales.
- **`uv run pytest` en verde** antes de entrenar.
- **Cada resultado a `EXPERIMENTS.md`**, con hash de folds, CV OOF, media ± desviación y tiempo.
- **Ante algo irreversible, para y pregunta.**
