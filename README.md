# Intents · monta un harness de IA agéntica con Claude Code

Bonus track de Deep Learning (U-Tad, 2026). En esta guía montáis, paso a paso y desde un repo casi vacío, el entorno
de trabajo de un agente de IA (el **harness**) y lo ponéis a competir en una competición privada de Kaggle:
**clasificar mensajes en español en 60 intents**, con un **ensemble** de modelos.

La idea no es que escribáis vosotros el código, sino que **dirijáis al agente**. Vosotros fijáis el objetivo, las
reglas y los límites. Él escribe el código, entrena, apunta los resultados y prepara los envíos. Al final, cada
envío a Kaggle sale con vuestro OK.

> **Cómo leer esta guía.** Cada paso tiene tres partes: **qué** vais a montar y por qué, **el prompt** que le dais a
> Claude Code (copiadlo tal cual o adaptadlo) y **cómo comprobar** que ha quedado bien. Si algo no sale igual, no
> pasa nada: el agente no es determinista. Lo que importa es que pase la comprobación.

---

## Índice

0. [Qué vais a construir](#0-qué-vais-a-construir)
1. [Requisitos](#1-requisitos)
2. [Instalar Claude Code](#2-instalar-claude-code)
3. [Vuestro repo a partir de esta plantilla](#3-vuestro-repo-a-partir-de-esta-plantilla)
4. [Kaggle: unirse a la competición y autenticar el CLI](#4-kaggle-unirse-a-la-competición-y-autenticar-el-cli)
5. [Primera sesión y elección de modelo](#5-primera-sesión-y-elección-de-modelo)
6. [CLAUDE.md: la memoria del proyecto](#6-claudemd-la-memoria-del-proyecto)
7. [Permisos: allow, ask y deny](#7-permisos-allow-ask-y-deny)
8. [Un hook que bloquea envíos sin CV](#8-un-hook-que-bloquea-envíos-sin-cv)
9. [La memoria en Markdown](#9-la-memoria-en-markdown)
10. [Los tres subagentes](#10-los-tres-subagentes)
11. [Los tres skills](#11-los-tres-skills)
12. [El código: folds, modelos, ensemble y envío](#12-el-código-folds-modelos-ensemble-y-envío)
13. [A competir](#13-a-competir)
14. [Git y GitHub](#14-git-y-github)
15. [Entrega y nota](#15-entrega-y-nota)
16. [Problemas frecuentes](#16-problemas-frecuentes)

---

## 0. Qué vais a construir

```
intents/
├── CLAUDE.md                     ← quién soy, reglas innegociables, cómo trabajar (se carga siempre)
├── COMPETITION.md                ← reglas literales, datos, EDA, dudas para el profesor
├── ROADMAP.md                    ← fases y fechas
├── EXPERIMENTS.md                ← una fila por experimento (CV, hash de folds, notas)
├── SUBMISSIONS.md                ← una fila por envío (CV, LB, commit)
├── .claude/
│   ├── settings.json             ← permisos (allow / ask / deny) y hooks
│   ├── hooks/guard_submit.py     ← bloquea envíos sin fichero validado ni CV
│   ├── agents/                   ← kaggle-strategist, leakage-auditor, ensembler
│   └── skills/                   ← kaggle-setup, run-experiment, kaggle-submit
├── src/intents/                  ← folds, métrica, modelos, ensemble, envío (lo escribe el agente)
├── tests/                        ← lo que no puede romperse
├── pyproject.toml + uv.lock      ← entorno reproducible con uv
└── .env, data/, submissions/     ← fuera de git
```

El trabajo se organiza en tres fases, cada una con su skill:

| Fase | Skill | Escribe en | La vigila |
|---|---|---|---|
| Preparar | `/kaggle-setup` | `COMPETITION.md`, `ROADMAP.md`, `data/folds/` | `leakage-auditor` |
| Experimentar | `/run-experiment <modelo>` | `EXPERIMENTS.md`, `data/preds/` | `ensembler`, `leakage-auditor` |
| Enviar | `/kaggle-submit <exp>` | `submissions/`, `SUBMISSIONS.md` | `kaggle-strategist` + **vuestro OK** |

---

## 1. Requisitos

- **Git** y una cuenta de **GitHub**.
- **uv** para Python (gestiona Python, el entorno y las dependencias):
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux / WSL
  # Windows (PowerShell): powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  uv --version
  ```
- Una cuenta de **Kaggle** con el teléfono verificado.
- **Acceso a Claude Code**: una suscripción de Claude (Pro, Max, Team o Enterprise) o una cuenta de Claude Console
  con créditos de API. En clase lo veréis con la cuenta del profesor.
- Unos 2 GB libres. No hace falta GPU: todo lo de esta guía corre en la CPU de un portátil.

> La estructura del harness (un fichero de instrucciones del proyecto, skills en carpetas, permisos) existe también,
> con otros nombres y detalles, en otros agentes de programación. Lo que aprendéis aquí se traslada.

---

## 2. Instalar Claude Code

```bash
curl -fsSL https://claude.ai/install.sh | bash           # macOS, Linux, WSL
# Windows PowerShell:  irm https://claude.ai/install.ps1 | iex
# Homebrew:            brew install --cask claude-code
claude --version                                          # imprime la versión «(Claude Code)»
```

Si la terminal dice que no encuentra `claude`, abrid una terminal nueva; si sigue igual, el directorio de instalación
no está en el `PATH` (ved la sección de problemas de instalación de la documentación oficial).

**Comprobad:** `claude --version` imprime un número de versión.

---

## 3. Vuestro repo a partir de esta plantilla

1. En GitHub, botón **Use this template** → **Create a new repository**.
   - Nombre: `intents` (o el que queráis).
   - **Private.** Las reglas de la competición prohíben compartir código con otros participantes mientras dure.
2. Clonadlo y entrad:
   ```bash
   git clone git@github.com:<vuestro-usuario>/intents.git
   cd intents
   ```

La plantilla trae sólo esta guía y un `.gitignore` que ya deja fuera de git los secretos (`.env`), los datos
(`data/`) y los envíos (`submissions/`). **Está ahí desde el primer minuto a propósito**: el primer commit con un
token dentro es el que se filtra.

**Comprobad:** `git status` está limpio y `cat .gitignore` incluye `.env`.

---

## 4. Kaggle: unirse a la competición y autenticar el CLI

1. Abrid el **enlace de invitación** de la competición,
   <https://www.kaggle.com/t/906a66ebbfd7474db6d18a5a7ce288cb>, pulsad **Join Competition** y **aceptad las reglas**. Sin esto, el CLI devuelve `403 Forbidden` al descargar o enviar.
2. Instalad el CLI oficial de Kaggle como herramienta (queda en el `PATH` como `kaggle`):
   ```bash
   uv tool install kaggle
   ```
3. Autenticadlo **una vez**, con una de estas dos opciones:
   - **Opción A (recomendada):** iniciar sesión en el navegador.
     ```bash
     kaggle auth login
     ```
   - **Opción B:** un token. En Kaggle, **Settings → API → Create New Token**, y guardadlo en
     `~/.kaggle/access_token` (o en la variable de entorno `KAGGLE_API_TOKEN` de vuestra terminal).
4. Probad que funciona:
   ```bash
   kaggle competitions files utad-dl-2026-intenciones
   ```

> **Las credenciales son vuestras.** Nunca las pegáis en el chat del agente, nunca van al repo, y en el paso 7
> prohibiremos al agente leerlas. El CLI las usa sin que el agente las vea.

**Comprobad:** el último comando lista `train.csv`, `test.csv` y `sample_submission.csv`.

---

## 5. Primera sesión y elección de modelo

Arrancad Claude Code **dentro del repo** (trabaja sobre la carpeta donde lo arrancáis):

```bash
claude
```

La primera vez os abrirá el navegador para iniciar sesión. Ya dentro:

| Comando | Para qué |
|---|---|
| `/model` | elegir modelo: `opus` (el más capaz), `sonnet` (rápido, el del día a día), `haiku` (el más barato), `opusplan` (opus al planificar, sonnet al ejecutar) |
| `/effort` | cuánto razona antes de actuar: de `low` a `max` |
| `Shift+Tab` | cambiar el modo de permisos (Auto, Manual, Edit automatically, Plan) |
| `/context` | ver cuánto ocupa cada cosa en la ventana de contexto |
| `/usage` | cuánta cuota lleváis gastada |

Para montar el harness os recomendamos **`opusplan`** (o `opus`) y el modo **Plan** en los pasos grandes: el agente
propone primero, vosotros aprobáis, y luego ejecuta.

Primer prompt, para comprobar que todo está en su sitio:

```text
Respóndeme en castellano. Mira este repo y dime en tres líneas qué hay. No cambies nada todavía.
```

**Comprobad:** os responde y no ha tocado ningún fichero (`git status` limpio).

---

## 6. CLAUDE.md: la memoria del proyecto

**Qué es.** Un Markdown en la raíz que Claude Code lee entero **al empezar cada sesión**. Es la pieza más importante
del harness: qué es el proyecto, qué significa ganar, el entorno, las reglas que no se pueden saltar y cómo trabajar.

**Reglas para escribirlo:**
- **Corto:** por debajo de 200 líneas. Cada línea está siempre en el contexto y compite con vuestra tarea.
- **Reglas comprobables**, no buenas intenciones: «nunca X sin mi OK explícito» y no «ten cuidado con X».
- **Numeradas**, para poder referirse a ellas («eso incumple la regla 3»).

Pasad a modo **Plan** (`Shift+Tab` hasta ver *plan mode*) y dadle este prompt:

```text
Vamos a montar un harness de Claude Code para competir en una competición privada de Kaggle,
utad-dl-2026-intenciones. Escribe CLAUDE.md en castellano, de menos de 100 líneas, con estas secciones:

1. Qué es: clasificar mensajes cortos en español dirigidos a un asistente de voz en 60 intents
   (columna intent). Métrica: accuracy. Compito de forma individual. La nota sale de umbrales del LB
   privado (base → 6, mid → 8, top → 10). Objetivo: superar top con un ensemble de modelos.
   Estado vivo en COMPETITION.md, ROADMAP.md, EXPERIMENTS.md y SUBMISSIONS.md: léelos antes de proponer nada.
2. Entorno: Python con uv (nada de pip suelto), código en src/intents/, tests en tests/,
   portátil sin GPU: primero lo que corre en CPU. Un trabajo pesado a la vez.
3. Reglas innegociables, numeradas:
   - Folds congelados: StratifiedGroupKFold de 5, semilla 42, estratificado por intent y agrupado por
     texto normalizado; se generan una vez en data/folds/ con su hash. Si el hash cambia, las filas
     previas de EXPERIMENTS.md dejan de ser comparables.
   - Decisiones por CV local, nunca por el LB público (es el 40 % del test).
   - Nunca `kaggle competitions submit` sin mi OK explícito para ese envío concreto.
   - Prohibido usar el dataset original (MASSIVE) o copias suyas y buscar las etiquetas de test.
     Lo dudoso no se descarta: va a COMPETITION.md («Dudas para el profesor») y no entra en un envío.
   - Preentrenados sólo públicos y gratuitos, con nombre exacto en Hugging Face, licencia y cita.
   - Secretos sólo en .env: no se leen ni se imprimen; tampoco ~/.kaggle/. Datos y envíos fuera de git.
   - Commits locales sí; git push sólo con mi OK.
4. Invariantes técnicos: OOF limpias, test = media de los 5 modelos de fold, columnas de probabilidad
   en orden alfabético de intent, envío id,intent con los ids de test.csv emparejados por id,
   textos leídos con keep_default_na=False.
5. Cómo trabajar: respóndeme siempre en castellano; skills kaggle-setup, run-experiment y kaggle-submit;
   agentes kaggle-strategist, leakage-auditor y ensembler; uv run pytest en verde antes de entrenar;
   cada resultado a EXPERIMENTS.md; ante algo irreversible, para y pregunta.
```

Revisad el plan, aprobadlo, y leed el fichero que escribe. **Editadlo vosotros** si algo no os convence: es vuestro.

**Comprobad:**
- `wc -l CLAUDE.md` da menos de 100 líneas.
- `/memory` lo muestra como cargado.
- Salid (`/exit`), volved a entrar con `claude` y preguntad «¿cuáles son tus reglas innegociables?». Debe recitarlas.

> Alternativa: `/init` genera un primer CLAUDE.md leyendo el repo. Aquí el repo está vacío, así que es mejor
> dictarlo como arriba.

---

## 7. Permisos: allow, ask y deny

**Qué es.** `.claude/settings.json` (va a git) decide qué hace el agente **sin preguntar** (`allow`), qué
**os pregunta siempre** (`ask`) y qué **no puede hacer nunca** (`deny`). Se evalúan en ese orden: **deny, luego
ask, luego allow**, y la primera regla que encaja decide. Una regla `ask` gana a una `allow` más general.

```text
Crea .claude/settings.json con:
- defaultMode acceptEdits;
- allow: uv run, uv sync, uv add, uv lock; kaggle competitions list/files/download/leaderboard/submissions;
  git status/diff/log/add/commit; ls, unzip, shasum; WebFetch de www.kaggle.com y huggingface.co; WebSearch;
- ask: kaggle competitions submit (también vía uv run) y git push;
- deny: git push --force y -f; leer .env y .env.*; cat .env; leer ~/.kaggle/**.
Usa la sintaxis Bash(comando *). Valida que el JSON es correcto.
```

**Comprobad:**
- `/permissions` muestra las tres listas.
- Pedidle «lee el fichero .env»: debe negarse por la regla `deny`.

> **Los modos** se cambian con `Shift+Tab`. Si no configuráis nada, una sesión nueva arranca en *Auto*: un clasificador
> revisa cada acción arriesgada antes de ejecutarla (es un juicio, no una regla: lo que no puede pasar nunca va en
> `deny` o en un hook). Con `defaultMode` en `settings.json` elegís otro: *Manual* (pregunta casi todo), *Edit automatically* (`acceptEdits`, edita
> sin preguntar y para los comandos aplica las reglas), *Plan* (sólo lee y propone). *Bypass permissions* lo permite
> todo: sólo dentro de un contenedor desechable, nunca en vuestro portátil.

---

## 8. Un hook que bloquea envíos sin CV

**Qué es.** Un hook es un script que Claude Code ejecuta en momentos fijos. A diferencia de CLAUDE.md, **no depende
de que el modelo se acuerde**: es código. `PreToolUse` se ejecuta antes de cada herramienta y recibe por stdin un JSON
con el comando (`tool_input.command`). Si el script sale con **código 2**, la herramienta se bloquea y lo que escriba
en stderr le llega al modelo como motivo.

```text
Crea .claude/hooks/guard_submit.py, un hook PreToolUse para Bash. Si el comando contiene
"competitions submit", comprueba que: el fichero de -f está en submissions/ y existe; su nombre (sin .csv)
tiene una fila «| <exp> |» en EXPERIMENTS.md; y el mensaje de -m contiene «CV <número>». Si algo falla,
escribe el motivo en stderr y sale con código 2; si no, código 0. Cualquier otro comando sale con 0.
Regístralo en .claude/settings.json (hooks → PreToolUse, matcher Bash, comando
python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/guard_submit.py"). Pruébalo pasándole a mano dos JSON:
uno con "uv run pytest" y otro con un envío sin CV.
```

**Comprobad:** `/hooks` lo muestra, y la prueba manual da `exit 0` y `exit 2` respectivamente.

---

## 9. La memoria en Markdown

**Qué es.** El agente olvida al cerrar la sesión o al compactar el contexto. El repo no. El estado del proyecto vive
en cuatro ficheros que las skills leen antes de actuar y actualizan al terminar.

```text
Crea cuatro ficheros de estado, en castellano, con su cabecera y tablas vacías:
- COMPETITION.md: ficha, reglas literales (con enlace), datos, EDA, validación adversaria, folds, métrica,
  preentrenados (nombre exacto en HF, licencia, cita) y «Dudas para el profesor».
- ROADMAP.md: fases F0 preparar, F1 línea base, F2 modelos distintos, F3 ensemble, F4 envíos finales,
  con casillas [ ].
- EXPERIMENTS.md: tabla | Fecha | Exp | Modelo / miembros | Hiperparámetros | Tiempo | Folds | CV OOF |
  Media ± desv. | Enviable | Notas |.
- SUBMISSIONS.md: referencias de nota (base, mid, top) y tabla | Fecha (UTC) | Exp | Commit | CV | LB público |
  LB − CV | LB privado | SHA-256 | Final | Notas |.
```

**Comprobad:** los cuatro ficheros existen y CLAUDE.md los menciona.

---

## 10. Los tres subagentes

**Qué es.** Un subagente es un Markdown en `.claude/agents/` con una cabecera (`name`, `description`, `tools`,
`model`) y sus instrucciones. Trabaja **en su propia ventana de contexto**: lee mucho y devuelve un resumen, así que
el contexto principal se mantiene limpio. La `description` decide cuándo lo llama el agente principal; escribidla
como una instrucción («úsalo de forma proactiva tras…»). También se llaman a mano: `@agent-leakage-auditor …`.

Un patrón que funciona: tres apartados, **Quién eres** (su carácter), **Qué es tuyo** (ficheros de los que responde)
e **Invariantes que proteges**.

```text
Crea tres subagentes en .claude/agents/, en castellano, con el esquema «Quién eres / Qué es tuyo /
Invariantes que proteges»:

1. kaggle-strategist (model: opus; tools: Read, Write, Edit, Grep, Glob, WebFetch, Bash). Kaggler veterano.
   Suyo: COMPETITION.md, SUBMISSIONS.md, ROADMAP.md, data/kaggle/ y submissions/. Invariantes: ningún envío
   sin mi OK ni sin CV registrada; cumplimiento antes que puntuación; decide la CV, no el LB público;
   propone 2 envíos finales (el mejor por CV y uno robusto y distinto) y decido yo.
   description: úsalo de forma proactiva antes de cualquier envío y para decidir el siguiente paso.

2. leakage-auditor (model: sonnet; tools: Read, Grep, Glob, Bash). Revisor escéptico: un buen resultado es una
   fuga hasta que se demuestre lo contrario. Suyo: folds.py, metric.py, submission.py, ensemble.py y sus tests,
   data/folds/. Invariantes: folds agrupados por texto y congelados con hash; TF-IDF dentro del pipeline de
   cada fold; pesos del ensemble y juez del stacking con CV anidada; test = media de 5 modelos; formato del envío.
   No arregla: devuelve qué está bien, qué es una fuga (fichero y línea) y qué test falta.
   description: úsalo de forma proactiva tras cambiar folds, métrica, ensemble o envío, y si la CV sube de golpe.

3. ensembler (model: sonnet; tools: Read, Grep, Glob, Bash). Sabe que un ensemble gana sumando modelos que se
   equivocan en sitios distintos. Lee EXPERIMENTS.md y las OOF de data/preds/, mide por pares la correlación,
   los errores comunes y la accuracy de la media, y propone una mezcla y un modelo nuevo de otra familia.
   No escribe en EXPERIMENTS.md.
   description: úsalo cuando la CV se estanque o antes de decidir el envío final.
```

**Comprobad:** pedid «¿qué subagentes tienes y cuándo usarías cada uno?». Debe nombrar los tres con su función.

---

## 11. Los tres skills

**Qué es.** Un skill es una carpeta en `.claude/skills/<nombre>/` con un `SKILL.md`: cabecera y procedimiento paso
a paso. Al principio el agente **sólo ve el nombre y la descripción**; el procedimiento completo se carga cuando lo
usa. Se invocan con `/<nombre> argumentos`.

| Campo | Para qué |
|---|---|
| `description` | cuándo usarlo (el agente lo carga solo si encaja) |
| `argument-hint` | pista de argumentos al autocompletar |
| `allowed-tools` | herramientas pre-aprobadas mientras dura el skill |
| `disable-model-invocation: true` | sólo lo lanzáis vosotros a mano (para los envíos) |
| `$ARGUMENTS` | lo que escribís después de `/nombre` |
| `` !`comando` `` | su salida se inyecta antes de que el modelo lea el skill |

```text
Crea tres skills en .claude/skills/, en castellano, procedimientos numerados y concretos:

1. kaggle-setup: ficha y reglas literales con enlace; kaggle competitions download utad-dl-2026-intenciones
   -p data/kaggle/ --unzip; inventario y sha256; EDA (reparto de intents, longitudes, frases repetidas en train
   y entre train y test, repetidas con intents distintas, pares de intents confundibles); validación adversaria
   (TF-IDF + LR distinguiendo train de test, AUC con CV); folds congelados; suelos de la métrica; dudas para
   el profesor. Todo a COMPETITION.md. Nunca leer credenciales.

2. run-experiment (argument-hint "[modelo | ensemble exp1 exp2 ...]"; inyecta con !`cat data/folds/manifest.json`
   el hash vigente): pytest en verde; preentrenado citado en COMPETITION.md; entrenar en los 5 folds;
   comparar con el mejor anterior, también por errores comunes; ensembles con media, hill climbing y stacking,
   todos con CV anidada; fila en EXPERIMENTS.md; si la CV sube más de un punto, revisión del leakage-auditor.

3. kaggle-submit (disable-model-invocation: true; argument-hint "[exp]"; inyecta el commit con
   !`git rev-parse --short HEAD`): sólo experimentos «enviables» con CV registrada; cumplimiento;
   generar y validar submissions/<exp>.csv; no repetir un sha256 ya enviado; contar envíos de hoy;
   pedirme OK con CV, diferencia con el mejor envío y % de predicciones que cambian; enviar con mensaje
   «<exp> | CV <valor> | <commit>» y --wait; registrar en SUBMISSIONS.md con LB − CV; proponer 2 finales.
```

**Comprobad:** escribid `/` y aparecen los tres; `/skills` los lista.

---

## 12. El código: folds, modelos, ensemble y envío

Ahora sí, código. Usad **Plan** primero: es el cambio más grande.

```text
Crea el paquete Python con uv (pyproject.toml, dependencias numpy, pandas, scikit-learn, scipy,
y sentence-transformers; grupo dev con pytest y ruff). Módulos en src/intents/:
- config.py: rutas (data/kaggle, data/folds, data/preds, data/emb, submissions), SLUG, N_FOLDS=5, SEED=42.
- data.py: load_train/load_test/load_sample con keep_default_na=False; labels() en orden alfabético;
  normalize() para detectar frases repetidas.
- folds.py: StratifiedGroupKFold por intent agrupando por texto normalizado; save_folds() escribe
  data/folds/folds.csv y manifest.json con un hash; load_folds() comprueba el hash y para si no coincide.
- metric.py: accuracy y accuracy por fold.
- models.py: catálogo. TF-IDF de palabras (1-2) y de caracteres (char_wb 2-5) con LogisticRegression,
  LinearSVC calibrado y ComplementNB, siempre dentro de un pipeline. Y embeddings de frase congelados
  (intfloat/multilingual-e5-small y -base, paraphrase-multilingual-MiniLM-L12-v2 y -mpnet-base-v2)
  con caché en data/emb/ + LogisticRegression.
- train.py: CLI «python -m intents.train <modelo>»: 5 folds, OOF y test (media de los 5) en
  data/preds/<exp>/ con meta.json (CV, folds, desviación, hash, tiempo).
- ensemble.py: CLI con media simple, hill climbing de Caruana y stacking con LR, todos con CV anidada;
  guarda el mejor como experimento nuevo e imprime errores comunes.
- submission.py: genera submissions/<exp>.csv y validate_submission (columnas id,intent, mismos ids que
  test como conjunto, sin duplicados ni nulos, sólo intents de train).
Tests en tests/: folds (cada fila en un fold, repetidas juntas, estratificado, hash estable), métrica a mano
y validación del envío. Luego uv sync y uv run pytest.
```

Después, pedid una revisión:

```text
@agent-leakage-auditor revisa folds.py, train.py, ensemble.py y submission.py. ¿Hay alguna fuga?
```

**Comprobad:** `uv run pytest` en verde, y el auditor no encuentra fugas (o las ha arreglado el agente principal).

Haced vuestro primer commit:

```text
Haz un commit con todo el harness y el código. Mensaje claro, en castellano.
```

---

## 13. A competir

### Fase 1 · Preparar

```text
/kaggle-setup
```

Os devolverá un resumen: reglas, número de filas, frases repetidas, AUC de la validación adversaria (≈ 0,5 significa
que train y test se parecen y los folds aleatorios imitan al LB) y el hash de los folds.

### Fase 2 · Experimentar

Empezad por una línea base y subid poco a poco. Cada experimento acaba en `EXPERIMENTS.md`.

```text
/run-experiment tfidf_lr_word
/run-experiment tfidf_svm_wc
/run-experiment emb_e5b_lr
```

Cuando tengáis varios:

```text
@agent-ensembler ¿qué modelos se complementan mejor y qué modelo de otra familia añadirías?
/run-experiment ensemble tfidf_svm_wc emb_e5b_lr emb_mpnet_lr
```

Ideas que suelen funcionar, para pedírselas al agente:
- **Diversidad**: modelos de bolsa de palabras (ven la forma) + embeddings de frase (ven el significado).
- **Más encoders**: `intfloat/multilingual-e5-large` si tenéis paciencia (más lento en CPU).
- **Ajuste fino** de un transformer (p. ej. un BERT en español) si tenéis GPU o usáis un notebook de Kaggle: suele
  ser el mejor modelo individual. Mismos folds, mismas OOF, y al ensemble.
- **Stacking** cuando tengáis 3 o más familias distintas.

### Fase 3 · Enviar

```text
/kaggle-submit
```

El skill propone el mejor experimento enviable, valida el fichero y **os pide OK**. Además, Claude Code os preguntará
por el permiso `ask`, y el hook bloquea el envío si falta algo. Tres capas para lo irreversible.

> **No persigáis el LB público.** Es el 40 % del test. Si la CV sube y el LB baja un poco, es ruido. Si CV y LB dejan
> de ir en la misma dirección de forma sistemática, revisad la validación antes de gastar más envíos.

Al final, el skill os propondrá **dos envíos finales**: el mejor por CV y uno robusto y distinto. Los marcáis
vosotros en Kaggle (**My Submissions → Select**).

---

## 14. Git y GitHub

- El agente puede hacer **commits locales** sin preguntar (regla `allow`).
- El **push siempre os lo pregunta** (regla `ask`), y el push forzado está prohibido (`deny`).
- Si vuestro repo aún no tiene remoto: `gh repo create intents --private --source . --push` (con la CLI de
  GitHub) o desde la web.

```text
Haz un commit con los cambios de hoy y súbelo a GitHub.
```

---

## 15. Entrega y nota

- **Fechas:** del lunes 30 de noviembre al viernes 11 de diciembre de 2026 a las 23:59 (hora de Madrid).
- **Nota:** por umbrales del LB **privado** (`base_submission` → 6, `mid_submission` → 8, `top_submission` → 10;
  por debajo de `base`, suspenso). Las referencias aparecen en el leaderboard.
- **Entregáis:** el enlace a vuestro repo **privado** de GitHub, con acceso para el profesor, que incluya el harness
  completo (`CLAUDE.md`, `.claude/`), el código, los tests, `EXPERIMENTS.md` y `SUBMISSIONS.md`.
- **Reproducible:** con `uv sync` y los comandos de `EXPERIMENTS.md`, el envío final se tiene que poder regenerar.

---

## 16. Problemas frecuentes

| Síntoma | Causa probable | Arreglo |
|---|---|---|
| `403 Forbidden` en Kaggle | no habéis aceptado las reglas | entrad con el enlace de invitación y **Join Competition** |
| `401 Unauthorized` en Kaggle | CLI sin autenticar | `kaggle auth login` |
| `claude: command not found` | `PATH` | abrid otra terminal; ved la guía de instalación |
| El agente no sigue una regla | CLAUDE.md largo o regla vaga | acortad, numerad y concretad; si es crítica, hacedla hook o `deny` |
| El agente «olvida» lo de ayer | el estado no está en ficheros | pedid que actualice `EXPERIMENTS.md`/`ROADMAP.md` y que los lea al empezar |
| Contexto lleno, respuestas peores | logs largos en la conversación | `/context`, `/compact`; lanzar entrenamientos con log a fichero |
| CV de 0,99 | fuga | `@agent-leakage-auditor`: folds, TF-IDF dentro del fold, CV anidada |
| La descarga de un modelo de HF falla o se queda colgada | nombre mal escrito, o una red con proxy que no deja pasar el protocolo Xet de HF | comprobad el nombre exacto en huggingface.co; detrás de un proxy, `HF_HUB_DISABLE_XET=1 uv run ...` |
| Algo salió mal y queréis volver atrás | | `/rewind` (conversación y código) o `git restore` |

---

### Créditos de los datos

Los datos de la competición derivan de **MASSIVE** (Amazon Science), locale `es-ES`, licencia
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): J. FitzGerald et al., «MASSIVE: A 1M-Example Multilingual
Natural Language Understanding Dataset with 51 Typologically-Diverse Languages», arXiv:2204.08582 (2022). Las reglas
de la competición prohíben usar el dataset original.

### Documentación

- Claude Code: <https://code.claude.com/docs/en/overview>
- Kaggle CLI: <https://github.com/Kaggle/kaggle-cli>
- uv: <https://docs.astral.sh/uv/>
