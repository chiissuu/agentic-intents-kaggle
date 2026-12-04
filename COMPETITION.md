# COMPETITION.md · utad-dl-2026-intenciones

Fuente de verdad sobre la competición. La rellena y actualiza `/kaggle-setup`; responde de ella `kaggle-strategist`.
Lo que no esté confirmado aquí se trata como desconocido.

## Ficha

| Campo | Valor |
|---|---|
| Slug | `utad-dl-2026-intenciones` |
| Tipo | Competición privada de Kaggle (bonus track de Deep Learning, U-Tad) |
| Invitación | <https://www.kaggle.com/t/906a66ebbfd7474db6d18a5a7ce288cb> |
| Página | <https://www.kaggle.com/competitions/utad-dl-2026-intenciones> |
| Tarea | Clasificar mensajes cortos en español (asistente de voz) en 60 intents (columna `intent`) |
| Métrica | Accuracy |
| Participación | Individual |
| Plazo | Del lunes 30-11-2026 al viernes 11-12-2026, 23:59 (hora de Madrid) |
| LB público / privado | 40 % / 60 % del test |
| Envíos por día | 10 (el CLI indicó «9 submissions remaining today» tras el primer envío del 04-12-2026; falta confirmarlo con el texto de las reglas) |
| Envíos finales seleccionables | Pendiente (confirmar en la página de reglas) |
| Nota | Umbrales del LB privado: `base_submission` → 6, `mid_submission` → 8, `top_submission` → 10 |

## Reglas literales

Copiadas tal cual de <https://www.kaggle.com/competitions/utad-dl-2026-intenciones/rules>. Fecha de la copia: pendiente.

> Pendiente. El 04-12-2026 la página de reglas y la de la competición devuelven 404 sin sesión iniciada (competición
> privada): no se han podido copiar. Hay que pegar aquí el texto literal desde el navegador. Mientras tanto, «Envíos por
> día» y «Envíos finales seleccionables» siguen pendientes y no se resumen de memoria.

Resumen operativo (no sustituye al texto literal):
- Prohibido usar el dataset original (MASSIVE) o copias suyas, y buscar las etiquetas de test.
- Prohibido compartir código con otros participantes mientras dure la competición (repo privado).

## Datos

Descargados con `kaggle competitions download utad-dl-2026-intenciones -p data/kaggle/ --unzip`.

| Fichero | Filas | Columnas | SHA-256 |
|---|---|---|---|
| `train.csv` | 13 547 | `id, texto, escenario, intent` | `5907fc0ddeff9392ab5530d473b4d8df9bffbf5b3951fb5f7ccbc142b7e3ef0b` |
| `test.csv` | 2 974 | `id, texto` | `69f0f600ec3421663aa41cf63c809c8f851fd8b54859aabad757ba6096962350` |
| `sample_submission.csv` | 2 974 | `id, intent` | `1d533c186d0984e6b6e39bbcdc40b5ff5755d9669a3f9faf21192ec7fae93540` |

Descarga e inventario: 04-12-2026. Notas:
- La columna de texto se llama `texto`; `data.py` la renombra a `text` (`config.TEXT_ALIASES`).
- `escenario` **sólo está en train** y coincide siempre con el prefijo del intent (`alarm_set` → `alarm`): no es una
  feature utilizable en test. Ver «Dudas para el profesor».
- `sample_submission.csv` tiene los mismos ids que `test.csv`, en el mismo orden, y predice `calendar_set` en todas
  las filas (clase mayoritaria). Sin textos vacíos en train ni en test.

Origen: derivados de MASSIVE (Amazon Science), locale `es-ES`, CC BY 4.0; J. FitzGerald et al., arXiv:2204.08582
(2022). El dataset original no se usa.

## EDA

### Reparto de intents

| Intent | Filas train | % |
|---|---|---|
| `calendar_set` | 941 | 6,95 |
| `play_music` | 762 | 5,62 |
| `weather_query` | 699 | 5,16 |
| `calendar_query` | 668 | 4,93 |
| `general_quirky` | 660 | 4,87 |
| … | | |
| `iot_hue_lighton` | 27 | 0,20 |
| `general_greet` | 27 | 0,20 |
| `audio_volume_other` | 18 | 0,13 |
| `music_dislikeness` | 16 | 0,12 |
| `cooking_query` | 6 | 0,04 |

60 intents en 18 escenarios. Mínimo 6 filas, mediana 150,5, máximo 941: muy desbalanceado.

### Longitudes

| Conjunto | Media (palabras) | Mediana | p95 | Máx. |
|---|---|---|---|---|
| train | 7,21 | 7 | 14 | 32 |
| test | 7,11 | 7 | 14 | 70 |

### Frases repetidas

| Caso | Nº de frases | Nº de filas | Notas |
|---|---|---|---|
| Repetidas dentro de train | 342 | 855 | Texto normalizado con `normalize()`. Los folds las agrupan. |
| Repetidas dentro de test | 31 | | |
| Repetidas entre train y test | 151 | 172 de test / 299 de train | P. ej. «qué hora es en valencia», «prepárame una taza de café». |
| Repetidas en train con intents distintos | 31 | 84 | «apaga las luces» (lightoff ×7, lightdim ×2, lightup), «buenas noches» (mute, greet, lightoff), «bien» (calendar_query/set). Ruido de etiqueta irreducible. |

Casos: repetidas dentro de train, repetidas entre train y test, repetidas con intents distintos.

### Pares de intents confundibles

| Intent A | Intent B | Evidencia | Notas |
|---|---|---|---|
| `general_quirky` | `qa_factoid` | 134 confusiones | TF-IDF palabras + LR rápido (StratifiedKFold 5, sólo EDA), acc 0,8141 |
| `calendar_query` | `calendar_set` | 80 | mismo escenario |
| `play_music` | `play_radio` | 51 | |
| `calendar_query` | `general_quirky` | 49 | |
| `general_quirky` | `news_query` | 48 | |
| `news_query` | `qa_factoid` | 44 | |
| `calendar_remove` | `calendar_set` | 37 | |
| `transport_query` | `transport_ticket` | 36 | |
| `iot_hue_lightoff` / `lightdim` / `lightup` | | por nombre y repetidas | |

`general_quirky` es el cajón de sastre: participa en 4 de los 10 pares más confundidos.

## Validación adversaria

TF-IDF + LogisticRegression distinguiendo train de test, AUC con CV. Un AUC ≈ 0,5 significa que train y test se
parecen y que los folds aleatorios imitan al LB.

| Fecha | Representación | AUC (media ± desv.) | Conclusión |
|---|---|---|---|
| 04-12-2026 | TF-IDF palabras 1-2 + LR | 0,5150 ± 0,0135 | train y test se parecen |
| 04-12-2026 | TF-IDF char_wb 2-5 + LR | 0,5192 ± 0,0115 | train y test se parecen; la CV debe imitar al LB |

## Folds

`StratifiedGroupKFold` de 5, semilla 42, estratificado por `intent` y agrupado por texto normalizado. Se generan una
vez en `data/folds/` (`folds.csv` + `manifest.json`). Si el hash cambia, las filas previas de `EXPERIMENTS.md` dejan de
ser comparables.

| Fecha | Hash | Filas | Filas por fold | Notas |
|---|---|---|---|---|
| 04-12-2026 | `085938c55b80b0d677be3160b1ed8312a3b92ea6bc8293d3a67d20326599e5d5` | 13 547 | 2709 / 2711 / 2708 / 2710 / 2709 | 13 034 grupos; 0 grupos partidos entre folds; los 60 intents en los 5 folds. Generados con `uv run python -m intents.folds`. |

## Métrica

Accuracy: proporción de filas de test con el intent correcto.

Suelos de referencia (CV OOF):

| Referencia | CV OOF | Notas |
|---|---|---|
| Clase mayoritaria (`calendar_set`) | 0,0695 | 0,0695 ± 0,0002; equivale a `sample_submission.csv` |
| Aleatorio estratificado | 0,0314 | 0,0314 ± 0,0026 |
| TF-IDF palabras + LR | ver `tfidf_lr_word` en `EXPERIMENTS.md` | línea base F1 |

## Preentrenados

Sólo públicos y gratuitos. Se registran aquí **antes** de usarlos.

| Nombre exacto en HF | Licencia | Cita | Uso | Fecha de alta |
|---|---|---|---|---|

## Dudas para el profesor

Lo dudoso no se descarta: se apunta aquí y **no entra en un envío** hasta que esté resuelto.

| Fecha | Duda | Estado | Respuesta |
|---|---|---|---|
| 04-12-2026 | Texto literal de las reglas: límite de envíos por día y nº de envíos finales seleccionables (la página da 404 sin sesión). | abierta | |
| 04-12-2026 | 151 frases de test (172 filas) aparecen tal cual en train. ¿Se permite una regla explícita de búsqueda (copiar el intent de train) además de lo que el modelo aprenda solo? | abierta | |
| 04-12-2026 | ¿Se puede usar la columna `escenario` de train (sólo está en train) como objetivo auxiliar o para un modelo jerárquico? | abierta | |
| 04-12-2026 | ¿Se permiten encoders preentrenados que pudieran haber visto MASSIVE durante su entrenamiento? | abierta | |
