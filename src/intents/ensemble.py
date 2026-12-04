"""Ensemble de experimentos ya entrenados, con CV anidada sobre los folds congelados.

    uv run python -m intents.ensemble exp1 exp2 [exp3 ...] [--name NOMBRE] [--force]

Métodos:
- mean: media simple de probabilidades (sin parámetros que ajustar).
- hill: hill climbing de Caruana (selección voraz con reemplazo que maximiza accuracy).
- stack: stacking con LogisticRegression sobre log-probabilidades OOF.

CV anidada: para puntuar el fold k, los pesos (hill) o el juez (stack) se ajustan sólo con las OOF de los otros
folds. El modelo final (pesos o juez para test) se ajusta con todas las OOF.
Nota: las OOF de entrada de cada fold j salen de modelos base que vieron el fold k (j != k). Es el stacking OOF
estándar; su sesgo optimista es pequeño frente al de ajustar pesos y evaluar con las mismas filas.

Guarda el mejor método como experimento nuevo en data/preds/<nombre>/ e imprime los errores comunes por pares.
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config
from .data import ids_digest, labels, load_test, load_train
from .folds import current_hash, load_folds
from .metric import summarize
from .models import align_proba
from .train import experiment_row


def load_exp(exp: str) -> tuple[dict, np.ndarray, np.ndarray]:
    d = config.PREDS_DIR / config.check_exp_name(exp)
    if not (d / "meta.json").exists():
        raise SystemExit(f"no existe el experimento {exp} ({d})")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return meta, np.load(d / "oof.npy").astype(np.float64), np.load(d / "test.npy").astype(np.float64)


def check_compatible(
    metas: list[dict],
    folds_hash: str,
    labs: list[str],
    train_digest: str,
    test_digest: str,
    oofs: list[np.ndarray] | None = None,
    tests: list[np.ndarray] | None = None,
) -> None:
    """Todos los miembros deben usar los folds vigentes, las mismas columnas y el orden de filas de los train.csv y
    test.csv actuales; si no, las OOF se compararían fila a fila con etiquetas de otras filas."""
    problems = []
    for i, m in enumerate(metas):
        if m["folds_hash"] != folds_hash:
            problems.append(f"{m['exp']}: hash de folds {m['folds_hash'][:12]} distinto del vigente {folds_hash[:12]}")
        if m["labels"] != labs:
            problems.append(f"{m['exp']}: columnas de probabilidad en otro orden o con otros intents")
        if m["train_ids_digest"] != train_digest:
            problems.append(f"{m['exp']}: sus OOF no siguen el orden de filas del train.csv actual")
        if m["test_ids_digest"] != test_digest:
            problems.append(f"{m['exp']}: sus predicciones de test no siguen el orden de filas del test.csv actual")
        if oofs is not None and oofs[i].shape != (m["n_train"], len(labs)):
            problems.append(
                f"{m['exp']}: oof.npy tiene forma {oofs[i].shape}, se esperaba ({m['n_train']}, {len(labs)})"
            )
        if tests is not None and tests[i].shape != (m["n_test"], len(labs)):
            problems.append(
                f"{m['exp']}: test.npy tiene forma {tests[i].shape}, se esperaba ({m['n_test']}, {len(labs)})"
            )
        if (oofs is not None and not np.isfinite(oofs[i]).all()) or (
            tests is not None and not np.isfinite(tests[i]).all()
        ):
            problems.append(f"{m['exp']}: hay probabilidades no finitas (NaN o infinito)")
    if problems:
        raise SystemExit("experimentos incompatibles:\n  - " + "\n  - ".join(problems))


def _acc(proba: np.ndarray, y_idx: np.ndarray) -> float:
    return float(np.mean(proba.argmax(1) == y_idx))


def blend(probas: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    return sum(w * p for w, p in zip(weights, probas, strict=True) if w > 0)


def hill_climb(oofs: list[np.ndarray], y_idx: np.ndarray, rows: np.ndarray, n_iter: int = 50) -> np.ndarray:
    """Pesos de Caruana ajustados sólo con `rows`: empieza por el mejor modelo y añade (con reemplazo) el que más
    sube la accuracy de la media; para cuando ninguno la mejora."""
    parts = [o[rows] for o in oofs]
    y = y_idx[rows]
    scores = [_acc(p, y) for p in parts]
    chosen = [int(np.argmax(scores))]
    current, best = parts[chosen[0]].copy(), max(scores)
    for _ in range(n_iter):
        n = len(chosen)
        cand = [_acc((current * n + p) / (n + 1), y) for p in parts]
        j = int(np.argmax(cand))
        if cand[j] <= best:
            break
        chosen.append(j)
        current, best = (current * n + parts[j]) / (n + 1), cand[j]
    return np.bincount(chosen, minlength=len(oofs)) / len(chosen)


def _stack_features(probas: list[np.ndarray]) -> np.ndarray:
    return np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in probas])


def _stacker() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=3000)


def run_methods(oofs, tests, y_idx, folds, labs):
    """Devuelve, por método: OOF anidada, predicción de test y parámetros finales."""
    n_labels = len(labs)
    label_idx = np.arange(n_labels)
    results = {}

    # mean
    w = np.full(len(oofs), 1 / len(oofs))
    results["mean"] = (blend(oofs, w), blend(tests, w), {"weights": w.tolist()})

    # hill (CV anidada)
    nested = np.zeros_like(oofs[0])
    for k in np.unique(folds):
        wk = hill_climb(oofs, y_idx, folds != k)
        nested[folds == k] = blend([o[folds == k] for o in oofs], wk)
    w = hill_climb(oofs, y_idx, np.ones(len(y_idx), dtype=bool))
    results["hill"] = (nested, blend(tests, w), {"weights": w.tolist()})

    # stack (CV anidada)
    f_oof, f_test = _stack_features(oofs), _stack_features(tests)
    nested = np.zeros_like(oofs[0])
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        clf = _stacker().fit(f_oof[tr], y_idx[tr])
        nested[va] = align_proba(clf.predict_proba(f_oof[va]), clf.classes_, label_idx.tolist())
    clf = _stacker().fit(f_oof, y_idx)
    test_proba = align_proba(clf.predict_proba(f_test), clf.classes_, label_idx.tolist())
    results["stack"] = (nested, test_proba, {"C": 1.0, "features": "log-proba OOF concatenadas"})
    return results


def pairwise_report(names: list[str], oofs: list[np.ndarray], y_idx: np.ndarray) -> list[dict]:
    """Por pares: correlación de probabilidades, errores comunes y accuracy de la media frente al mejor."""
    rows = []
    for a, b in combinations(range(len(names)), 2):
        wrong_a = oofs[a].argmax(1) != y_idx
        wrong_b = oofs[b].argmax(1) != y_idx
        acc_a, acc_b = 1 - wrong_a.mean(), 1 - wrong_b.mean()
        rows.append(
            {
                "a": names[a],
                "b": names[b],
                "corr": float(np.corrcoef(oofs[a].ravel(), oofs[b].ravel())[0, 1]),
                "both_wrong": float((wrong_a & wrong_b).mean()),
                "only_a_wrong": float((wrong_a & ~wrong_b).mean()),
                "only_b_wrong": float((~wrong_a & wrong_b).mean()),
                "acc_mean": _acc((oofs[a] + oofs[b]) / 2, y_idx),
                "gain_vs_best": _acc((oofs[a] + oofs[b]) / 2, y_idx) - max(acc_a, acc_b),
            }
        )
    return rows


def run(exps: list[str], name: str | None = None, force: bool = False) -> dict:
    if len(exps) < 2:
        raise SystemExit("un ensemble necesita al menos 2 experimentos")
    if len(set(exps)) != len(exps):
        raise SystemExit("hay experimentos repetidos")
    train = load_train()
    labs = labels(train)
    folds = load_folds(train)
    folds_hash = current_hash()
    y_idx = np.searchsorted(np.asarray(labs), train[config.TARGET_COL].to_numpy())
    y = train[config.TARGET_COL].to_numpy()

    loaded = [load_exp(e) for e in exps]
    metas = [m for m, _, _ in loaded]
    oofs = [o for _, o, _ in loaded]
    tests = [t for _, _, t in loaded]
    train_digest = ids_digest(train[config.ID_COL])
    test_digest = ids_digest(load_test()[config.ID_COL])
    check_compatible(metas, folds_hash, labs, train_digest, test_digest, oofs, tests)

    t0 = time.perf_counter()
    results = run_methods(oofs, tests, y_idx, folds, labs)
    elapsed = time.perf_counter() - t0
    scores = {m: summarize(y, np.asarray(labs)[r[0].argmax(1)], folds) for m, r in results.items()}
    best = max(scores, key=lambda m: scores[m]["cv"])

    print("Miembros:")
    for m in metas:
        print(f"  {m['exp']:<28} CV {m['cv']:.4f}")
    print("\nErrores comunes por pares (fracción de filas de train):")
    print(f"  {'A':<22} {'B':<22} {'corr':>6} {'ambos':>7} {'sólo A':>7} {'sólo B':>7} {'media':>7} {'ganancia':>9}")
    for r in pairwise_report(exps, oofs, y_idx):
        print(
            f"  {r['a']:<22} {r['b']:<22} {r['corr']:6.3f} {r['both_wrong']:7.4f} {r['only_a_wrong']:7.4f} "
            f"{r['only_b_wrong']:7.4f} {r['acc_mean']:7.4f} {r['gain_vs_best']:+9.4f}"
        )
    print("\nMétodos (CV anidada):")
    for m, s in scores.items():
        print(f"  {m:<6} CV {s['cv']:.4f} | media {s['mean']:.4f} ± {s['std']:.4f}{'   <- mejor' if m == best else ''}")

    best_member = max(m["cv"] for m in metas)
    nested_oof, test_proba, params = results[best]
    wrong_ens = nested_oof.argmax(1) != y_idx
    print(
        f"\nMejor: {best}, CV {scores[best]['cv']:.4f} ({scores[best]['cv'] - best_member:+.4f} sobre el mejor "
        f"miembro). Filas que falla el ensemble: {wrong_ens.mean():.4f}; que fallan todos los miembros: "
        f"{np.all([o.argmax(1) != y_idx for o in oofs], axis=0).mean():.4f}"
    )

    if name is None:
        name = f"ens_{best}_{len(exps)}m_{hashlib.sha256('+'.join(exps).encode()).hexdigest()[:6]}"
    name = config.check_exp_name(name)
    out = config.PREDS_DIR / name
    if (out / "meta.json").exists() and not force:
        raise SystemExit(f"ya existe {out}; usa otro --name o --force")

    meta = {
        "exp": name,
        "kind": "ensemble",
        "model": f"ensemble:{best}",
        "members": exps,
        "members_text": f"{best}: " + " + ".join(exps),
        "method": best,
        "params": json.dumps(params, ensure_ascii=False),
        "method_scores": {m: s["cv"] for m, s in scores.items()},
        "labels": labs,
        "folds_hash": folds_hash,
        "n_folds": config.N_FOLDS,
        **scores[best],
        "time_s": round(elapsed, 1),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_train": metas[0]["n_train"],
        "n_test": metas[0]["n_test"],
        "train_ids_digest": metas[0]["train_ids_digest"],
        "test_ids_digest": metas[0]["test_ids_digest"],
        "command": " ".join(["python -m intents.ensemble", *sys.argv[1:]]),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", nested_oof.astype(np.float32))
    np.save(out / "test.npy", test_proba.astype(np.float32))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nGuardado como {name}.\nFila para EXPERIMENTS.md:\n" + experiment_row(meta))
    return meta


def main(argv=None) -> None:
    config.utf8_output()
    parser = argparse.ArgumentParser(description="Ensemble con CV anidada de experimentos ya entrenados.")
    parser.add_argument("exps", nargs="+", help="experimentos de data/preds/")
    parser.add_argument("--name", help="nombre del experimento resultante")
    parser.add_argument("--force", action="store_true", help="sobrescribe data/preds/<name>/ si existe")
    args = parser.parse_args(argv)
    run(args.exps, args.name, args.force)


if __name__ == "__main__":
    main()
