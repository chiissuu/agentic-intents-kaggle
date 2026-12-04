#!/usr/bin/env python3
"""Hook PreToolUse (Bash): bloquea `kaggle competitions submit` si falta algo.

Comprueba, sólo para comandos que contienen «competitions submit»:
  1. el fichero de -f/--file está en submissions/ y existe;
  2. su nombre (sin .csv) tiene una fila «| <exp> |» en EXPERIMENTS.md;
  3. el mensaje de -m/--message contiene «CV <número>».

Salida: 0 deja pasar; 2 bloquea y el motivo (stderr) le llega al modelo.
Si el hook no puede analizar un envío, lo bloquea (falla cerrado).
"""
import json
import os
import re
import shlex
import sys

SUBMIT_RE = re.compile(r"competitions\s+submit\b")
CV_RE = re.compile(r"\bCV\s+\d+(?:[.,]\d+)?")


def block(motivos):
    sys.stderr.write("guard_submit: envío bloqueado.\n")
    for m in motivos:
        sys.stderr.write(f"  - {m}\n")
    sys.exit(2)


def option(tokens, short, long_):
    """Valor de -f / --file / --file=valor tras «submit». None si no aparece."""
    for i, tok in enumerate(tokens):
        if tok in (short, long_):
            return tokens[i + 1] if i + 1 < len(tokens) else ""
        if tok.startswith(long_ + "="):
            return tok.split("=", 1)[1]
        if tok.startswith(short) and len(tok) > len(short) and not tok.startswith("--"):
            return tok[len(short):]
    return None


def check(command, cwd, project_dir):
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError as e:
        return [f"no se puede analizar el comando ({e})"]

    # Sólo los argumentos que siguen a «submit».
    idx = next((i for i in range(len(tokens) - 1)
                if tokens[i] == "competitions" and tokens[i + 1] == "submit"), None)
    if idx is None:
        return ["el comando parece un envío pero no se reconoce «competitions submit»"]
    args = tokens[idx + 2:]

    motivos = []

    # 1. Fichero en submissions/ y existente.
    fichero = option(args, "-f", "--file")
    exp = None
    if not fichero:
        motivos.append("falta el fichero del envío (-f submissions/<exp>.csv)")
    else:
        ruta = os.path.realpath(os.path.join(cwd, fichero))
        subs = os.path.realpath(os.path.join(project_dir, "submissions"))
        try:
            dentro = os.path.commonpath([ruta, subs]) == subs and ruta != subs
        except ValueError:  # p. ej., otra unidad en Windows
            dentro = False
        if not dentro:
            motivos.append(f"el fichero «{fichero}» no está en submissions/")
        elif not os.path.isfile(ruta):
            motivos.append(f"el fichero «{fichero}» no existe")
        nombre = os.path.basename(fichero)
        if not nombre.lower().endswith(".csv"):
            motivos.append(f"el fichero «{nombre}» no es un .csv")
        else:
            exp = nombre[:-4]

    # 2. Fila del experimento en EXPERIMENTS.md.
    if exp:
        experiments = os.path.join(project_dir, "EXPERIMENTS.md")
        try:
            with open(experiments, encoding="utf-8") as fh:
                texto = fh.read()
        except OSError:
            motivos.append("no se puede leer EXPERIMENTS.md")
        else:
            fila = re.compile(r"\|\s*`?" + re.escape(exp) + r"`?\s*\|")
            if not fila.search(texto):
                motivos.append(f"el experimento «{exp}» no tiene fila «| {exp} |» en EXPERIMENTS.md")

    # 3. «CV <número>» en el mensaje.
    mensaje = option(args, "-m", "--message")
    if not mensaje:
        motivos.append("falta el mensaje del envío (-m \"<exp> | CV <valor> | <commit>\")")
    elif not CV_RE.search(mensaje):
        motivos.append(f"el mensaje «{mensaje}» no contiene «CV <número>»")

    return motivos


def main():
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except ValueError:
        if SUBMIT_RE.search(raw):
            block(["la entrada del hook no es JSON válido"])
        sys.exit(0)

    command = (data.get("tool_input") or {}).get("command") or ""
    if not SUBMIT_RE.search(command):
        sys.exit(0)

    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd()
    cwd = data.get("cwd") or project_dir
    try:
        motivos = check(command, cwd, project_dir)
    except Exception as e:  # falla cerrado
        motivos = [f"error interno del hook: {e!r}"]
    if motivos:
        block(motivos)
    sys.exit(0)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except AttributeError:
            pass
    main()
