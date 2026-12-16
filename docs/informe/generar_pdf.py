# -*- coding: utf-8 -*-
"""Genera el PDF del informe en Windows sin pandoc: Markdown -> HTML (conversor mínimo) -> PDF con Chrome o Edge.

Uso desde la raíz del repo:
    python docs/informe/generar_pdf.py                  -> informe (docs/Alcantarilla_Peran_Jaime_FinEvalIA.pdf)
    python docs/informe/generar_pdf.py --todos          -> informe + DECISIONES.pdf + MEDICION.pdf
Cubre la sintaxis de los documentos de docs/: cabecera YAML, títulos, tablas, listas (también anidadas), citas,
separadores, bloques de código, imágenes con {width=..}, negrita, cursiva y código en línea.
(En Linux/Mac sigue sirviendo generar_pdf.sh para el informe.)
"""
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
MD = DOCS / "INFORME_PROYECTO.md"
CSS = DOCS / "informe" / "estilo.css"
HTML = DOCS / "informe" / "informe.html"
PDF = DOCS / "Alcantarilla_Peran_Jaime_FinEvalIA.pdf"
# Chrome primero: Edge headless a veces no escribe el PDF si hay ventanas de Edge abiertas.
NAVEGADORES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
               r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
               r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


def en_linea(t: str) -> str:
    codigos = []
    t = re.sub(r"`([^`]+)`", lambda m: codigos.append(m.group(1)) or f"\x00{len(codigos) - 1}\x00", t)
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{html.escape(codigos[int(m.group(1))])}</code>", t)


def celdas(fila: str) -> list[str]:
    return [c.strip() for c in fila.strip().strip("|").split("|")]


def convertir(texto: str) -> str:
    meta = {}
    if texto.startswith("---"):
        cab, texto = texto[3:].split("\n---", 1)
        for ln in cab.strip().splitlines():
            k, v = ln.split(":", 1)
            meta[k.strip()] = v.strip().strip('"')
    out = []
    if meta:
        out = ['<header id="title-block-header">',
               f'<h1 class="title">{html.escape(meta.get("title", ""))}</h1>',
               f'<p class="subtitle">{html.escape(meta.get("subtitle", ""))}</p>',
               f'<p class="author">{html.escape(meta.get("author", ""))}</p></header>']
    else:
        m = re.match(r"\s*# (.*)", texto)
        meta["title"] = m.group(1) if m else ""
    lineas, i = texto.splitlines(), 0
    while i < len(lineas):
        ln = lineas[i]
        if ln.startswith("```"):
            j = i + 1
            while not lineas[j].startswith("```"):
                j += 1
            out.append("<pre>" + html.escape("\n".join(lineas[i + 1:j])) + "</pre>")
            i = j + 1
        elif re.fullmatch(r"-{3,}\s*", ln):
            out.append("<hr>")
            i += 1
        elif ln.startswith(">"):
            cita = []
            while i < len(lineas) and lineas[i].startswith(">"):
                cita.append(lineas[i].lstrip("> ").strip()); i += 1
            out.append(f"<blockquote>{en_linea(' '.join(cita))}</blockquote>")
        elif m := re.match(r"(#{1,4}) (.*)", ln):
            n = len(m.group(1))
            out.append(f"<h{n}>{en_linea(m.group(2))}</h{n}>")
            i += 1
        elif m := re.match(r"!\[(.*?)\]\((.*?)\)(\{width=(.*?)\})?", ln):
            ancho = m.group(4) or "100%"
            out.append(f'<figure><img src="{(DOCS / m.group(2)).as_uri()}" style="width:{ancho}">'
                       f"<figcaption>{en_linea(m.group(1))}</figcaption></figure>")
            i += 1
        elif ln.startswith("|"):
            filas = []
            while i < len(lineas) and lineas[i].startswith("|"):
                filas.append(lineas[i]); i += 1
            cab, cuerpo = celdas(filas[0]), [celdas(f) for f in filas[2:]]
            out.append("<table><thead><tr>" + "".join(f"<th>{en_linea(c)}</th>" for c in cab) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{en_linea(c)}</td>" for c in f) + "</tr>" for f in cuerpo)
                       + "</tbody></table>")
        elif re.match(r" *(\d+\.|-) ", ln):
            ordenada = ln.lstrip()[0].isdigit()
            items = []  # (nivel, texto)
            while i < len(lineas) and re.match(r" *(\d+\.|-) ", lineas[i]):
                nivel = 1 if lineas[i].startswith("  ") else 0
                items.append([nivel, re.sub(r"^ *(\d+\.|-) ", "", lineas[i])]); i += 1
                while (i < len(lineas) and lineas[i].startswith("   ") and lineas[i].strip()
                       and not re.match(r" *(\d+\.|-) ", lineas[i])):
                    items[-1][1] += " " + lineas[i].strip(); i += 1
            tag = "ol" if ordenada else "ul"
            h, abierta = f"<{tag}>", False
            for nivel, x in items:
                if nivel and not abierta:
                    h, abierta = h + "<ul>", True
                elif not nivel and abierta:
                    h, abierta = h + "</ul>", False
                h += f"<li>{en_linea(x)}</li>"
            out.append(h + ("</ul>" if abierta else "") + f"</{tag}>")
        elif not ln.strip():
            i += 1
        else:
            parrafo = []
            while i < len(lineas) and lineas[i].strip() and not re.match(r"(#|\||```|!\[|>| *\d+\. | *- |-{3,})", lineas[i]):
                parrafo.append(lineas[i].strip()); i += 1
            out.append(f"<p>{en_linea(' '.join(parrafo))}</p>")
    estilo = CSS.read_text(encoding="utf-8") + (
        "\n@page { size: A4; margin: 16mm; }"
        "\nblockquote { border-left: 3px solid #9dc8f7; background: #f5f9fe; margin: 8px 0; padding: 4px 10px; }"
        "\nhr { border: none; border-top: 1px solid #e7e7e7; margin: 14px 0; }"
        "\nh4 { font-size: 11pt; margin-top: 12px; } ul ul { margin-top: 2px; }")
    return (f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>{html.escape(meta.get("title", ""))}</title>'
            f"<style>{estilo}</style></head><body>{''.join(out)}</body></html>")


def generar(md: Path, pdf: Path) -> None:
    HTML.write_text(convertir(md.read_text(encoding="utf-8")), encoding="utf-8")
    nav = next(p for p in NAVEGADORES if Path(p).exists())
    antes = pdf.stat().st_mtime if pdf.exists() else 0
    with tempfile.TemporaryDirectory() as perfil:  # perfil propio: si el navegador ya está abierto, no se engancha a él
        subprocess.run([nav, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={perfil}",
                        f"--print-to-pdf={pdf}", HTML.as_uri()], check=True, capture_output=True)
    HTML.unlink()
    if not pdf.exists() or pdf.stat().st_mtime <= antes:
        sys.exit(f"ERROR: el navegador no generó {pdf}")
    print(f"PDF generado: {pdf}")


if __name__ == "__main__":
    generar(MD, PDF)
    if "--todos" in sys.argv:
        for nombre in ("DECISIONES", "MEDICION"):
            generar(DOCS / f"{nombre}.md", DOCS / f"{nombre}.pdf")
