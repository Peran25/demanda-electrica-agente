# -*- coding: utf-8 -*-
"""Genera el PDF del informe en Windows sin pandoc: Markdown -> HTML (conversor mínimo) -> PDF con Edge o Chrome.

Uso desde la raíz del repo:  python docs/informe/generar_pdf.py
Cubre la sintaxis que usa docs/INFORME_PROYECTO.md: cabecera YAML, títulos, tablas, listas, bloques de código,
imágenes con {width=..}, negrita, cursiva y código en línea. (En Linux/Mac sigue sirviendo generar_pdf.sh.)
"""
import html
import re
import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
MD = DOCS / "INFORME_PROYECTO.md"
CSS = DOCS / "informe" / "estilo.css"
HTML = DOCS / "informe" / "informe.html"
PDF = DOCS / "Alcantarilla_Peran_Jaime_FinEvalIA.pdf"
NAVEGADORES = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
               r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
               r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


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
    out = ['<header id="title-block-header">',
           f'<h1 class="title">{html.escape(meta.get("title", ""))}</h1>',
           f'<p class="subtitle">{html.escape(meta.get("subtitle", ""))}</p>',
           f'<p class="author">{html.escape(meta.get("author", ""))}</p></header>']
    lineas, i = texto.splitlines(), 0
    while i < len(lineas):
        ln = lineas[i]
        if ln.startswith("```"):
            j = i + 1
            while not lineas[j].startswith("```"):
                j += 1
            out.append("<pre>" + html.escape("\n".join(lineas[i + 1:j])) + "</pre>")
            i = j + 1
        elif m := re.match(r"(#{1,3}) (.*)", ln):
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
        elif re.match(r"(\d+\.|-) ", ln):
            ordenada = ln[0].isdigit()
            items = []
            while i < len(lineas) and re.match(r"(\d+\.|-) ", lineas[i]):
                items.append(re.sub(r"^(\d+\.|-) ", "", lineas[i])); i += 1
                while i < len(lineas) and lineas[i].startswith("   ") and lineas[i].strip():
                    items[-1] += " " + lineas[i].strip(); i += 1
            tag = "ol" if ordenada else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{en_linea(x)}</li>" for x in items) + f"</{tag}>")
        elif not ln.strip():
            i += 1
        else:
            parrafo = []
            while i < len(lineas) and lineas[i].strip() and not re.match(r"(#|\||```|!\[|\d+\. |- )", lineas[i]):
                parrafo.append(lineas[i].strip()); i += 1
            out.append(f"<p>{en_linea(' '.join(parrafo))}</p>")
    estilo = CSS.read_text(encoding="utf-8") + "\n@page { size: A4; margin: 16mm; }"
    return (f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>{html.escape(meta.get("title", ""))}</title>'
            f"<style>{estilo}</style></head><body>{''.join(out)}</body></html>")


if __name__ == "__main__":
    HTML.write_text(convertir(MD.read_text(encoding="utf-8")), encoding="utf-8")
    nav = next(p for p in NAVEGADORES if Path(p).exists())
    subprocess.run([nav, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={PDF}",
                    HTML.as_uri()], check=True, capture_output=True)
    HTML.unlink()
    print(f"PDF generado: {PDF}")
