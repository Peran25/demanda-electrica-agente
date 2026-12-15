#!/usr/bin/env bash
# Regenera el PDF del informe desde docs/INFORME_PROYECTO.md (requiere pandoc y wkhtmltopdf).
# Uso desde la raíz del repo: bash docs/informe/generar_pdf.sh  (en Windows sin pandoc: python docs/informe/generar_pdf.py)
set -euo pipefail
cd "$(dirname "$0")/.."
pandoc INFORME_PROYECTO.md -s --embed-resources --css informe/estilo.css --metadata pagetitle="Informe" -o informe/informe.html
wkhtmltopdf --enable-local-file-access --encoding utf-8 -s A4 -T 16mm -B 16mm -L 16mm -R 16mm \
  --footer-center "[page] / [topage]" --footer-font-size 8 informe/informe.html Alcantarilla_Peran_Jaime_FinEvalIA.pdf
rm -f informe/informe.html
echo "PDF generado: docs/Alcantarilla_Peran_Jaime_FinEvalIA.pdf"
