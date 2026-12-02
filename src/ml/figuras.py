"""Figuras del documento de medición (se guardan en docs/figuras/)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURAS_DIR  # noqa: E402

AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TINTA, TINTA_SUAVE, REJILLA = "#1f1f1f", "#5c5c5c", "#e7e7e7"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TINTA,
    "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "axes.grid": True,
    "grid.color": REJILLA, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 130,
})


def _guardar(fig, nombre: str):
    FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURAS_DIR / nombre, bbox_inches="tight")
    plt.close(fig)


def matriz_confusion(cm, etiquetas, titulo: str, nombre: str):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(1.3 * len(etiquetas) + 2.2, 1.1 * len(etiquetas) + 1.6))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(len(etiquetas)), etiquetas)
    ax.set_yticks(range(len(etiquetas)), etiquetas)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(titulo, color=TINTA, fontsize=10)
    umbral = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", "."), ha="center", va="center",
                    color="white" if cm[i, j] > umbral else TINTA, fontsize=10)
    _guardar(fig, nombre)


def real_vs_predicho(test: pd.DataFrame, modelo: str, horizonte: str, anio: int):
    """Una semana de invierno con el pico del año y una semana de verano."""
    t = test.copy()
    t["ts"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
    semanas = [("Semana de enero (incluye el pico de 2024)", f"{anio}-01-08", f"{anio}-01-15"),
               ("Semana de julio", f"{anio}-07-15", f"{anio}-07-22")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharey=True)
    for ax, (tit, ini, fin) in zip(axes, semanas):
        s = t[(t["ts"] >= ini) & (t["ts"] < fin)]
        ax.plot(s["ts"], s["demanda_real"], color=AZUL, lw=2, label="Real")
        ax.plot(s["ts"], s["pred"], color=NARANJA, lw=2, ls="--", label=f"Predicho ({modelo})")
        ax.set_title(tit, color=TINTA, fontsize=10, loc="left")
        ax.set_ylabel("MW")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(f"Demanda real vs. predicha, test {anio}, horizonte {horizonte}", fontsize=11)
    _guardar(fig, f"regresion_real_vs_predicho_{horizonte}.png")


def curva_temperatura(train_diario, test_diario, ajustes: dict):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.scatter(train_diario["temp"], train_diario["demanda"], s=8, color="#9dc8f7",
               label="Días laborables 2021-2023", zorder=1)
    ax.scatter(test_diario["temp"], test_diario["demanda"], s=8, color="#c2c2c2",
               label="Días laborables 2024 (test)", zorder=1)
    xs = pd.DataFrame({"temp": np.linspace(train_diario["temp"].min(), train_diario["temp"].max(), 200)})
    colores = {"lineal": TINTA_SUAVE, "polinomica_g2": AZUL, "polinomica_g3": NARANJA}
    estilos = {"lineal": ":", "polinomica_g2": "-", "polinomica_g3": "--"}
    for nombre, m in ajustes.items():
        ax.plot(xs["temp"], m.predict(xs), lw=2, color=colores[nombre], ls=estilos[nombre],
                label=nombre.replace("_g", " grado "), zorder=3)
    ax.set_xlabel("Temperatura media diaria (°C)")
    ax.set_ylabel("Demanda media diaria (MW)")
    ax.set_title("Relación en U entre temperatura y demanda", color=TINTA, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _guardar(fig, "regresion_temperatura_U.png")


def barras_metrica(nombres, valores, titulo: str, eje: str, nombre: str, destacar: str | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(nombres) + 1.3))
    colores = [NARANJA if n == destacar else AZUL for n in nombres]
    ax.barh(nombres, valores, color=colores, height=0.6)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(eje)
    ax.set_title(titulo, color=TINTA, fontsize=10, loc="left")
    for i, v in enumerate(valores):
        ax.text(v, i, f" {v:,.3f}".replace(",", "X").replace(".", ",").replace("X", "."),
                va="center", fontsize=8, color=TINTA)
    _guardar(fig, nombre)


def curva_umbral(filas: list[dict], umbral_elegido: float, nombre: str):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    u = [f["umbral"] for f in filas]
    for clave, color, ls in (("precision", AZUL, "-"), ("recall", NARANJA, "--"), ("f1", AQUA, "-")):
        ax.plot(u, [f[clave] for f in filas], color=color, ls=ls, lw=2, label=clave)
    ax.axvline(umbral_elegido, color=TINTA_SUAVE, lw=1, ls=":")
    ax.text(umbral_elegido, 0.02, f" umbral elegido = {umbral_elegido:.2f}", color=TINTA_SUAVE, fontsize=8)
    ax.set_xlabel("Umbral de probabilidad")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision, recall y F1 en validación (2023) según el umbral", color=TINTA,
                 fontsize=10, loc="left")
    ax.legend(frameon=False)
    _guardar(fig, nombre)
