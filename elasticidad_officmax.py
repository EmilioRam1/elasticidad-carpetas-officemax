# -*- coding: utf-8 -*-
"""
Elasticidad Precio - OfficeMax | Categoria: CARPETAS
======================================================
MODELO 1 (simple): log(unidades+1) = alpha + beta * log(precio_real)
  - Mensual    : una regresion por SKU usando todos los meses disponibles
  - Trimestral : ventana deslizante de 3 meses, avanzando 1 mes a la vez
  - Semestral  : ventana deslizante de 6 meses, avanzando 1 mes a la vez

MODELO 2 (extendido): agrega dummies de tienda, mes, flag premium, promocion
  log(unidades+1) = alpha + beta*log(precio) + delta*tienda
                  + omega*mes + gamma*SKU_premium + epsilon*promocion + ...
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
from sklearn.preprocessing import OneHotEncoder
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import warnings, os, glob

warnings.filterwarnings("ignore")

# ── Rutas ─────────────────────────────────────────────────────────────────────
BASE    = r"C:\Users\ramir\OneDrive\Escritorio\datos_officmax"
DESKTOP = r"C:\Users\ramir\OneDrive\Escritorio"
OUT_XL  = os.path.join(DESKTOP, "Elasticidad_CARPETAS.xlsx")
OUT_PDF = os.path.join(DESKTOP, "Elasticidad_CARPETAS.pdf")
MIN_OBS = 3   # minimo de observaciones para correr OLS

def find(base, pat):
    m = glob.glob(os.path.join(base, pat))
    if not m: raise FileNotFoundError(f"No encontrado: {pat}")
    return m[0]

# ── 1. Carga y merge ──────────────────────────────────────────────────────────
print("Cargando datos...")
ventas   = pd.read_csv(find(BASE,"Ventas_OfficeMax.csv"),  encoding="latin-1", low_memory=False)
catalogo = pd.read_csv(find(BASE,"Cat*.csv"),              encoding="latin-1", low_memory=False)
precios  = pd.read_csv(find(BASE,"Precios_de_Productos.csv"), encoding="latin-1")

for d in [ventas, catalogo, precios]:
    d["prod_nbr"] = d["prod_nbr"].astype(str).str.strip()

cat_slim  = catalogo[["prod_nbr","prod_nm","dept_nm","subdept_nm","class_nm",
                       "marca_fabricante","tipo_marca"]].drop_duplicates("prod_nbr")
prec_slim = precios[["prod_nbr","Precio_Unitario"]].rename(
            columns={"Precio_Unitario":"precio_catalogo"})

ventas["tran_date"]     = pd.to_datetime(ventas["tran_date"], errors="coerce")
ventas["qty"]           = pd.to_numeric(ventas["qty"],           errors="coerce")
ventas["venta_con_iva"] = pd.to_numeric(ventas["venta_con_iva"], errors="coerce")
ventas["margen"]        = pd.to_numeric(ventas["margen"],        errors="coerce")
ventas = ventas[(ventas["qty"] > 0) & (ventas["venta_con_iva"] > 0)].copy()
ventas["precio_tx"] = ventas["venta_con_iva"] / ventas["qty"]
ventas["mes"]       = ventas["tran_date"].dt.to_period("M")
ventas["mes_num"]   = ventas["mes"].apply(lambda x: x.ordinal)

df = (ventas
      .merge(cat_slim,  on="prod_nbr", how="left", suffixes=("","_cat"))
      .merge(prec_slim, on="prod_nbr", how="left"))

# ── 2. Filtrar CARPETAS ───────────────────────────────────────────────────────
carp = df[df["dept_nm"].str.contains("CARPETA", na=False, case=False)].copy()
print(f"  CARPETAS: {len(carp):,} filas | {carp['prod_nbr'].nunique()} SKUs | "
      f"{carp['store_nbr'].nunique()} tiendas | {carp['mes'].nunique()} meses")

# ── 3. Flags ──────────────────────────────────────────────────────────────────
# Premium por keyword en nombre del producto
KEYWORDS = ["PREMIUM","PRO ","PROFESIONAL","EXECUTIVE","EJECUTIV",
            "DELUXE","ELITE","PLUS","GOLD","CARBON","PIEL","CUERO","ERGON"]
carp["es_premium"] = carp["prod_nm"].apply(
    lambda n: int(any(k in str(n).upper() for k in KEYWORDS)) if pd.notna(n) else 0)

# Premium por precio: top 25% dentro de CARPETAS
carp["precio_rank"] = carp["precio_tx"].rank(pct=True)
carp["premium_precio"] = (carp["precio_rank"] >= 0.75).astype(int)

# Flag premium combinado (al menos 1 de 2)
carp["es_premium"] = ((carp["es_premium"] + carp["premium_precio"]) >= 1).astype(int)

# Flag promocion: precio real < 90% del precio catalogo
carp["es_promo"] = np.where(
    carp["precio_catalogo"].notna(),
    (carp["precio_tx"] < carp["precio_catalogo"] * 0.90).astype(int),
    0)

print(f"  SKUs premium: {carp.groupby('prod_nbr')['es_premium'].max().sum()}")
print(f"  Transacciones en promocion: {carp['es_promo'].sum():,}")

# ── 4. Agregacion mensual por SKU (para Modelo 1) ─────────────────────────────
# Una obs por SKU x mes: suma de unidades, precio promedio ponderado
mensual = (
    carp.groupby(["prod_nbr","mes"])
    .agg(
        unidades  = ("qty",          "sum"),
        venta_tot = ("venta_con_iva","sum"),
        es_premium= ("es_premium",   "max"),
        prod_nm   = ("prod_nm",      "first"),
        subdept_nm= ("subdept_nm",   "first"),
    )
    .reset_index()
)
mensual["precio"]  = mensual["venta_tot"] / mensual["unidades"]
mensual = mensual[mensual["precio"] > 0].copy()
mensual["log_u1"]  = np.log1p(mensual["unidades"])   # log(units + 1)
mensual["log_p"]   = np.log(mensual["precio"])
mensual["mes_dt"]  = mensual["mes"].dt.to_timestamp()
mensual = mensual.sort_values(["prod_nbr","mes"]).reset_index(drop=True)

todos_meses = sorted(mensual["mes"].unique())
print(f"\n  Obs mensuales SKU-mes: {len(mensual):,}")

# ── 5. Funcion OLS log-log ────────────────────────────────────────────────────
def ols_loglog(subset, min_obs=MIN_OBS):
    """Regresa dict con alpha, beta, r2, n, pval o None si no hay suficientes datos."""
    n = len(subset)
    if n < min_obs or subset["log_p"].std() < 1e-6:
        return None
    try:
        res = OLS(subset["log_u1"].values,
                  add_constant(subset["log_p"].values)).fit()
        return {"alpha": round(res.params[0],4),
                "beta":  round(res.params[1],4),
                "r2":    round(res.rsquared,4),
                "n":     n,
                "pval":  round(res.pvalues[1],4)}
    except Exception:
        return None

# ── 6. MODELO 1A: Mensual (un beta por SKU, todos los meses) ─────────────────
print("\n[MODELO 1A] Mensual — un beta por SKU usando todos los meses...")
betas_mensual = []
for sku, grp in mensual.groupby("prod_nbr"):
    r = ols_loglog(grp)
    if r:
        betas_mensual.append({"prod_nbr":sku, "prod_nm":grp["prod_nm"].iloc[0],
                               "subdept_nm":grp["subdept_nm"].iloc[0],
                               "n_meses":len(grp), **r})
df_mensual = pd.DataFrame(betas_mensual)
print(f"  SKUs con beta valida: {len(df_mensual)} de {mensual['prod_nbr'].nunique()}")

# ── 7. MODELO 1B: Trimestral rolling (ventana 3, paso 1) ─────────────────────
print("[MODELO 1B] Trimestral rolling (ventana 3 meses, paso 1 mes)...")
betas_trim = []
for sku, grp in mensual.groupby("prod_nbr"):
    grp_idx = grp.set_index("mes")
    for i in range(len(todos_meses) - 2):
        ventana = todos_meses[i: i+3]
        sub = grp_idx[grp_idx.index.isin(ventana)]
        r = ols_loglog(sub)
        if r:
            betas_trim.append({
                "prod_nbr": sku,
                "prod_nm":  grp["prod_nm"].iloc[0],
                "mes_inicio": str(ventana[0]),
                "mes_fin":    str(ventana[-1]),
                "mes_fin_dt": ventana[-1].to_timestamp(),
                **r
            })
df_trim = pd.DataFrame(betas_trim)
print(f"  Betas trimestrales validas: {len(df_trim):,}")

# ── 8. MODELO 1C: Semestral rolling (ventana 6, paso 1) ──────────────────────
print("[MODELO 1C] Semestral rolling (ventana 6 meses, paso 1 mes)...")
betas_sem = []
for sku, grp in mensual.groupby("prod_nbr"):
    grp_idx = grp.set_index("mes")
    for i in range(len(todos_meses) - 5):
        ventana = todos_meses[i: i+6]
        sub = grp_idx[grp_idx.index.isin(ventana)]
        r = ols_loglog(sub)
        if r:
            betas_sem.append({
                "prod_nbr": sku,
                "prod_nm":  grp["prod_nm"].iloc[0],
                "mes_inicio": str(ventana[0]),
                "mes_fin":    str(ventana[-1]),
                "mes_fin_dt": ventana[-1].to_timestamp(),
                **r
            })
df_sem = pd.DataFrame(betas_sem)
print(f"  Betas semestrales validas: {len(df_sem):,}")

# ── 9. MODELO 2: Extendido con dummies (nivel SKU x Tienda x Mes) ─────────────
print("\n[MODELO 2] Extendido con tienda, mes, premium, promo...")

# Agregar por SKU x tienda x mes
agg2 = (
    carp.groupby(["prod_nbr","store_nbr","mes"])
    .agg(
        unidades  = ("qty",          "sum"),
        venta_tot = ("venta_con_iva","sum"),
        es_premium= ("es_premium",   "max"),
        es_promo  = ("es_promo",     "max"),
        margen    = ("margen",       "mean"),
        prod_nm   = ("prod_nm",      "first"),
        store_nm  = ("store_nm",     "first"),
        subdept_nm= ("subdept_nm",   "first"),
    )
    .reset_index()
)
agg2["precio"]   = agg2["venta_tot"] / agg2["unidades"]
agg2             = agg2[agg2["precio"] > 0].copy()
agg2["log_u1"]   = np.log1p(agg2["unidades"])
agg2["log_p"]    = np.log(agg2["precio"])
agg2["mes_str"]  = agg2["mes"].astype(str)
agg2["mes_dt"]   = agg2["mes"].dt.to_timestamp()

# --- One-Hot Encoding de tiendas ---
ohe_store = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")
store_enc  = ohe_store.fit_transform(agg2[["store_nbr"]])
store_cols = [f"store_{c}" for c in ohe_store.categories_[0][1:]]
df_store_enc = pd.DataFrame(store_enc, columns=store_cols, index=agg2.index)

# --- One-Hot Encoding de mes ---
ohe_mes = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")
mes_enc  = ohe_mes.fit_transform(agg2[["mes_str"]])
mes_cols = [f"mes_{c}" for c in ohe_mes.categories_[0][1:]]
df_mes_enc = pd.DataFrame(mes_enc, columns=mes_cols, index=agg2.index)

# --- One-Hot Encoding de subcategoria ---
ohe_sub = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")
sub_enc  = ohe_sub.fit_transform(agg2[["subdept_nm"]].fillna("OTRO"))
sub_cols = [f"sub_{i}" for i in range(sub_enc.shape[1])]
df_sub_enc = pd.DataFrame(sub_enc, columns=sub_cols, index=agg2.index)

# Construir X del modelo 2
X2 = pd.concat([
    pd.DataFrame({"log_precio":  agg2["log_p"].values,
                  "es_premium":  agg2["es_premium"].values,
                  "es_promo":    agg2["es_promo"].values,
                  "margen":      agg2["margen"].fillna(0).values},
                 index=agg2.index),
    df_store_enc,
    df_mes_enc,
    df_sub_enc,
], axis=1)

X2 = add_constant(X2)
y2 = agg2["log_u1"].values
mask2 = np.isfinite(X2.values).all(axis=1) & np.isfinite(y2)
mod2  = OLS(y2[mask2], X2[mask2]).fit()

print(f"  N obs: {int(mod2.nobs):,}")
print(f"  R2: {mod2.rsquared:.4f}  |  R2 adj: {mod2.rsquared_adj:.4f}")
print(f"  Beta log_precio: {mod2.params['log_precio']:.4f}  (p={mod2.pvalues['log_precio']:.4f})")
print(f"  Coef premium:    {mod2.params['es_premium']:.4f}  (p={mod2.pvalues['es_premium']:.4f})")
print(f"  Coef promo:      {mod2.params['es_promo']:.4f}   (p={mod2.pvalues['es_promo']:.4f})")

# Tabla de coeficientes de tienda para Modelo 2
store_coef2 = pd.DataFrame({
    "store_nbr": ohe_store.categories_[0][1:],
    "coef":      mod2.params[store_cols].values.round(4),
    "pval":      mod2.pvalues[store_cols].values.round(4),
}).sort_values("coef", ascending=False)
store_names = agg2[["store_nbr","store_nm"]].drop_duplicates()
store_coef2 = store_coef2.merge(store_names, on="store_nbr", how="left")
store_coef2["sig"] = (store_coef2["pval"] < 0.05).map({True:"*",False:""})

# Tabla completa de coeficientes Modelo 2 (solo variables clave, no todas las dummies)
vars_clave = ["const","log_precio","es_premium","es_promo","margen"]
coef_tabla2 = pd.DataFrame({
    "variable":    mod2.params.index,
    "coeficiente": mod2.params.values.round(4),
    "std_error":   mod2.bse.values.round(4),
    "t_stat":      mod2.tvalues.values.round(3),
    "p_value":     mod2.pvalues.values.round(4),
    "significativo": (mod2.pvalues.values < 0.05),
})

# ── 10. Resumen por SKU (para exportar) ───────────────────────────────────────
sku_info = (
    carp.groupby(["prod_nbr","prod_nm","subdept_nm","tipo_marca"])
    .agg(unidades_tot=("qty","sum"), precio_prom=("precio_tx","mean"),
         margen_prom=("margen","mean"), n_tiendas=("store_nbr","nunique"),
         n_meses=("mes","nunique"), es_premium=("es_premium","max"))
    .reset_index()
    .sort_values("unidades_tot", ascending=False)
)

# Unir betas del modelo mensual al resumen
resumen_sku = sku_info.merge(
    df_mensual[["prod_nbr","beta","r2","pval","n_meses"]].rename(
        columns={"beta":"beta_mensual","r2":"r2_mensual",
                 "pval":"pval_mensual","n_meses":"n_meses_reg"}),
    on="prod_nbr", how="left")

# ── 11. Guardar Excel ─────────────────────────────────────────────────────────
print("\nGuardando Excel...")

# Metricas Modelo 2
metricas2 = pd.DataFrame({
    "metrica": ["N obs","R2","R2 adj","F-stat",
                "Beta log_precio","p-val precio",
                "Coef premium","p-val premium",
                "Coef promo","p-val promo",
                "Coef margen","p-val margen"],
    "valor":   [int(mod2.nobs), round(mod2.rsquared,4), round(mod2.rsquared_adj,4),
                round(mod2.fvalue,2),
                round(mod2.params["log_precio"],4), round(mod2.pvalues["log_precio"],4),
                round(mod2.params["es_premium"],4), round(mod2.pvalues["es_premium"],4),
                round(mod2.params["es_promo"],4),   round(mod2.pvalues["es_promo"],4),
                round(mod2.params["margen"],4),      round(mod2.pvalues["margen"],4)]
})

df_trim_out = df_trim.copy()
df_sem_out  = df_sem.copy()

with pd.ExcelWriter(OUT_XL, engine="openpyxl") as w:
    resumen_sku.to_excel(    w, sheet_name="Resumen_SKU",          index=False)
    df_mensual.to_excel(     w, sheet_name="M1_Mensual",           index=False)
    df_trim_out.to_excel(    w, sheet_name="M1_Trimestral_Rolling",index=False)
    df_sem_out.to_excel(     w, sheet_name="M1_Semestral_Rolling", index=False)
    metricas2.to_excel(      w, sheet_name="M2_Metricas",          index=False)
    coef_tabla2.to_excel(    w, sheet_name="M2_Coeficientes",      index=False)
    store_coef2[["store_nbr","store_nm","coef","pval","sig"]].to_excel(
                             w, sheet_name="M2_Coef_Tiendas",      index=False)

print(f"  Guardado: {OUT_XL}")

# ── 12. GRAFICAS ──────────────────────────────────────────────────────────────
print("Generando graficas...")

with pdf_backend.PdfPages(OUT_PDF) as pdf:

    # ── PORTADA ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis("off")
    txt = (
        "ANALISIS DE ELASTICIDAD PRECIO — OFFICEMAX\n"
        "Categoria: CARPETAS\n\n"
        "MODELO 1 (simple): log(unidades+1) = alpha + beta * log(precio_real)\n"
        f"  1A Mensual    : {len(df_mensual)} SKUs con beta valida\n"
        f"  1B Trimestral : {len(df_trim):,} betas (ventana 3m, paso 1m)\n"
        f"  1C Semestral  : {len(df_sem):,} betas (ventana 6m, paso 1m)\n\n"
        "MODELO 2 (extendido): + tienda + mes + premium + promo + margen\n"
        f"  N obs         : {int(mod2.nobs):,}\n"
        f"  R2            : {mod2.rsquared:.4f}\n"
        f"  Beta precio   : {mod2.params['log_precio']:.4f}  "
        f"(p={mod2.pvalues['log_precio']:.4f})"
    )
    ax.text(0.08, 0.88, txt, transform=ax.transAxes, fontsize=13,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#E8F5E9", alpha=0.9))
    ax.set_title("Elasticidad Precio — OfficeMax CARPETAS", fontsize=16, fontweight="bold", pad=20)
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # ── 1A: Distribucion de betas (mensual) ──────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Modelo 1A — Beta Mensual por SKU (todos los meses)", fontsize=13, fontweight="bold")

    betas_vals = df_mensual["beta"].dropna()
    axes[0].hist(betas_vals, bins=30, color="#5C6BC0", edgecolor="white", alpha=0.85)
    axes[0].axvline(-1, color="red",    linestyle="--", lw=1.5, label="beta=-1 (unitario)")
    axes[0].axvline( 0, color="orange", linestyle="--", lw=1.2, label="beta=0")
    axes[0].set_xlabel("Beta (elasticidad)")
    axes[0].set_ylabel("N de SKUs")
    axes[0].set_title("Distribucion de betas — CARPETAS")
    axes[0].legend()

    top_sku = df_mensual.nlargest(15, "n_meses").sort_values("beta")
    colors  = ["#E53935" if b < -1 else "#43A047" if b < 0 else "#FF9800"
               for b in top_sku["beta"]]
    ax2 = axes[1]
    ax2.barh(range(len(top_sku)), top_sku["beta"], color=colors, edgecolor="white")
    ax2.set_yticks(range(len(top_sku)))
    ax2.set_yticklabels(top_sku["prod_nm"].str[:35], fontsize=7)
    ax2.axvline(-1, color="red",  linestyle="--", lw=1, alpha=0.5)
    ax2.axvline( 0, color="gray", linestyle="--", lw=0.8, alpha=0.4)
    ax2.set_xlabel("Beta")
    ax2.set_title("Top 15 SKUs (mas meses de datos)")
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # ── 1B y 1C: Evolucion temporal de beta por SKU ───────────────────────────
    # Elegir top SKUs por volumen que tengan betas en ambas ventanas
    top_skus_vol = resumen_sku.head(12)["prod_nbr"].tolist()
    skus_plot = [s for s in top_skus_vol
                 if s in df_trim["prod_nbr"].values or s in df_sem["prod_nbr"].values][:9]

    for page_start in range(0, len(skus_plot), 6):
        batch = skus_plot[page_start: page_start+6]
        fig, axes = plt.subplots(3, 2, figsize=(18, 14))
        fig.suptitle("Modelos 1B y 1C — Evolucion de Beta Trimestral y Semestral",
                     fontsize=13, fontweight="bold")
        axes_flat = axes.flatten()

        for idx, sku in enumerate(batch):
            ax = axes_flat[idx]
            d3 = df_trim[df_trim["prod_nbr"]==sku].sort_values("mes_fin_dt")
            d6 = df_sem[df_sem["prod_nbr"]==sku].sort_values("mes_fin_dt")
            nm = resumen_sku.loc[resumen_sku["prod_nbr"]==sku,"prod_nm"]
            nombre = str(nm.iloc[0])[:40] if len(nm)>0 else sku

            if len(d3) > 0:
                ax.plot(d3["mes_fin_dt"], d3["beta"], marker="o", ms=4,
                        lw=1.8, color="#1976D2", label="Trimestral (3m)")
            if len(d6) > 0:
                ax.plot(d6["mes_fin_dt"], d6["beta"], marker="s", ms=4,
                        lw=1.8, color="#E53935", label="Semestral (6m)")

            # Beta mensual como referencia horizontal
            b_men = df_mensual.loc[df_mensual["prod_nbr"]==sku,"beta"]
            if len(b_men) > 0:
                ax.axhline(b_men.iloc[0], color="green", linestyle=":", lw=1.5,
                           alpha=0.8, label=f"Mensual={b_men.iloc[0]:.2f}")

            ax.axhline(-1, color="gray", linestyle="--", lw=0.9, alpha=0.5)
            ax.axhline( 0, color="gray", linestyle="--", lw=0.6, alpha=0.4)
            ax.set_title(f"{sku} | {nombre}", fontsize=8, fontweight="bold")
            ax.set_xlabel("Mes fin de ventana", fontsize=7)
            ax.set_ylabel("Beta", fontsize=8)
            ax.tick_params(axis="x", rotation=40, labelsize=6)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.25)

        for idx in range(len(batch), 6):
            axes_flat[idx].set_visible(False)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # ── MODELO 2: Resultados ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    vars_show = ["const","log_precio","es_premium","es_promo","margen"]
    filas = []
    for v in vars_show:
        if v in mod2.params.index:
            sig = "***" if mod2.pvalues[v]<0.01 else ("**" if mod2.pvalues[v]<0.05
                  else ("*" if mod2.pvalues[v]<0.10 else ""))
            filas.append([v, f"{mod2.params[v]:.4f}", f"{mod2.bse[v]:.4f}",
                          f"{mod2.tvalues[v]:.3f}", f"{mod2.pvalues[v]:.4f}", sig])
    tabla = ax.table(
        cellText=filas,
        colLabels=["Variable","Coef","Std Error","t-stat","p-value","Sig"],
        loc="center", cellLoc="center")
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(11)
    tabla.scale(1, 2)
    ax.set_title(
        f"Modelo 2 — Coeficientes clave\n"
        f"N={int(mod2.nobs):,}  R2={mod2.rsquared:.4f}  R2adj={mod2.rsquared_adj:.4f}  "
        f"(+ {len(store_cols)} dummies tienda, {len(mes_cols)} dummies mes, {len(sub_cols)} dummies subcategoria)",
        fontsize=11, fontweight="bold", pad=15)
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # ── MODELO 2: Coeficientes de tienda ─────────────────────────────────────
    n_show = min(40, len(store_coef2))
    top_h  = store_coef2.head(n_show//2)
    bot_h  = store_coef2.tail(n_show//2)
    show   = pd.concat([top_h, bot_h]).drop_duplicates()

    fig, ax = plt.subplots(figsize=(16, 10))
    colors  = ["#43A047" if c >= 0 else "#E53935" for c in show["coef"]]
    labels  = show.apply(lambda r: f"{r['store_nbr']} {str(r['store_nm']).strip()[:20]}", axis=1)
    ax.barh(range(len(show)), show["coef"].values, color=colors, edgecolor="white")
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coeficiente tienda (vs tienda base T001)")
    ax.set_title("Modelo 2 — Contribucion de Tienda a la Demanda de CARPETAS\n"
                 "Verde = mas demanda que base | Rojo = menos demanda",
                 fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # ── Comparativa Premium vs No Premium ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Premium vs No Premium — CARPETAS", fontsize=13, fontweight="bold")

    prem    = resumen_sku[resumen_sku["es_premium"]==1]
    no_prem = resumen_sku[resumen_sku["es_premium"]==0]

    for i, (col, tit) in enumerate([("precio_prom","Precio Promedio"),
                                     ("margen_prom","Margen Promedio")]):
        axes[i].boxplot([no_prem[col].dropna(), prem[col].dropna()],
                        labels=["No Premium","Premium"], patch_artist=True,
                        boxprops=dict(facecolor="#90CAF9"),
                        medianprops=dict(color="red", lw=2))
        axes[i].set_title(tit, fontweight="bold")
        axes[i].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight"); plt.close()

print(f"  Guardado: {OUT_PDF}")

print("\n========== RESUMEN FINAL ==========")
print(f"Categoria: CARPETAS")
print(f"\n[M1A] Mensual — beta por SKU (todos los meses):")
print(df_mensual["beta"].describe().round(3).to_string())
print(f"\n[M1B] Trimestral rolling — beta por SKU por ventana:")
print(df_trim["beta"].describe().round(3).to_string())
print(f"\n[M1C] Semestral rolling — beta por SKU por ventana:")
print(df_sem["beta"].describe().round(3).to_string())
print(f"\n[M2] Modelo extendido:")
print(f"  Beta precio   : {mod2.params['log_precio']:.4f}  (p={mod2.pvalues['log_precio']:.4f})")
print(f"  Coef premium  : {mod2.params['es_premium']:.4f}  (p={mod2.pvalues['es_premium']:.4f})")
print(f"  Coef promo    : {mod2.params['es_promo']:.4f}   (p={mod2.pvalues['es_promo']:.4f})")
print(f"  R2 / R2 adj   : {mod2.rsquared:.4f} / {mod2.rsquared_adj:.4f}")
