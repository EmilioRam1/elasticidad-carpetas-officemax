# Análisis de Elasticidad Precio — OfficeMax | Categoría: CARPETAS

Proyecto del Reto Tec — análisis de elasticidad precio por SKU para la categoría **CARPETAS** de OfficeMax, usando regresiones log-log sobre datos de ventas 2024–2026.

---

## Metodología

### Modelo 1 — Simple por SKU

```
log(unidades + 1) = α + β · log(precio_real)
```

El coeficiente **β** es la elasticidad precio: cuánto cambian (en %) las unidades vendidas ante un cambio de 1% en el precio.

Se estima en tres granularidades temporales:

| Variante | Ventana | Paso |
|----------|---------|------|
| Mensual | Todos los meses disponibles | — |
| Trimestral | 3 meses | 1 mes |
| Semestral | 6 meses | 1 mes |

### Modelo 2 — Extendido (pooled)

```
log(unidades + 1) = α + β·log(precio_real) + δ·tienda + ω·mes
                  + γ·SKU_premium + ε·promocion + ...
```

Variables adicionales:
- **δ · tienda** — dummies de tienda (One-Hot Encoding, 84 tiendas)
- **ω · mes** — dummies de mes para capturar estacionalidad
- **γ · SKU_premium** — flag de producto premium (keyword + precio top 25%)
- **ε · promocion** — flag si el precio real < 90% del precio catálogo

---

## Resultados

| Modelo | Beta precio | p-value | R² |
|--------|------------|---------|-----|
| M1 Mensual (mediana) | −0.24 | — | — |
| M2 Extendido | −0.119 | 0.000 | 0.178 |

- **CARPETAS es inelástica**: subir el precio 10% reduce las unidades vendidas ~1.2%
- **SKUs premium venden más** (+6.9% unidades, p=0.007)
- Las **dummies de tienda** explican parte importante de la variación en demanda

---

## Estructura del repositorio

```
elasticidad-carpetas-officemax/
│
├── elasticidad_officmax.py     # Script principal de análisis
├── requirements.txt            # Dependencias de Python
├── .gitignore
├── README.md
│
└── outputs/
    ├── Elasticidad_CARPETAS.xlsx   # Resultados tabulares (7 hojas)
    └── Elasticidad_CARPETAS.pdf    # Gráficas del análisis
```

### Hojas del Excel

| Hoja | Contenido |
|------|-----------|
| `Resumen_SKU` | Un renglón por SKU con volumen, precio, margen, beta mensual |
| `M1_Mensual` | Beta por SKU usando todos los meses |
| `M1_Trimestral_Rolling` | Beta por SKU × ventana de 3 meses (paso 1 mes) |
| `M1_Semestral_Rolling` | Beta por SKU × ventana de 6 meses (paso 1 mes) |
| `M2_Metricas` | R², F-stat y coeficientes clave del Modelo 2 |
| `M2_Coeficientes` | Tabla completa de coeficientes del Modelo 2 |
| `M2_Coef_Tiendas` | Coeficiente por tienda (contribución a demanda) |

---

## Cómo reproducir el análisis

### 1. Clonar el repositorio

```bash
git clone https://github.com/EmilioRam1/elasticidad-carpetas-officemax.git
cd elasticidad-carpetas-officemax
```

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3. Agregar los datos

Colocar los archivos CSV en la carpeta `datos_officmax/` (no incluidos en el repo por confidencialidad):

```
datos_officmax/
├── Ventas_OfficeMax.csv
├── Catálogo_de_Producto.csv
├── Precios_de_Productos.csv
└── Costos_de_Productos.csv
```

Ajustar la variable `BASE` en el script si la carpeta está en otra ubicación.

### 4. Correr el script

```bash
python elasticidad_officmax.py
```

Los outputs se guardan en `outputs/`.

---

## Tecnologías

- Python 3.13
- pandas, numpy
- statsmodels (OLS)
- scikit-learn (OneHotEncoder)
- matplotlib

---

## Autores

- Emilio Ramírez Álvarez — [GitHub](https://github.com/EmilioRam1)

*Proyecto académico — Reto Tec OfficeMax*
