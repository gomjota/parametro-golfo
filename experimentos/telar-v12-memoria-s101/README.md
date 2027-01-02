# Telar v12 + memoria post-hoc de n-gramas, frases y corrección BPE

Envío de Minigolfo (examen v1.2, ventana de 1.000 tokens, `prefix_token_id=1`).

## Red

- 18 capas, ancho 512, atención LoomFormer con memoria de slots y proyecciones RoPE.
- MoE en las 18 capas: 96 expertos de ancho 104, top-6, experto compartido de 352 y compuerta compartida.
- RosA, Canon convolution, U-Net skips, PLE con 13 sitios, 8 tablas léxicas de 524.288 buckets × 96, lag2, value/x0 residuals y AntiMem en la repetición.
- Receta `run_v12.sh`: batch 64, micro 16, 865.000 filas (500.000 distintas y 365.000 repetidas), 864.960.000 tokens, semilla 101.
- Presupuesto medido con `FlopCounterMode` y contabilidad explícita: **298.737.707.206.734.330 FLOPs** (2,9874e17 ≤ 3e17). Parámetros 628.984.294 totales y 53.314.438 activos.

## Post-hoc (red congelada)

1. **Memoria de n-gramas** órdenes 3 a 7, `minc=2`, construida sobre las 500.000 filas de entrenamiento. Para cada contexto se guardan B (ocurrencias) y A(v) (continuaciones vistas al menos 2 veces), con S = Σ A(v). La mezcla es
   `p(v) = p_red(v) · (w0 + Σ_c w_c (1 − S_c/B_c)) + Σ_c w_c A_c(v)/B_c`.
2. **Compuerta de memoria** propia de 4.616 parámetros: MLP 16→64→6 sobre log(1+t), presencia, log(1+B) y S/B por orden, más capa lineal 523→6 sin sesgo sobre el estado final normalizado de la red (512) y sus 11 ramas de salida.
3. **Recuperación de frases**: índice de 4-gramas del corpus de entrenamiento; se contrastan hasta 32 tokens hacia atrás y se cuentan las continuaciones de las coincidencias más largas (hasta 96 posiciones). Compuerta MLP 10→32→1 que fija el peso de la mezcla.
4. **Corrección BPE**: 34.013 pares de tokens cuyo concatenado forma un token del vocabulario; 89 observados en el corpus de entrenamiento y 33.924 penalizados con −7 unidades de logaritmo, renormalizando.
5. La compuerta se ajustó con 2.048 filas (284.128–286.175) usando un índice leave-one-interval-out que excluye [249.600, 312.000), para evitar fuga de esas filas en las tablas. La evaluación usa el índice completo de 500.000 filas.

Cómputo adicional de la pasada congelada de calibración: 2 × 53.314.438 × 2.048.000 = **218.375.938.048.000 FLOPs**; total declarado **298.956.083.144.782.330 FLOPs** ≤ 3e17. La construcción de índices es aritmética entera y la evaluación queda fuera.

## Atribución

La idea pública de memoria de n-gramas calibrada con compuerta procede de pablosanchezcontento-afk (PR #267), la recuperación de frases, compuerta y corrección de pares BPE de CalvoSeko (PR #283), y la combinación post-hoc con varias rutas de ikergarcia1996 (PR #335). La implementación aquí incluida (`ngmem.py`, `phrase.py`, `fit_eval_ngmem.py`, `model_telar_final.py`) es propia sobre la red Telar.

## Archivos

- `run_v12.sh`, `receta.json`: receta y presupuesto del run.
- `train_telar.py`, `model_telar.py`, `optim_telar.py`: código de entrenamiento de la red.
- `ngmem.py`, `phrase.py`, `model_telar_final.py`, `fit_eval_ngmem.py`: inferencia y ajuste post-hoc.
- `build_ngmem.cpp`, `build_ngmem_lo.cpp`, `build_phrase.cpp`, `build_phrase_lo.cpp`: constructores de índices.
- `eval_final.py`, `pack_ck100.py`: evaluación y empaquetado del corte final.
