# LOGBOOK: xview_recognition

Clasificación de 13 tipos de objeto en recortes 224×224 de imágenes aéreas de xView [R7].

Bitácora viva del notebook [xview_recognition.ipynb](xview_recognition.ipynb) (hasta la entrega 2 se llamaba `ffNN_example.ipynb`, nombre que conservan las entradas antiguas: DEC-014): todo cambio, experimento, idea, incidencia y decisión, con su justificación teórica. Es la memoria del proyecto: si no está aquí, no pasó.

**Convenciones**
- IDs: `EXP-###` experimento · `CHG-###` cambio de código sin efecto en el modelo · `ISS-###` incidencia · `IDEA-###` idea pendiente · `DEC-###` decisión.
- Citas: `[C#]` documentos del curso en [references/](references/README.md) (con página o sección), `[R#]` referencias externas (al final).
- Métricas crudas por run: [experiments/runs.csv](experiments/runs.csv) y `experiments/runs/<run_id>/` (`history.csv`, `confusion_matrix.csv/png`, `config.json`, `model_summary.txt`). El `EXP_ID` de la celda de tracking del notebook enlaza cada run con su entrada aquí.
- Un experimento cambia **un solo factor** respecto a su experimento base, para poder atribuirle el efecto.
- Lo que no se ha ejecutado figura como *pendiente*; nunca se anotan resultados de memoria.

---

## Estado actual

| | |
|---|---|
| Etapa del curso | **Entrega 4: transfer learning** (DEC-022: espectro de transferencia, una semilla para explorar). Entrega 3 cerrada (etiqueta `delivery-03`: notebook EXP-046 + `prediction.zip` de EXP-051, test 81,65 %). Las entregas 3 y 4 comparten un solo informe y unas solas slides, que se entregan con la 4 (DEC-021). Entregas 1 y 2 cerradas |
| Entorno | **Magerit** (CHG-029): `.venv` con Python 3.13.5 y TF 2.21; runs por SLURM en `standard-gpu` (`slurm/run.sbatch`); GPU verificada (A100, trabajo 1344317). Antes, WSL2 con una RTX 4050 (CHG-006). Caché `uint8` (en SCRATCH) y barridos con `sweep.py` (CHG-007) |
| Mejor experimento | Con criterio de accuracy (DEC-019), a 112 px empatan dentro del ruido VGG16-BN (**EXP-045**, 0,805), InceptionV3 (0,803), ResNet50 (0,800) y la **CNN propia a 112 px (EXP-043, 0,799 ± 0,002, con 5 veces menos parámetros)**. CNN propia a 32 px: EXP-042_shift2 (0,790). Receta común: sin tratamiento del desbalance, rotaciones + desplazamientos, monitor `val_accuracy`. Mejor ffNN: EXP-018 (etiqueta `ffnn-full-plan`) |
| Entrega 2 (DEC-009) | Regularización; modelo `EXP-021_final` (BN + rotaciones de 90°): 0,643 ± 0,011 / 0,646 ± 0,015; test 55,26 % (entrega 1: 53,23 %, EXP-010). **`ffNN_example.ipynb` entrena ahora este modelo** (CHG-019, run idéntico a la semilla 1). Documentos ampliados al nivel de la entrega 1 (CHG-020): paquete listo para Overleaf |
| Entrega 1 (DEC-008) | Fases 0-5; modelo `EXP-010_bs256_sqrt_60ep` (0,616 ± 0,006 / 0,578 ± 0,007), el que entrenaba `ffNN_example.ipynb` hasta CHG-019 (versión en el commit `d557b09`). Documentos ampliados con las ediciones del usuario y la fase 4 (LeakyReLU) con figura (CHG-018) |
| Mejor val accuracy / mean recall | **0,825 / 0,835: ensemble de 12 modelos de 112 px con TTA (EXP-048).** Modelo único: CNN propia + TTA, 0,808 (EXP-046); VGG16-BN sin TTA, 0,805 ± 0,003 (EXP-045). **Test del challenge: 85,20 % con la entrega 4 (EXP-065, 3 DINOv3-L reentrenados con train + validación); 81,65 % con la entrega 3 (EXP-051, ensemble de EXP-048 reentrenado con train + validación)**; 81,18 % con EXP-048 (antes, 78,65 % con CNN + TTA; el primero tiene 82,16 %). Mejor ffNN: EXP-018, 0,635 / 0,651. Split estratificado, no comparable con EXP-000 |
| Referencia | EXP-001 (baseline con el split nuevo): 0,389 / 0,282 · clase mayoritaria: 19,2 % de accuracy · azar: 7,7 % de mean recall |
| Diagnóstico | Entrega 2: la regularización explícita tampoco ayuda con redes más anchas (EXP-024); desplazamientos y TTA no mejoran (EXP-025..EXP-027); label smoothing descartado (EXP-022) y promedio de semillas no concluyente (EXP-023, +0,6 pp); errores restantes en vehículos entre sí y Building como cajón de objetos pequeños. Ruido entre semillas σ ≈ 1–2 pp (EXP-009). Las mejoras grandes: resolución 16×16 (fase 2), desbalance (fase 7) y D4 (fase 8). La regularización clásica no ayuda (EXP-013). Límite: el sesgo del MLP sobre píxeles; los vehículos se confunden entre sí y Truck se queda en recall 0,28 |
| Próximo paso | **Entrega final del trabajo (12/01/2027; DEC-014 de `../image-detection`):** un solo informe de las dos competiciones y un notebook por fase. Aquí faltan los notebooks de las fases 4 (EXP-065) y 5 (EXP-081_mix) y el material de la fase 5 para el informe (`reports/delivery_05/`). **Modelo de la fase 5 cerrado: EXP-081_mix (test 86,64 %)**; EXP-084 analizado en 5 folds (lr8e5 +0,27 pp, aceptada, sin reentrenar). Historial: **Entrega 5 (2026-10-29, DEC-023):** plan de 7 fases con validación cruzada de 5 folds. Hechos: EXP-066 (línea base, OOF 0,854), **EXP-067 aceptado (OOF 0,858, +0,37 pp [+0,01; +0,71])**, EXP-070 (DINOv2-B, 0,832), EXP-071 (w = 1: sin ensemble) y EXP-072 (τ = 0: el ajuste baja la accuracy). EXP-068 a 448 px descartado tras el fold 1 (+0,13 pp, no concluyente, coste ×4,2). **EXP-073: zip verificado en `submissions/EXP-073/` (93,7 % de concordancia con EXP-065), a falta de que el usuario lo revise y lo envíe.** Fase 4 (pista de tamaño) saltada: no hay cajas originales. La entrega 4 está cerrada en el modelo (EXP-065; nota 85,20 %); falta su notebook. **2026-11-06, plan del usuario en 3 pasos:** (1) EXP-079, media de los 8 modelos ya entrenados: zip en `submissions/EXP-079/`, nuevo candidato de envío (sustituto OOF +0,27 pp); (2) EXP-080, ablación de CutMix en 5 folds: **refutada** (−0,08 pp, no concluyente; Truck sin cambios), se mantiene la receta de EXP-067; (3) EXP-081 (IDEA-036), receta de EXP-067 con el 100 % de los datos, 3 semillas: ejecutado. **Test: `EXP-081_mix` 86,64 % (+1,44 pp sobre la entrega 4; envío fijado de antemano, el que se reporta)**; `EXP-081_solo` 86,89 %, enviado también, diferencia no fiable (~6 imágenes). **2026-11-08:** mejora de la receta con validación cruzada: EXP-083 (volteos, 5 folds) y EXP-084 (cribado de 4 variantes en los folds 1-2) |

## Índice de experimentos

Las métricas de cada variante están en [experiments/experiments.csv](experiments/experiments.csv) (EXP-001 en adelante). Gráficas e interpretación por fase: [hyperparameter_sweep.ipynb](hyperparameter_sweep.ipynb).

| ID | Fecha | Fase | Cambio respecto a la base | Base | val acc | mean recall | Run | Estado |
|----|-------|------|---------------------------|------|---------|-------------|-----|--------|
| EXP-000 | 2026-10-03 | — | Baseline del enunciado, sin cambios | — | 0,385 | 0,340 | `EXP-000_20261003-025155` | ejecutado (split antiguo) |
| EXP-001 | 2026-10-03 | 0 | Semilla 1 y split estratificado | EXP-000 | 0,389 | 0,282 | `EXP-001` | ejecutado (nueva base) |
| EXP-002 | 2026-10-03 | 1 | `Rescaling(1/255)` | EXP-001 | 0,418 | 0,365 | `EXP-002` | ejecutado |
| EXP-003 | 2026-10-03 | 1 | Callbacks ES 10 / RLR 4, 60 épocas; métrica vigilada (mejor: `val_mean_recall`) | CHG-008 | 0,413 | 0,382 | `EXP-003_val_mean_recall` | ejecutado |
| EXP-004 | 2026-10-03 | 1 | Estandarización por canal en lugar de `/255` | EXP-003 | 0,367 | 0,344 | `EXP-004` | ejecutado (descartado) |
| EXP-005 | 2026-10-03 | 2 | Resolución de entrada (8–224) con `Dense(256)`, y rejilla resolución × lr | EXP-003 | 0,600 | 0,549 | `EXP-005_r16` | ejecutado |
| EXP-006 | 2026-10-03 | 3 | Profundidad y anchura de las capas ocultas (16×16) | EXP-005_r16 | 0,604 | 0,572 | `EXP-006_h256-256-256-256` | ejecutado |
| EXP-007 | 2026-10-03 | 4 | Activación de las capas ocultas | EXP-006_h256-256-256-256 | 0,635 | 0,591 | `EXP-007_leaky0.3` | ejecutado |
| EXP-008 | 2026-10-03 | 5.1 | Learning rate (Adam y SGD con momentum), runs de ≤ 20 épocas | EXP-007_leaky0.3 | 0,609 | 0,582 | `EXP-008_sgdm_lr1e-2` | ejecutado |
| EXP-009 | 2026-10-03 | 5.2 | Momentum, β de Adam, RMSprop (≤ 20 épocas); ruido entre 3 semillas | EXP-008 | 0,608 ± 0,019 | 0,571 ± 0,009 | `EXP-009_adam_b1_0.95*` | ejecutado |
| EXP-010 | 2026-10-03 | 5.3 | Tamaño de batch con lr reescalada; batch 256 con 60 épocas, 3 semillas | EXP-009_adam_b1_0.95 | 0,616 ± 0,006 | 0,578 ± 0,007 | `EXP-010_bs256_sqrt_60ep*` | ejecutado (entrega 1: test 53,23 %) |
| EXP-011 | 2026-10-03 | 5.4 | Schedule de la lr (3 semillas en los finalistas) | EXP-010_bs256_sqrt_60ep | — | sin mejora | `EXP-011_*` | ejecutado |
| EXP-012 | 2026-10-03 | 5.5 | Clipnorm, AMSGrad, AdamW (3 semillas) | EXP-010_bs256_sqrt_60ep | — | sin mejora | `EXP-012_*` | ejecutado |
| EXP-013 | 2026-10-03 | 6 | Regularización: dropout, L2, BatchNorm (3 semillas); gana BN con lr ×3 | EXP-010_bs256_sqrt_60ep | 0,612 ± 0,005 | 0,590 ± 0,009 | `EXP-013_bn_before_lr3x*` | ejecutado |
| EXP-014 | 2026-10-03 | 7 | Desbalance: class weights y sobremuestreo (3 semillas) | EXP-013_bn_before_lr3x | 0,614 ± 0,011 | 0,622 ± 0,005 | `EXP-014_cw_sqrt*` | ejecutado |
| EXP-015 | 2026-10-03 | 8 | Data augmentation D4 y fotométrica (3 semillas) | EXP-014_cw_sqrt | 0,625 ± 0,003 | 0,656 ± 0,006 | `EXP-015_d4*` | ejecutado |
| EXP-016 | 2026-10-03 | 9 | Ajuste fino y revisión (lr, dropout, anchura, resolución 32, batch 16) | EXP-015_d4 | — | sin mejora | `EXP-016_*` | ejecutado |
| EXP-017 | 2026-10-03 | 9 | Ablación del modelo combinado; ReLU empata con LeakyReLU | EXP-015_d4 | 0,638 ± 0,002 | 0,652 ± 0,004 | `EXP-017_relu*` | ejecutado |
| **EXP-018** | 2026-10-03 | 9 | **Modelo final** (ReLU, entrenamiento más largo) | EXP-017_relu | **0,635 ± 0,003** | **0,651 ± 0,009** | `EXP-018_final*`, `EXP-018_20261003-142325` | ejecutado |
| EXP-019 | 2026-10-03 | E2 | Augmentation sobre BN sin pesos de clase (3 semillas) | EXP-013_bn_before_lr3x | 0,632 ± 0,005 | 0,617 ± 0,015 | `EXP-019_rot90*` | ejecutado |
| EXP-020 | 2026-10-03 | E2 | Dropout, L2 y ablación de BN sobre BN + rotaciones (3 semillas) | EXP-019_rot90 | — | sin mejora | `EXP-020_*` | ejecutado |
| **EXP-021** | 2026-10-03 | E2 | **Modelo de la entrega 2**: BN + rotaciones, entrenamiento más largo | EXP-019_rot90 | **0,643 ± 0,011** | **0,646 ± 0,015** | `EXP-021_final*` | ejecutado (test 55,26 %) |
| EXP-022 | 2026-10-15 | E2 | Label smoothing ε ∈ {0,05; 0,1; 0,2} (3 semillas) | EXP-021_final | 0,641 ± 0,003 | 0,617 ± 0,006 | `EXP-022_ls0.1*` | ejecutado (descartado) |
| EXP-023 | 2026-10-15 | E2 | Promedio de las probabilidades de las 3 semillas (sin entrenar) | EXP-021_final | 0,651 | 0,652 | `ensembles/EXP-023_ens_EXP-021` | ejecutado (no concluyente) |
| EXP-024 | 2026-10-16 | E2 | Capacidad × regularización: anchura {256, 512, 1024} × {nada, Dropout 0,2/0,5, L2 1e-4} (DEC-013) | EXP-021_final | 0,643 ± 0,006 | 0,645 ± 0,003 (mejor celda: 512 + L2) | `EXP-024_*` | ejecutado (se mantiene 4 × 256) |
| EXP-025 | 2026-10-16 | E2 | Desplazamientos aleatorios de ≤ 1 / ≤ 2 px | EXP-021_final | 0,600 ± 0,001 | 0,585 ± 0,021 | `EXP-025_shift1*` | ejecutado (descartado) |
| EXP-026 | 2026-10-16 | E2 | TTA con las 4 rotaciones (sin entrenar), por semilla | EXP-021_final | 0,647 ± 0,007 | 0,643 ± 0,010 | `ensembles/EXP-026_tta_*` | ejecutado (descartado) |
| EXP-027 | 2026-10-16 | E2 | Medio píxel: entrada de 32 + promedio 2×2, con y sin desplazamiento de 1 px | EXP-021_final | 0,626 ± 0,006 | 0,620 ± 0,012 (control 0,631) | `EXP-027_*` | ejecutado (descartado) |
| EXP-028 | 2026-10-16 | E2 | Ablación de las paciencias de EXP-021: solo RLR 6 → 8 / solo ES 15 → 25 | EXP-019_rot90 | 0,643 ± 0,011 / 0,632 ± 0,005 | 0,646 ± 0,015 / 0,617 ± 0,015 | `EXP-028_*` | ejecutado (todo el salto es la paciencia de RLR) |
| EXP-029 | 2026-10-17 | D3-1 | CNN propia (3 bloques 32-64-128, GAP) a 16×16, batch 256 / 64 (3 semillas) | EXP-021_final | 0,746 ± 0,003 / 0,748 ± 0,006 | 0,741 ± 0,011 / **0,751 ± 0,007** | `EXP-029_cnn16_*` | ejecutado |
| EXP-030 | 2026-10-17 | D3-2 | Resolución de la CNN propia: 32 / 64 / 112 (16 = EXP-029), batch 64 | EXP-029_cnn16_bs64 | **0,769 ± 0,010** (32) | **0,770 ± 0,006** (32) | `EXP-030_r*` | ejecutado |
| EXP-031 | 2026-10-18 | D3-3 | Profundidad {3, 4, 5} bloques × resolución {32, 64, 112} (DEC-018) | EXP-030 | 0,772 ± 0,006 (32, 4 bloques) | **0,784 ± 0,010** (32, 4 bloques; empata con 64/5 y 112/5) | `EXP-031_*` | ejecutado |
| EXP-032 | 2026-10-18 | D3-4 | Optimización: lr ×0,5 / ×2; batch 32 / 128 (regla de la raíz) | EXP-031_r32_b4 | 0,775 ± 0,006 (batch 128) | 0,785 ± 0,012 (batch 128; todas empatan) | `EXP-032_*` | ejecutado |
| EXP-033 | 2026-10-18 | D3-5 | Capacidad: anchura ×0,5 / ×2, 1 / 3 convs por bloque, AveragePool / stride 2, cabeza Flatten | EXP-032_bs128 | — | sin mejora (se mantiene la base) | `EXP-033_*` | ejecutado |
| EXP-034 | 2026-10-18 | D3-6 | Desbalance: pesos raíz / inverso, sobremuestreo 0,5 / 1, logit adjustment | EXP-032_bs128 | 0,762 ± 0,015 (logit adj.) | **0,803 ± 0,007** (logit adj.) | `EXP-034_*` | ejecutado |
| EXP-035 | 2026-10-18 | D3-7 | Regularizadores: criba con 1 semilla y las 3 mejores con 3 semillas | EXP-034_logitadj1 | 0,779 ± 0,007 (desplazamientos) | **0,821 ± 0,007** (desplazamientos ±2 px) | `EXP-035_*` | ejecutado |
| EXP-036 | 2026-10-18 | D3-7 | AdamW + desplazamientos + borrado combinados | EXP-034_logitadj1 | 0,780 ± 0,013 | 0,820 ± 0,010 | `EXP-036_combo*` | ejecutado (no suma) |
| EXP-037 | 2026-10-19 | D3-7 | Receta final de la CNN propia a 112 px (5 bloques, desplazamientos ±7 px, batch 64) | EXP-035_shift2 | 0,781 ± 0,018 | 0,814 ± 0,021 (empata con 32 px) | `EXP-037_cnn112*` | ejecutado |
| EXP-038 | 2026-10-19 | D3-8 | Criba de lr de VGG16, ResNet50 e InceptionV3 desde cero a 112 px (1 semilla, ≤ 40 épocas) | EXP-037 | — | VGG16 1e-3: 0,761; ResNet50 3e-4: 0,824; InceptionV3 3e-4: 0,781 | `EXP-038_*` | ejecutado |
| EXP-039 | 2026-10-19 | D3-8 | VGG16, ResNet50 e InceptionV3 desde cero, receta completa, 3 semillas | EXP-038 | 0,795 ± 0,002 (InceptionV3) | **0,825 ± 0,005** (InceptionV3; ResNet50 0,818, VGG16 0,758 con 2 semillas: ISS-014) | `EXP-039_*` | ejecutado (empate con la CNN propia) |
| EXP-040 | 2026-10-23 | D3-acc | `monitor='val_accuracy'` (DEC-019) | EXP-032_bs128 | 0,779 ± 0,004 | 0,785 ± 0,007 | `EXP-040_base*` | ejecutado (nueva base) |
| EXP-041 | 2026-10-23 | D3-acc | Desbalance con criterio de accuracy: sobremuestreo 0,5 / logit adjustment | EXP-040 | 0,777 / 0,770 | 0,783 / 0,806 | `EXP-041_*` | ejecutado (ninguno se adopta) |
| **EXP-042** | 2026-10-23 | D3-acc | **Rotaciones + desplazamientos ±2 px: CNN propia final a 32 px (DEC-019)** | EXP-040 | **0,790 ± 0,003** | 0,796 ± 0,013 | `EXP-042_shift2*` | ejecutado |
| EXP-043 | 2026-10-23 | D3-acc | CNN propia a 112 px con la receta de accuracy | EXP-037 | 0,799 ± 0,002 | 0,805 | `EXP-043_cnn112*` | ejecutado |
| EXP-044 | 2026-10-23 | D3-acc | VGG16 / ResNet50 / InceptionV3 desde cero con la receta de accuracy | EXP-039 | 0,800 (ResNet50) / 0,803 (InceptionV3) | 0,811 / 0,818 | `EXP-044_*` | ejecutado (empate con la CNN propia; VGG16 colapsa en 2 de 3) |
| **EXP-045** | 2026-10-23 | D3-acc | **VGG16 con BN después de cada convolución (plan B, ISS-014)** | EXP-044_vgg16 | **0,805 ± 0,003** | 0,809 | `EXP-045_vgg16_bn*` | ejecutado (0 colapsos) |
| **EXP-046** | 2026-10-24 | D3-acc | **TTA (4 rotaciones; 4 rotaciones × 5 posiciones) sobre los modelos de EXP-043** | EXP-043 | **0,808** (1 modelo, 20 vistas) / **0,812** (ensemble de 3 + 20 vistas) | 0,819 / 0,822 | `ensembles/EXP-046_*` | ejecutado (confirmado) |
| EXP-047 | 2026-10-24 | D3-acc | Bagging: 3 CNN a 112 px con muestras bootstrap y su ensemble | EXP-043 | 0,776 (miembro) / 0,789 (ensemble) | 0,776 / 0,790 | `EXP-047_bag_cnn112*` | ejecutado (refutado) |
| **EXP-048** | 2026-10-27 | D3-acc | **Ensemble heterogéneo de 12 modelos (4 arquitecturas × 3 semillas) con TTA** | EXP-046 (ensemble de 3 CNN + TTA) | **0,825** | 0,835 | `ensembles/EXP-048*` | ejecutado (confirmado) |
| EXP-049 | 2026-10-27 | D3-acc | Especialistas de vehículos (4 + Other), 4 arquitecturas × 3 semillas | EXP-043/044/045 | 0,748 (dentro de los vehículos, 12) frente a 0,754 del general | — | `EXP-049_spec_*` | ejecutado (refutado) |
| EXP-050 | 2026-10-27 | D3-acc | General + especialista: jerárquica y combinador aprendido (stacking) | EXP-048 | 0,821 (b) / 0,828 (c, CV) | — | `ensembles/EXP-050.json` | ejecutado (refutado: no significativo) |
| EXP-051 | 2026-10-27 | D3-acc | Los 12 modelos de EXP-048 reentrenados con train + validación (épocas y lr fijadas por su run) | EXP-048 | sin validación (DEC-020) | — | `EXP-051_full_*` | test 81,65 % (+0,47 pp; envío final) |
| EXP-052 | 2026-10-28 | D4 | Sondas lineales sobre features congeladas: por profundidad (ResNet50, VGG16; ImageNet frente a pesos aleatorios) y features finales de 10 backbones | — (sin entrenamiento de red) | mejor tap ResNet50 etapa 4: 0,729 / 0,744; mejor final DINOv3-L web 0,731 / 0,752; DINOv3-L satélite 0,667 | — | `experiments/probes/EXP-052.json` | ejecutado |
| EXP-053 | 2026-10-28 | D4 | Huella del reescalado: espectro radial de cada recorte como pista del tamaño real | — | 0,351 (8 cifras por imagen; mayoritaria 0,191) | — | `experiments/probes/EXP-053.json` | ejecutado (hay señal, pero no ordena los vehículos por tamaño) |
| EXP-054 | 2026-10-28 | D4 | CLIP ViT-B/16: zero-shot y sonda lineal | — | zero-shot 0,164-0,216; sonda lineal 0,709 | — | `experiments/probes/EXP-054.json` | ejecutado (zero-shot ≈ clase mayoritaria) |
| EXP-055 | 2026-10-28 | D4 | VGG16, ResNet50 e InceptionV3 con pesos de ImageNet y fine-tuning completo, misma receta y lr que desde cero | EXP-044 / EXP-045, semilla 1 | ResNet50 **0,822** / 0,836 (desde cero 0,805); InceptionV3 0,819 / 0,845 (0,813); VGG16 0,741 / 0,732 (VGG16-BN desde cero 0,807) | ResNet50 +1,7 pp en 23 épocas frente a 60 | `experiments.csv` | ejecutado |
| EXP-056 | 2026-10-28 | D4 | LP-FT en ResNet50: primero la cabeza (backbone congelado), después todo con lr / 10 | EXP-055_resnet50 | solo cabeza 0,728; LP-FT 0,807 / 0,826 | −1,5 pp frente a fine-tuning directo | `experiments.csv` | ejecutado (no mejora) |
| EXP-057 | 2026-10-28 | D4 | ResNet50 con fine-tuning y BatchNorm congelada (estadísticas de ImageNet) | EXP-055_resnet50 | 0,810 / 0,830 (repetición `_fix`; el primer run, inválido por ISS-021) | −1,3 pp: adaptar la BN es mejor | `experiments.csv` | ejecutado |
| EXP-058 | 2026-10-28 | D4 | VGG16 ImageNet con lr 1e-4 | EXP-055_vgg16 | 0,823 / 0,842 | +8,2 pp | `experiments.csv` | ejecutado |
| EXP-059 | 2026-10-28 | D4 | DenseNet121, EfficientNetV2-S y ConvNeXt-T con ImageNet, receta de EXP-055_resnet50 | EXP-055_resnet50 | EfficientNetV2-S 0,832 / 0,859; ConvNeXt-T 0,832 / 0,855; DenseNet121 0,827 / 0,834 | +0,5 a +1,0 pp | `experiments.csv` | ejecutado |
| EXP-060 | 2026-10-28 | D4 | Fine-tuning de ViT-B/16, DINOv2-B y DINOv3-L web / satélite a 224 px, lr 3e-5 | EXP-055_resnet50 (referencia, no un solo factor) | **DINOv3-L web 0,853 / 0,869**; DINOv2-B 0,841 / 0,867; DINOv3-L satélite 0,828 / 0,840; ViT-B 0,823 / 0,851 | web +3,1 pp sobre ResNet50; satélite −2,5 pp frente al web | `experiments.csv` | ejecutado (mejor modelo único del proyecto) |
| EXP-061 | 2026-10-28 | D4 | DINOv3-L web con lr 1e-5 | EXP-060_dinov3_l_web | 0,848 / 0,869 / 0,561 | −0,6 pp (ruido) | `experiments.csv` | ejecutado (no mejora) |
| EXP-062 | 2026-10-28 | D4 | DINOv3-L web con stochastic depth 0,2 | EXP-060_dinov3_l_web | **0,857 / 0,880 / 0,597** | +0,3 pp acc, +1,1 pp mean recall, +5 pp min recall; train final 0,953 (base 0,999) | `experiments.csv` | ejecutado (mejor modelo único) |
| EXP-063 | 2026-10-28 | D4 | Ensembles de los modelos con fine-tuning + TTA rot90_shift4 (solo validación) | EXP-060_dinov3_l_web | DINOv3 web + TTA 0,852 / 0,865; **DINOv3 web + DINOv2-B 0,859 / 0,881**; 10 modelos 0,857 / 0,877 | TTA −0,1 pp; ensemble de 2 +0,6 pp | `experiments/ensembles/EXP-063_*.json` | ejecutado |
| EXP-064 | 2026-10-28 | D4 | Bagging de la receta de EXP-062 (DINOv3-L web, stochastic depth 0,2): 3 miembros, cada uno con su muestra bootstrap y su semilla | EXP-062 | **0,857 / 0,879 / 0,570** (miembros 0,837–0,849) | empate: +0,05 pp acc, −0,2 pp mean recall, −2,7 pp min recall | `experiments.csv`, `experiments/ensembles/EXP-064_ens_bag.json` | ejecutado (modelo de la entrega 4) |
| EXP-065 | 2026-10-28 | D4 | Los 3 miembros de EXP-064 reentrenados con bootstrap de train + validación; `prediction.zip` de la entrega 4 | EXP-064 | — (sin validación; solo la nota del challenge) | — | `submissions/EXP-065/` | ejecutado (**test 85,20 %**) |
| EXP-066 | 2026-10-29 | D5 | Receta exacta de EXP-062 en validación cruzada de 5 folds (DEC-023): línea base de la entrega 5 | EXP-062 | **OOF 0,854 [0,849; 0,859] / 0,873 / 0,595**; folds 0,849–0,858 (sd 0,3 pp) | — (línea base) | `experiments/oof/EXP-066_dinov3_dp_f*`, `experiments/cv/EXP-066_dinov3_dp*` | ejecutado (línea base) |
| EXP-067 | 2026-10-29 | D5 | Paquete de fine-tuning del ViT (AdamW + LLRD 0,85 + warmup/coseno + label smoothing + MixUp/CutMix + EMA), varios factores a la vez | EXP-066 | **OOF 0,858 [0,852; 0,862] / 0,875 / 0,585** | **aceptado por poco:** +0,37 pp [+0,01; +0,71], 4/5 folds; min recall −1,0 pp (n. s.) | `experiments/oof/EXP-067_dinov3_recipe_f*`, `experiments/cv/EXP-067_dinov3_recipe*`, `compare_EXP-067_*` | ejecutado (nueva receta base) |
| EXP-068 | 2026-10-29 | D5 | La mejor receta con la entrada a 448 px (bicúbico) | EXP-067 | fold 1: 0,857 / 0,871 / 0,586 | fold 1: +0,13 pp [−0,45; +0,77], no concluyente; folds 2-5 no se lanzan (coste ×4,2) | `experiments/oof/EXP-068_dinov3_448_f1_*` | descartado (solo fold 1) |
| EXP-070 | 2026-10-29 | D5 | DINOv2-B con la receta de EXP-067 (LLRD 0,75, 12 bloques): segundo backbone para el ensemble | EXP-067 | OOF 0,832 [0,827; 0,838] / 0,842 / 0,523 | −2,2 pp frente a EXP-066 (no es su objetivo) | `experiments/oof/EXP-070_dinov2_recipe_f*`, `experiments/cv/EXP-070_dinov2_recipe*` | ejecutado (infraajustado: mejor época 30/30 en 3 folds) |
| EXP-071 | 2026-10-29 | D5 | Peso w del ensemble DINOv3 (EXP-067) + DINOv2-B (EXP-070) sobre OOF, w ∈ {0; 0,1; …; 1} | EXP-067 | w = 1,0: 0,858 / 0,875 / 0,585 (= EXP-067) | ninguna: DINOv2-B no aporta (w 0,9: 0,8576 también) | `experiments/cv/EXP-071_search.json` | ejecutado (sin ensemble) |
| EXP-073 | 2026-10-29 | D5 | Envío: media de los 5 modelos de los folds de EXP-067, sin reentrenar | EXP-067 | — (sin validación propia: OOF de EXP-067, 0,858) | — | `submissions/EXP-073/` | ejecutado (zip verificado; nota pendiente) |
| EXP-072 | 2026-10-29 | D5 | Ajuste de logits log p − τ·log prior sobre EXP-071 (w = 1), τ ∈ [0; 1] | EXP-071 | τ = 0 (= EXP-067) | todo τ > 0 baja la accuracy; mejor mean recall +0,45 pp con τ 0,55 a costa de −0,26 pp de accuracy | `experiments/cv/EXP-072_search.json` | ejecutado (no se aplica) |
| EXP-078 | 2026-10-30 | D5 | Diagnóstico: revisión manual de los 99 errores OOF más seguros de EXP-067 entre vehículos (IDEA-035) | — | — (sin entrenamiento) | 41 % ilegibles, 47 % ambiguos, 10 % parecen la clase predicha, 1 % error claro | `experiments/analysis/EXP-078/` | ejecutado (sin acción posible sobre el modelo) |
| EXP-079 | 2026-11-06 | D5 | Envío: media de los 8 modelos ya entrenados (3 de EXP-065 + 5 de EXP-073), peso 3/8 fijado por número de modelos (IDEA-037) | EXP-073 | sustituto OOF (EXP-066 + EXP-067, w 3/8): 0,860 / 0,878 / 0,593 | sustituto: +0,27 pp [+0,03; +0,53] frente a EXP-067, 4/5 folds mejoran y 1 empata | `submissions/EXP-079/` | ejecutado (zip verificado; nota pendiente) |
| EXP-080 | 2026-11-06 | D5 | Receta de EXP-067 con MixUp en lugar de CutMix (`cutmix_share` 0), un factor (IDEA-038) | EXP-067 | OOF 0,857 [0,852; 0,862] / 0,872 / 0,580 | −0,08 pp [−0,32; +0,17], no concluyente; mean recall −0,31 pp [−0,61; −0,04] | `experiments/oof/EXP-080_dinov3_nocutmix_f*`, `experiments/cv/EXP-080_dinov3_nocutmix*` | ejecutado (refutada: se mantiene EXP-067) |
| EXP-081 | 2026-11-07 | D5 | Receta de EXP-067 con las 18 746 imágenes etiquetadas, 3 semillas (IDEA-036) | EXP-067 | — (sin validación: todas las imágenes se usan para entrenar) | — | `experiments/ensembles/EXP-081_test_probs.npz`, `submissions/EXP-081_mix/`, `submissions/EXP-081_solo/` | ejecutado; **test: mix 86,64 % (envío previsto), solo 86,89 %** |
| EXP-082 | 2026-11-07 | D4 (informe) | Top-k de la receta de la entrega 4 en 5 folds y cómo falla cuando la clase correcta es la 2.ª opción (análisis, sin GPU) | EXP-066 | top-1 0,854 · **top-2 0,949** [0,946; 0,952] · top-3 0,982 | 65 % de los errores tienen la clase correcta 2.ª (+9,5 pp); Truck 0,59 → 0,89 | `experiments/analysis/EXP-082/topk_EXP-066_dinov3_dp.json` | ejecutado |
| EXP-083 | 2026-11-08 | D5 | Receta de EXP-067 + volteos aleatorios (grupo D4 completo), un factor (IDEA-039) | EXP-067 | OOF 0,8575 [0,852; 0,862] / 0,876 / 0,577 | −0,01 pp [−0,25; +0,23], 1/5 folds: no concluyente | `experiments/oof/EXP-083_dinov3_d4_f*`, `experiments/cv/EXP-083_dinov3_d4*` | ejecutado (refutada: se mantiene EXP-067) |
| EXP-084 | 2026-11-08 | D5 | Cribado en los folds 1-2 de 5 variantes de un factor de la receta de EXP-067: label smoothing 0, drop path 0,1, lr 8e-5, LLRD 0,9 y cabeza CLS + media de parches (IDEA-040, IDEA-041) | EXP-067 | lr8e5 0,860 (OOF) | lr8e5 0,878 | `experiments/oof/EXP-084_*`, `experiments/cv/` | validado: pasan el cribado lr8e5 y llrd09; en 5 folds lr8e5 +0,27 pp [+0,05; +0,49] (aceptada), llrd09 +0,20 pp (4/5 folds); no se reentrena el modelo final (DEC-014 de detección) |

---

## Experimentos

### EXP-000: Baseline del enunciado
- **Fecha:** entrada 2026-10-02, ejecutado 2026-10-03 · **Etapa:** ffNN · **Base:** — · **Estado:** ejecutado
- **Hipótesis:** el modelo del enunciado es una cota inferior; sirve para medir cuánto aporta cada mejora posterior.
- **Configuración:** `Flatten(224×224×3) → ReLU → Dense(13) → softmax` (1 956 877 parámetros) · Adam con AMSGrad [R4] (lr = 1e-3, clipnorm = 1.0) · batch 16 · 20 épocas · split 90/10 aleatorio (`random_state=1`, 16 871 / 1 875 imágenes) · píxeles crudos en [0, 255], sin augmentation · **sin semilla fija** (no es reproducible exactamente).
- **Ejecución:** notebook completo, sin interfaz (nbclient, fuera del repo), con el kernel global: Python 3.12, TF 2.20, **CPU** (celda 1 original, CHG-004). En las salidas guardadas solo se colapsaron los redibujados `\r` de la barra de progreso, para dejar lo mismo que se vería en pantalla. `prediction.json` (test, 2 365 imágenes) se generó con el modelo de la época 17. El test no tiene etiquetas locales: su puntuación solo se obtiene en la competición.
- **Fundamento:** el ReLU sobre píxeles no negativos es la identidad (ver ISS-001), así que el modelo es una **regresión logística multinomial** sobre 150 528 píxeles: fronteras de decisión lineales en el espacio de píxeles, sin invarianza alguna a traslación ni rotación [R8 §6.1]. No se espera que generalice bien. La accuracy debe compararse con el 19,2 % de la clase mayoritaria y el mean recall con el 7,7 % del azar.
- **Resultados** (run `EXP-000_20261003-025155`, mejor época 17 de 20):
  - **val acc 0,385 · mean recall 0,340 · mean precision 0,286 · min recall 0,000** · train acc en la época 17: 0,371.
  - **Recall por clase** (casos en validación): Small car 0,81 (329) · Excavator 0,79 (81) · Pylon 0,56 (32) · Building 0,43 (363) · Storage tank 0,41 (152) · Cargo plane 0,41 (59) · Motorboat 0,30 (109) · Shipping container 0,30 (135) · Dump truck 0,20 (118) · Bus 0,20 (174) · **Truck 0 (241) · Fishing vessel 0 (73) · Helipad 0 (9)**.
  - **Truck y Fishing vessel no se predicen nunca.** Clases sobrepredichas: Small car (527 predicciones para 329 casos), Excavator (281 para 81) y Storage tank (288 para 152).
  - **Confusiones principales** (porcentaje de la clase real): Dump truck → Excavator 47 % · Motorboat → Small car 38 % · Bus → Small car 35 % · Truck → Small car 32 % · Building → Storage tank 19 % · Truck → Excavator 17 % · Truck → Storage tank 17 %.
  - **Curvas** (`history.csv`): la train acc sube despacio de 0,26 a 0,37. La pérdida se queda entre ~3 100 y ~4 300 en train y entre ~2 650 y ~5 700 en val durante todo el entrenamiento; lo razonable sería ≈ ln 13 ≈ 2,6 o menos. La val acc oscila entre 0,18 y 0,39 de una época a otra (σ = 0,048; media de las épocas 11–20: 0,317). La lr se mantuvo en 1e-3 las 20 épocas: ningún callback actuó (ISS-002 confirmada).
  - **Tiempos:** 70 min de entrenamiento (época 1: 446 s, 422 ms/paso con lecturas en frío; épocas 2–20: 111–401 s, media de 197 s, irregular). Predicción de validación: 133 s. Test: 174 s. RAM libre al empezar: 1,5 GB (ISS-005).
- **Conclusión:**
  - **Hipótesis confirmada:** es una cota inferior. Duplica la accuracy de la clase mayoritaria (0,385 frente a 0,192) y multiplica por 4,4 el mean recall del azar (0,340 frente a 0,077).
  - **No hay overfitting** (val ≥ train): el límite es de sesgo y, sobre todo, de **optimización**. La regularización (IDEA-007) no es prioritaria todavía.
  - **Por qué la pérdida es enorme y la val acc oscila:** con entradas no negativas, todos los pesos de una fila reciben gradientes del mismo signo [R1 §4.3]. Adam da pasos de tamaño ≈ lr por parámetro, sea cual sea la escala del gradiente (por eso `clipnorm=1.0` no lo limita) [R4 §2.1]. Un solo paso puede mover un logit unos 10⁻³ × 150 528 × 62 ≈ 9 300 (estimación con la media de píxel real). Con logits de ~10³, la softmax está saturada y la cross-entropy ≈ max_j z_j − z_y (log-sum-exp ≈ max). Solo aprenden los ejemplos mal clasificados, con un gradiente de magnitud fija: el entrenamiento se comporta como un perceptrón multiclase, que no converge si las clases no son linealmente separables [R17 §4.1.7]. Por eso la frontera salta de época en época. La oscilación (σ = 0,048) es unas 4 veces el error muestral de la validación (√(0,385·0,615/1875) ≈ 0,011), así que es inestabilidad del modelo, no ruido de la muestra. Todo esto apunta a **IDEA-001 como el cambio con más impacto esperado**.
  - **Clases que nunca se predicen:** que Helipad no se prediga encaja con el desbalance (IDEA-005). Truck, en cambio, es la 3.ª clase más frecuente (2 210 imágenes), así que su recall 0 no se explica por el desbalance. Hipótesis (sin verificar): con la softmax saturada, la fila de logits de Truck pierde siempre frente a las de Small car, Excavator y Storage tank, hacia las que van sus errores; para un clasificador lineal sobre píxeles crudos, esas clases ocupan regiones solapadas. Comprobarlo tras IDEA-001: si con la entrada normalizada Truck empieza a predecirse, la causa era la optimización.
  - **El 0,385 es optimista:** es el máximo de 20 épocas muy ruidosas, elegido y medido sobre la misma validación [R18]. Un valor más representativo es la media de las épocas 11–20 (0,317). Hasta que se estabilice el entrenamiento, comparar experimentos por su mejor época exagera las diferencias.
- **Siguiente paso:** IDEA-009 (caché, un CHG que no cambia el modelo) para pasar de ~70 min a minutos por run. Después EXP-001 = IDEA-003: el split estratificado cambia el conjunto de validación, así que EXP-001 pasa a ser la nueva base y los números de EXP-000 no son comparables con los siguientes. Luego EXP-002 = IDEA-001.

### EXP-001: Baseline con semilla fija y split estratificado (fase 0)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** EXP-000 · **Estado:** ejecutado · **Idea:** IDEA-003 (probada)
- **Hipótesis:** mismo modelo y entrenamiento que EXP-000; solo cambia el conjunto de validación (estratificado) y el run pasa a ser reproducible. Es la referencia del plan de fases (DEC-006).
- **Cambio:** `train_test_split(..., stratify=labels)` y semilla 1 (`keras.utils.set_random_seed` + determinismo de TF, CHG-007). Imágenes desde la caché (CHG-007).
- **Fundamento:** IDEA-003. Con estratificación, cada clase tiene en validación exactamente su 10 % (Helipad: 11 casos frente a los 9 de EXP-000), y la semilla elimina la varianza entre runs que hace inconcluyentes diferencias de ~1 pp [R9].
- **Configuración:** `Flatten → ReLU → Dense(13) → softmax` (1 956 877 parámetros), píxeles crudos, Adam AMSGrad lr = 1e-3 con clipnorm = 1, batch 16, 20 épocas, callbacks originales (ReduceLROnPlateau con paciencia 10, EarlyStopping con paciencia 40, checkpoint sobre `val_accuracy`). Run `EXP-001` en `experiments/experiments.csv`, que es la evidencia de este y de todos los EXP siguientes.
- **Resultados:** mejor época 12 de 20 · **val acc 0,389 · mean recall 0,282 · min recall 0** (Fishing vessel y Helipad nunca se predicen; Motorboat 0,02, Excavator 0,06) · train acc 0,438 (en inferencia) · pérdida de train ~3 200–3 800 durante todo el run · 290 s (14,5 s por época, GPU).
- **Conclusión:** reproduce el comportamiento de EXP-000: softmax saturada (pérdida de ~10³), oscilación de la val acc (σ = 0,041 en las últimas 10 épocas) y clases que no se predicen nunca. La val acc es similar (0,389 frente a 0,385), pero el mean recall es menor (0,282 frente a 0,340): las validaciones son distintas, y con estas oscilaciones el mejor valor de 20 épocas depende mucho de la suerte. No se comparan. **Esta es la línea base del plan.**
- **Siguiente paso:** fase 1 (EXP-002).

### EXP-002: Normalizar la entrada con `Rescaling(1/255)` (fase 1)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** EXP-001 · **Estado:** ejecutado · **Idea:** IDEA-001 (probada; la estandarización por canal va en EXP-004)
- **Hipótesis:** escalar a [0, 1] reduce la magnitud de los logits y desatura la softmax, así que mejora mucho la optimización (IDEA-001, conclusión de EXP-000).
- **Cambio:** `Input(224, 224, 3) → Rescaling(1/255)` como primera capa del modelo. Al ir dentro del modelo, train, validación y test reciben el mismo preprocesado sin tocar el resto del código.
- **Fundamento:** IDEA-001 [R1 §4.3].
- **Resultados:** mejor época 20 de 20 · **val acc 0,418 · mean recall 0,365 (+8,3 pp frente a EXP-001) · min recall 0** (Helipad) · train acc 0,550 · pérdida de train: 13,6 en la época 1 y 4,2 en la 20 (de ~3 500 en EXP-001). ReduceLROnPlateau actuó una vez (lr 1e-3 → 1e-4). 271 s.
- **Conclusión:** **se confirma** en parte. Mejora clara del mean recall; Fishing vessel (0,45) y Motorboat (0,42) pasan a predecirse. Pero la pérdida de la época 1 es 13,6 y no ln 13 ≈ 2,6: con 150 528 entradas en [0, 1] (media ≈ 0,24), un paso de Adam de tamaño ≈ lr por peso mueve un logit hasta ≈ 1e-3 × 150 528 × 0,24 ≈ 36, así que la softmax se vuelve a saturar enseguida [R4 §2.1]. Apunta a que lr = 1e-3 es alta para este modelo (fase 5.1) y a que centrar la entrada debería ayudar (EXP-004). La val acc sigue oscilando (σ = 0,064 en las últimas 10 épocas) y la mejor época es la última: el entrenamiento no había terminado (ISS-002, EXP-003). Aparece una brecha train-val de 13 pp: el modelo lineal ya empieza a memorizar.
- **Siguiente paso:** CHG-008 y EXP-003.

### EXP-003: Callbacks acoplados a la duración real del entrenamiento y métrica vigilada (fase 1)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** CHG-008 (= EXP-002 sin el ReLU tras `Flatten`) · **Estado:** ejecutado · **Idea:** IDEA-004 (probada) · **Resuelve:** ISS-002
- **Hipótesis:** con paciencias acordes al número de épocas, ReduceLROnPlateau baja la lr cuando la validación se estanca, lo que estabiliza el final del entrenamiento, y EarlyStopping lo termina. Vigilar una señal más suave que `val_accuracy` debería elegir mejor la época.
- **Cambio:** `epochs` 20 → 60, `EarlyStopping` con paciencia 40 → 10 (el mejor modelo se recupera del checkpoint), `ReduceLROnPlateau` con paciencia 10 → 4 (factor 0,1). Se prueban tres métricas vigiladas (checkpoint, EarlyStopping y ReduceLROnPlateau a la vez): `val_loss`, `val_accuracy` y `val_mean_recall`.
- **Fundamento:** parada temprana como regularización [R8 §7.8]; bajar la lr al estancarse reduce el ruido del gradiente estocástico cerca del mínimo [R8 §8.3.1]. Las paciencias (4 y 10) son heurísticas.
- **Resultados:**

| Métrica vigilada | Mejor época / épocas | val acc | mean recall | min recall | train acc | Tiempo |
|---|---|---|---|---|---|---|
| `val_loss` | 50 / 60 | 0,410 | 0,365 | 0,182 | 0,576 | 823 s |
| `val_accuracy` | 10 / 20 | 0,417 | 0,338 | 0,081 | 0,513 | 253 s |
| **`val_mean_recall`** | **24 / 34** | **0,413** | **0,382** | **0,199** | 0,560 | 434 s |

  En las tres, ReduceLROnPlateau actúa varias veces (lr hasta 1e-6 o menos) y la val acc se estabiliza: σ de las últimas 10 épocas 0,001–0,013, frente a 0,064 en EXP-002.
- **Conclusión:**
  - **Se confirma:** los callbacks ya actúan, y con la lr reducida desaparecen las oscilaciones y las clases con recall 0 (min recall de 0 a ~0,19).
  - Vigilando `val_accuracy`, EarlyStopping corta en la época 20 tras un máximo temprano y ruidoso (época 10).
  - `val_mean_recall` da el mejor mean recall (+1,7 pp sobre `val_loss`, poco concluyente con una semilla) y en menos tiempo. **Se elige `val_mean_recall`**, porque además coincide con la métrica de decisión (DEC-006). Contrapartida: la época se elige con la misma métrica con la que se compara, así que la cifra es algo optimista [R18].
- **Siguiente paso:** EXP-004 (estandarizar en lugar de escalar).

### EXP-004: Estandarización por canal en lugar de `/255` (fase 1)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** EXP-003 (`val_mean_recall`) · **Estado:** ejecutado
- **Hipótesis:** centrar en cero y escalar a varianza 1 mejora el condicionamiento [R1 §4.3] y debería superar a `/255`, que deja las entradas en [0, 1] con media ≈ 0,24.
- **Cambio:** `keras.layers.Normalization(mean, variance)` por canal, con la media y la varianza de **train** (sin información de validación), en lugar de `Rescaling(1/255)`.
- **Resultados:** mejor época 12 de 22 · **val acc 0,367 · mean recall 0,344 (−3,8 pp frente a EXP-003) · min recall 0,181** · train acc 0,501 · pérdida de train en la época 1: **60,2** (13,6 con `/255`) · 277 s.
- **Conclusión:** **se refuta** con este optimizador. Con Adam, cada peso se mueve ≈ lr por paso, sea cual sea su gradiente [R4 §2.1], así que el cambio de un logit en un paso escala con Σ|x_i|. Las entradas estandarizadas tienen |x| medio ≈ 0,8, frente a ≈ 0,24 con `/255`: los logits se mueven unas 3 veces más por paso y la softmax se satura antes (pérdida inicial 60 frente a 13,6). La ventaja de centrar queda tapada por una lr demasiado alta. **Se mantiene `Rescaling(1/255)`.** Volver a probar cuando la lr esté ajustada (IDEA-010).
- **Siguiente paso:** fase 2, la resolución de entrada (EXP-005).

### EXP-005: Resolución de entrada (fase 2)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** EXP-003 (`val_mean_recall`) + una capa oculta `Dense(256, relu, he_normal)` · **Estado:** ejecutado · **Idea:** IDEA-006 (probada; primera prueba de IDEA-002)
- **Hipótesis:** a 224×224 la primera capa tiene 150 528 × 256 ≈ 38,5 M de pesos para 16 871 imágenes: mucha varianza. Reducir la imagen (con promedio por área, CHG-007) divide los parámetros de la primera capa por 4 (112), 12 (64) o 49 (32) a cambio de perder detalle fino (Small car, Pylon). Se espera un óptimo en 32–64.
- **Cambio:** solo la resolución de entrada, con la misma arquitectura `Flatten → Dense(256) → Dense(13)` en todas. Rejilla del plan: 32, 64, 112, 224. Ampliada a 8, 16, 24 y 48 porque el óptimo caía en el borde. Además, una rejilla conjunta resolución × lr (16, 32 y 64 con 3–4 lr cada una), porque la accuracy de train también caía con la resolución (ver conclusión).
- **Fundamento:** compromiso sesgo-varianza: menos parámetros libres por ejemplo reducen la varianza del estimador [R8 §5.4]. Un MLP con capa oculta es un aproximador universal [R3; R8 §6.4.1]; He init para ReLU [R2]. El submuestreo por área es un filtro paso bajo, que evita el aliasing [R19, cap. 4].
- **Resultados** (mean recall de validación; ids `EXP-005_r<res>[_lr<lr>]` en `experiments.csv`):

| lr \ resolución | 8 | 16 | 24 | 32 | 48 | 64 | 112 | 224 |
|---|---|---|---|---|---|---|---|---|
| 3e-3 | | 0,510 | | | | | | |
| **1e-3** | 0,499 | **0,549** | 0,535 | 0,497 | 0,469 | 0,427 | 0,325 | 0,129 |
| 3e-4 | | 0,511 | | **0,524** | | 0,463 | | |
| 1e-4 | | 0,342 | | 0,474 | | **0,510** | | |
| 3e-5 | | | | | | 0,395 | | |

  - Mejor run: **`EXP-005_r16`** (16×16, lr = 1e-3, 200 205 parámetros): **val acc 0,600 · mean recall 0,549 · min recall 0,182** (Helipad: 2 de 11) · train acc 0,661, train mean recall 0,609 · mejor época 26 de 36 · 279 s (7,8 s por época).
  - A lr = 1e-3, la **métrica de train baja con la resolución, igual que la de validación**: 0,609 (16) → 0,469 (64) → 0,133 (224). A 224, la pérdida de train se queda en ≈ 2,28 desde la época 2 (≈ la entropía de las frecuencias de clase) y la accuracy en ≈ 0,21 (clase mayoritaria: 19 %): la red ha colapsado a la distribución a priori.
  - Recall por clase en `EXP-005_r16`: Small car 0,83 · Cargo plane 0,77 · Building 0,76 · Excavator 0,67 · Fishing vessel 0,62 · Shipping container 0,59 · Pylon 0,58 · Storage tank 0,52 · Bus 0,45 · Motorboat 0,45 · Dump truck 0,44 · Truck 0,27 · Helipad 0,18.
- **Conclusión:**
  - **Se confirma que conviene reducir mucho la resolución, pero no por el motivo previsto.** A lr fija, el empeoramiento con la resolución es sobre todo un **problema de optimización** (subajuste: train y val bajan juntas), no de varianza. Con Adam, cada peso se mueve ≈ lr por paso [R4 §2.1], así que una preactivación se mueve ≈ lr · Σ|x_i|, que crece con el número de entradas. Pasos de ese tamaño dejan muertas las ReLU, que ya no reciben gradiente [R8 §6.3.1]. **Medido** con los modelos guardados (unidades de la capa oculta que no se activan con ninguna imagen de validación): **28 % a 16×16, 74 % a 64, 79 % a 112 y 93 % a 224** (activación media: 20,9 %, 3,1 %, 1,1 % y 0,1 %). La lr óptima cae ≈ ×3 cada vez que se dobla el lado (×4 entradas): 16 → 1e-3, 32 → 3e-4, 64 → 1e-4.
  - Comparando cada resolución con su mejor lr, **16×16 sigue ganando** (0,549 frente a 0,524 de 32×32 y 0,510 de 64×64), con el modelo más pequeño y las épocas más rápidas. 8×8 pierde detalle (0,499). La diferencia 16 frente a 32 (2,5 pp) es moderada con una sola semilla.
  - **Se elige 16×16 con lr = 1e-3** como base de las fases siguientes; 32×32 con lr = 3e-4 queda como segundo candidato, a revisar en la fase 9.
  - La primera capa oculta (IDEA-002) ya aporta: a 224, la regresión softmax de EXP-003 daba 0,382, y a 16×16 con `Dense(256)` se llega a 0,549 (dos factores a la vez; no se atribuye por separado).
  - *Añadido con CHG-017 (2026-10-04):* las unidades inactivas de los 16 runs, medidas con los modelos guardados, ya están en `history/EXP-005_*.json` (`val.inactive_units`). Confirman las cifras de arriba y muestran que **la fracción crece también con la lr**: a 16×16, 5 % (1e-4), 13 % (3e-4), 28 % (1e-3) y 59 % (3e-3); a 64×64, 17 % (3e-5), 32 % (1e-4), 54 % (3e-4) y 74 % (1e-3). Con la mejor lr de cada tamaño queda en un nivel parecido: 28 % (16, 1e-3), 25 % (32, 3e-4) y 32 % (64, 1e-4). Encaja con que lo que mata las ReLU es el tamaño del paso en la preactivación, ≈ lr · Σ|x_i| [R4 §2.1; R8 §6.3.1]. Ordenadas por lr × número de entradas, las 16 medidas crecen de forma monótona; es una observación sobre estos runs, no una ley comprobada.
  - *Corrección (ISS-008):* a 224×224 el colapso a la distribución a priori dura unas 11 épocas (pérdida de train 2,27–2,32, accuracy 0,21–0,22). Después se recupera en parte: la pérdida baja a 2,03 y la accuracy de train llega a 0,315 al final del run.
- **Siguiente paso:** fase 3, la arquitectura (EXP-006).

### EXP-006: Profundidad y anchura de la red (fase 3)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-005_r16` · **Estado:** ejecutado · **Idea:** IDEA-002 (probada)
- **Hipótesis:** con 768 entradas, ensanchar o añadir capas aumenta la capacidad; mientras la brecha train-val sea pequeña (≈ 6 pp en la base), más capacidad debería mejorar la validación hasta que empiece el sobreajuste.
- **Cambio:** solo las capas ocultas: 1 capa (64, 128, 256, 512, 1024), 2 capas (256-128, 512-128, 512-256, 1024-256), 3 en embudo (512-256-128, 1024-512-256) y una estrecha y profunda (256-256-256-256) para comparar con presupuestos de parámetros parecidos.
- **Fundamento:** con una capa basta en teoría [R3], pero la profundidad puede representar algunas funciones con exponencialmente menos unidades [R8 §6.4.1]. Capacidad frente a generalización [R8 §5.2].
- **Resultados** (ids `EXP-006_h<capas>`; "inactivas" = unidades de la 1.ª capa oculta muertas en validación, CHG-009):

| Capas ocultas | Parámetros | train acc | val acc | train mean recall | **val mean recall** | min recall | Inactivas |
|---|---|---|---|---|---|---|---|
| 64 | 50 061 | 0,573 | 0,526 | 0,507 | 0,468 | 0,091 | 31 % |
| 128 | 100 109 | 0,611 | 0,569 | 0,558 | 0,514 | 0,182 | 31 % |
| 256 | 200 205 | 0,661 | 0,600 | 0,609 | 0,549 | 0,182 | 28 % |
| 512 | 400 397 | 0,671 | 0,595 | 0,629 | 0,543 | 0,182 | 27 % |
| 1024 | 800 781 | 0,698 | 0,602 | 0,659 | 0,562 | 0,272 | 25 % |
| 256-128 | 231 437 | 0,717 | 0,599 | 0,674 | 0,565 | 0,244 | 23 % |
| 512-128 | 461 069 | 0,723 | 0,605 | 0,684 | 0,560 | 0,182 | 23 % |
| 512-256 | 528 397 | 0,649 | 0,590 | 0,602 | 0,548 | 0,182 | 20 % |
| 1024-256 | 1 053 197 | 0,755 | 0,610 | 0,716 | 0,561 | 0,182 | 25 % |
| 512-256-128 | 559 629 | 0,789 | 0,603 | 0,762 | 0,568 | 0,312 | 25 % |
| 1024-512-256 | 1 446 925 | 0,976 | 0,596 | 0,968 | 0,572 | 0,281 | 33 % |
| **256-256-256-256** | 397 581 | 0,796 | 0,604 | 0,777 | 0,572 | 0,294 | 34 % |

- **Conclusión:**
  - **Se confirma en parte.** Más capacidad ayuda hasta ~200 k parámetros. A partir de ahí la validación se estanca en 0,56–0,57 (todas dentro de ~1 pp, no concluyente con una semilla), mientras **train sigue subiendo** (accuracy 0,66 → 0,98): la capacidad extra se gasta en memorizar. Es el paso del buen ajuste al **sobreajuste**, que tratará la fase 6.
  - Con el mismo presupuesto (~400 k), **la red estrecha y profunda gana a la ancha**: 256×4 da 0,572 y una capa de 512 da 0,543 (+2,9 pp), en línea con [R8 §6.4.1].
  - **Se elige 256-256-256-256**: empata en lo más alto con 1024-512-256 con 3,6 veces menos parámetros, mucha menos brecha (train acc 0,80 frente a 0,98) y el mejor min recall (0,294). La elección es por simplicidad, no por rendimiento.
  - Entre el 20 % y el 34 % de las ReLU de la primera capa están muertas en todas las arquitecturas: lo pone a prueba la fase 4.
- **Siguiente paso:** fase 4, las activaciones (EXP-007).

### EXP-007: Función de activación de las capas ocultas (fase 4)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-006_h256-256-256-256` (ReLU + He) · **Estado:** ejecutado
- **Hipótesis:** con un 34 % de ReLU muertas en la primera capa, las activaciones que dejan pasar gradiente para entradas negativas (LeakyReLU, ELU, GELU, SELU) deberían aprovechar mejor la red. tanh, con saturación en los dos lados, se espera peor.
- **Cambio:** solo la activación de las capas ocultas, cada una con su inicializador recomendado: LeakyReLU (α = 0,1 y 0,3), ELU y GELU con `he_normal`; SELU con `lecun_normal`; tanh con `glorot_uniform`.
- **Fundamento:** LeakyReLU [R21], ELU [R22], GELU [R23], SELU con `lecun_normal` (red autonormalizante) [R24], Glorot para activaciones simétricas [R25], He para la familia ReLU [R2]. ReLU muertas [R8 §6.3.1].
- **Resultados** (ids `EXP-007_<activación>`; la fila de ReLU es la base):

| Activación | Mejor época / épocas | train acc | val acc | train mean recall | **val mean recall** | min recall | Inactivas |
|---|---|---|---|---|---|---|---|
| ReLU (base) | 21 / 31 | 0,796 | 0,604 | 0,777 | 0,572 | 0,294 | 33,6 % |
| LeakyReLU α = 0,1 | 19 / 29 | 0,717 | 0,596 | 0,676 | 0,544 | 0,182 | 0,4 % |
| **LeakyReLU α = 0,3** | 30 / 40 | 0,819 | 0,635 | 0,813 | 0,591 | 0,273 | 0,0 % |
| ELU | 27 / 37 | 0,969 | 0,595 | 0,967 | 0,561 | 0,344 | 0,0 % |
| GELU | 32 / 42 | 0,999 | 0,601 | 0,999 | 0,583 | 0,344 | 5,9 % |
| SELU (`lecun_normal`) | 28 / 38 | 0,923 | 0,601 | 0,923 | 0,569 | 0,273 | 0,0 % |
| tanh (`glorot_uniform`) | 20 / 30 | 0,764 | 0,574 | 0,726 | 0,526 | 0,182 | 1,2 % |

- **Conclusión:**
  - **Se confirma en parte.** Todas las alternativas eliminan las unidades muertas (34 % con ReLU → ≈ 0 %; GELU 5,9 %), y ninguna muestra una pérdida que no baje al principio. **LeakyReLU con α = 0,3 es la mejor** en mean recall (0,591, +1,9 pp) y en accuracy (0,635, +3,1 pp).
  - Pero quitar las neuronas muertas no basta: LeakyReLU con α = 0,1 queda *por debajo* de ReLU (0,544), así que parte de estas diferencias de 1–3 pp es ruido de una sola semilla [R9]. No hay que sobreinterpretar la ventaja de α = 0,3.
  - GELU, ELU y SELU llegan a una train acc de 0,92–1,00 y su pérdida de validación **sube** desde la época ~12: memorizan más fácilmente sin generalizar mejor. tanh es la peor, como se esperaba de una activación que satura por los dos lados [R25].
  - **Se elige LeakyReLU con α = 0,3** (`he_normal`).
  - *Añadido al cerrar la fase 5:* repetido con las semillas 2 y 3, da **0,587 ± 0,004** de mean recall y 0,626 ± 0,008 de val acc.
- **Siguiente paso:** fase 5.1, la learning rate (EXP-008).

### EXP-008: Learning rate de Adam y de SGD con momentum (fase 5.1)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-007_leaky0.3` con **≤ 20 épocas** · **Estado:** ejecutado
- **Hipótesis:** la lr es el hiperparámetro más influyente [R26 §3.1.1]. Para Adam se espera el óptimo cerca de 1e-3, el valor que ya mostró ser bueno a 16×16 en la rejilla de EXP-005. SGD con momentum, al no normalizar por la magnitud del gradiente, necesitará lr mayores (1e-2 a 1e-1).
- **Cambio:** Adam (AMSGrad, clipnorm = 1) con lr ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}; SGD con momentum 0,9 y lr ∈ {1e-3, 1e-2, 1e-1}. Rejilla logarítmica.
- **Presupuesto:** la fase 5 explora con runs cortos (máximo 20 épocas, con EarlyStopping 10 y ReduceLROnPlateau 4), como pide el plan. Por eso la referencia es `EXP-008_adam_lr1e-3` (la configuración de EXP-007 con 20 épocas), no EXP-007: con menos épocas las cifras son más bajas y favorecen a las lr altas, que convergen antes. El modelo final se reentrena más tiempo en la fase 9.
- **Fundamento:** [R26 §3.1.1] (la lr como primer hiperparámetro a ajustar, en escala logarítmica); Adam [R4]; momentum [R8 §8.3.2].
- **Resultados** (ids `EXP-008_<optimizador>_lr<lr>`):

| Variante | Mejor época / épocas | train acc | val acc | train mean recall | **val mean recall** | min recall | s/época |
|---|---|---|---|---|---|---|---|
| Adam lr 1e-4 | 20 / 20 | 0,657 | 0,581 | 0,605 | 0,527 | 0,182 | 10,5 s |
| Adam lr 3e-4 | 16 / 20 | 0,687 | 0,570 | 0,660 | 0,535 | 0,226 | 10,5 s |
| Adam lr 1e-3 | 20 / 20 | 0,665 | 0,559 | 0,652 | 0,518 | 0,222 | 10,4 s |
| Adam lr 3e-3 | 20 / 20 | 0,592 | 0,539 | 0,535 | 0,480 | 0,000 | 10,7 s |
| Adam lr 1e-2 | 17 / 20 | 0,642 | 0,578 | 0,593 | 0,520 | 0,182 | 10,6 s |
| SGD momentum 0.9 lr 1e-3 | 20 / 20 | 0,571 | 0,533 | 0,498 | 0,455 | 0,000 | 7,5 s |
| SGD momentum 0.9 lr 1e-2 | 20 / 20 | 0,773 | 0,609 | 0,747 | 0,582 | 0,364 | 7,4 s |
| SGD momentum 0.9 lr 1e-1 | 20 / 20 | 0,622 | 0,547 | 0,589 | 0,512 | 0,182 | 7,6 s |

- **Conclusión:**
  - **Adam es casi insensible a la lr entre 1e-4 y 1e-2** con este presupuesto: todo cae en 0,52–0,535 salvo 3e-3 (0,480), y esas diferencias son del orden del ruido de una semilla. No diverge ni a 1e-2, probablemente por `clipnorm = 1` y AMSGrad. El mejor punto es 3e-4 (0,535).
  - **SGD con momentum 0,9 y lr = 1e-2 es claramente el mejor** (0,582, val acc 0,609, min recall 0,364): +4,7 pp sobre el mejor Adam con el mismo presupuesto, y cada época es un 30 % más rápida (menos estado del optimizador). A 1e-3 avanza demasiado despacio (0,455) y a 1e-1 es inestable (0,512).
  - **El presupuesto de 20 épocas pesa:** la referencia (Adam 1e-3) da 0,518 frente a 0,591 en EXP-007, cuya mejor época fue la 30. Varias variantes tienen su mejor época en la 20.ª, así que este barrido mide también la velocidad de convergencia. Al cerrar la fase 5 se comprueba la configuración ganadora con el presupuesto completo frente a EXP-007.
  - Se siguen ambos: **SGD con lr = 1e-2** para el barrido de momentum, y **Adam con lr = 3e-4** para sus β.
- **Siguiente paso:** fase 5.2, momentum y comparación de optimizadores (EXP-009).

### EXP-009: Momentum y comparación de optimizadores (fase 5.2)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-008_sgdm_lr1e-2` (SGD) y `EXP-008_adam_lr3e-4` (Adam), ≤ 20 épocas · **Estado:** ejecutado
- **Hipótesis:** momentum alto (0,9–0,95) acelera SGD al promediar gradientes en direcciones consistentes; 0,99 puede volverse inestable a lr = 1e-2 (la lr efectiva es lr/(1 − m) = 1). Nesterov suele ayudar un poco. En Adam, β₁ hace el papel del momentum; β₂ = 0,99 adapta antes la escala.
- **Cambio:** SGD (lr = 1e-2) con momentum ∈ {0; 0,5; 0,9; 0,95; 0,99}, con y sin Nesterov; Adam (lr = 3e-4) con β₁ ∈ {0,8; 0,95} y β₂ = 0,99; RMSprop con lr ∈ {1e-4, 3e-4, 1e-3, 3e-3}. Cada optimizador se compara con su mejor lr.
- **Fundamento:** momentum y Nesterov [R8 §8.3.2–8.3.3; R27]; Adam [R4]; RMSprop [R8 §8.5.2].
- **Resultados** (ids `EXP-009_*`; SGD con momentum 0,9 sin Nesterov es `EXP-008_sgdm_lr1e-2`: 0,582):

| Variante | Mejor época / épocas | train acc | val acc | **val mean recall** | min recall |
|---|---|---|---|---|---|
| SGD lr 1e-2 momentum 0.0 | 14 / 20 | 0,542 | 0,519 | 0,459 | 0,000 |
| SGD lr 1e-2 momentum 0.5 | 20 / 20 | 0,642 | 0,576 | 0,524 | 0,182 |
| SGD lr 1e-2 momentum 0.95 | 20 / 20 | 0,614 | 0,537 | 0,508 | 0,182 |
| SGD lr 1e-2 momentum 0.99 | 20 / 20 | 0,572 | 0,520 | 0,451 | 0,182 |
| SGD lr 1e-2 momentum 0.5 Nesterov | 20 / 20 | 0,645 | 0,573 | 0,526 | 0,182 |
| SGD lr 1e-2 momentum 0.9 Nesterov | 18 / 20 | 0,695 | 0,584 | 0,559 | 0,249 |
| SGD lr 1e-2 momentum 0.95 Nesterov | 14 / 20 | 0,681 | 0,601 | 0,572 | 0,182 |
| SGD lr 1e-2 momentum 0.99 Nesterov | 20 / 20 | 0,611 | 0,553 | 0,506 | 0,182 |
| Adam beta_1 0.8 | 17 / 20 | 0,703 | 0,595 | 0,553 | 0,213 |
| Adam beta_1 0.95 | 20 / 20 | 0,761 | 0,614 | 0,569 | 0,273 |
| Adam beta_2 0.99 | 20 / 20 | 0,747 | 0,603 | 0,558 | 0,273 |
| RMSprop lr 1e-4 | 20 / 20 | 0,636 | 0,554 | 0,528 | 0,182 |
| RMSprop lr 3e-4 | 14 / 20 | 0,697 | 0,601 | 0,562 | 0,182 |
| RMSprop lr 1e-3 | 18 / 20 | 0,629 | 0,551 | 0,516 | 0,091 |
| RMSprop lr 3e-3 | 20 / 20 | 0,647 | 0,562 | 0,536 | 0,182 |
| SGD lr 1e-2 momentum 0.9, seed 2 | 20 / 20 | 0,718 | 0,621 | 0,568 | 0,182 |
| Adam beta_1 0.95, seed 2 | 20 / 20 | 0,758 | 0,625 | 0,582 | 0,273 |
| SGD lr 1e-2 momentum 0.9, seed 3 | 17 / 20 | 0,682 | 0,593 | 0,545 | 0,273 |
| Adam beta_1 0.95, seed 3 | 16 / 20 | 0,687 | 0,587 | 0,564 | 0,226 |

  **Ruido entre semillas** (los dos finalistas, semillas 1, 2 y 3): SGD con momentum 0,9 → 0,582 / 0,568 / 0,545 = **0,565 ± 0,018**; Adam con β₁ = 0,95 → 0,569 / 0,582 / 0,564 = **0,571 ± 0,009** (val acc 0,608 ± 0,014 y 0,608 ± 0,019).
- **Conclusión:**
  - **El momentum importa:** SGD sin momentum se queda en 0,459 y con 0,9 llega a 0,582. A partir de 0,95 empeora (0,99: 0,451), porque la lr efectiva lr/(1 − m) se vuelve demasiado grande [R27]. Nesterov no da una ventaja consistente (mejor con 0,95, peor con 0,9).
  - En Adam, β₁ = 0,95 (0,569) y β₂ = 0,99 (0,558) mejoran la referencia de β = (0,9; 0,999) (0,535), pero β₁ = 0,8 también (0,553): los resultados no son monótonos.
  - RMSprop rinde parecido a Adam en su mejor lr (3e-4: 0,562).
  - **La medida de ruido cambia la lectura de todo el barrido:** con σ ≈ 1–2 pp entre semillas, las diferencias de menos de ~3 pp con una sola semilla no son concluyentes, tanto aquí como en las fases 3–4. Los dos finalistas **empatan** (0,565 ± 0,018 frente a 0,571 ± 0,009).
  - **Se elige Adam con lr = 3e-4 y β₁ = 0,95**: tiene la mitad de varianza entre semillas, en la 5.1 fue casi insensible a la lr (importante para reescalarla en la 5.3), y los ajustes de la 5.5 son de Adam. A cambio, SGD es un 30 % más rápido por época. Elección por robustez, no por rendimiento.
- **Siguiente paso:** fase 5.3, el tamaño de batch (EXP-010).

### EXP-010: Tamaño de batch (fase 5.3)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-009_adam_b1_0.95` (Adam lr = 3e-4, β₁ = 0,95, batch 16), ≤ 20 épocas · **Estado:** ejecutado
- **Hipótesis:** batches mayores dan gradientes menos ruidosos y épocas más rápidas en GPU (menos sobrecarga por paso, CHG-007), pero menos actualizaciones por época; con un presupuesto fijo de 20 épocas pueden quedarse cortos. El ruido de los batches pequeños puede además actuar como regularizador.
- **Cambio:** batch ∈ {32, 64, 128, 256} con lr = 3e-4 · √(batch/16) (regla de la raíz), y con lr = 3e-4 · batch/16 (regla lineal) para 64 y 256.
- **Fundamento:** la regla lineal mantiene la escala del paso de SGD por muestra [R28]; para optimizadores adaptativos se suele proponer la raíz cuadrada (heurística, sin un resultado tan establecido; ver [R29]). Que el batch grande generaliza peor es una observación empírica discutida [R30].
- **Resultados** (ids `EXP-010_bs<batch>_<regla>`):

| Variante | Mejor época / épocas | val acc | **val mean recall** | min recall | s/época | Hasta val acc ≥ 0,58 |
|---|---|---|---|---|---|---|
| batch 16, lr 3e-4 (= `EXP-009_adam_b1_0.95`) | 20 / 20 | 0,614 | 0,569 | 0,273 | 10,6 s | 159 s |
| batch 32, lr 0.00042 (sqrt rule) | 20 / 20 | 0,578 | 0,552 | 0,273 | 4,45 s | 68 s |
| batch 64, lr 0.0006 (sqrt rule) | 20 / 20 | 0,614 | 0,571 | 0,253 | 2,52 s | 34 s |
| batch 128, lr 0.00085 (sqrt rule) | 19 / 20 | 0,611 | 0,566 | 0,273 | 1,44 s | 26 s |
| batch 256, lr 0.0012 (sqrt rule) | 20 / 20 | 0,609 | 0,574 | 0,240 | 0,68 s | 14 s |
| batch 64, lr 0.0012 (linear rule) | 17 / 20 | 0,582 | 0,563 | 0,113 | 2,8 s | 45 s |
| batch 256, lr 0.0048 (linear rule) | 20 / 20 | 0,591 | 0,565 | 0,258 | 0,66 s | 12 s |

  Con el presupuesto completo (60 épocas, EarlyStopping 10), batch 256 da lo mismo (`EXP-010_bs256_sqrt_60ep`: mejor época 20, parada en la 30) y, con 3 semillas, **0,578 ± 0,007** de mean recall y 0,616 ± 0,006 de val acc.
- **Conclusión:**
  - **Todas las variantes caen dentro del ruido** (0,552–0,574 frente a σ ≈ 1–2 pp, EXP-009), con cualquiera de las dos reglas. No se observa la peor generalización de los batches grandes [R30] en este rango.
  - **El coste cae drásticamente:** 10,6 s por época con batch 16 frente a 0,7 s con 256 (×15; con batch 16 manda la sobrecarga por paso de la GPU, CHG-007), y val acc 0,58 se alcanza en 14 s en lugar de 159 s.
  - **Se elige batch 256 con lr = 1,2e-3** (regla de la raíz). Como un run baja de 1 min, se abandona el presupuesto corto de exploración: **vuelta a 60 épocas con EarlyStopping 10, y 3 semillas en cada decisión** a partir de la 5.4.
- **Siguiente paso:** fase 5.4, el schedule de la lr (EXP-011).
- **Nota del challenge de la entrega 1** (dato del usuario, 2026-12-29; `prediction.json` del notebook de la entrega 1, run `EXP-010_20261003-160510`, val acc 0,609): **accuracy 53,23 %**, precision 48,07 %, recall 46,58 %. Queda unos 8 pp por debajo de la validación (0,616 ± 0,006 con 3 semillas; 0,609 el run del notebook). Sin las etiquetas del test no se puede diagnosticar (DEC-020). Se usa en el informe final (`../image-detection`, DEC-014).

### EXP-011: Schedule de la learning rate (fase 5.4)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-010_bs256_sqrt_60ep` (ReduceLROnPlateau, lr = 1,2e-3, 60 épocas) · **Estado:** ejecutado
- **Hipótesis:** un decaimiento suave (coseno) o un warmup que permita una lr inicial mayor pueden encontrar mejores mínimos que reducir la lr a saltos.
- **Cambio:** coseno sobre 60 épocas; decaimiento exponencial (×0,9 por época); warmup lineal de 3 épocas + coseno con lr ×2; warmup de 3 épocas + plateau con lr ×2. Para separar factores, también plateau con lr ×2 sin warmup. Los finalistas, con 3 semillas.
- **Fundamento:** decaimiento de la lr en SGD [R8 §8.3.1]; coseno [R31]; warmup para lr altas o batches grandes [R28].
- **Resultados:**

| Variante | Semillas | val mean recall | val acc |
|---|---|---|---|
| ReduceLROnPlateau, lr 1,2e-3 (base, `EXP-010_bs256_sqrt_60ep`) | 3 | 0,578 ± 0,007 | 0,616 ± 0,006 |
| Coseno | 1 | 0,570 | 0,594 |
| Exponencial 0,9/época | 1 | 0,554 | 0,589 |
| Warmup 3 + coseno, lr ×2 | 1 | 0,581 | 0,604 |
| Plateau, lr ×2 (sin warmup) | 1 | 0,590 | 0,615 |
| Warmup 3 + plateau, lr ×2 | 3 | 0,584 ± 0,028 | 0,613 ± 0,018 |

- **Conclusión:** **ningún schedule supera a la base más allá del ruido.** Con una semilla, warmup + plateau con lr ×2 parecía el mejor (0,594), pero sin warmup da lo mismo (0,590), y con 3 semillas empata con la base con cuatro veces más varianza. El coseno y el exponencial no mejoran (y con EarlyStopping el coseno no llega a completar su ciclo). **Se mantiene ReduceLROnPlateau con lr = 1,2e-3 y sin warmup**, la opción más simple y estable.
- **Siguiente paso:** fase 5.5 (EXP-012).

### EXP-012: Clipnorm, AMSGrad y weight decay desacoplado (fase 5.5)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-010_bs256_sqrt_60ep` · **Estado:** ejecutado
- **Hipótesis:** `clipnorm = 1` y AMSGrad venían del enunciado sin justificar; puede que no aporten. El weight decay desacoplado de AdamW regulariza de forma distinta a la L2 dentro de Adam.
- **Cambio:** sin clipnorm; sin AMSGrad; AdamW con weight decay ∈ {1e-4, 1e-3, 1e-2}. 3 semillas cada uno.
- **Fundamento:** AMSGrad [R4]; AdamW [R32].
- **Resultados:**

| Variante | Semillas | val mean recall | val acc |
|---|---|---|---|
| Base (Adam, AMSGrad, clipnorm 1) | 3 | 0,578 ± 0,007 | 0,616 ± 0,006 |
| Sin clipnorm | 3 | 0,565 ± 0,032 | 0,605 ± 0,017 |
| Sin AMSGrad | 3 | 0,572 ± 0,006 | 0,608 ± 0,003 |
| AdamW, weight decay 1e-4 | 3 | 0,565 ± 0,017 | 0,606 ± 0,011 |
| AdamW, weight decay 1e-3 | 3 | 0,579 ± 0,023 | 0,611 ± 0,010 |
| AdamW, weight decay 1e-2 | 3 | 0,566 ± 0,010 | 0,606 ± 0,008 |

- **Conclusión:** **nada cambia más allá del ruido.** Quitar clipnorm aumenta la varianza entre semillas (σ = 0,032), lo que sugiere que estabiliza algo el entrenamiento, aunque no mejora la media. Se mantiene la base.
- **Cierre de la fase 5, comprobación con 3 semillas frente a EXP-007:** EXP-007 (Adam, lr = 1e-3, β₁ = 0,9, batch 16) da **0,587 ± 0,004** (val acc 0,626 ± 0,008), frente a **0,578 ± 0,007** de la base de la fase 5. La fase 5 cuesta **~1 pp** (algo más de una σ: probablemente real, pero pequeño) a cambio de épocas 15 veces más rápidas. Hipótesis: el ruido del batch pequeño regulariza. Se sigue con batch 256 en las fases 6–8 (3 semillas por variante serían inviables con batch 16), y el modelo final se vuelve a probar con batch 16 en la fase 9 (IDEA-011).
- **Siguiente paso:** fase 6, la regularización (EXP-013).

### EXP-013: Regularización (fase 6)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-010_bs256_sqrt_60ep` (3 semillas: 0,578 ± 0,007) · **Estado:** ejecutado · **Idea:** IDEA-007
- **Hipótesis:** la brecha train-val de la base (train acc ≈ 0,76 frente a 0,62 en val) indica sobreajuste; regularizar debería cerrarla y, con suerte, subir la validación.
- **Cambio:** una técnica cada vez: Dropout ∈ {0,1; 0,2; 0,3; 0,5} tras cada capa oculta; L2 ∈ {1e-5, 1e-4, 1e-3} en todas las `Dense`; BatchNormalization antes de la activación (sin sesgo en la `Dense`) o después. 3 semillas cada una.
- **Fundamento:** Dropout [R5]; penalización L2 [R8 §7.1]; BatchNorm [R6].
- **Cambio añadido durante la fase:** el tope de épocas sube de 60 a 150 en toda la fase, porque con regularización el entrenamiento es más lento (en un primer intento, dropout 0,2 tuvo su mejor época en la 60 de 60). La base no cambia: sus 3 semillas pararon por EarlyStopping en las épocas 30, 41 y 42, y los runs son deterministas. Ese primer intento (4 runs) se descartó.
- **Resultados** (3 semillas por variante, media ± desviación típica):

| Variante | val mean recall | val acc | min recall | train acc | Épocas |
|---|---|---|---|---|---|
| Base (sin regularización) | 0,578 ± 0,007 | 0,616 ± 0,006 | 0,270 | 0,756 | 38 |
| Dropout 0,1 | 0,555 ± 0,016 | 0,605 ± 0,012 | 0,206 | 0,672 | 41 |
| Dropout 0,2 | 0,559 ± 0,011 | 0,605 ± 0,011 | 0,182 | 0,669 | 57 |
| Dropout 0,3 | 0,530 ± 0,016 | 0,579 ± 0,013 | 0,155 | 0,615 | 51 |
| Dropout 0,5 | 0,394 ± 0,014 | 0,479 ± 0,010 | 0,000 | 0,489 | 28 |
| L2 1e-5 | 0,575 ± 0,021 | 0,614 ± 0,012 | 0,299 | 0,775 | 45 |
| L2 1e-4 | 0,577 ± 0,007 | 0,611 ± 0,006 | 0,278 | 0,769 | 44 |
| L2 1e-3 | 0,469 ± 0,012 | 0,550 ± 0,008 | 0,030 | 0,581 | 34 |
| BN antes de la activación | 0,578 ± 0,014 | 0,608 ± 0,002 | 0,281 | 0,836 | 32 |
| BN después de la activación | 0,578 ± 0,006 | 0,613 ± 0,004 | 0,277 | 0,821 | 35 |
| **BN antes, lr ×3 (3,6e-3)** | 0,590 ± 0,009 | 0,612 ± 0,005 | 0,323 | 0,797 | 32 |
| BN después, lr ×3 | 0,569 ± 0,011 | 0,602 ± 0,006 | 0,244 | 0,700 | 29 |

- **Conclusión:**
  - **Se refuta para dropout y L2:** al aumentar la regularización, **train y validación bajan juntas** (dropout 0,5: train acc 0,489, val 0,479). No hay una varianza que recortar: la regularización solo empuja hacia el subajuste. La brecha de la base (train 0,76 frente a val 0,62) no se cierra subiendo la validación, sino bajando train. El límite parece ser el sesgo del modelo: un MLP sobre píxeles no tiene ninguna invarianza espacial [R8 §9.2]. Es lo que pueden aportar la augmentation (fase 8) y, en la etapa siguiente del curso, las CNN.
  - **BatchNorm** con la misma lr empata con la base (0,578 en los dos órdenes). Con **lr ×3 y BN antes de la activación** llega a **0,590 ± 0,009** (+1,2 pp, min recall 0,32 frente a 0,27): BN permite una lr mayor [R6]. Con 3 semillas por grupo es una mejora **marginal** (t ≈ 2), pero las tres semillas superan o igualan a la mejor de la base. **Se adopta BN antes de la activación con lr = 3,6e-3.**
- **Siguiente paso:** fase 7, el desbalance de clases (EXP-014).

### EXP-014: Tratamiento del desbalance de clases (fase 7)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-013_bn_before_lr3x` (3 semillas) · **Estado:** ejecutado · **Idea:** IDEA-005 (probada)
- **Hipótesis:** con un desbalance de 32:1, la pérdida está dominada por las clases frecuentes. Reponderar o sobremuestrear sube el recall de las minoritarias y, con él, el mean recall, a costa de algo de accuracy global.
- **Cambio:** pesos por muestra n_total / (n_clases · n_c) (inverso) o su raíz cuadrada, normalizados para que su media sobre las muestras sea 1 (misma escala de pérdida); o sobremuestreo dentro del generador con probabilidad por clase ∝ n_c^(1−α): α = 1 balanceado, α = 0,5 con raíz. 3 semillas.
- **Fundamento:** IDEA-005 [R10, R11]. Reponderar la pérdida y sobremuestrear son equivalentes en esperanza, pero el sobremuestreo cambia la varianza del gradiente (repite ejemplos).
- **Resultados** (3 semillas por variante):

| Variante | val mean recall | val acc | min recall | train acc | Épocas |
|---|---|---|---|---|---|
| Base (sin tratamiento) | 0,590 ± 0,009 | 0,612 ± 0,005 | 0,323 | 0,797 | 32 |
| `class_weight` inverso | 0,625 ± 0,010 | 0,588 ± 0,025 | 0,214 | 0,746 | 42 |
| **`class_weight` con raíz** | 0,622 ± 0,005 | 0,614 ± 0,011 | 0,252 | 0,795 | 40 |
| Sobremuestreo balanceado (α = 1) | 0,619 ± 0,002 | 0,598 ± 0,010 | 0,241 | 0,774 | 37 |
| Sobremuestreo con raíz (α = 0,5) | 0,620 ± 0,003 | 0,604 ± 0,014 | 0,249 | 0,778 | 31 |

  Recall por clase (media de 3 semillas), base → `class_weight` con raíz, de mayor a menor ganancia: Helipad 0,455 → 0,636; Pylon 0,731 → 0,839; Dump truck 0,403 → 0,454; Motorboat 0,495 → 0,545; Bus 0,397 → 0,437; Storage tank 0,626 → 0,660; Excavator 0,650 → 0,684; Cargo plane 0,740 → 0,760; Shipping container 0,678 → 0,697; Small car 0,791 → 0,794; Fishing vessel 0,615 → 0,610; Building 0,752 → 0,717; Truck 0,342 → 0,252.
- **Conclusión:**
  - **Se confirma, y con claridad:** las cuatro técnicas suben el mean recall unos **3 pp** (0,619–0,625 frente a 0,590), más de tres σ por encima de la base. Es la mejora más clara desde la fase 2. Entre ellas, las diferencias están dentro del ruido.
  - Los pesos inversos bajan la accuracy (0,588 frente a 0,612), como se esperaba; con la raíz no baja (0,614).
  - La ganancia se concentra en las clases minoritarias (Helipad 0,455 → 0,636, Pylon 0,731 → 0,839), pero **Truck baja** (0,342 → 0,252) y Building algo (0,752 → 0,717): los pesos desplazan predicciones de las clases grandes hacia las pequeñas, y el **min recall baja** (0,323 → 0,252), ahora en Truck. Truck ya era la clase más difícil desde EXP-000; se revisa en la matriz de confusión.
  - **Se elige `class_weight` con raíz:** el mismo mean recall que los pesos inversos (0,622 ± 0,005 frente a 0,625 ± 0,010) sin perder accuracy, y con la menor varianza entre semillas.
- **Siguiente paso:** fase 8, la augmentation (EXP-015).

### EXP-015: Data augmentation (fase 8)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-014_cw_sqrt` con paciencia 15 / 6 (`EXP-015_none_patience15`) · **Estado:** ejecutado · **Idea:** IDEA-008
- **Hipótesis:** las imágenes aéreas no tienen un "arriba" canónico, así que las 8 transformaciones del grupo diedral D4 conservan la etiqueta. Mostrarlas en train es codificar esa invarianza, que el MLP no tiene, y debería reducir la brecha train-val. Las variaciones suaves de brillo y contraste imitan cambios de iluminación y sensor.
- **Cambio:** solo en train, dentro del generador y sobre la caché: volteos horizontal y vertical aleatorios (`flip`); rotación aleatoria de 0/90/180/270° (`rot90`); ambas (`d4`, el grupo completo); brillo ±20 niveles y contraste ×[0,8; 1,2] (`color`); y `d4` + `color`. Con augmentation se necesitan más épocas: en toda la fase EarlyStopping 15 y ReduceLROnPlateau 6, también en la referencia sin augmentation, para que solo cambie la augmentation. 3 semillas.
- **Fundamento:** IDEA-008 [R8 §7.4]. Para una ffNN, que no comparte pesos entre posiciones, la invarianza se tiene que aprender a partir de los ejemplos, así que el beneficio será menor que en una CNN [R8 §9.2].
- **Resultados** (3 semillas por variante):

| Variante | val mean recall | val acc | min recall | train acc | Épocas |
|---|---|---|---|---|---|
| Sin augmentation (referencia, paciencia 15/6) | 0,615 ± 0,007 | 0,606 ± 0,011 | 0,288 | 0,837 | 44 |
| Volteos | 0,647 ± 0,003 | 0,623 ± 0,007 | 0,176 | 0,707 | 71 |
| Rotaciones de 90° | 0,654 ± 0,015 | 0,629 ± 0,009 | 0,202 | 0,684 | 59 |
| **D4 (volteos + rotaciones)** | 0,656 ± 0,006 | 0,625 ± 0,003 | 0,186 | 0,694 | 66 |
| Brillo y contraste | 0,596 ± 0,009 | 0,594 ± 0,007 | 0,279 | 0,788 | 49 |
| D4 + brillo y contraste | 0,619 ± 0,007 | 0,599 ± 0,006 | 0,136 | 0,633 | 62 |

  Recall por clase (media de 3 semillas), sin augmentation → D4: Helipad 0,576 → 0,818; Motorboat 0,539 → 0,664; Dump truck 0,406 → 0,503; Fishing vessel 0,582 → 0,676; Cargo plane 0,792 → 0,849; Bus 0,458 → 0,497; Small car 0,752 → 0,775; Storage tank 0,628 → 0,642; Building 0,706 → 0,719; Excavator 0,692 → 0,700; Shipping container 0,717 → 0,715; Pylon 0,860 → 0,785; Truck 0,288 → 0,186.
  Confusiones principales con D4 (semilla 1): Truck → Small car 0,20; Dump truck → Excavator 0,16; Truck → Dump truck 0,16; Bus → Small car 0,16; Dump truck → Truck 0,15; Storage tank → Building 0,15.
- **Conclusión:**
  - **Se confirma, y es la mayor mejora del plan:** D4 sube el mean recall de 0,615 ± 0,007 a **0,656 ± 0,006** (+4,1 pp, unas seis σ). Los volteos solos (0,647) y las rotaciones solas (0,654) dan casi lo mismo. La brecha se cierra por el lado bueno: train acc baja de 0,84 a 0,69 y val acc sube de 0,606 a 0,625. La red deja de memorizar píxeles ligados a una orientación concreta, justo la invarianza que la fase 6 apuntaba que faltaba.
  - **La augmentation fotométrica empeora** (0,596 sola, 0,619 con D4): a 16×16, el brillo y el contraste son información útil (p. ej. Storage tank frente a Building), no ruido. Sin verificar por clase.
  - La ganancia se concentra en Helipad, Motorboat, Dump truck y Fishing vessel, pero **Truck vuelve a bajar** (0,288 → 0,186) y es la clase de min recall: se confunde con Small car, Dump truck y Shipping container. Hipótesis: a 16×16 se pierde el detalle que distingue los vehículos; se prueba 32×32 en la fase 9.
  - **Se elige D4 sin augmentation fotométrica**, con paciencia 15 / 6.
  - La referencia con paciencia 15/6 (0,615 ± 0,007) es igual, dentro del ruido, a la base con paciencia 10/4 (0,622 ± 0,005): el cambio de paciencia por sí solo no influye.
- **Siguiente paso:** fase 9, combinación, ajuste fino, ablación y modelo final (EXP-016 en adelante).

### EXP-016: Ajuste fino y revisión de decisiones con el modelo combinado (fase 9)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-015_d4` (= combinación de todas las fases; 3 semillas: 0,656 ± 0,006) · **Estado:** ejecutado
- **Por qué:** el plan se ejecutó de forma acumulativa (cada fase parte de la ganadora de la anterior), así que la combinación ya es `EXP-015_d4` y no empeora nada. Pero la augmentation cambia el régimen (menos sobreajuste), y algunas decisiones tomadas antes pueden cambiar de signo: una red más ancha o una resolución mayor (más detalle para Truck, la clase más difícil) podrían aprovecharse ahora; algo de dropout también.
- **Cambio** (cada uno por separado, 3 semillas): lr ×0,5 y ×2 (ajuste fino); dropout 0,1; capas 512×4; resolución 32×32 (Truck, segundo candidato de EXP-005); batch 16 con lr = 3,6e-3·√(16/256) = 9e-4 (IDEA-011).
- **Fundamento:** [R26 §3.1.1] (ajustar la lr alrededor del óptimo); interacción entre regularización implícita y explícita [R8 §7.4, §7.12]; IDEA-011 [R30].
- **Resultados** (3 semillas por variante):

| Variante | val mean recall | Δ frente a `EXP-015_d4` | val acc | min recall | train acc | Épocas |
|---|---|---|---|---|---|---|
| Modelo combinado (`EXP-015_d4`) | 0,656 ± 0,006 | — | 0,625 ± 0,003 | 0,186 | 0,694 | 66 |
| lr ×0,5 (1,8e-3) | 0,656 ± 0,014 | 0,0 pp | 0,625 ± 0,010 | 0,190 | 0,693 | 68 |
| lr ×2 (7,2e-3) | 0,656 ± 0,010 | 0,0 pp | 0,623 ± 0,007 | 0,184 | 0,678 | 73 |
| Dropout 0,1 | 0,617 ± 0,019 | -3,9 pp | 0,598 ± 0,018 | 0,151 | 0,624 | 61 |
| Capas 512×4 | 0,647 ± 0,003 | -0,9 pp | 0,619 ± 0,003 | 0,175 | 0,668 | 60 |
| Resolución 32×32 | 0,634 ± 0,008 | -2,2 pp | 0,615 ± 0,008 | 0,170 | 0,651 | 53 |
| Batch 16, lr 9e-4 (15,9 s/época frente a 1,0) | 0,619 ± 0,008 | -3,7 pp | 0,592 ± 0,010 | 0,093 | 0,624 | 75 |

- **Conclusión:** **nada mejora el modelo combinado.** Con BatchNorm la lr deja de ser crítica (×0,5 y ×2 dan lo mismo). El dropout vuelve a empeorar (−3,9 pp), una red más ancha no aporta (−0,9 pp) y 32×32 tampoco (−2,2 pp; Truck no mejora: min recall 0,170). **IDEA-011 queda refutada:** con augmentation, el batch 16 es peor (−3,7 pp, min recall 0,093) y 16 veces más lento; la ventaja del batch pequeño en la fase 5 desaparece cuando ya hay otra fuente de regularización.
- **Siguiente paso:** EXP-017 (ablación).

### EXP-017: Ablación del modelo combinado (fase 9)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-015_d4` · **Estado:** ejecutado
- **Por qué:** cuantificar cuánto aporta cada ingrediente dentro del modelo final, porque las ganancias medidas en cada fase pueden no sumarse.
- **Cambio** (quitando uno cada vez, 3 semillas): sin D4 (`EXP-015_none_patience15`, ya ejecutado); sin `class_weight`; sin BN (y lr de vuelta a 1,2e-3, la de antes de BN); ReLU en lugar de LeakyReLU(0,3); una sola capa de 256; Adam con β₁ = 0,9.
- **Resultados** (3 semillas por variante; ordenadas por pérdida):

| Variante | val mean recall | Δ frente a `EXP-015_d4` | val acc | min recall | train acc | Épocas |
|---|---|---|---|---|---|---|
| Modelo combinado (`EXP-015_d4`) | 0,656 ± 0,006 | — | 0,625 ± 0,003 | 0,186 | 0,694 | 66 |
| Sin profundidad (una capa de 256) | 0,576 ± 0,032 | -8,0 pp | 0,554 ± 0,017 | 0,116 | 0,572 | 74 |
| Sin BatchNorm (lr 1,2e-3) | 0,603 ± 0,031 | -5,3 pp | 0,592 ± 0,016 | 0,167 | 0,636 | 62 |
| Sin `class_weight` | 0,606 ± 0,008 | -5,0 pp | 0,630 ± 0,005 | 0,247 | 0,671 | 61 |
| Sin D4 (`EXP-015_none_patience15`) | 0,615 ± 0,007 | -4,1 pp | 0,606 ± 0,011 | 0,288 | 0,837 | 44 |
| Adam β₁ = 0,9 | 0,641 ± 0,021 | -1,5 pp | 0,611 ± 0,017 | 0,163 | 0,674 | 58 |
| ReLU en lugar de LeakyReLU(0,3) | 0,652 ± 0,004 | -0,4 pp | 0,638 ± 0,002 | 0,264 | 0,790 | 59 |

- **Conclusión:**
  - Por orden de aportación dentro del modelo final: **profundidad** (−8,0 pp), **BatchNorm** (−5,3 pp), **pesos de clase** (−5,0 pp de mean recall, aunque la accuracy sube un poco sin ellos, como se espera), **augmentation D4** (−4,1 pp) y β₁ = 0,95 (−1,5 pp, ~1 σ).
  - **BatchNorm pesa mucho más aquí que en la fase 6** (+1,2 pp entonces): interactúa con la augmentation. Sin BN, la varianza entre semillas se dispara (σ = 0,031).
  - **ReLU empata con LeakyReLU(0,3)** en mean recall (0,652 ± 0,004 frente a 0,656 ± 0,006, dentro del ruido) y es mejor en accuracy (0,638 frente a 0,625) y en min recall (0,264 frente a 0,186). Con BN antes de la activación, las preactivaciones están centradas y el problema de las ReLU muertas de la fase 4 desaparece [R6]. **El modelo final usa ReLU**: es más simple y gana en las métricas secundarias.
- **Siguiente paso:** EXP-018 (modelo final).

### EXP-018: Modelo final (fase 9)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN · **Base:** `EXP-017_relu` · **Estado:** ejecutado
- **Configuración:** 16×16 (caché con promedio por área) → `Rescaling(1/255)` → `Flatten` → 4 × [`Dense(256, he_normal, sin sesgo)` → `BatchNormalization` → ReLU] → `Dense(13, softmax)` (400 653 parámetros). Adam con AMSGrad, lr = 3,6e-3, β₁ = 0,95, clipnorm = 1; batch 256; `class_weight` con raíz; augmentation D4 en train; ReduceLROnPlateau (×0,1) y EarlyStopping sobre `val_mean_recall`.
- **Cambio:** entrenar más tiempo, como pide el plan: paciencias 25 / 8 (antes 15 / 6) y hasta 300 épocas. 3 semillas.
- **Resultados** (ids `EXP-018_final[_seed2|_seed3]`):
  - Semilla 1: mejor época 47 de 72 · val acc 0,637 · **mean recall 0,644** · min recall 0,294. Semilla 2: 0,636 / 0,661. Semilla 3: 0,632 / 0,648.
  - **Media de 3 semillas: mean recall 0,651 ± 0,009 · val acc 0,635 ± 0,003 · min recall 0,276.** Frente a la base EXP-001 (0,282 / 0,389): ×2,3 el mean recall y +24,6 pp de accuracy.
  - Recall por clase (media de 3 semillas): Cargo plane 0,885 · Small car 0,777 · Pylon 0,731 · Building 0,728 · Shipping container 0,711 · Helipad 0,697 · Fishing vessel 0,685 · Excavator 0,671 · Motorboat 0,660 · Storage tank 0,655 · Dump truck 0,535 · Bus 0,454 · **Truck 0,276**.
  - **Reproducción en el notebook entregable** (CHG-010): run `EXP-018_20261003-142325` en `experiments/runs.csv`, idéntico al run `EXP-018_final` del barrido (época 47 de 72, mean recall 0,6443, val acc 0,6373, min recall 0,2941). Entrenamiento de 79 s; el notebook completo tarda ~1,5 min (EXP-000 tardaba ~75 min). `model.keras` y `prediction.json` (2 365 imágenes de test) salen de este run. La `train_accuracy` de `runs.csv` (0,828) es la media durante la época con augmentation; el `train_acc` de `experiments.csv` (0,851) se evalúa en inferencia sobre todo train.
- **Conclusión:** entrenar más no cambia nada (EarlyStopping corta hacia la época 70, igual que con paciencia 15): el modelo final rinde lo mismo que `EXP-017_relu`. **Es el mejor modelo de la etapa ffNN.** El límite sigue siendo el sesgo de una red densa sobre píxeles: los vehículos (Truck, Bus, Dump truck) se confunden entre sí, y Truck se queda en 0,28. Las mejoras grandes vinieron de la resolución (fase 2), el desbalance (fase 7) y la invarianza D4 (fase 8). El siguiente salto natural es la etapa CNN, que incorpora por arquitectura la conectividad local y la equivarianza a traslaciones [R8 §9.2].
- **Siguiente paso:** etapa CNN del curso. Pendiente de la ffNN: IDEA-010 (estandarización con la lr ajustada, prioridad baja).

### EXP-019: Data augmentation como regularización, sin pesos de clase (entrega 2)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN, regularización (entrega 2, DEC-009) · **Base:** `EXP-013_bn_before_lr3x` (BatchNorm antes de la activación, lr = 3,6e-3; sobre el modelo final de la entrega 1) con paciencias 15 / 6 · **Estado:** ejecutado
- **Por qué:** EXP-015 midió la augmentation sobre el modelo con pesos de clase (EXP-014). El desbalance pasa a la entrega 5, así que para la entrega 2 la augmentation se mide sobre el ganador de la regularización sin pesos de clase.
- **Hipótesis:** como en EXP-015, D4 debería reducir la brecha train-val y subir la validación; la variación fotométrica, empeorarla.
- **Cambio:** las mismas variantes que EXP-015 (sin augmentation con paciencia 15/6 como referencia, volteos, rotaciones de 90°, D4, brillo y contraste, D4 + brillo y contraste), 3 semillas.
- **Fundamento:** IDEA-008 [R8 §7.4].
- **Resultados** (3 semillas por variante; base de la fase 6 con paciencia 10/4: 0,590 ± 0,009):

| Variante | val mean recall | val acc | min recall | train acc | Épocas |
|---|---|---|---|---|---|
| Sin augmentation (referencia, paciencia 15/6) | 0,595 ± 0,010 | 0,615 ± 0,005 | 0,327 | 0,817 | 39 |
| Volteos | 0,609 ± 0,018 | 0,629 ± 0,005 | 0,213 | 0,694 | 63 |
| **Rotaciones de 90°** | 0,617 ± 0,015 | 0,632 ± 0,005 | 0,244 | 0,694 | 58 |
| D4 (volteos + rotaciones) | 0,606 ± 0,008 | 0,630 ± 0,005 | 0,247 | 0,671 | 61 |
| Brillo y contraste | 0,571 ± 0,009 | 0,601 ± 0,003 | 0,315 | 0,821 | 50 |
| D4 + brillo y contraste | 0,591 ± 0,011 | 0,615 ± 0,002 | 0,181 | 0,652 | 64 |

  Recall por clase (media de 3 semillas), sin augmentation → rotaciones: Cargo plane 0,740 → 0,839; Motorboat 0,530 → 0,626; Dump truck 0,355 → 0,449; Bus 0,412 → 0,471; Fishing vessel 0,587 → 0,638; Building 0,745 → 0,784; Small car 0,817 → 0,823; Helipad 0,485 → 0,485; Storage tank 0,599 → 0,594; Pylon 0,731 → 0,720; Shipping container 0,708 → 0,691; Excavator 0,696 → 0,654; **Truck 0,327 → 0,244**.
- **Conclusión:**
  - **Se confirma que la augmentation geométrica regulariza:** la accuracy de train baja de 0,817 a ~0,67–0,69 y la de validación sube de 0,615 a ~0,63 con muy poca dispersión (σ = 0,005). En mean recall la ganancia es de +1,1 a +2,2 pp, menor que en EXP-015 (+4,1 pp con pesos de clase): parte de aquella ganancia era interacción con el tratamiento del desbalance.
  - Volteos, rotaciones y D4 empatan dentro del ruido; la variación fotométrica vuelve a empeorar (0,571).
  - El min recall baja (0,327 → 0,244): Truck pierde recall, como en EXP-015, mientras Cargo plane, Motorboat y Dump truck ganan.
  - **Se elige rotaciones de 90°** (0,617 ± 0,015 de mean recall, 0,632 de accuracy): la mejor media en las dos métricas y un subconjunto más simple que D4; la diferencia con D4 no es concluyente.
- **Siguiente paso:** EXP-020 (penalizaciones sobre BN + rotaciones, y ablación de BN).

### EXP-020: Penalizaciones y BatchNorm sobre BN + rotaciones (entrega 2)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN, regularización (entrega 2) · **Base:** `EXP-019_rot90` · **Estado:** ejecutado
- **Hipótesis:** con la augmentation cerrando parte de la brecha, una penalización explícita suave podría sumar; y BatchNorm, que en la fase 6 aportó poco (+1,2 pp), puede pesar más con augmentation (como en la ablación EXP-017).
- **Cambio:** dropout 0,1 y 0,2; L2 1e-5 y 1e-4; sin BatchNorm (con la lr de la fase 5, 1,2e-3). 3 semillas.
- **Fundamento:** Dropout [R5], L2 [R8 §7.1], BatchNorm [R6].
- **Resultados:**

| Variante | val mean recall | val acc | min recall | train acc | Épocas |
|---|---|---|---|---|---|
| BN + rotaciones (base, `EXP-019_rot90`) | 0,617 ± 0,015 | 0,632 ± 0,005 | 0,244 | 0,694 | 58 |
| + dropout 0,1 | 0,577 ± 0,010 | 0,616 ± 0,009 | 0,177 | 0,645 | 73 |
| + dropout 0,2 | 0,550 ± 0,039 | 0,593 ± 0,033 | 0,151 | 0,622 | 68 |
| + L2 1e-5 | 0,603 ± 0,006 | 0,630 ± 0,001 | 0,256 | 0,677 | 64 |
| + L2 1e-4 | 0,608 ± 0,012 | 0,630 ± 0,009 | 0,247 | 0,681 | 62 |
| Sin BatchNorm (lr 1,2e-3) | 0,569 ± 0,023 | 0,600 ± 0,017 | 0,205 | 0,658 | 64 |

- **Conclusión:** **ninguna penalización mejora.** El dropout vuelve a bajar train y validación a la vez (subajuste); L2 deja la accuracy igual (0,630) y el mean recall algo por debajo, dentro del ruido. **Sin BatchNorm se pierden 4,8 pp**: con augmentation, BatchNorm es el ingrediente de regularización/optimización que más aporta, igual que en la ablación EXP-017. Se mantiene BN + rotaciones, sin dropout ni L2.
- **Siguiente paso:** EXP-021 (el modelo de la entrega 2 entrenado más tiempo).

### EXP-021: Modelo final de la entrega 2 (BN + rotaciones, entrenamiento más largo)
- **Fecha:** 2026-10-03 · **Etapa:** ffNN, regularización (entrega 2) · **Base:** `EXP-019_rot90` · **Estado:** ejecutado
- **Configuración:** 16×16 `/255` → 4 × [`Dense(256)` → BatchNorm → LeakyReLU(0,3)] → `Dense(13)`; Adam AMSGrad, lr = 3,6e-3, β₁ = 0,95; batch 256; rotaciones aleatorias de 90° en train; sin pesos de clase.
- **Cambio:** paciencias 25 / 8 (antes 15 / 6) y hasta 300 épocas, como en EXP-018. 3 semillas.
- **Resultados:** semilla 1: época 82 de 107, mean recall 0,660, val acc 0,642; semilla 2: época 65 de 90, mean recall 0,647, val acc 0,654; semilla 3: época 55 de 80, mean recall 0,630, val acc 0,632. **Media: mean recall 0,646 ± 0,015 · val acc 0,643 ± 0,011 · min recall 0,258** · train acc 0,764.
- **Conclusión:** a diferencia de EXP-018, **entrenar más sí ayuda aquí** (+2,9 pp sobre `EXP-019_rot90`, con las mejores épocas entre la 55 y la 82): con augmentation la validación sigue subiendo más tarde. Frente al modelo de la entrega 1 (`EXP-010_bs256_sqrt_60ep`: 0,578 ± 0,007 / 0,616 ± 0,006), la regularización suma +6,8 pp de mean recall y +2,7 pp de accuracy. **Es el modelo final de la entrega 2.**
- **Siguiente paso:** documentos de la entrega 2 (`reports/delivery_02/`).
- **Corrección (2026-10-16, EXP-028):** «entrenar más» era una mala descripción del cambio. EXP-021 cambió a la vez dos factores (paciencia de EarlyStopping 15 → 25 y de ReduceLROnPlateau 6 → 8; el tope de 300 épocas nunca se alcanza). La ablación muestra que **todo el +2,9 pp es la paciencia de ReduceLROnPlateau**: la lr baja más tarde. La de EarlyStopping no cambia nada.
- **Nota del challenge de la entrega 2** (dato del usuario, 2026-12-29; `prediction.json` del notebook, run `EXP-021_20261015-165309`, val acc 0,642): **accuracy 55,26 %**, precision 56,53 %, recall 52,88 %. Frente a la entrega 1 (EXP-010, 53,23 %): +2,0 pp de accuracy, +8,5 de precision y +6,3 de recall, la misma dirección que en validación. Como en la entrega 1, el test queda unos 9 pp por debajo de la validación (0,643 ± 0,011), cuando desde la entrega 3 la diferencia es ≤ 1 pp (EXP-051, EXP-065, EXP-081); sin etiquetas de test no se puede diagnosticar (DEC-020).

### EXP-022: Label smoothing sobre el modelo de la entrega 2
- **Fecha:** 2026-10-15 · **Etapa:** ffNN, regularización (entrega 2) · **Base:** `EXP-021_final` · **Estado:** ejecutado (descartado)
- **Por qué:** a petición del usuario ("no estoy obteniendo buenos resultados"). Es la propuesta 4 de `next-ideas`: una regularización de la salida que todavía no se había probado.
- **Hipótesis:** penalizar la sobreconfianza en entrenamiento reduce la brecha de 12,1 pp sin perder validación.
- **Cambio:** objetivos $(1-ε)$·one-hot + ε/K (`CategoricalCrossentropy(label_smoothing=ε)`) con ε ∈ {0,05; 0,1; 0,2}. Todo lo demás, como `EXP-021_final`. 3 semillas.
- **Fundamento:** Szegedy et al. 2016, §7 [R38]; Müller, Kornblith, Hinton 2019 [R39].
- **Resultados** (3 semillas; brecha = train acc − val acc):

| Variante | val mean recall | val acc | min recall | train acc | Brecha (pp) | Mejor época / épocas |
|---|---|---|---|---|---|---|
| Sin label smoothing (base) | 0,646 ± 0,015 | 0,643 ± 0,011 | 0,258 | 0,764 | 12,1 | 67 / 92 |
| ε = 0,05 | 0,603 ± 0,004 | 0,638 ± 0,008 | 0,255 | 0,695 | 5,7 | 42 / 67 |
| ε = 0,1 | 0,617 ± 0,006 | 0,641 ± 0,003 | 0,262 | 0,721 | 8,0 | 59 / 84 |
| ε = 0,2 | 0,593 ± 0,011 | 0,640 ± 0,005 | 0,212 | 0,699 | 5,9 | 49 / 74 |

  Recall por clase, base → ε = 0,1: **Helipad 0,697 → 0,424** (11 imágenes de validación), Storage tank 0,660 → 0,590, Excavator 0,700 → 0,650, Dump truck 0,478 → 0,430; Bus 0,443 → 0,482, Small car 0,812 → 0,846.
- **Conclusión:**
  - **Se refuta.** La brecha baja, pero porque baja la accuracy de train. La de validación no cambia y el mean recall baja entre 2,9 y 5,3 pp con las tres intensidades, con poca dispersión entre semillas: es el mismo patrón que Dropout y L2 (EXP-013, EXP-020).
  - La pérdida se concentra en pocas clases. Solo Helipad aporta unos 2 pp de los 2,9 de ε = 0,1, y en esa clase la diferencia son unas 3 imágenes.
  - El entrenamiento para antes (mejor época 42-59 frente a 67).
  - Una posible explicación, no verificada: repartir ε entre todas las clases resta margen a las que tienen pocos ejemplos.
  - Se mantiene `EXP-021_final`.

### EXP-023: Promedio de las 3 semillas del modelo de la entrega 2
- **Fecha:** 2026-10-15 · **Etapa:** ffNN, regularización (entrega 2) · **Base:** `EXP-021_final` (3 semillas por separado) · **Estado:** ejecutado (no concluyente)
- **Por qué:** a petición del usuario; es la propuesta 1 de `next-ideas`. Las semillas varían mucho: mean recall 0,630-0,660 y train acc 0,73-0,81.
- **Hipótesis:** promediar los modelos reduce la varianza entre runs [R8 §7.11] y debería superar en más de 1 pp a la media de los modelos por separado.
- **Cambio:** se promedian las probabilidades softmax de los 3 modelos guardados (`experiments/models/EXP-021_final*.keras`), sin entrenar nada (`tools/ensemble_eval.py`).
- **Resultados** (`experiments/ensembles/EXP-023_ens_EXP-021.json`):
  - **Promedio:** val acc **0,651**, mean recall **0,652**, min recall 0,262, train acc 0,786 (brecha 13,5 pp).
  - **Modelos por separado** (recalculados): 0,660 / 0,647 / 0,630 de mean recall (media 0,646) y 0,642 / 0,654 / 0,633 de accuracy (media 0,643). Coinciden con `experiments.csv`; la semilla 3 difiere en 0,0005 (inferencia en CPU frente a GPU).
- **Conclusión:**
  - Mejora +0,6 pp de mean recall y +0,8 pp de accuracy sobre la media de los modelos, pero no llega a la mejor semilla (0,660). No supera el criterio de éxito de 1 pp.
  - Es una sola medida, con una ganancia menor que el ruido entre semillas (1,5 pp): **no concluyente**.
  - Triplica el coste de predecir. El modelo entregable sigue siendo uno solo (el del notebook), y el `prediction.json` de la entrega 2 sigue saliendo de él.
- **Siguiente paso:** quedan dos propuestas que no requieren cambiar el alcance de la entrega: TTA con las 4 rotaciones (IDEA-012) y traslaciones aleatorias (IDEA-013).

### EXP-024: Capacidad × regularización (entrega 2)
- **Fecha:** 2026-10-16 · **Etapa:** ffNN, regularización (entrega 2) · **Base:** `EXP-021_final` · **Estado:** ejecutado
- **Por qué:** DEC-013. Dropout y L2 solo se habían juzgado sobre 4 × 256, una red elegida en la entrega 1 en parte porque las mayores memorizaban.
- **Hipótesis:** con más capacidad, Dropout y L2 dejan de empujar al subajuste y ayudan [R5].
- **Cambio** (dos factores a propósito): anchura de las 4 capas ocultas ∈ {256, 512, 1024} × {ninguna, Dropout 0,2, Dropout 0,5, L2 1e-4}. Todo lo demás, como EXP-021. 3 semillas; la celda 256 sin regularización es EXP-021.
- **Resultados** (val mean recall, media ± desviación típica; entre paréntesis, brecha en accuracy en pp):

| Anchura (parámetros) | Ninguna | Dropout 0,2 | Dropout 0,5 | L2 1e-4 |
|---|---|---|---|---|
| 256 (400 653) | **0,646 ± 0,015** (12,1) | 0,561 ± 0,030 (3,1) | 0,445 ± 0,011 (1,8) | 0,625 ± 0,009 (7,8) |
| 512 (1 194 509) | 0,644 ± 0,005 (11,4) | 0,594 ± 0,013 (3,5) | 0,506 ± 0,007 (2,5) | 0,645 ± 0,003 (8,5) |
| 1024 (3 961 869) | 0,640 ± 0,013 (8,8) | 0,624 ± 0,008 (5,3) | 0,545 ± 0,014 (3,0) | 0,638 ± 0,007 (8,4) |

- **Conclusión:**
  - **La interacción existe:** el coste de Dropout frente a la misma anchura sin regularizar baja al crecer la red. Con 0,2 pasa de −8,4 a −5,0 y a −1,7 pp; con 0,5, de −20,1 a −9,5 pp.
  - **Pero ninguna celda supera a EXP-021** (criterio de DEC-013).
    - Las redes anchas sin regularizar empatan con ella (0,644 y 0,640) y no memorizan más: con BN y rotaciones, la brecha baja de 12,1 a 8,8 pp con 1024 unidades.
    - La mejor celda regularizada, 512 + L2 (0,645 ± 0,003), también empata, con menos dispersión entre semillas.
  - **Se mantiene 4 × 256 sin Dropout ni L2**, que iguala a redes con 3 a 10 veces más parámetros. La conclusión de la entrega ya no depende de la red pequeña.
  - **Corrección (2026-10-17, CHG-027):** «no memorizan más» era una lectura excesiva de la brecha.
    - La brecha media de 4 × 256 (12,1 pp) se debe sobre todo a la semilla 1 (17,2 pp, mejor época 82); las otras dos dan 9,6 y 9,5. Las de 4 × 1024 son 10,8, 10,2 y 5,5. La brecha de cada run sigue sobre todo a la época conservada.
    - La diferencia de brecha entre anchuras no es concluyente. Con la validación empatada, una brecha menor solo significa ajustar menos el entrenamiento, no generalizar mejor. Se elige 4 × 256 por ser el modelo más simple.

### EXP-025: Desplazamientos aleatorios (entrega 2)
- **Fecha:** 2026-10-16 · **Etapa:** ffNN, regularización (entrega 2) · **Base:** `EXP-021_final` · **Estado:** ejecutado (descartado) · **Idea:** IDEA-013
- **Hipótesis:** desplazar la imagen enseña la invarianza a traslaciones [R8 §7.4, §9.2], igual que las rotaciones enseñaron la de orientación.
- **Cambio:** se añaden a las rotaciones desplazamientos aleatorios de hasta 1 o 2 píxeles en cada eje, con relleno por reflejo (`augment_batch`, op `shiftK`). 3 semillas.
- **Resultados:**
  - ≤ 1 px: mean recall 0,585 ± 0,021, val acc 0,600, train acc 0,638, brecha 3,8 pp.
  - ≤ 2 px: mean recall 0,552 ± 0,018, val acc 0,572, train acc 0,589, brecha 1,6 pp.
  - Pierden casi todas las clases; Helipad (−24 / −33 pp), Storage tank y Shipping container son las que más.
- **Conclusión:** **se refuta.** El mean recall cae 6,0 y 9,4 pp y la accuracy de train baja con él: subajuste. A 16 × 16, un píxel es el 6 % del lado y los recortes están encuadrados sobre el objeto, así que el desplazamiento recorta parte de él (explicación plausible, no verificada). EXP-027 comprueba si es el tamaño del desplazamiento.

### EXP-026: Test-time augmentation con las 4 rotaciones (entrega 2)
- **Fecha:** 2026-10-16 · **Etapa:** ffNN (entrega 2) · **Base:** `EXP-021_final` · **Estado:** ejecutado (descartado) · **Idea:** IDEA-012
- **Cambio:** cada modelo predice la imagen y sus 3 rotaciones y se promedian las probabilidades (`tools/ensemble_eval.py --tta rot90`). Se mide por semilla; no hay que entrenar. Fundamento: [R40].
- **Resultados** (`experiments/ensembles/EXP-026_tta_*`):
  - Mean recall por semilla, sin → con TTA: 0,660 → 0,643, 0,647 → 0,653 y 0,630 → 0,634. Media: 0,646 → **0,643 ± 0,010** (−0,3 pp).
  - Accuracy: 0,643 → **0,647 ± 0,007** (+0,4 pp).
- **Conclusión:** no mejora. La semilla 1, la que baja, es la que tiene la época elegida como máximo del mean recall sin TTA: parte de su 0,660 es efecto de esa selección, y cualquier cambio en la predicción lo hace volver hacia la media. Que TTA apenas cambie las métricas sugiere que la red ya responde de forma parecida a las cuatro orientaciones.

### EXP-027: Desplazamiento de medio píxel (entrega 2)
- **Fecha:** 2026-10-16 · **Etapa:** ffNN, regularización (entrega 2) · **Base:** `EXP-021_final` · **Estado:** ejecutado (descartado)
- **Hipótesis:** el problema de EXP-025 es el tamaño del desplazamiento; medio píxel podría ayudar.
- **Cambio:**
  - Reducir de 224 a 32 por área y promediar después bloques de 2 × 2 equivale a reducir de 224 a 16 (224 / 16 = 14 = 7 × 2). Por tanto, entrada de 32 + `AveragePooling2D(2)` delante de la red (`pool`, clave nueva) equivale a la entrada de 16.
  - Desplazar 1 px a 32 es desplazar medio píxel a 16.
  - Control: 32 + pooling sin desplazamiento. Variante: lo mismo con `shift1`. 3 semillas cada una.
- **Resultados:**
  - Control: 0,631 ± 0,005, val acc 0,637, train acc 0,718.
  - Medio píxel: 0,620 ± 0,012, val acc 0,626, train acc 0,692.
- **Conclusión:**
  - El control queda 1,5 pp por debajo de EXP-021, del orden del ruido entre semillas. Difieren el redondeo `uint8` de las cachés y la trayectoria del entrenamiento.
  - Frente al control, el medio píxel cuesta 1,1 pp (dentro del ruido) y no mejora.
  - **El patrón es monótono:** cuanto mayor el desplazamiento, peor, y siempre bajando el train. A esta resolución, la invarianza a traslaciones no se le puede dar a una red densa a través de los datos; es lo que una CNN aporta en su arquitectura (pesos compartidos y pooling [R8 §9.2]). Puente a la entrega 3.
- **Siguiente paso:** el modelo final de la entrega 2 sigue siendo `EXP-021_final`. Las vías dentro del alcance de la entrega están agotadas.

### EXP-028: Ablación de las paciencias del modelo final (entrega 2)
- **Fecha:** 2026-10-16 · **Etapa:** ffNN (entrega 2) · **Base:** `EXP-019_rot90` (EarlyStopping 15, ReduceLROnPlateau 6) · **Estado:** ejecutado
- **Por qué:** el usuario preguntó de dónde salía el salto de 0,617 a 0,646 tras la augmentation. Era EXP-021, que cambiaba **dos** factores a la vez y lo llamaba «entrenamiento más largo».
- **Diagnóstico previo, en los historiales:** con rotaciones, la validación oscila mucho entre épocas. Con paciencia 6, ReduceLROnPlateau bajaba la lr en las épocas 14, 27 y 37 (una por semilla); con 8, en la 71, la 43 y la 39. Que el modelo final suba también la media de las 5 últimas épocas (semilla 1: 0,594 → 0,646; semilla 2: 0,608 → 0,646) descarta que el salto sea solo un efecto de elegir el máximo de una curva ruidosa.
- **Cambio:** un factor cada vez, con 3 semillas: (a) solo ReduceLROnPlateau 6 → 8, con EarlyStopping 15; (b) solo EarlyStopping 15 → 25, con ReduceLROnPlateau 6.
- **Resultados** (los runs son deterministas):
  - (a) mean recall 0,646 ± 0,015, val acc 0,643 ± 0,011, mejores épocas 82 / 65 / 55. Idéntico a EXP-021, salvo que para 10 épocas antes.
  - (b) mean recall 0,617 ± 0,015, val acc 0,632 ± 0,005, mejores épocas 40 / 42 / 48. Idéntico a EXP-019_rot90, salvo que entrena 10 épocas más.
- **Conclusión:**
  - **Todo el salto (+2,9 pp) es la paciencia de ReduceLROnPlateau.** Con una validación ruidosa, una paciencia corta confunde el ruido con una meseta y baja la lr antes de tiempo. La paciencia de EarlyStopping no influye.
  - La ganancia se apoya en las semillas 1 y 2. En la 3, la primera bajada ya llegaba casi en la misma época (37 frente a 39) y no gana nada.
  - El modelo final no cambia (EXP-021 y la variante (a) dan las mismas mejores épocas; solo difiere cuándo para). Lo que cambia es cómo se explica.
  - Fundamento: ReduceLROnPlateau reacciona a una métrica ruidosa, y la paciencia es su único filtro frente a ese ruido. Es una explicación empírica a partir de los historiales: no hay una referencia específica.

### EXP-029: La convolución a igual entrada que la ffNN (entrega 3, D3-1)
- **Fecha:** 2026-10-17 · **Etapa:** CNN (entrega 3, DEC-017) · **Base:** `EXP-021_final` (ffNN de la entrega 2, 16×16) · **Estado:** ejecutado
- **Hipótesis:** el límite de la ffNN era su sesgo: cada píxel tiene su peso y no hay invarianza a traslaciones (EXP-024..027). Una CNN, con conectividad local, pesos compartidos y pooling [R8 §9.2], debería mejorar a igual entrada y con parámetros parecidos.
- **Cambio:**
  - (a) Las capas densas se sustituyen por la CNN propia: 3 bloques de 2 × [Conv3×3 → BN → LeakyReLU 0,3] con 32, 64 y 128 filtros, MaxPool 2×2 tras cada bloque, global average pooling [R45] y Dense(13). El resto de la receta de EXP-021 no cambia: 16×16, rotaciones, Adam β₁ 0,95, batch 256, lr 3,6e-3 y paciencias 25/8.
  - (b) Igual que (a), con batch 64 y lr 1,8e-3 (regla de la raíz, como en EXP-010). Es el batch que exigirán las resoluciones mayores, por memoria.
  - 3 semillas cada una.
- **Resultados:**

| Variante | val mean recall | val acc | min recall | train mean recall | Brecha (acc, pp) | Mejor época | s/época | Parámetros |
|---|---|---|---|---|---|---|---|---|
| ffNN EXP-021 (base) | 0,646 ± 0,015 | 0,643 ± 0,011 | 0,258 | 0,774 | 12,1 | 67 | 1,0 | 400 653 |
| (a) CNN, batch 256 | 0,741 ± 0,011 | 0,746 ± 0,003 | 0,425 | 0,870 | 11,3 | 41 | 1,6 | 290 029 |
| (b) CNN, batch 64 | **0,751 ± 0,007** | 0,748 ± 0,006 | 0,394 | 0,910 | 15,2 | 48 | 6,2 | 290 029 |

- **Conclusión:**
  - **Se confirma, y con margen.** Solo con la arquitectura, a la misma entrada de 16×16 y con menos parámetros, el mean recall sube 9,5 pp y la accuracy 10,3. Es más que toda la entrega 2 junta (+6,8 pp), y confirma el diagnóstico: lo que fallaba era el sesgo de la red densa.
  - El recall mínimo pasa de 0,258 a 0,425.
  - **El batch 64 empata con el 256** (+1,0 pp, dentro del ruido), así que se puede usar en las resoluciones mayores sin coste en resultados, aunque cada época tarda 4 veces más.
  - La brecha no cambia mucho: con batch 64 el train sube más.
- **Siguiente paso:** D3-2, la resolución (EXP-030), con batch 64.

### EXP-030: Resolución de entrada de la CNN propia (entrega 3, D3-2)
- **Fecha:** 2026-10-17 · **Etapa:** CNN (entrega 3) · **Base:** `EXP-029_cnn16_bs64` · **Estado:** ejecutado
- **Hipótesis:** una CNN comparte pesos entre posiciones, así que más píxeles no le multiplican los parámetros como a la ffNN y debería aprovechar más detalle (DEC-016).
- **Cambio:** solo la resolución de entrada, 32, 64 y 112 (16 es EXP-029), con la misma red de 3 bloques, batch 64 y 3 semillas.
- **Resultados:**

| Entrada | val mean recall | val acc | min recall | train mean recall | Brecha (acc, pp) | Mejor época | s/época |
|---|---|---|---|---|---|---|---|
| 16 (EXP-029) | 0,751 ± 0,007 | 0,748 ± 0,006 | 0,394 | 0,910 | 15,2 | 48 | 6,2 |
| **32** | **0,770 ± 0,006** | 0,769 ± 0,010 | 0,401 | 0,871 | 9,0 | 58 | 6,7 |
| 64 | 0,745 ± 0,017 | 0,745 ± 0,007 | 0,357 | 0,784 | 3,5 | 61 | 14,0 |
| 112 | 0,675 ± 0,018 | 0,689 ± 0,016 | 0,330 | 0,706 | 2,4 | 66 | 42,8 |

- **Conclusión:**
  - **32 × 32 es la mejor** (+1,9 pp sobre 16). Por encima, más píxeles empeoran.
  - **No es sobreajuste, es subajuste:** al subir la resolución baja también el mean recall de train (0,871 → 0,706) y la brecha casi desaparece.
  - **Explicación (cálculo, no medida):** el campo receptivo teórico de la última capa es de 36 px con 3 bloques. Cada Conv3×3 suma 2 × el paso acumulado, y cada MaxPool 2×2 suma 1 × el paso y lo duplica. A 32 px ese campo cubre toda la imagen; a 112 solo un trozo, y el global average pooling promedia rasgos locales sin ver nunca el objeto entero. El campo receptivo efectivo es además menor que el teórico [R52].
  - **Resolución y profundidad interactúan:** una imagen mayor necesita una red más profunda. Con 4 bloques el campo es de 76 px y con 5, de 156.
- **Siguiente paso:** la rejilla profundidad × resolución (EXP-031), adelantada a la optimización (DEC-018).

### EXP-031: Profundidad × resolución de la CNN propia (entrega 3, D3-3)
- **Fecha:** 2026-10-18 · **Etapa:** CNN (entrega 3, DEC-018) · **Base:** `EXP-030` (3 bloques) · **Estado:** ejecutado
- **Hipótesis:** con más bloques, el campo receptivo (76 px con 4 y 156 con 5) cubre las imágenes grandes y desaparece el subajuste de EXP-030 a 64 y 112.
- **Cambio:** rejilla de dos factores a propósito (DEC-013, DEC-018): bloques {4, 5} (filtros 32 → 256 o 32 → 512, duplicándose; 1 178 477 y 4 724 845 parámetros) × resolución {32, 64, 112}. Las celdas de 3 bloques son EXP-030. 3 semillas, cada run en su propio proceso.
- **Resultados** (val mean recall, media ± desviación típica; entre paréntesis, val acc, mean recall de train y s/época):

| Entrada | 3 bloques (290 029) | 4 bloques (1 178 477) | 5 bloques (4 724 845) |
|---|---|---|---|
| 32 | 0,770 ± 0,006 (0,769; 0,871; 6,7 s) | **0,784 ± 0,010** (0,772; 0,916; 8,2 s) | 0,781 ± 0,004 (0,764; 0,920; 9,9 s) |
| 64 | 0,745 ± 0,017 (0,745; 0,784; 14,0 s) | 0,778 ± 0,011 (0,776; 0,895; 15,4 s) | 0,787 ± 0,013 (0,776; 0,904; 17,6 s) |
| 112 | 0,675 ± 0,018 (0,689; 0,706; 42,8 s) | 0,775 ± 0,024 (0,767; 0,835; 48,1 s) | 0,788 ± 0,002 (0,781; 0,916; 51,4 s) |

- **Conclusión:**
  - **Se confirma la interacción.** A 112, la profundidad recupera +11,3 pp (de 0,675 con 3 bloques a 0,788 con 5), y el mean recall de train sube con ella (0,706 → 0,916): el subajuste de EXP-030 era de campo receptivo. A 32, la profundidad aporta menos (+1,4 pp con 4 bloques), porque 4 bloques ya cubren la imagen.
  - **Las tres mejores celdas empatan dentro del ruido:** 32/4 (0,784), 64/5 (0,787) y 112/5 (0,788), a 0,4 pp entre ellas.
  - **Se elige 32×32 con 4 bloques:** con la validación empatada, el modelo más simple y barato (1,2 M de parámetros frente a 4,7 M; 8 s/época frente a 51, 6 veces menos). Las fases siguientes se abaratan en esa proporción.
  - La celda 112/5 queda como referencia: la receta final se reentrenará a 112 (D3-7) para comparar en igualdad con las arquitecturas conocidas (DEC-016).
- **Siguiente paso:** D3-4, optimización (lr y batch) sobre 32×32 con 4 bloques.

### EXP-032: Optimización de la CNN propia (entrega 3, D3-4)
- **Fecha:** 2026-10-18 · **Etapa:** CNN (entrega 3) · **Base:** `EXP-031_r32_b4` (batch 64, lr 1,8e-3) · **Estado:** ejecutado
- **Hipótesis:** la receta heredada de la ffNN (lr y batch) puede no ser la óptima para la CNN (DEC-017).
- **Cambio:** un factor cada vez, con 3 semillas: lr ×0,5 (0,9e-3) y ×2 (3,6e-3); batch 32 y 128 con la lr escalada por la regla de la raíz (1,27e-3 y 2,55e-3) [R29].
- **Resultados:**

| Variante | val mean recall | val acc | min recall | train mean recall | Brecha (pp) | s/época |
|---|---|---|---|---|---|---|
| Base: batch 64, lr 1,8e-3 | 0,784 ± 0,010 | 0,772 ± 0,006 | 0,466 | 0,916 | 13,2 | 8,2 |
| lr 0,9e-3 | 0,776 ± 0,014 | 0,761 ± 0,017 | 0,382 | 0,920 | 14,5 | 8,3 |
| lr 3,6e-3 | 0,788 ± 0,012 | 0,773 ± 0,006 | 0,425 | 0,883 | 9,3 | 8,4 |
| batch 32 | 0,785 ± 0,003 | 0,768 ± 0,002 | 0,436 | 0,948 | 17,2 | 16,6 |
| **batch 128** | **0,785 ± 0,012** | 0,775 ± 0,006 | 0,433 | 0,887 | 10,0 | **4,9** |

- **Conclusión:**
  - La receta es robusta: todas las variantes empatan dentro del ruido (0,776-0,788).
  - **Se elige batch 128 con lr 2,55e-3:** misma validación y épocas 1,7 veces más rápidas, como en la entrega 1 (EXP-010).
  - El batch pequeño sube el train (0,948 con batch 32) sin subir la validación.
- **Siguiente paso:** D3-5, el resto de la capacidad (EXP-033).

### EXP-033: El resto de la capacidad de la CNN propia (entrega 3, D3-5)
- **Fecha:** 2026-10-18 · **Etapa:** CNN (entrega 3) · **Base:** `EXP-032_bs128` (4 bloques 32 → 256, 2 convs por bloque, MaxPool, GAP; 32×32, batch 128) · **Estado:** ejecutado
- **Hipótesis:** ajustar la anchura, las convoluciones por bloque, el tipo de reducción espacial y la cabeza puede afinar la arquitectura elegida por profundidad y resolución.
- **Cambio:** un factor cada vez, con 3 semillas.
  - Anchura ×0,5 (16 → 128) y ×2 (64 → 512).
  - 1 o 3 convoluciones por bloque.
  - Reducción espacial con AveragePool o con convolución de stride 2 [R46], en lugar de MaxPool.
  - Cabeza Flatten en lugar de global average pooling [R45].
- **Resultados:**

| Variante | val mean recall | Δ (pp) | val acc | train mean recall | Brecha (pp) | Parámetros | s/época |
|---|---|---|---|---|---|---|---|
| Base | **0,785 ± 0,012** | — | 0,775 | 0,887 | 10,0 | 1 178 477 | 4,9 |
| Anchura ×0,5 | 0,753 ± 0,009 | −3,2 | 0,754 | 0,901 | 13,5 | 296 637 | 4,2 |
| Anchura ×2 | 0,778 ± 0,008 | −0,7 | 0,772 | 0,899 | 11,8 | 4 697 805 | 9,2 |
| 1 conv por bloque | 0,756 ± 0,009 | −2,9 | 0,739 | 0,926 | 17,0 | 393 197 | 3,9 |
| 3 convs por bloque | 0,778 ± 0,013 | −0,7 | 0,771 | 0,855 | 7,1 | 1 963 757 | 9,1 |
| AveragePool | 0,770 ± 0,014 | −1,5 | 0,777 | 0,825 | 3,9 | 1 178 477 | 6,4 |
| Convolución con stride 2 | 0,754 ± 0,010 | −3,1 | 0,749 | 0,889 | 12,5 | 1 178 477 | 5,7 |
| Cabeza Flatten | 0,774 ± 0,008 | −1,1 | 0,757 | 0,940 | 17,6 | 1 188 461 | 5,2 |

- **Conclusión:**
  - **Se mantiene la base:** ningún cambio la mejora.
  - Reducir la capacidad cuesta unos 3 pp (anchura ×0,5, 1 conv por bloque); aumentarla empata (anchura ×2, 3 convs).
  - **MaxPool supera a las alternativas.** La convolución con stride 2 pierde 3,1 pp. El AveragePool pierde 1,5 pp y ajusta menos el train (0,825): promediar diluye los objetos pequeños (explicación plausible, no verificada).
  - **El global average pooling supera a Flatten.** Flatten memoriza más (brecha de 17,6 pp) y generaliza peor: la regularización estructural de [R45].
- **Siguiente paso:** D3-6, el desbalance de clases (EXP-034).

### EXP-034: Desbalance de clases en la CNN propia (entrega 3, D3-6)
- **Fecha:** 2026-10-18 · **Etapa:** CNN (entrega 3; DEC-009 actualizada) · **Base:** `EXP-032_bs128` · **Estado:** ejecutado
- **Hipótesis:** como en la ffNN (EXP-014: pesos con raíz, +3,2 pp), reponderar o remuestrear sube el recall de las clases pequeñas y el mean recall. Logit adjustment está diseñado para minimizar el error balanceado, es decir, para maximizar el mean recall [R51].
- **Cambio:** un tratamiento cada vez, con 3 semillas.
  - Pesos de clase con raíz e inversos [R10, R11].
  - Sobremuestreo con α = 0,5 y α = 1 (balanceado).
  - Logit adjustment con τ = 1: entropía cruzada de softmax(log p + τ log π), solo en entrenamiento; `LogitAdjustedCE`, CHG-028.
- **Resultados:**

| Tratamiento | val mean recall | Δ (pp) | val acc | min recall | Brecha (pp) |
|---|---|---|---|---|---|
| Ninguno (base) | 0,785 ± 0,012 | — | 0,775 ± 0,006 | 0,433 | 10,0 |
| Pesos con raíz | 0,790 ± 0,007 | +0,5 | 0,765 ± 0,009 | 0,421 | 13,0 |
| Pesos inversos | 0,796 ± 0,004 | +1,1 | 0,755 ± 0,012 | 0,370 | 8,8 |
| Sobremuestreo α 0,5 | 0,797 ± 0,006 | +1,2 | 0,774 ± 0,002 | 0,416 | 8,4 |
| Sobremuestreo α 1 | 0,789 ± 0,003 | +0,4 | 0,762 ± 0,004 | 0,406 | 10,1 |
| **Logit adjustment τ 1** | **0,803 ± 0,007** | **+1,8** | 0,762 ± 0,015 | 0,406 | 10,9 |

  Recall por clase con logit adjustment, frente a la base (pp): Helipad +12, Pylon +8, Fishing vessel +5, Storage tank +5, Dump truck +4, Cargo plane +3; Building −8, Small car −4, Truck −3.
- **Conclusión:**
  - **Solo logit adjustment supera el ruido** (+1,8 pp, frente a ~1,5), a costa de 1,3 pp de accuracy: pasa predicciones de las clases grandes a las pequeñas.
  - El sobremuestreo con α 0,5 empata dentro del ruido sin perder accuracy; es la segunda opción.
  - Las ganancias son mucho menores que en la ffNN (EXP-014): elegir la época por mean recall ya compensa parte del desbalance.
  - **Se adopta logit adjustment, τ = 1**, con el criterio de mejorar la métrica guía por encima del ruido.
- **Siguiente paso:** D3-7, criba de regularizadores (EXP-035). `LogitAdjustedCE` acepta ahora también label smoothing; antes, con logit adjustment, el label smoothing se habría ignorado en silencio.

### EXP-035: Regularización revisada en la CNN propia (entrega 3, D3-7)
- **Fecha:** 2026-10-18 · **Etapa:** CNN (entrega 3) · **Base:** `EXP-034_logitadj1` (rotaciones; logit adjustment) · **Estado:** ejecutado
- **Hipótesis:** sobre un modelo con otro sesgo, la pregunta de la entrega 2 tiene otra respuesta. En particular, los desplazamientos, que rompían la ffNN (EXP-025), deberían funcionar con la convolución.
- **Cambio, en dos pasos:**
  - (1) Criba de 10 regularizadores con 1 semilla, comparados con la semilla 1 de la base (0,809):
    - Geométricos, añadidos a las rotaciones: D4, desplazamientos ±2 px, recorte con escala.
    - Fotométricos suaves: brillo, contraste, saturación y ganancia por canal.
    - De oclusión: Random Erasing [R47].
    - De mezcla: MixUp con α 0,2 [R49] y CutMix con α 1 [R50].
    - Clásicos: Dropout 0,3 en la cabeza, AdamW con weight decay 1e-4 [R32] y label smoothing 0,1.
  - (2) Las 3 mejores, con 3 semillas.
- **Resultados de la criba** (Δ en pp frente a la semilla 1 de la base: mean recall / accuracy):
  - AdamW: +0,7 / +0,2. Desplazamientos: +0,6 / +0,3. Borrado: +0,4 / +0,2. Recorte: +0,2 / −1,0. Dropout: +0,2 / −1,1.
  - D4: −0,1 / −0,8. MixUp: −0,2 / 0,0. Color: −0,5 / −0,9. Label smoothing: −0,9 / −2,4.
  - **CutMix: −1,6 / −3,5**, y su mean recall de train baja a 0,807: el parche pegado tapa objetos pequeños y centrados.
- **Confirmación** (3 semillas):

| Variante | val mean recall | Δ (pp) | val acc | min recall | train mean recall | Brecha (pp) |
|---|---|---|---|---|---|---|
| Base (rotaciones) | 0,803 ± 0,007 | — | 0,762 ± 0,015 | 0,406 | 0,901 | 10,9 |
| AdamW (wd 1e-4) | 0,810 ± 0,008 | +0,7 | 0,770 ± 0,004 | 0,421 | 0,920 | 12,6 |
| **+ desplazamientos ±2 px** | **0,821 ± 0,007** | **+1,8** | **0,779 ± 0,007** | 0,357 | 0,864 | **5,1** |
| + borrado | 0,805 ± 0,016 | +0,2 | 0,772 ± 0,006 | 0,413 | 0,939 | 14,8 |
| Las tres (EXP-036) | 0,820 ± 0,010 | +1,7 | 0,780 ± 0,013 | 0,373 | 0,877 | 6,5 |

- **Conclusión:**
  - **Los desplazamientos se confirman:** +1,8 pp de mean recall (por encima del ruido) y +1,7 de accuracy, y la brecha se reduce a la mitad.
  - Es la invarianza que la ffNN no podía aprender por los datos: en la ffNN a 16 px, 1 px de desplazamiento costaba −6 pp (EXP-025); aquí, 2 px a 32 px (el mismo 6 % del lado) suman. La convolución convierte la traslación en algo que la red puede aprovechar.
  - AdamW y el borrado quedan dentro del ruido, y combinarlos con los desplazamientos no suma (EXP-036: 0,820).
  - **Se adoptan rotaciones + desplazamientos**, la opción más simple.
  - **La CNN propia final** (D3-7) es `EXP-035_shift2`:
    - Arquitectura: 32×32, 4 bloques de 2 × [Conv3×3 → BN → LeakyReLU 0,3] (32 → 256), MaxPool y GAP.
    - Entrenamiento: logit adjustment, rotaciones + desplazamientos, Adam con batch 128 y lr 2,55e-3.
    - Resultado: **mean recall 0,821 ± 0,007 y accuracy 0,779 ± 0,007**, frente a 0,646 / 0,643 de la ffNN de la entrega 2 (+17,5 y +13,6 pp).
- **Siguiente paso:** la misma receta a 112 px con 5 bloques (EXP-037), para comparar en igualdad con las arquitecturas conocidas; después, la criba de lr de esas arquitecturas (EXP-038).

### EXP-037: La CNN propia final a 112 px (entrega 3, D3-7)
- **Fecha:** 2026-10-19 · **Etapa:** CNN (entrega 3) · **Base:** `EXP-035_shift2` (32 px) · **Estado:** ejecutado
- **Por qué:** las arquitecturas conocidas se comparan a 112 px (DEC-016), así que la CNN propia necesita también su versión a 112 para comparar en igualdad.
- **Cambio:** la receta final llevada a 112 px.
  - 5 bloques (32 → 512 filtros), que EXP-031 mostró necesarios por el campo receptivo a esa resolución.
  - Desplazamientos ±7 px: el mismo 6 % del lado que ±2 px a 32.
  - Batch 64 por memoria, con lr 1,8e-3 por la regla de la raíz; EXP-032 mostró que el batch no influye.
  - 3 semillas, cada una en su propio proceso.
- **Resultados:** mean recall 0,814 ± 0,021 (semillas 0,790 / 0,824 / 0,828), val acc 0,781 ± 0,018, min recall 0,377, brecha 7,0 pp; 4 724 845 parámetros; 52,8 s/época, frente a 4,9 a 32 px.
- **Conclusión:**
  - Empata con la versión de 32 px (0,821 ± 0,007), con más dispersión entre semillas y 10 veces más coste por época. Los desplazamientos también funcionan aquí: la celda 112/5 de EXP-031, sin desplazamientos ni logit adjustment, daba 0,788.
  - **El modelo final de la CNN propia sigue siendo el de 32 px.** Este es su punto de comparación a 112 px con las arquitecturas conocidas.

### EXP-038: Criba de lr de las arquitecturas conocidas desde cero (entrega 3, D3-8)
- **Fecha:** 2026-10-19 · **Etapa:** CNN conocidas (entrega 3, DEC-015) · **Base:** la receta de `EXP-037` a 112 px (logit adjustment, rotaciones + desplazamientos ±7 px, Adam β₁ 0,95, batch 64) · **Estado:** ejecutado
- **Por qué:** cada arquitectura tiene su lr óptima, y compararlas con una lr común castigaría a alguna. La criba solo ordena las lr: 1 semilla, como mucho 40 épocas y paciencias 10/4.
- **Cambio:** lr ∈ {3e-4, 1e-3, 3e-3} para VGG16 [R41], ResNet50 [R42] e InceptionV3 [R38]. Como el óptimo de ResNet50 e InceptionV3 quedó en el borde de la rejilla, se añadió 1e-4 para las dos.
- **Resultados** (val mean recall, semilla 1; entre paréntesis, mejor época / épocas):

| Modelo (parámetros; s/época) | 1e-4 | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|---|
| VGG16 (14,7 M; 67 s) | — | 0,077 (1/11) | **0,761** (31/40) | 0,077 (1/11) |
| ResNet50 (23,6 M; 86 s) | 0,799 (36/40) | **0,824** (31/40) | 0,724 (40/40) | 0,565 (40/40) |
| InceptionV3 (21,8 M; 68 s) | 0,768 (37/40) | **0,781** (33/40) | 0,700 (37/40) | 0,483 (38/40) |

- **Conclusión:**
  - **VGG16, sin BatchNorm, solo entrena en una ventana estrecha de lr.**
    - Con 3e-4, la pérdida se queda plana en 2,314 desde la primera época, prácticamente la entropía de las clases (2,31): predice siempre la misma clase.
    - Con 3e-3 diverge: la pérdida salta a 13,8 y la red queda muerta.
    - Es el problema conocido de las VGG profundas sin BN, que sus autores sortearon inicializándolas desde redes menos profundas [R41], y que BatchNorm resolvió después [R6].
    - Se mantiene el VGG16 de Keras sin BN, porque es el que tendrá pesos de ImageNet en la entrega 4 (DEC-015). Si alguna de las 3 semillas colapsa a 1e-3, se añadirá la variante con BN (plan B).
  - **ResNet50 e InceptionV3 prefieren lr bajas,** con el óptimo en 3e-4 (1e-4 ya es peor). Las conexiones residuales [R42] y la BN de ambas las hacen entrenables en todo el rango, a diferencia de VGG16.
  - **ResNet50 empata ya con la CNN propia** (0,824 con 1 semilla y presupuesto corto, frente a 0,821), con 20 veces más parámetros.
  - **lr elegidas:** VGG16 1e-3, ResNet50 3e-4 e InceptionV3 3e-4.
- **Siguiente paso:** EXP-039, 3 semillas con la receta completa.

### EXP-039: Las arquitecturas conocidas desde cero con la receta completa (entrega 3, D3-8)
- **Fecha:** 2026-10-19 · **Etapa:** CNN conocidas (entrega 3, DEC-015) · **Base:** EXP-038 (lr elegidas: VGG16 1e-3, ResNet50 3e-4, InceptionV3 3e-4) · **Estado:** ejecutado
- **Por qué:** EXP-038 solo ordenaba las lr, con 1 semilla y como mucho 40 épocas. Para compararlas con la CNN propia a 112 px (EXP-037) hace falta el mismo presupuesto y varias semillas.
- **Cambio:** el único factor respecto a EXP-038 es el presupuesto completo de `D3_FINAL112`: hasta 300 épocas, con paciencias 25 / 8 en lugar de 10 / 4. Se usan 3 semillas, cada run en su propio proceso, en `sweep.py d3_known`.
- **Resultados** (validación, media ± σ entre semillas; brecha = train acc − val acc):

| Modelo | Semillas válidas | Mean recall | Val acc | Min recall | Brecha | Épocas (mejor) |
|---|---|---|---|---|---|---|
| VGG16, lr 1e-3 | 2 de 3 (ISS-014) | 0,758 ± 0,003 | 0,724 ± 0,000 | 0,358 | 10,9 pp | 53 (28), 91 (66) |
| ResNet50, lr 3e-4 | 3 | 0,818 ± 0,003 | 0,782 ± 0,009 | 0,391 | 9,6 pp | 63–89 (38–64) |
| InceptionV3, lr 3e-4 | 3 | **0,825 ± 0,005** | **0,795 ± 0,002** | **0,468** | 16,8 pp | 85–105 (60–80) |
| CNN propia a 112 px (EXP-037) | 3 | 0,814 ± 0,021 | 0,781 ± 0,018 | 0,377 | 7,0 pp | — |
| CNN propia a 32 px (EXP-035_shift2) | 3 | 0,821 ± 0,007 | 0,779 ± 0,007 | — | — | — |

  - Semillas de mean recall: VGG16 0,756 / 0,760 / colapso (0,077); ResNet50 0,822 / 0,818 / 0,815; InceptionV3 0,820 / 0,831 / 0,824.
  - Coste: ResNet50 ~84 s/época, VGG16 e InceptionV3 ~67-79 s/época. El barrido entero duró ~14 h de GPU, contando el relanzamiento de ISS-013.
  - Recall por clase (media de las semillas válidas): la clase más difícil es Truck en todas (VGG16 0,36, ResNet50 0,39, InceptionV3 0,47, CNN propia a 112 0,38), seguida de Bus y Dump truck. El min recall más alto de InceptionV3 es casi todo Truck.
- **Conclusión:**
  - **InceptionV3, ResNet50 y la CNN propia empatan en mean recall:** quedan dentro de ~1 pp, menos que el ruido entre semillas (σ hasta 2 pp en EXP-037). La CNN propia a 112 px tiene 4,7 M parámetros, unas 5 veces menos que ResNet50 (23,6 M) e InceptionV3 (21,8 M).
  - **InceptionV3 destaca en la clase difícil:** Truck sube ~8 pp frente a ResNet50 y la CNN propia. Es la red que más sobreajusta (train acc 0,96, brecha 16,8 pp), así que su ventaja no viene de ajustar peor el train.
  - **VGG16 queda claramente por detrás** (−6 pp) y es frágil: una de las 3 semillas colapsa a una sola clase con la misma lr que funciona en las otras dos (ISS-014). Era el escenario previsto en EXP-038 para el plan B, la variante con BatchNorm [R6].
  - El ranking de EXP-038 se mantiene salvo InceptionV3, que con el presupuesto completo pasa de 0,781 a 0,825: con 40 épocas estaba cortada lejos de su mejor época (60-80).
- **Siguiente paso:** decidir sobre VGG16 (relanzar la semilla 3, aplicar el plan B con BN o dejar las 2 semillas documentadas); después, MixUp y la comparación final de D3-8 para elegir el modelo del notebook.

---

### EXP-040: La CNN propia de EXP-032_bs128 con `monitor='val_accuracy'` (entrega 3, DEC-019)
- **Fecha:** 2026-10-23 · **Etapa:** CNN (entrega 3) · **Base:** `EXP-032_bs128` · **Estado:** pendiente
- **Hipótesis:** si el checkpoint, EarlyStopping y RLR siguen a la accuracy, la mejor época se elige por la métrica que se evalúa. Se espera una val acc ≥ 0,778 (la del reanálisis de la base) y algo menos de mean recall.
- **Cambio:** `monitor`: `val_mean_recall` → `val_accuracy`. **Configuración:** 32 px, 4 bloques, batch 128, sin tratamiento del desbalance, rot90. 3 semillas.
- **Fundamento:** DEC-019 [R8, §11.1].
- **Resultados** (3 semillas, `EXP-040_base*`): val acc **0,779 ± 0,004** (0,784 / 0,776 / 0,777), mean recall 0,785 ± 0,007, min recall 0,493, brecha train-val 12,3 pp, mejor época 44 de media.
  - Coincide con el reanálisis (0,778 ± 0,005) y está +0,4 pp por encima de la val acc que dio `EXP-032_bs128` al entrenar con el criterio de recall (0,775), dentro del ruido.
  - **GPU:** la semilla 1 corrió en una A100 (trabajo `1344394`); las semillas 2 y 3, en L40S (`1344424`, `1344425`). Todas las variantes de una semilla comparten GPU, así que las diferencias por semilla son pareadas. Logs en `experiments/logs/d3acc_32_s*-*.out`.
- **Conclusión:** cambiar el monitor no cambia el modelo de forma apreciable. Simplemente elige la época que la métrica del curso prefiere. Queda como base de EXP-041/EXP-042.

### EXP-041: Desbalance con el criterio de accuracy (entrega 3, DEC-019)
- **Fecha:** 2026-10-23 · **Base:** EXP-040 · **Estado:** pendiente
- **Hipótesis:** con accuracy, ningún tratamiento supera a la base. El sobremuestreo 0,5 empata (0,776 en el reanálisis) y el *logit adjustment* pierde ~1 pp, porque optimiza el error balanceado [R51].
- **Cambio:** un tratamiento por variante: `oversample` 0,5 o `logit_adjust` τ 1. 3 semillas cada uno. **Éxito:** solo se adopta un tratamiento si mejora la val acc media por encima del ruido (σ ≈ 0,5 pp).
- **Resultados** (3 semillas; Δ pareado por semilla frente a EXP-040):

| Variante | val acc | Δ por semilla (pp) | mean recall | min recall | brecha train-val |
|---|---|---|---|---|---|
| Sobremuestreo 0,5 | 0,777 ± 0,007 | −1,4 / +0,8 / −0,1 | 0,783 | 0,453 | 15,5 pp |
| Logit adjustment τ 1 | 0,770 ± 0,004 | −1,0 / −0,6 / −1,1 | **0,806** | 0,415 | 15,8 pp |

- **Conclusión:** se confirma la hipótesis. El *logit adjustment* pierde accuracy en las 3 semillas (−0,9 pp de media) y gana +2,2 pp de mean recall: es el intercambio que predice su objetivo, el error balanceado [R51]. El sobremuestreo empata, con signos mezclados. **No se adopta ningún tratamiento del desbalance.** Ninguno de los dos sube el min recall de la base, y los dos aumentan la brecha train-val (sobremuestrear repite las clases pequeñas).

### EXP-042: Desplazamientos ±2 px sobre la base sin tratamiento (entrega 3, DEC-019)
- **Fecha:** 2026-10-23 · **Base:** EXP-040 · **Estado:** pendiente
- **Hipótesis:** el regularizador que ganó EXP-035 (sobre *logit adjustment*: +0,4 pp de accuracy en el reanálisis) también ayuda sin tratamiento del desbalance. La invariancia a traslaciones pequeñas encaja con objetos centrados con un error de recorte de unos pocos píxeles (EXP-035).
- **Cambio:** `augment`: rot90 → rot90 + shift2. 3 semillas. Se lanza en paralelo con EXP-041, porque el reanálisis apunta a la base sin tratamiento. Si EXP-041 elige un tratamiento, se repite sobre él.
- **Resultados** (3 semillas, `EXP-042_shift2*`): val acc **0,790 ± 0,003** (0,788 / 0,793 / 0,788). Δ pareado frente a EXP-040: **+0,4 / +1,7 / +1,1 pp**, positivo en las 3 semillas, +1,05 pp de media. Mean recall 0,796 ± 0,013, min recall 0,451, brecha train-val 8,5 pp (frente a 12,3), mejor época 59. Tarda 217 s por run de media, frente a 164.
- **Conclusión:** se confirma. Los desplazamientos son el único cambio de la entrega 3 que mejora la accuracy de forma consistente sin tratar el desbalance, y además recortan la brecha un tercio. Es el efecto esperado de una augmentation que impone una invariancia válida para el problema [R8, §7.4]. **EXP-042_shift2 es la CNN propia final a 32 px con el criterio de DEC-019**: 0,790 de val acc, frente a 0,779 de EXP-035_shift2 con *logit adjustment*. EXP-041 no eligió ningún tratamiento, así que no hace falta repetir EXP-042.
- **Coste por GPU:** 1,6 s por época en L40S frente a 3,6 en A100 y 4,9 en la RTX 4050. La L40S es 2,2 veces más rápida que la A100 en este float32 determinista; probablemente por su mayor potencia en FP32, sin comprobarlo aparte. Para las fases siguientes se piden L40S.

### EXP-043: La CNN propia a 112 px con la receta de accuracy (entrega 3, DEC-019)
- **Fecha:** 2026-10-23 · **Base:** EXP-037 (`EXP-037_cnn112`) · **Estado:** pendiente
- **Cambio:** los dos de DEC-019 a la vez, que juntos forman la receta de EXP-042 llevada a 112 px: sin *logit adjustment* (`loss` `ce`) y `monitor='val_accuracy'`. Comprobado contra `experiments.csv`: son las únicas diferencias. 5 bloques, desplazamientos ±7 px, batch 64, lr 1,8e-3. 3 semillas. Si se cambia el criterio de selección, cambiar a la vez la pérdida que este hizo elegir es una sola decisión (DEC-019); sus efectos por separado ya se midieron a 32 px (EXP-040, EXP-041).
- **Hipótesis:** igual que a 32 px, +0,5-1 pp de accuracy frente a EXP-037 (0,781 ± 0,018 con criterio de recall).
- **Resultados** (3 semillas, L40S, trabajos `1344519`..`1344521`): val acc **0,799 ± 0,002** (0,797 / 0,800 / 0,800), mean recall 0,805, min recall 0,463, brecha train-val 8,1 pp, mejor época 71, 21 min por run.
  - Frente a EXP-037: +3,7 / +1,0 / +0,6 pp por semilla (+1,8 de media), y la desviación entre semillas baja de 1,8 a 0,2 pp. EXP-037 corrió en la RTX 4050, así que esta comparación mezcla también el cambio de entorno, que CHG-029 midió dentro del ruido.
  - Frente a la misma receta a 32 px (EXP-042): +0,9 / +0,7 / +1,1 pp, con ~6 veces más coste por run (21 frente a 3,6 min).
- **Conclusión:** se confirma la hipótesis, por encima de lo esperado. Con criterio de accuracy, la CNN propia a 112 px es la mejor CNN propia, y la más estable entre semillas.

### EXP-044: VGG16, ResNet50 e InceptionV3 desde cero con la receta de accuracy (entrega 3, D3-8, DEC-019)
- **Fecha:** 2026-10-23 · **Base:** EXP-039 · **Estado:** pendiente
- **Cambio:** igual que EXP-043 (sin *logit adjustment*, monitor `val_accuracy`), con las lr de EXP-038, que el reanálisis no cambia: VGG16 1e-3, ResNet50 3e-4, InceptionV3 3e-4. 3 semillas cada una. Cada semilla es un trabajo de SLURM con los 4 modelos (EXP-043 + EXP-044), para que la comparación entre arquitecturas sea pareada en la misma GPU.
- **Hipótesis:** el orden InceptionV3 > ResNet50 > CNN propia > VGG16 se mantiene. VGG16 puede volver a colapsar (ISS-014); si pasa, plan B con BN (aprobado por el usuario).
- **Resultados** (3 semillas, L40S, cada semilla en el mismo trabajo que su CNN propia, así que la comparación es pareada):

| Modelo (112 px) | Parámetros | val acc | Δ frente a la CNN propia por semilla (pp) | mean recall | min recall | brecha train-val | min/run |
|---|---|---|---|---|---|---|---|
| CNN propia (EXP-043) | 4,7 M | 0,799 ± 0,002 | — | 0,805 | 0,463 | 8,1 pp | 21 |
| ResNet50 | 23,6 M | 0,800 ± 0,009 | +0,9 / −0,9 / +0,6 | 0,811 | 0,495 | 13,2 pp | 27 |
| InceptionV3 | 21,8 M | 0,803 ± 0,009 | +1,7 / −0,3 / −0,2 | 0,818 | 0,507 | 13,3 pp | 27 |
| VGG16 | 14,7 M | 0,378 (0,191 / 0,191 / 0,750) | colapsa en 2 de 3 | 0,304 | — | — | 12 |

  - Frente a EXP-039 (receta de recall, RTX 4050): ResNet50 +1,3 / +1,5 / +2,6 pp (+1,8), InceptionV3 +1,9 / +0,2 / 0,0 (+0,7).
- **Conclusión:**
  - **El orden de EXP-039 no se mantiene.** Con la receta de accuracy, ResNet50, InceptionV3 y la CNN propia empatan dentro del ruido. Las diferencias pareadas cambian de signo entre semillas y la media no pasa de +0,4 pp.
  - La CNN propia consigue lo mismo con 5 veces menos parámetros y sobreajusta menos (brecha de 8 pp frente a 13). Las arquitecturas conocidas tienen más capacidad de la que estos datos (18 746 recortes a 112 px) pueden aprovechar desde cero.
  - VGG16 sin normalización colapsa en las semillas 1 y 2, desde la primera época, y entrena en la 3 (0,750): su fragilidad depende de la semilla y de la pérdida (ISS-014). Se sustituye por VGG16-BN (EXP-045).
- **Resultado parcial (VGG16):** `EXP-044_vgg16` y `EXP-044_vgg16_seed2` **colapsan a la clase mayoritaria desde la primera época**: val acc 0,191 (la proporción de Building, 19,2 %), mean recall 0,077 = 1/13. EarlyStopping los cortó en las épocas 26 y 27 (unos 400 s cada uno, trabajos `1344519` y `1344520`, en L40S). Con *logit adjustment* (EXP-039), las mismas semillas sí entrenaban (0,724). Sin él, la lr de 1e-3 queda fuera de la ventana en la que VGG16 sin normalización entrena (ISS-014, EXP-038), así que se activa el plan B (EXP-045). ResNet50 e InceptionV3 siguen en los mismos trabajos.

### EXP-045: VGG16 con BatchNorm después de cada convolución (entrega 3, plan B de ISS-014)
- **Fecha:** 2026-10-23 · **Base:** `EXP-044_vgg16` · **Estado:** pendiente
- **Hipótesis:** VGG16 colapsa porque, sin normalización, la escala de las activaciones a lo largo de 13 convoluciones hace que el entrenamiento solo funcione en una ventana estrecha de lr, que depende de la inicialización (EXP-038: 3e-4 y 3e-3 colapsan; 1e-3 colapsa o no según la semilla y la pérdida). Simonyan y Zisserman ya tuvieron que inicializar sus redes profundas desde otras menos profundas para que entrenaran [R41]. BatchNorm normaliza la entrada de cada capa, permite lr más altas y reduce la dependencia de la inicialización [R6]. Se espera que las 3 semillas entrenen y queden cerca de la VGG16 con *logit adjustment* (≥ 0,72) o por encima.
- **Cambio:** `arch` `vgg16` → `vgg16_bn` (CHG-033): mismas 13 convoluciones, BN después de cada una, sin sesgo en las convoluciones. Comprobado: es la única diferencia de configuración con `EXP-044_vgg16`. Misma lr, 1e-3. 3 semillas. **Éxito:** ninguna semilla colapsa.
- **Resultados** (3 semillas, L40S, trabajos `1344527`..`1344529`): val acc **0,805 ± 0,003** (0,807 / 0,801 / 0,806), mean recall 0,809, min recall 0,492, brecha train-val 11,3 pp, mejor época 72, 41 min por run (25 s por época, frente a 15 s sin BN).
  - Frente a VGG16 sin BN con la misma semilla: +61,5 / +61,0 / +5,6 pp. La semilla 3, la única que entrenaba sin BN, mejora 5,6 pp.
  - Frente a la CNN propia a 112 px: +1,0 / +0,2 / +0,6 pp, positivo en las 3 semillas pero +0,6 de media, dentro del ruido.
- **Conclusión:** se confirma la hipótesis. Con BN, las 3 semillas entrenan y VGG16 pasa de ser la peor arquitectura a tener la val acc media más alta de la entrega 3 (0,805), empatada con InceptionV3, ResNet50 y la CNN propia. Resuelve ISS-014. Encaja con [R6]: lo que impedía entrenar VGG16 desde cero era la escala de las activaciones, no la capacidad. A la vista de la ventana de lr de EXP-038, que BN amplía, probablemente admitiría una lr mayor, pero no se ha probado.
- **Nota para la entrega 4:** `keras.applications` no trae pesos de ImageNet para VGG16-BN. Por eso el transfer learning usará VGG16 sin BN, y la comparación entre entrenar desde cero y usar pesos preentrenados tendrá que decir qué variante es cada una.

### EXP-046: Test-time augmentation sobre la CNN propia a 112 px (IDEA-014)
- **Fecha:** 2026-10-24 · **Base:** `EXP-043_cnn112` (los 3 modelos guardados, sin reentrenar) · **Estado:** pendiente
- **Hipótesis:** promediar la predicción sobre transformaciones que no cambian la clase reduce su varianza [R40, §4.1]. A diferencia de la ffNN (EXP-026), esta CNN se entrenó con rotaciones y desplazamientos, así que las vistas transformadas son imágenes que ya conoce. Se espera +0,5 pp o más de val accuracy.
- **Cambio:** solo la predicción. (a) 4 rotaciones de 90°; (b) 4 rotaciones × 5 posiciones (desplazamientos de 4 px, dentro de los ±7 px del entrenamiento). Cada semilla por separado (comparación pareada con su accuracy sin TTA) y el ensemble de las 3 semillas sin y con TTA. Este último es la referencia de EXP-047.
- **Resultados** (trabajo `1345025`, L40S de `debug-gpu`, 10 min; `experiments/ensembles/EXP-046_*.json`). Cada modelo cargado reproduce exactamente su fila de `experiments.csv`.

| val acc (mean recall) | Semilla 1 | Semilla 2 | Semilla 3 | Media | Δ media |
|---|---|---|---|---|---|
| Sin TTA (EXP-043) | 0,797 (0,799) | 0,800 (0,803) | 0,800 (0,811) | 0,799 | — |
| 4 rotaciones | 0,802 (0,813) | 0,804 (0,814) | 0,814 (0,822) | 0,807 | +0,8 pp (+0,5 / +0,5 / +1,5) |
| 4 rot. × 5 posiciones | 0,806 (0,817) | 0,805 (0,816) | 0,814 (0,824) | **0,808** | **+1,0 pp** (+0,9 / +0,5 / +1,4) |
| Ensemble de las 3 semillas | — | — | — | 0,808 (0,808) | +0,9 pp |
| Ensemble + 4 rotaciones | — | — | — | 0,811 (0,820) | +1,2 pp |
| Ensemble + 20 vistas | — | — | — | **0,812** (0,822) | **+1,4 pp** |

- **Conclusión:**
  - **Se confirma la hipótesis.** El TTA mejora la accuracy en las 3 semillas con los dos modos, y con 20 vistas cumple el criterio de éxito (≥ +0,5 pp en las 3). Las 20 vistas apenas mejoran a las 4 rotaciones (+0,2 pp de media).
  - A diferencia de la ffNN (EXP-026), esta CNN se entrenó con rotaciones y desplazamientos, y la media sobre esas vistas reduce el ruido de su predicción [R40, §4.1]. El mean recall también sube (+1,4 pp con 20 vistas).
  - **El TTA y el ensemble de semillas no se suman del todo:** cada uno aporta ~+0,9-1,0 pp y juntos +1,4. Los dos promedian sobre la misma fuente de variabilidad de la predicción.
  - **Limitación:** la misma validación elige la época de cada modelo y mide el TTA, y se eligió el mejor de los dos modos. Es un sesgo de selección pequeño (solo 2 opciones, sin ajustar nada), pero la cifra exacta es algo optimista. En el test solo se puede comprobar con la nota del servidor.
  - **Coste:** con 20 vistas, predecir cuesta 20 veces más; las 2 365 imágenes de test siguen tardando segundos en GPU.

### EXP-047: Bagging de la CNN propia a 112 px (IDEA-015)
- **Fecha:** 2026-10-24 · **Base:** EXP-043 (receta y semillas 1-3) · **Estado:** pendiente
- **Hipótesis:** el bagging reduce la varianza [R54], pero en redes profundas suele perder frente al ensemble de semillas entrenado con todo el train, porque cada miembro ve un 37 % menos de imágenes únicas [R55]. Se espera que los miembros sueltos pierdan 1-2 pp frente a EXP-043, y que el ensemble bootstrap no supere al ensemble de semillas.
- **Cambio:** `bootstrap=True`, el único cambio (CHG-035). 3 miembros (semillas 1-3), y su ensemble sin y con TTA.
- **Resultados** (miembros: trabajos `1345026`..`1345028`, L40S, 17-24 min; ensemble: trabajo `1345035`, `experiments/ensembles/EXP-047_*.json`):
  - **Miembros por separado:** val acc 0,781 / 0,775 / 0,771 (**0,776 ± 0,005**), frente a 0,797 / 0,800 / 0,800 de EXP-043 con la misma semilla: **−1,6 / −2,4 / −2,9 pp**. Mean recall 0,776; brecha train-val 6,1 pp (medida sobre el train completo).
  - **Ensemble de los 3:** **0,789** (mean recall 0,790), frente a 0,808 del ensemble de semillas con todo el train (EXP-046): **−1,9 pp**. Con TTA: 0,796 (4 rotaciones) y 0,793 (20 vistas), frente a 0,811 y 0,812.
- **Conclusión:**
  - **Se confirma la hipótesis: el bagging empeora.** El ensemble gana más sobre sus miembros (+1,3 pp, frente a +0,9 del de semillas), porque el bootstrap los hace más diversos. Pero los miembros pierden más (−2,3 pp de media), porque cada uno ve solo el 63 % de las imágenes, y el balance es −1,9 pp.
  - Es lo que observaron Lakshminarayanan et al. en redes profundas [R55]: la aleatoriedad de la inicialización y del orden de los datos ya da diversidad suficiente, y quitar datos cuesta más de lo que aporta la diversidad extra. Con solo 18 746 recortes, cada imagen única cuenta.
  - **No se adopta.** Si se quiere un ensemble, mejor el de semillas con todo el train.

### EXP-048: Ensemble heterogéneo de los 12 modelos de 112 px con TTA (IDEA-016)
- **Fecha:** 2026-10-27 · **Base:** ensemble de 3 CNN con TTA (`EXP-046_ens_rot90_shift4_EXP-043`, val acc 0,812) · **Estado:** pendiente
- **Hipótesis:** arquitecturas distintas fallan en sitios distintos, así que su promedio reduce más la varianza que el de semillas de la misma arquitectura [R8, §7.11; R55]. Se espera superar 0,812.
- **Cambio:** los miembros del ensemble: los 12 modelos (3 semillas × CNN propia, VGG16-BN, ResNet50, InceptionV3) en lugar de las 3 CNN. Pesos iguales y TTA `rot90_shift4`, como la base.
- **Candidato fijado antes de ejecutar (DEC-020):** los 12 modelos con pesos iguales. Los ensembles de una sola arquitectura y los que quitan una arquitectura son solo diagnóstico. **Éxito:** val acc del candidato > 0,812.
- **Protocolo:** solo se calculan métricas en validación. Las probabilidades de test se guardan sin leerlas (`experiments/ensembles/EXP-048_probs/`), por si el candidato gana y hay que generar el envío.
- **Resultados** (trabajo `1349792`, A100 de `debug-gpu`, 10 min; `experiments/ensembles/EXP-048.json`):
  - **Miembros con TTA (val acc):**
    - CNN propia: 0,806 / 0,805 / 0,814.
    - VGG16-BN: 0,815 / 0,819 / 0,814.
    - ResNet50: 0,815 / 0,809 / 0,808.
    - InceptionV3: 0,817 / 0,807 / 0,808.
    - En esta A100, alguno sin TTA difiere en 1 imagen (0,0005) de `experiments.csv` (L40S): es redondeo numérico, como en EXP-023.
  - **Candidato (12 modelos, pesos iguales, TTA):** val acc **0,825**, mean recall 0,835, min recall 0,516. Sin TTA, 0,827.
  - **Diagnóstico (no se usa para elegir):**
    - Cada arquitectura sola, con sus 3 semillas y TTA: CNN 0,812, VGG16-BN 0,820, ResNet50 0,817, InceptionV3 0,818.
    - Sin una de ellas: 0,821-0,826.
- **Conclusión:**
  - **Se cumple el criterio de éxito: +1,3 pp sobre el ensemble de 3 CNN con TTA** (0,825 frente a 0,812). Es la mejor val acc del proyecto.
  - La ganancia viene de la diversidad: los ensembles de una sola arquitectura se quedan en 0,812-0,820, y ninguna arquitectura es imprescindible.
  - Con 12 modelos el TTA ya no suma (0,825 frente a 0,827, 3 imágenes), porque el promedio de modelos ya reduce esa varianza. Se mantiene el candidato fijado (con TTA) para no elegir a posteriori (DEC-020).
  - **La cifra es optimista:** la época de cada miembro se eligió en esta misma validación. Si se mantiene la diferencia de ~2 pp entre validación y test de CHG-036, cabe esperar ~80-81 % en test. Es una estimación, no una medida.
- **Envío:** `submissions/EXP-048/prediction.zip` (no versionado), con el mismo formato que el `prediction.json` del notebook y la media de los 12 modelos con TTA sobre el test. Las predicciones de test no se han analizado (DEC-020).
- **Nota del challenge** (dato del usuario, 2026-10-27; medida, no criterio): **test accuracy 81,18 %**, precision 79,38 %, recall 79,81 %.
  - Frente al envío anterior (1 CNN + TTA, CHG-036): +2,5 pp de accuracy (78,65 → 81,18), +1,1 de precision y +3,1 de recall.
  - La diferencia entre validación y test baja de 1,9 pp (80,6 / 78,6) a 1,3 pp (82,5 / 81,2). Encaja con que el ensemble dependa menos de las decisiones tomadas sobre la validación.
  - El primero del challenge tiene 82,16 %: queda a ~1 pp.

### EXP-049: Especialistas de vehículos (4 vehículos + Other) con las 4 arquitecturas (IDEA-021)
- **Fecha:** 2026-10-27 · **Base:** el modelo de 13 clases de cada arquitectura (EXP-043, EXP-045, EXP-044) · **Estado:** pendiente
- **Cambio:** `class_map='vehicles5'` (CHG-038), el único cambio respecto a cada base. Comprobado contra `experiments.csv`. 3 semillas por arquitectura.
- **Qué se mide (solo validación):** la accuracy de 5 clases y la accuracy dentro de los vehículos de cada especialista. Es la comparación de arquitecturas que pidió el usuario, como análisis. **El especialista que entra en EXP-050 se fija de antemano: la media de los 12**, no el mejor de ellos (DEC-020).
- **Ejecución:** trabajos `1349857`..`1349860` (L40S; CNN 1 h 08, VGG16-BN ~2 h, ResNet50 ~1 h 15, InceptionV3 ~1 h 25) y evaluación `1350052` (A100, `debug-gpu`, 10 min, `experiments/ensembles/EXP-049_probs/`). Accuracy de 5 clases sin TTA: 0,825-0,835 en los 12.
- **Resultados.** Métrica: accuracy dentro de los 854 vehículos de validación, decidiendo entre los 4 vehículos, con TTA. Se compara cada especialista con el modelo de 13 clases de su misma arquitectura y semilla (`EXP-048_probs`):

| Arquitectura | Especialista | General de la misma arquitectura | Δ por semilla (pp) | Detección de vehículo (esp. / gen.) |
|---|---|---|---|---|
| CNN propia | 0,730 ± 0,001 | 0,745 ± 0,007 | −1,2 / −0,8 / −2,5 | 0,934 / 0,947 |
| VGG16-BN | 0,740 ± 0,009 | 0,748 ± 0,004 | −1,8 / −1,2 / +0,6 | 0,939 / 0,950 |
| ResNet50 | 0,742 ± 0,004 | 0,748 ± 0,008 | −0,7 / 0,0 / −1,1 | 0,934 / 0,944 |
| InceptionV3 | 0,737 ± 0,005 | 0,753 ± 0,007 | −2,5 / −0,9 / −1,4 | 0,942 / 0,945 |
| Ensemble de 12 | 0,748 | 0,754 | −0,6 | 0,944 / 0,953 |

  - Recall por clase (ensemble de 12, especialista / general): Small car 0,937 / 0,934, Truck 0,570 / 0,579, Bus 0,706 / 0,701, Dump truck 0,621 / 0,661.
- **Conclusión:**
  - **Se refuta la hipótesis.** El especialista separa los vehículos **peor** que el modelo general de su misma arquitectura, en 10 de las 12 parejas (−0,6 pp con el ensemble), y también detecta peor si una imagen es un vehículo.
  - Entre arquitecturas, ResNet50 y VGG16-BN especializan algo mejor (0,740-0,742) que la CNN (0,730), pero ninguna alcanza a su general.
  - Concentrar la capacidad en 4 clases no ayuda: las 9 clases restantes, metidas en "Other", también aportaban señal útil al general [R56]. Y el límite está en la información de las imágenes (DEC-020), no en el reparto de la capacidad.

### EXP-050: General + especialista, jerárquica y aprendida (IDEA-022)
- **Fecha:** 2026-10-27 · **Base:** EXP-048 (general de 12 modelos con TTA, val acc 0,825) · **Estado:** pendiente
- **Variantes, fijadas de antemano (DEC-020):**
  - (a) el general solo;
  - (b) jerárquica: P(v) = P_general(vehículo) × P_esp(v | vehículo);
  - (c) combinador aprendido: `z_v = log p_g(v) + w_v log p_s(v) + b_v` y `z_c = log p_g(c) + u log p_s(Other)`, 9 parámetros, L2 = 0,01 fijo, medido con validación cruzada de 5 particiones estratificadas dentro de la validación.
  - General y especialista con TTA `rot90_shift4`.
- **Éxito:** (b) o (c) > (a). Si gana (c), para el envío se reajusta con toda la validación.
- **Resultados** (`tools/specialist_combine.py`, nodo de acceso, segundos; `experiments/ensembles/EXP-050.json`):

| Variante | val acc | Dentro de los vehículos |
|---|---|---|
| (a) General solo (EXP-048) | 0,8251 | 0,725 |
| (b) Jerárquica | 0,8208 (−0,4 pp) | 0,717 |
| (c) Combinador aprendido (validación cruzada de 5) | 0,8277 (+0,27 pp) | 0,733 |
| (c′) *Diagnóstico:* la misma capa con solo los sesgos de clase, sin especialista | 0,8272 | — |

  - Pesos aprendidos por (c), media de las 5 particiones: los del especialista son pequeños y **negativos**, w = −0,08 / −0,10 / −0,03 / −0,02 (Small car / Truck / Bus / Dump truck), y u = 0,03. Los sesgos son algo mayores: b = −0,19 / −0,09 / +0,05 / +0,03.
  - (c) frente a (a): gana 8 imágenes y pierde 3, **McNemar exacto p = 0,23**. (c′) frente a (a): gana 8 y pierde 4, p = 0,39.
  - **Primera ejecución inválida (ISS-019):** con las probabilidades en float32, (c) daba pesos exactamente 0. Se detectó porque el gradiente en 0 no era nulo y se corrigió antes de sacar conclusiones.
- **Conclusión:**
  - **Se refuta la idea.** El criterio de éxito se cumple solo nominalmente: (c) supera a (a) por 5 imágenes, sin significación (p = 0,23).
  - **La ganancia no viene del especialista:** la misma capa sin especialista, con solo los sesgos por clase, da lo mismo (0,8272, 1 imagen menos), y el peso aprendido para el especialista es ligeramente negativo. Es un pequeño reajuste de los sesgos de clase ajustado sobre la validación, que en test no tiene por qué mantenerse.
  - La jerarquía (b) empeora, porque sustituye la decisión del general dentro del grupo por la del especialista, que es peor (EXP-049).
  - **No se adopta.** El envío sigue siendo el de EXP-048. Un general de 10 clases reentrenado (opción de IDEA-022) tampoco se justifica, porque la versión sin reentrenar, (b), ya empeora.

### EXP-051: Los 12 modelos de EXP-048 reentrenados con train + validación (IDEA-019)
- **Fecha:** 2026-10-27 · **Base:** EXP-048 (ensemble de 12 + TTA; test 81,18 %) · **Estado:** completado; test 81,65 % (envío final) (trabajos 1350433-1350435 `full_s1..s3`, L40S, 3 h; 1350436 `EXP-051_submit` en debug-gpu con `afterok` sobre los tres)
- **Ejecución (2026-10-27):** los 4 trabajos COMPLETED, exit 0. `full_s1` 1 h 36 min, `full_s2` 1 h 47 min, `full_s3` 1 h 28 min (L40S; `full_s3` esperó GPU y empezó a las 20:56), `EXP-051_submit` 6 min (A100). Los 12 modelos llegaron a su número de épocas fijado. El log de `submit_full` predice los 12 y escribe `submissions/EXP-051/prediction.zip` (`prediction.json` con 2 365 anotaciones, mismas claves que el `prediction.json` del notebook) y `experiments/ensembles/EXP-051_test_probs.npz`. Las métricas de "val" de los logs son sobre imágenes de entrenamiento y no se usan.
- **Hipótesis:** un 11 % más de imágenes (18 746 frente a 16 871) reduce la varianza de cada modelo y sube unas décimas la accuracy en test. Es una heurística habitual en competiciones; con este tamaño de datos, la curva de aprendizaje no está saturada (EXP-047: quitar un 37 % de imágenes únicas costó −2,3 pp).
- **Cambio:** solo los datos de entrenamiento y la forma de parar. Cada modelo usa la configuración exacta de su run de referencia (de `experiments.csv`), entrena con train + validación hasta la mejor época de ese run y repite sus bajadas de lr en las mismas épocas (verificado: lr idéntica época a época en los 12). Sin EarlyStopping ni ReduceLROnPlateau; se guarda el modelo final. La predicción es igual que en EXP-048: media de los 12 con TTA `rot90_shift4`.
- **Protocolo (DEC-020):** no queda validación, así que sus métricas en `experiments.csv` son sobre imágenes vistas y no miden nada. La **única medida** será la nota del challenge, con un solo envío. Si baja respecto a EXP-048, se vuelve a EXP-048 sin probar más variantes en el leaderboard.
- **Resultado** (nota del challenge, dato del usuario, 2026-10-27; un solo envío): **test accuracy 81,65 %**, precision 81,39 %, recall 80,11 %.
  - Frente a EXP-048: +0,47 pp de accuracy (81,18 → 81,65, unas 11 imágenes de 2 365), +2,0 de precision y +0,3 de recall. Al primero del challenge (82,16 / 82,72 / 80,14) le separan 0,5 pp de accuracy.
  - **Lectura:** la mejora va en la dirección esperada y las tres métricas suben, pero 0,5 pp en 2 365 imágenes está dentro del ruido (sin las etiquetas del test no se puede hacer McNemar; ver regla 4 de CLAUDE.md). No demuestra que train + validación sea mejor; según el protocolo fijado antes del envío, EXP-051 pasa a ser el envío final.

### EXP-052: ¿Qué parte de ImageNet sirve para mirar desde arriba? Sondas lineales por capa (IDEA-024)
- **Fecha:** 2026-10-28 · **Etapa:** transfer learning (entrega 4) · **Base:** ninguna red entrenada; el control de cada backbone es la misma arquitectura con pesos aleatorios · **Estado:** ejecutado (`tools/layer_probe.py`)
- **Hipótesis:** las capas tempranas de ImageNet (bordes, texturas) transfieren a imágenes aéreas y las tardías, especializadas en objetos de fotos naturales, menos [R12]. Si la curva de accuracy por profundidad se aplana o cae al final, conviene congelar poco y hacer fine-tuning de las capas altas.
- **Cambio:** no se entrena ninguna red. Cada backbone, congelado y a 224 px con su normalización, da features por global average pooling al final de cada etapa (ResNet50: 5 etapas; VGG16: 5 bloques). Una regresión logística (C = 1, fija, sin ajustar: DEC-020) se entrena en train y se mide en validación. Control: los mismos taps con pesos aleatorios. Además, las features finales de InceptionV3, DenseNet121, EfficientNetV2-S, ConvNeXt-T, ViT-B/16 y DINOv2-B dan una primera clasificación de los backbones antes de hacer fine-tuning de ninguno [R59].
- **Fundamento:** [R12] mide la transferibilidad capa a capa; la sonda lineal es su versión barata y es una de las dos medidas de transferencia de [R59]. Limitación: el GAP de las capas tempranas pierde la información espacial, así que la sonda infravalora esas capas.
- **Coste:** un trabajo de ~1-2 h en una L40S: 16 extractores × 18 746 imágenes y ~30 regresiones logísticas.
- **Ejecución:** trabajo 1350739 (COMPLETED, 1 h 01 min en una A100, nodo r2n1). Lo pasé a `gpu:1` con un límite de 3 h, a petición del usuario, porque la cola de L40S no lo iba a arrancar hasta el 30-oct. Se añadieron los dos DINOv3 de IDEA-027, así que son 10 backbones. Extraer las features de ConvNeXt-T tardó 1 192 s, frente a los 44-116 s de los demás; no lo he investigado (seguramente la primera compilación o el autotuning en la A100). La regresión logística es determinista, así que una sola ejecución basta para la sonda.
- **Resultados (validación, 1 875 imágenes; accuracy / mean recall):**
  - **Por profundidad** (final de cada etapa, 1 → 5):

    | | etapa 1 | 2 | 3 | 4 | 5 (final) |
    |---|---|---|---|---|---|
    | ResNet50 ImageNet | 0,458 | 0,644 | 0,708 | **0,729** / 0,744 | 0,676 / 0,690 |
    | ResNet50 aleatoria | 0,473 | 0,570 | 0,619 | 0,653 | 0,606 |
    | VGG16 ImageNet | 0,502 | 0,613 | 0,661 | **0,705** / 0,714 | 0,666 / 0,666 |
    | VGG16 aleatoria | 0,462 | 0,554 | 0,601 | 0,634 | 0,603 |

  - **Features finales, clasificación:** DINOv3-L web 0,731 / 0,752 · ViT-B/16 0,723 / 0,734 · DINOv2-B 0,715 / 0,743 · ConvNeXt-T 0,705 / 0,725 · DenseNet121 0,693 / 0,720 · ResNet50 0,676 / 0,690 · EfficientNetV2-S 0,673 / 0,703 · **DINOv3-L satélite 0,667 / 0,676** · VGG16 0,666 / 0,666 · InceptionV3 0,635 / 0,665. Como referencia, CLIP ViT-B/16 da 0,709 (EXP-054).
  - **DINOv3 web frente a satélite** (recall por clase): el web gana en 11 de las 13 clases, sobre todo en Cargo plane (0,98 frente a 0,84), Excavator (0,90 / 0,76), Storage tank (0,88 / 0,76), Bus (0,54 / 0,40) y Dump truck (0,60 / 0,47). El de satélite solo gana en Fishing vessel (0,79 / 0,68) y Small car (0,81 / 0,80). Comprobé la normalización de los dos presets: la de satélite es su media y desviación propias (0,430/0,411/0,296 y 0,213/0,156/0,143), las que se usaron.
- **Conclusión:**
  - **La hipótesis de [R12] se confirma, y con un dato concreto:** ImageNet supera a los pesos aleatorios desde la etapa 2 (+6 a +8 pp). En la etapa 1 no aporta nada (ResNet50 aleatoria 0,473 frente a 0,458): los bordes los da cualquier proyección. La accuracy sube hasta la etapa 4 y **cae en la última** (−5,3 pp en ResNet50, −3,9 pp en VGG16). La etapa final está especializada en los objetos de ImageNet. Consecuencia para el fine-tuning: no basta con entrenar la cabeza; hay que adaptar al menos la última etapa, o toda la red.
  - **Congelado no basta:** el mejor tap (0,729) queda 7 pp por debajo de los mismos modelos entrenados desde cero (0,800-0,805, EXP-044/045). El salto de dominio es real; el preentreno solo puede ayudar como inicialización con fine-tuning.
  - **El control aleatorio es alto** (0,653 en la etapa 4 de ResNet50): una red sin entrenar ya separa bastante, lo que encaja con [R59] y explica que desde cero se llegue lejos con 18 000 imágenes.
  - **Los ViT preentrenados con muchos datos transfieren mejor congelados que las CNN** (ViT-B 0,723 y DINOv3 0,731 frente a ResNet50 0,676). Es una sonda de la última capa, que favorece a los modelos cuya última capa es más general: no predice el resultado con fine-tuning [R59].
  - **IDEA-027, en contra de lo esperado: el preentreno en satélite transfiere peor congelado** (−6,4 pp, muy por encima del ruido de una sonda determinista). Mi interpretación, sin probar: los recortes de xView están centrados en un objeto y ampliados, y se parecen más a una foto web «de objeto» que a una tesela de satélite de 0,6 m [R75]. Además solo se usó el token de clase; DINOv3 recomienda el modelo de satélite para tareas densas, así que la media de los tokens de parche podría cambiar la comparación. La pregunta sigue abierta para el fine-tuning, pero ya no es la apuesta principal.

### EXP-053: La huella del reescalado como pista del tamaño real del objeto (IDEA-025)
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 (diagnóstico) · **Base:** ninguna · **Estado:** preparado (`tools/scale_fingerprint.py`)
- **Hipótesis:** comprobado el 2026-10-28, los `.tif` no conservan georreferencia (transformación identidad, sin CRS) y el bbox del JSON es siempre [0, 0, 224, 224]: el tamaño real del objeto se ha perdido. Pero ampliar un recorte por un factor s deja casi sin energía las frecuencias por encima de 1/s de Nyquist, así que el espectro radial debería delatar cuánto se amplió, es decir, el tamaño del objeto. Es lo que separa Small car, Truck, Bus y Dump truck (el 57 % de los errores del ensemble, EXP-048).
- **Cambio:** solo medida, sin red. 8 bandas radiales de la energía espectral (luminancia, ventana de Hann, log de la fracción), y regresión logística (C = 1) sobre esas 8 cifras, en las 13 clases y dentro de los 4 vehículos, frente a la clase mayoritaria. Comprobación: las rotaciones de 90° dan las mismas features.
- **Fundamento:** heurística propia; no conozco un paper que lo aplique a este caso. Base física: el teorema de muestreo y el filtrado paso bajo de la interpolación. Aviso: el desenfoque también depende del sensor, la atmósfera o el movimiento, así que una correlación con la clase no prueba que mida el tamaño.
- **Coste:** CPU (FFT de 18 746 imágenes), minutos. Va en el mismo trabajo que EXP-052.
- **Éxito:** dentro de los vehículos, accuracy claramente por encima de la clase mayoritaria con solo 8 cifras. Si sale, el siguiente paso es dar estas features al modelo como entrada extra y medir si ayudan sobre la red (con validación).
- **Ejecución:** trabajo 1350742 (A100, 2 min). El primer intento (1350737) falló con NaN: hay 2 recortes completamente planos, sin ninguna variación de intensidad (1 Small car y 1 Building), con energía espectral 0. Ahora reciben fracciones iguales y se cuentan en el resultado. Comprobación de rotación: diferencia máxima de 2,9e-6.
- **Resultados (validación):**
  - **Hay señal:** con solo las 8 cifras del espectro, 0,351 de accuracy en 13 clases frente a 0,191 de la clase mayoritaria; dentro de los 4 vehículos, 0,516 frente a 0,389 (recall: Small car 0,79, Truck 0,31, Bus 0,37, Dump truck 0,36).
  - **Pero no ordena los vehículos por tamaño:** mediana del log10 de la fracción de energía por encima de 0,5 Nyquist (más negativa = más borrosa = más ampliada): Pylon −3,04, Helipad −3,08, Cargo plane −3,11, Building −3,50, …, Small car −4,03, Bus −4,32. Los objetos grandes (aviones, helipuertos) son los más nítidos, como se esperaba si sus recortes se redujeron en vez de ampliarse. Sin embargo, Bus sale más borroso que Small car, al revés de lo esperado si la nitidez solo midiera el tamaño.
- **Conclusión:** la hipótesis se confirma solo en parte. El espectro distingue objetos grandes de pequeños, pero dentro de los vehículos mezcla el tamaño con otras causas (contexto, sensor, cómo se recortaron). Una CNN ve directamente las altas frecuencias, así que puede que ya use esta señal.
- **Siguiente paso:** medir si estas 8 cifras aportan algo sobre las probabilidades del ensemble (validación cruzada dentro de validación, como EXP-050). Si no aportan, la idea se cierra.

### EXP-054: El extremo sin entrenamiento: CLIP zero-shot (IDEA-026)
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** ninguna · **Estado:** preparado (`tools/clip_zeroshot.py`)
- **Hipótesis:** un modelo visión-lenguaje [R62] reconoce sin ninguna etiqueta de xView las clases con forma clara desde arriba (aviones, barcos, tanques), y falla en las que se distinguen por tamaño (vehículos). La diferencia por clase señala dónde está el salto de dominio.
- **Cambio:** CLIP ViT-B/16 (preset `clip_vit_base_patch16` de keras-hub). Zero-shot con 3 plantillas de texto fijadas antes de ejecutar (no se ajustan en validación) y su media. Además, una sonda lineal sobre los mismos embeddings de imagen, comparable con EXP-052.
- **Fundamento:** [R62] (*prompt ensembling* y sondas lineales sobre CLIP).
- **Ejecución:** trabajo 1350741 (A100, 3 min). El primer intento (1350738) falló al resolver la carpeta del preset (CHG-040).
- **Resultados (validación, 1 875 imágenes):**
  - **Zero-shot:** «a satellite image of a {}» 0,216; «an aerial photo of a {}» 0,164; «a top-down view of a {} seen from above» 0,192; media de las 3 plantillas 0,186. Es el nivel de la clase mayoritaria (0,191). Por clase, con la primera plantilla: Cargo plane 0,89, Dump truck 0,58, Helipad 0,55; Bus 0,01, Fishing vessel 0,03, Shipping container 0,07.
  - **Sonda lineal sobre los mismos embeddings:** 0,709 (Helipad 1,00, Cargo plane 0,95, Small car 0,86, Building 0,86; Truck 0,35, Bus 0,52, Dump truck 0,52).
- **Conclusión:** la hipótesis se confirma en lo cualitativo: sin etiquetas, CLIP solo reconoce bien las formas inconfundibles (aviones, helipuertos). Pero el conjunto queda en el nivel del azar ponderado: el texto «de foto» no se alinea con estos recortes. Con las etiquetas, sus features congeladas llegan a 0,709. Es mucho, pero menos que cualquier modelo desde cero de la entrega 3 (0,800-0,808): las features genéricas sin adaptar no bastan. Los vehículos siguen siendo lo difícil.

### EXP-055: Las arquitecturas de la entrega 3, con ImageNet en vez de desde cero (IDEA-023)
- **Fecha:** 2026-10-28 · **Etapa:** transfer learning (entrega 4) · **Base:** el run de la semilla 1 de EXP-044 (ResNet50 0,805, InceptionV3 0,813, VGG16 colapsado a la clase mayoritaria) y EXP-045 (VGG16-BN 0,807) · **Estado:** preparado (`sweep.py d4_ft_<arch>`, un trabajo por arquitectura)
- **Hipótesis:** según EXP-052, ImageNet da mejores features que los pesos aleatorios desde la etapa 2, pero congeladas no bastan. Como inicialización con fine-tuning de toda la red deberían converger antes y algo más arriba que desde cero [R12, R59].
- **Cambio:** un solo factor, la inicialización: `weights='imagenet'`, con la normalización de cada checkpoint (`norm='raw'` + `ChannelAffine`, ISS-020; forma parte del mismo factor, porque los pesos solo tienen sentido con su normalización). Misma receta que EXP-044 (`D3A_FINAL112`: 112 px, rotaciones + desplazamientos de 7 px, batch 64, Adam con la lr de EXP-038, monitor `val_accuracy`), toda la red entrenable y BN adaptándose (`bn_mode='train'`). Semilla 1 (DEC-022).
- **Fundamento:** [R12] (transferibilidad e inicialización), [R59] (el fine-tuning transfiere mejor que la sonda lineal). Riesgo: una lr pensada para entrenar desde cero puede ser demasiado alta para ajustar pesos preentrenados (sobre todo la de VGG16, 1e-3, sin BN); EXP-056 prueba una lr 10 veces menor. Además, 112 px es la mitad de la resolución del preentreno: los objetos se ven a otra escala que en ImageNet.
- **Coste:** 3 trabajos, ~30 min cada uno en la GPU que toque.
- **Éxito:** ≥ +1 pp de val accuracy sobre su run desde cero, o la misma accuracy en claramente menos épocas.
- **Ejecución:** trabajos 1350829 (ResNet50, 25 min), 1350830 (VGG16, 31 min) y 1350831 (InceptionV3, 39 min), todos COMPLETED, en A100 (r2n1, r2n2).
- **Resultados (validación; accuracy / mean recall / min recall; entre paréntesis, el run desde cero de la semilla 1):**

  | | preentrenado | desde cero | mejor época | 1.ª época con ≥ 0,78 | época 1 |
  |---|---|---|---|---|---|
  | ResNet50 | **0,822** / 0,836 / 0,548 | 0,805 / 0,812 / 0,498 | 23 (60) | 14 (47) | 0,607 (0,081) |
  | InceptionV3 | 0,819 / **0,845** / 0,557 | 0,813 / 0,823 / 0,525 | 47 (59) | 12 (51) | 0,663 (0,171) |
  | VGG16 | 0,741 / 0,732 / 0,453 | 0,191 (colapso); VGG16-BN 0,807 | 83 (67) | — | 0,335 (0,177) |

- **Conclusión:**
  - **ResNet50:** +1,7 pp de accuracy y +2,4 pp de mean recall, en menos de la mitad de épocas. Es por encima de la σ entre semillas de EXP-044 (~0,7 pp), pero con una sola semilla. Es el mejor modelo único sin TTA del proyecto (antes, VGG16-BN 0,807).
  - **InceptionV3:** +0,6 pp de accuracy, dentro del ruido, pero +2,1 pp de mean recall y llega a 0,78 cuatro veces antes.
  - **En los dos, la ventaja más clara es la velocidad:** a la época 1 ya están en 0,61-0,66, donde desde cero estaban en 0,08-0,17. El preentreno actúa sobre todo como una buena inicialización [R12], como predecía EXP-052.
  - **VGG16 sin BN:** con ImageNet ya no colapsa (desde cero, con lr 1e-3, se quedaba en la clase mayoritaria), pero se queda en 0,741 con train 0,879: está infraajustado. Interpretación, sin probar: lr 1e-3 es demasiado alta para pesos preentrenados sin BN y los destruye al principio (época 1: 0,335). Lo directo es repetirlo con lr 1e-4.
  - **El sobreajuste sube:** train 0,971 en ResNet50 (0,935 desde cero) e InceptionV3 0,998.

### EXP-056: LP-FT en ResNet50: primero la cabeza, después toda la red
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-055_resnet50 · **Estado:** preparado (`sweep.py d4_lpft`)
- **Hipótesis:** con la cabeza aleatoria, los primeros pasos del fine-tuning mandan gradientes grandes que deforman las features preentrenadas. Entrenar antes la cabeza sobre el backbone congelado y después toda la red con una lr pequeña conserva mejor lo aprendido [R60].
- **Cambio:** dos etapas. (1) `EXP-056_resnet50_lp`: backbone congelado, solo la Dense(13), lr 1e-3, ≤ 30 épocas (paciencia 10 / 4). (2) `EXP-056_resnet50_lpft`: toda la red desde ese modelo (`init_from`), lr 3e-5 (la de EXP-055 entre 10). Son dos factores juntos (el orden y la lr): es la receta de [R60] completa, y así se dice.
- **Fundamento:** [R60]; la lr pequeña al descongelar es la recomendación de [R70]. La etapa 1 sirve además de comprobación: debe quedar cerca de la sonda de EXP-052 (ResNet50 final, 0,676, a 224 px y sin augmentation).
- **Coste:** 1 trabajo, ~45 min.
- **Ejecución:** trabajo 1350832 (COMPLETED, 39 min, A100 r2n2).
- **Resultados (validación):**
  - **Etapa 1, solo la cabeza:** 0,728 / 0,729 en la época 20 de 30, con train 0,772. Es más que la sonda de EXP-052 (0,676 a 224 px, sin augmentation), así que 112 px y las rotaciones no perjudican a las features congeladas.
  - **LP-FT:** 0,807 / 0,826 / 0,516, mejor época 38, train 0,999. Frente al fine-tuning directo (EXP-055_resnet50: 0,822 / 0,836), **−1,5 pp**. Empieza mucho más arriba (0,716 en la época 1, ≥ 0,78 en la 4), pero se estanca y sobreajusta más.
- **Conclusión:** la hipótesis no se confirma en este caso. [R60] muestra la ventaja de LP-FT sobre todo fuera de distribución; aquí train y validación vienen de la misma distribución. Además se cambiaron dos cosas a la vez (el orden y la lr / 10): una lr 10 veces menor puede ser la que deja a la red más pegada a ImageNet y más dispuesta a memorizar. No se sigue con LP-FT; la receta es fine-tuning directo.

### EXP-057: Fine-tuning de ResNet50 con BatchNorm congelada
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-055_resnet50 · **Estado:** preparado (`sweep.py d4_bnfrozen`)
- **Hipótesis:** el factor es si la BN usa las estadísticas de ImageNet o se adapta a las de xView. Hay dos posturas: [R70] recomienda mantenerla en modo inferencia al descongelar, para no destruir lo aprendido con batches pequeños; AdaBN [R66] dice que adaptar las estadísticas al dominio nuevo es justo lo que corrige el cambio de dominio. Con batch 64 y un dominio tan distinto (EXP-052), espero que adaptar gane.
- **Cambio:** `bn_mode='frozen'` (la base se llama con `training=False`); todo lo demás igual que EXP-055_resnet50.
- **Fundamento:** [R66, R70].
- **Coste:** 1 trabajo, ~30 min.
- **Primer run inválido (trabajo 1350833, COMPLETED, 25 min):** `EXP-057_resnet50_bnfrozen` salió idéntico a EXP-055_resnet50 en todas las métricas y en el historial, época a época: `bn_mode='frozen'` no tenía efecto (ISS-021). La fila se queda en `experiments.csv`, pero no es un resultado.
- **Repetición:** `EXP-057_resnet50_bnfrozen_fix`, con la corrección de ISS-021 (las BatchNorm con `trainable=False`, lo que también congela gamma y beta, como en [R70]). Trabajo 1350863 (COMPLETED, 26 min).
- **Resultados (validación):** 0,810 / 0,830 / 0,484, mejor época 49 (base: 0,822 / 0,836 en la 23), train 0,972 en los dos.
- **Conclusión:** congelar la BN cuesta −1,3 pp y converge la mitad de rápido. Se confirma lo esperado: con un dominio tan distinto de ImageNet (EXP-052), recalcular las estadísticas sobre xView es lo que corrige el cambio de dominio [R66]. El consejo de [R70] aplica a batches pequeños o a dominios próximos. Una semilla: la diferencia es moderada, pero va en la dirección predicha. Receta: BN adaptada.

### EXP-058: VGG16 preentrenada con lr 1e-4
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-055_vgg16 (0,741, train 0,879) · **Estado:** enviado (`sweep.py d4_vgg_lr`)
- **Hipótesis:** sin BN, la lr de 1e-3 (la única con la que VGG16 entrenaba desde cero, EXP-038) destruye los pesos preentrenados en las primeras épocas (época 1: 0,335 frente a 0,61-0,66 en ResNet50 e InceptionV3). Una lr 10 veces menor debería conservarlos [R70].
- **Cambio:** lr 1e-4; todo lo demás como EXP-055_vgg16.
- **Ejecución:** trabajo 1350864 (COMPLETED, 19 min).
- **Resultados (validación):** **0,823 / 0,842 / 0,511**, mejor época 41, train 0,984 (con lr 1e-3: 0,741, train 0,879).
- **Conclusión:** se confirma: +8,2 pp solo con la lr. VGG16 preentrenada empata con ResNet50 (0,822) y supera a VGG16-BN desde cero (0,807). Sin BN, el preentreno es lo que permite entrenar VGG16, siempre que la lr no lo destruya.

### EXP-059: Otras CNN de ImageNet con la receta de ResNet50
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-055_resnet50 (0,822) · **Estado:** enviado (`sweep.py d4_ft_<arch>`)
- **Hipótesis:** según EXP-052, DenseNet121 (0,693) y ConvNeXt-T (0,705) dan mejores features congeladas que ResNet50 (0,676). Si la sonda predice el fine-tuning [R59], deberían quedar por encima de 0,822.
- **Cambio:** la arquitectura (DenseNet121 [Huang 2017], EfficientNetV2-S [Tan & Le 2021], ConvNeXt-T [Liu 2022]); misma receta (112 px, lr 3e-4, Adam, rotaciones + desplazamientos de 7 px).
- **Riesgo:** ConvNeXt se suele ajustar con AdamW y lr más bajas; con la receta de ResNet50 puede quedar infravalorado.
- **Ejecución:** trabajos 1350865-1350867 (COMPLETED; 44, 73 y 60 min).
- **Resultados (validación; accuracy / mean recall / min recall, mejor época):** EfficientNetV2-S **0,832** / 0,859 / 0,552 (66); ConvNeXt-T **0,832** / 0,855 / 0,552 (26); DenseNet121 0,827 / 0,834 / 0,548 (33). Train ≥ 0,995 en los tres.
- **Conclusión:** las tres superan a ResNet50 (+0,5 a +1,0 pp de accuracy, hasta +2,3 pp de mean recall), en el orden aproximado de sus sondas. Las diferencias entre ellas están dentro del ruido de una semilla. ConvNeXt-T rinde bien aun con la receta de ResNet50.

### EXP-060: Fine-tuning de los Vision Transformers (IDEA-027, IDEA-028)
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** referencia EXP-055_resnet50; no es un experimento de un solo factor frente a ella (cambian la arquitectura, la resolución y la lr), y se dice así. Entre los cuatro ViT, sí: ViT-B frente a DINOv2-B (mismo tamaño, cambia el preentreno) y **DINOv3-L web frente a satélite (solo cambian los datos del preentreno)**. · **Estado:** enviado (`sweep.py d4_ft_<arch>`)
- **Hipótesis:** con fine-tuning, los ViT preentrenados con muchos datos superan a las CNN [R61, R64], como ya pasaba congelados en EXP-052. En la pareja DINOv3, la sonda dio −6,4 pp para el de satélite; con fine-tuning, la diferencia del preentreno debería reducirse.
- **Cambio:** 224 px (la resolución de sus embeddings de posición y del preentreno), lr 3e-5 (10 veces menos que las CNN: heurística habitual para ajustar transformers grandes, sin un barrido), ≤ 60 épocas con paciencia 10 / 4 (el coste por época es de 3 a 10 veces el de una CNN a 112 px), batch 64 (DINOv3-L: 32, por memoria). El resto, igual que EXP-055.
- **Coste:** ViT-B y DINOv2-B ~1-2 h; DINOv3-L ~3-5 h cada uno (estimación a partir de `tl_smoke` y EXP-052).
- **Ejecución:** trabajos 1350868-1350871, COMPLETED: ViT-B 35 min, DINOv2-B 64 min, DINOv3-L web 1 h 50 min, DINOv3-L satélite 3 h 39 min. En los logs solo hay avisos inofensivos: la estructura de la entrada del backbone de keras-hub y el `mask_token` sin gradiente, que solo se usa en el preentreno.
- **Resultados (validación; accuracy / mean recall / min recall; mejor época / épocas; s por época):**

  | | resultado | épocas | s/época |
  |---|---|---|---|
  | **DINOv3-L web** | **0,853 / 0,869 / 0,548** | 7 / 17 | 376 |
  | DINOv2-B | 0,841 / 0,867 / 0,534 | 12 / 22 | 168 |
  | DINOv3-L satélite | 0,828 / 0,840 / 0,579 | 28 / 38 | 338 |
  | ViT-B/16 | 0,823 / 0,851 / 0,389 | 7 / 17 | 118 |

- **Conclusión:**
  - **DINOv3-L web es el mejor modelo único del proyecto:** 0,853, +3,1 pp sobre ResNet50 y por encima del ensemble de 12 modelos con TTA de la entrega 3 (EXP-048, 0,825). Va con una semilla y sin TTA, y cambian a la vez la arquitectura, la resolución (224 px) y la lr, así que no es una comparación de un factor.
  - **El orden de las sondas de EXP-052 se mantiene:** los ViT preentrenados con muchos datos van primero. DINOv2-B (86 M parámetros) supera a ViT-B (el mismo tamaño, preentreno supervisado en ImageNet-21k) por +1,8 pp: el preentreno autosupervisado sobre datos curados transfiere mejor [R75].
  - **IDEA-027, web frente a satélite con fine-tuning: el web gana por 2,5 pp** (sonda: 6,4 pp). El fine-tuning reduce la diferencia, pero no la invierte. El de satélite converge más despacio (0,756 en la época 1, frente a 0,805) y su min recall es el más alto (0,579), pero su accuracy no llega. Para estos recortes centrados en objetos, la diversidad del preentreno web pesa más que la coincidencia de dominio. Esto contradice la intuición; es el resultado más interesante para el informe. Recordatorio del riesgo de solapamiento (IDEA-027): aquí el que podría verse favorecido sería el de satélite, y aun así pierde.
  - **Los ViT tocan techo pronto** (época 7 en DINOv3-L web y ViT-B) y después solo memorizan (train 0,96 → 1,00). Hay margen con más regularización (stochastic depth, una lr menor, decaimiento de la lr por capa); no se ha probado.

### EXP-061: DINOv3-L web con lr 1e-5
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-060_dinov3_l_web (0,853 / 0,869; mejor época 7 de 17; train 0,961) · **Estado:** enviado (`sweep.py d4_vit_lr`)
- **Hipótesis:** el modelo toca techo en la época 7 y después memoriza: con lr 3e-5 se aleja demasiado deprisa del preentreno. Una lr 3 veces menor lo mantiene más cerca del punto de partida (un regularizador implícito: el fine-tuning se queda en un entorno de los pesos preentrenados [R60]) y debería subir algo, más despacio.
- **Cambio:** lr 1e-5; todo lo demás igual (224 px, batch 32, ≤ 60 épocas, paciencia 10 / 4).
- **Fundamento:** [R60] (el fine-tuning deforma las features preentrenadas más cuanto más se aleja de ellas); la elección de 1e-5 es heurística.
- **Coste:** ~2-4 h en una A100 (376 s por época); límite de 7 h.
- **Ejecución:** trabajo 1351296 (COMPLETED, 1 h 41 min, A100 r2n2).
- **Resultados (validación):** 0,848 / 0,869 / 0,561, mejor época 7 de 17 (la base: 0,853 / 0,869 / 0,548, también en la 7). Train 0,941 en la mejor época y 0,993 al final.
- **Conclusión:** no mejora (−0,6 pp, dentro del ruido de una semilla). La lr menor solo retrasa la memorización (train 0,99 en la época 14 en vez de la 12): no cambia hacia dónde va el ajuste. Se descarta.

### EXP-062: DINOv3-L web con stochastic depth 0,2
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-060_dinov3_l_web · **Estado:** enviado (`sweep.py d4_vit_dp`)
- **Hipótesis:** saltarse bloques residuales al azar durante el entrenamiento (con probabilidad que crece linealmente hasta 0,2 en el último de los 24) regulariza como un ensemble implícito de redes de distinta profundidad [Huang et al. 2016, R76]. Es el regularizador estándar al ajustar ViT [R64]. Debería retrasar la memorización y subir la accuracy de validación.
- **Cambio:** `drop_path=0.2` (CHG-042); todo lo demás igual que la base.
- **Fundamento:** [R76], [R64]. El valor 0,2 es heurístico (habitual en ViT-L), sin barrido.
- **Ejecución:** el primer envío (trabajo 1351297) falló a los 49 s por ISS-022; repetido con CHG-043 (trabajo 1351299, COMPLETED, 2 h 14 min, A100 r2n2).
- **Coste:** como EXP-061.
- **Resultados (validación):** **0,857 / 0,880 / 0,597**, mejor época 13 de 23 (base: 0,853 / 0,869 / 0,548 en la 7). Train 0,900 en la mejor época y 0,953 al final (base: 0,999).
- **Conclusión:** el regularizador hace lo esperado sobre el sobreajuste: train se queda en 0,95 en vez de 1,00 y la curva de validación se mantiene plana (~0,852) en vez de oscilar. En accuracy, +0,3 pp (ruido); en mean recall, +1,1 pp; y el min recall sube 5 pp (0,548 → 0,597). Es el mejor modelo único del proyecto. Una semilla: lo sólido es la reducción del hueco train-validación, no la diferencia de accuracy.

### EXP-063: Ensembles de los modelos con fine-tuning, con TTA
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-060_dinov3_l_web sin TTA (0,853) · **Estado:** enviado (`sweep.py eval_d4_ensembles`)
- **Hipótesis:** como en la entrega 3 (EXP-046, EXP-048), la TTA de 4 rotaciones × 5 posiciones y el promedio de modelos distintos reducen la varianza [R8 §7.11]. Modelos de familias distintas (ViT y CNN) se equivocan en imágenes distintas, así que el ensemble debería ganar más que con semillas.
- **Cambio:** sin entrenamiento. Tres ensembles fijados antes de ejecutar: (1) DINOv3-L web solo con TTA; (2) DINOv3-L web + DINOv2-B; (3) los 10 modelos con fine-tuning de EXP-055..060 (los que pasan de 0,82: los 4 ViT, las 3 CNN modernas, ResNet50, InceptionV3 y VGG16 con lr 1e-4). TTA `rot90_shift4` en todos, solo validación.
- **Aviso:** elegir los miembros por su accuracy de validación y medir el ensemble en la misma validación lo sesga un poco al alza; se dice así en el informe. El test no se usa (DEC-020).
- **Coste:** ~1 h de GPU (13 predicciones de 1 875 imágenes × 20 vistas).
- **Ejecución:** trabajo 1351298 (COMPLETED, 29 min, A100 r2n4). Comprobación: cada miembro recalculado solo, sin TTA, coincide con su fila de `experiments.csv` (InceptionV3: 0,8197 frente a 0,8192, una imagen de diferencia por el no determinismo de la inferencia).
- **Resultados (validación; accuracy / mean recall / min recall):**
  - DINOv3-L web + TTA: 0,852 / 0,865 / 0,543 (sin TTA: 0,853 / 0,869 / 0,548).
  - **DINOv3-L web + DINOv2-B, con TTA: 0,859 / 0,881 / 0,570.**
  - Los 10 modelos con TTA: 0,857 / 0,877 / 0,561.
- **Conclusión:**
  - **La TTA no ayuda a DINOv3** (−0,1 pp, una imagen y media): el modelo ya es casi invariante a rotaciones y desplazamientos pequeños. En la CNN de la entrega 3 aportaba +0,9 pp (EXP-046).
  - **El ensemble de los 2 ViT da +0,6 pp de accuracy y +1,2 pp de mean recall:** es el mejor resultado del proyecto, +3,4 pp sobre el ensemble de 12 modelos de la entrega 3 (EXP-048, 0,825 / 0,835). Con una semilla, +0,6 pp está en el límite del ruido; la mejora del mean recall es más clara.
  - **Añadir CNN no suma** (10 modelos: 0,857): los miembros más débiles diluyen a los dos mejores con un promedio simple.
  - Recordatorio: los miembros se eligieron con esta validación, así que estas cifras tienen un sesgo leve al alza.

### EXP-064: Bagging de DINOv3-L web con stochastic depth (modelo de la entrega 4)
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-062 (0,857 / 0,880, modelo único, todo el train) · **Estado:** enviado (`sweep.py d4_bag_s1..s3` y `eval_d4_bag`)
- **Decisión del usuario (2026-10-28):** el modelo de la entrega 4 es la receta de EXP-062 con bagging.
- **Hipótesis:** cada miembro se entrena con una muestra bootstrap distinta del train (N extracciones con reemplazo, ~63,2 % de imágenes únicas) y su semilla, y el promedio de sus probabilidades reduce la varianza [R54]. **En contra:** en la entrega 3 el bagging perdió 1,9 pp frente al ensemble de semillas (EXP-047), porque cada miembro ve un 37 % menos de imágenes únicas [R55]. Con un modelo preentrenado la pérdida de datos podría doler menos, porque las features ya vienen aprendidas. Es lo que mide este experimento.
- **Cambio:** `bootstrap=True`, semillas 1, 2 y 3, receta de EXP-062 sin tocar. Ensemble: media de las softmax, sin TTA (EXP-063: no ayuda a DINOv3).
- **Comparación:** el ensemble frente a EXP-062 (un modelo con todo el train). No hay un ensemble de semillas de DINOv3 con todo el train para separar el efecto del bootstrap del de promediar: costaría 3 runs más (~2 h cada uno).
- **Coste:** 3 trabajos de ~2,2 h en paralelo (A100) + 1 corto de evaluación.
- **Ejecución:** trabajos 1351436..1351438 (miembros, 1 h 52, 2 h 39 y 3 h 08 en A100) y 1351439 (evaluación, 3 min), todos COMPLETED con exit 0.
- **Resultados** (validación; acc / mean recall / min recall; `experiments.csv` y `experiments/ensembles/EXP-064_ens_bag.json`):

  | Run | Mejor época | Acc | Mean recall | Min recall |
  |---|---|---|---|---|
  | miembro seed 1 | 9 | 0,847 | 0,872 | 0,484 |
  | miembro seed 2 | 17 | 0,849 | 0,869 | 0,579 |
  | miembro seed 3 | 22 | 0,837 | 0,862 | 0,579 |
  | **ensemble bagging (media softmax)** | — | **0,857** | **0,879** | **0,570** (Truck) |
  | EXP-062 (base, un modelo, todo el train) | 7 | 0,857 | 0,880 | 0,597 |

- **Conclusión:** empate con la base: +0,05 pp de acc, −0,2 pp de mean recall y −2,7 pp de min recall, diferencias dentro del ruido de 1 semilla (regla 4). Cada miembro pierde de 0,8 a 2 pp por ver solo ~63 % de imágenes únicas, y el promedio recupera esa pérdida (+1,3 pp sobre la media de los miembros, 0,844) pero no la supera. Coincide con EXP-047 y con [R55]: el bootstrap reduce el sesgo de cada miembro a cambio de varianza, y con 3 miembros el promedio solo compensa. Las features preentrenadas no evitan la pérdida por miembro (hipótesis de la entrada: no se cumple). Como modelo de la entrega 4 se mantiene por decisión del usuario; en el informe se presenta como equivalente a EXP-062, no como mejora.

### EXP-065: Reentrenamiento con train + validación y envío de la entrega 4
- **Fecha:** 2026-10-28 · **Etapa:** entrega 4 · **Base:** EXP-064 · **Estado:** enviado (`sweep.py d4_full_s1..s3` y `submit_d4`), encadenado con dependencias de SLURM a EXP-064
- **Cambio:** como EXP-051 (IDEA-019): cada miembro, con la configuración exacta de su run de EXP-064 (`full_cfg`), se entrena con el bootstrap de las 18 746 imágenes (train + validación) hasta su mejor época, repitiendo sus bajadas de lr. Predicción del test con los 3 miembros, sin TTA, promediada → `submissions/EXP-065/prediction.zip`.
- **Aviso:** no queda validación (sus métricas en `experiments.csv` son sobre imágenes vistas). La única medida es la nota del challenge, un solo envío (DEC-020).
- **Coste:** 3 trabajos de ~1,5 h + la predicción (~15 min).
- **Ejecución:** trabajos 1351440..1351442 (1 h 02, 1 h 54 y 2 h 27; 9, 17 y 22 épocas, las mejores de cada miembro de EXP-064) y 1351443 (predicción, 3 min), todos COMPLETED con exit 0.
- **Resultados:** `submissions/EXP-065/prediction.zip` (`prediction.json` con `images` y `annotations`, 2 365 de cada, mismos ids y mismo orden que EXP-051), probabilidades en `experiments/ensembles/EXP-065_test_probs.npz`. Coincide con la predicción de EXP-051 (entrega 3) en el 86,6 % de las imágenes del test. Las 13 clases aparecen (Small car 433 … Helipad 13). **Nota del challenge (dada por el usuario, 2026-11-06): accuracy 85,20 %, precision 85,61 %, recall 84,74 %.** Son +3,55 pp de accuracy sobre la entrega 3 (EXP-051, 81,65 %) y quedan 0,5 pp por debajo de la val acc de EXP-064 (0,857): el modelo generaliza al test sin sorpresas.

### EXP-066: La receta de EXP-062 en 5 folds (línea base de la entrega 5)
- **Fecha:** 2026-10-29 · **Etapa:** entrega 5 (plan del usuario, fase 1) · **Base:** EXP-062 (0,857 / 0,880 / 0,597 en el split 90/10, una semilla) · **Estado:** enviado (`sweep.py cv66_f1..f5`, un trabajo por fold)
- **Hipótesis:** con 3 750 imágenes de validación por fold y las 18 746 en OOF, el error estándar de la accuracy baja de ~0,8 pp (1 875 imágenes) a ~0,26 pp, y las comparaciones pareadas con la misma partición deberían detectar diferencias de 0,5-1 pp [R77, R9]. La accuracy OOF debería rondar 0,85: cada fold entrena con 14 997 imágenes, un 11 % menos que EXP-062.
- **Cambio:** solo el protocolo (DEC-023). Receta `D4_FINAL` sin tocar: DINOv3-L web, 224 px, drop path 0,2, Adam (AMSGrad, β1 0,95, clipnorm 1) con lr 3e-5, `ReduceLROnPlateau` y EarlyStopping sobre `val_accuracy` del fold, batch 32, rotaciones + desplazamientos de 7 px, float32. Fold k con semilla k. Se guardan solo los pesos (CHG-045), sin efecto en el entrenamiento.
- **Configuración:** `experiments/configs/EXP-066_dinov3_dp.json`.
- **Comprobación prevista:** si la accuracy OOF se aleja más de ~1,5 pp de 0,85, parar y avisar (plan, fase 1).
- **Ejecución:** trabajos 1351924, 1351931 (fold 2 reenviado, ISS-023), 1351926, 1351927 y 1351928, todos COMPLETED. Folds 1, 2 y 5 en A100 (~315 s por época); folds 3 y 4 en L40S (~346 s por época). Entre 2 h 22 y 3 h 56 por fold.
- **Resultados** (`tools/cv_eval.py summary`; `experiments/cv/EXP-066_dinov3_dp.json`, matriz de confusión en `_cm.png` / `_cm.csv`):

  | | OOF (18 746 imágenes) | IC 95 % (bootstrap) | por fold (1 → 5) | sd entre folds |
  |---|---|---|---|---|
  | Accuracy | **0,8539** | [0,8488; 0,8590] | 0,858 · 0,853 · 0,853 · 0,856 · 0,849 | 0,32 pp |
  | Mean recall | 0,8732 | [0,8677; 0,8788] | 0,875 · 0,874 · 0,875 · 0,866 · 0,877 | 0,44 pp |
  | Min recall | 0,5946 (Truck) | [0,574; 0,615] | 0,606 · 0,595 · 0,586 · 0,620 · 0,566 | 2,1 pp |

  - **Recall por clase:** Cargo plane 1,00 · Small car 0,91 · Bus 0,72 · **Truck 0,59** · Motorboat 0,91 · Fishing vessel 0,84 · Dump truck 0,74 · Excavator 0,96 · Building 0,94 · Helipad 0,95 · Storage tank 0,96 · Shipping container 0,86 · Pylon 0,96.
  - **Épocas:** mejor época entre la 14 y la 34 (de 24 a 44 en total); train 0,95–0,99 en la mejor época.
- **Conclusión:**
  - **La comprobación se cumple:** 0,854, a 0,3 pp de lo esperado y 0,3 pp por debajo de EXP-062 (0,857 con 1 875 imágenes, una semilla), coherente con entrenar con un 11 % menos de imágenes.
  - Los 5 folds coinciden dentro de 0,9 pp (sd 0,32 pp), sin ninguna anomalía (regla 6 del plan).
  - El IC de ±0,5 pp sobre las 18 746 imágenes confirma la precisión esperada. El min recall ya no depende de Helipad (0,95 en OOF, ~111 imágenes) sino de Truck, el error dominante de siempre.
  - Es la línea base de todas las comparaciones pareadas de la entrega 5.



### EXP-067: Paquete de fine-tuning del ViT (fase 2 del plan)
- **Fecha:** 2026-10-29 · **Etapa:** entrega 5 · **Base:** EXP-066 (los mismos 5 folds y semillas: comparación pareada) · **Estado:** ejecutado, aceptado (`sweep.py cv67_f1..f5`; tests de `tools/test_d5_recipe.py` superados)
- **Cambio: varios factores a la vez, como un único paquete** (decisión del plan; si gana, las ablaciones solo se lanzan si el usuario las pide):

  | Componente | Valor |
  |---|---|
  | Optimizador | AdamW, weight decay 0,05 (desacoplado [R32]) |
  | Sin weight decay | todas las variables 1-D (biases, LayerNorm, LayerScale) y los tokens CLS, de registro y de máscara |
  | LLRD | lr pico 5e-5 en el último bloque y la cabeza; ×0,85 por bloque hacia abajo; embeddings con el factor del bloque 0 (0,85²³ ≈ 0,024) [R79, R80] |
  | Programación de lr | warmup lineal por paso de 2 épocas + coseno hasta 0 [R31, R28] |
  | Épocas | 30, sin early stopping; se guarda la mejor época de `val_accuracy` |
  | Label smoothing | 0,1 [R38] |
  | MixUp / CutMix | en la mitad de los batches, uno de los dos (50/50): MixUp α 0,8 [R49], CutMix α 1,0 [R50] |
  | EMA de pesos | decay 0,999, validación y checkpoint con los pesos EMA [R81] |

  Todo lo demás como EXP-062: drop path 0,2, rotaciones + desplazamientos de 7 px, batch 32, AMSGrad, β1 0,95, clipnorm 1, float32.
- **Hipótesis:** es la receta estándar de fine-tuning de ViT (BEiT/DeiT/MAE [R80, R82]). EXP-060..062 mostraron que DINOv3-L llega a su techo en la época 7-13 y memoriza (train 0,95-1,00). La LLRD conserva las capas bajas cerca del preentreno; mezclar etiquetas, label smoothing y EMA regularizan la parte alta. Se espera que la accuracy OOF suba. El riesgo es que MixUp/CutMix necesiten más de 30 épocas.
- **Fundamento de la implementación:** Adam es invariante a la escala del gradiente, así que la LLRD multiplica la lr de cada variable dentro de `update_step` (CHG-046), no el gradiente. El weight decay usa la misma lr escalada, como los grupos de parámetros de PyTorch.
- **Coste:** 5 trabajos de ~3 h (30 épocas de ~5 min).
- **Ejecución:** trabajos 1351932, 1351933, 1351934 (L40S) y 1351942, 1351943 (A100, reenviados por ISS-024), todos COMPLETED; ~3 h por fold. Sin NaN ni accuracy de train anómala (0,92 en la mejor época).
- **Resultados** (`tools/cv_eval.py summary` y `compare EXP-066_dinov3_dp EXP-067_dinov3_recipe`; `experiments/cv/EXP-067_dinov3_recipe.json`, `compare_EXP-067_dinov3_recipe_vs_EXP-066_dinov3_dp.json`):

  | | OOF EXP-067 | IC 95 % | por fold (1 → 5) | Δ frente a EXP-066 | IC 95 % pareado de Δ | folds que mejoran |
  |---|---|---|---|---|---|---|
  | Accuracy | **0,8576** | [0,8523; 0,8624] | 0,856 · 0,859 · 0,854 · 0,863 · 0,857 | **+0,37 pp** | [+0,01; +0,71] | 4/5 (−0,2 · +0,5 · +0,0 · +0,7 · +0,7) |
  | Mean recall | 0,8754 | [0,8697; 0,8811] | 0,870 · 0,878 · 0,876 · 0,878 · 0,875 | +0,22 pp | [−0,21; +0,62] | 3/5 |
  | Min recall | 0,5846 (Truck) | [0,563; 0,606] | 0,593 · 0,575 · 0,581 · 0,611 · 0,563 | −1,0 pp | [−2,6; +0,6] | 0/5 |

  - **Recall por clase:** Cargo plane 1,00 · Small car 0,92 · Bus 0,72 · **Truck 0,58** · Motorboat 0,92 · Fishing vessel 0,85 · Dump truck 0,75 · Excavator 0,97 · Building 0,95 · Helipad 0,95 · Storage tank 0,96 · Shipping container 0,85 · Pylon 0,95. Las predicciones coinciden con las de EXP-066 en el 92,5 % de las imágenes.
  - **Épocas:** mejor época 30, 26, 30, 29 y 23 de 30; train 0,92–0,93 (EXP-066: 0,95–0,99). La val accuracy de las 6 últimas épocas varía menos de 0,2 pp en cada fold: la curva está en meseta, no subiendo.
- **Conclusión:**
  - **Aceptado según la regla de DEC-023, pero por poco:** el IC pareado excluye el 0 por 0,01 pp, y la mejora del fold 3 es de +0,0 pp (positiva por pocas imágenes). Es una mejora real pero pequeña, del orden de 0,4 pp, no de 1-2 pp.
  - Reduce la memorización (train 0,92 frente a 0,95–0,99) sin bajar la validación. El error dominante no cambia: Truck sigue en 0,58 y el min recall baja 1 pp (no significativo).
  - Como paquete, no se sabe qué componente aporta: las ablaciones solo se harían si el usuario las pide (plan, fase 2).
  - **Pasa a ser la receta base**: EXP-068 (448 px, ya en marcha con esta receta) y EXP-070 son válidos sin repetirlos.

### EXP-070: DINOv2-B con la receta de la fase 2 (fase 5 del plan)
- **Fecha:** 2026-10-29 · **Etapa:** entrega 5 · **Base:** EXP-067 (misma receta y mismos folds; cambia el backbone) · **Estado:** enviado
- **Objetivo:** no ganar a DINOv3, sino aportar diversidad al ensemble. En EXP-063, DINOv3 web + DINOv2-B fue el mejor par (+0,6 pp sobre DINOv3 solo).
- **Cambio:** `arch='dinov2_b'` (86 M parámetros, 12 bloques, embeddings de posición aprendidos e interpolados a 224 px), LLRD 0,75 por bloque (plan: 0,85^24 ≈ 0,75^12 ≈ 0,02 en el bloque inferior, la misma caída total). El resto, receta de EXP-067.
- **Se lanza antes de que termine EXP-067** porque es barato (~1,5 h por fold). Si EXP-067 no gana a EXP-066, se repite con la receta de EXP-066.
- **Ejecución:** trabajos 1352548..1352552, COMPLETED, 1 h 19 por fold (A100).
- **Resultados** (OOF): accuracy **0,832** [0,827; 0,838], folds 0,827–0,838 (sd 0,5 pp); mean recall 0,842; min recall 0,523 (Truck). Recall por clase: Truck 0,52, Bus 0,71, Dump truck 0,73, Shipping container 0,79, Helipad 0,84; el resto ≥ 0,80.
- **Lectura:**
  - **2,2 pp por debajo de DINOv3 (EXP-066)**, como se esperaba de un modelo 3,5 veces más pequeño. También queda ~0,9 pp por debajo de su run de EXP-060 (0,841, con otro protocolo: una semilla, 1 875 imágenes y la receta de Adam).
  - **Está infraajustado:** la mejor época es la 30 de 30 en 3 folds y train en la mejor época es 0,87. Con la regularización del paquete (MixUp/CutMix, label smoothing, drop path 0,2, EMA), 30 épocas no le bastan a DINOv2-B. No se corrige aquí: su papel es aportar diversidad en la fase 6, y cambiarle la receta sería otro experimento.



### EXP-071: Peso del ensemble DINOv3 + DINOv2-B sobre OOF (fase 6 del plan)
- **Fecha:** 2026-10-29 · **Etapa:** entrega 5 · **Base:** EXP-067 (el miembro fuerte) · **Estado:** ejecutado
- **Cambio:** p = w·p(EXP-067) + (1 − w)·p(EXP-070), con w ∈ {0; 0,1; …; 1} elegido por la accuracy OOF (desempate por mean recall). Sin reentrenar (`tools/cv_ensemble.py EXP-071`).
- **Hipótesis:** en EXP-063, DINOv3 web + DINOv2-B fue el mejor par (+0,6 pp) porque los dos backbones se equivocan en imágenes distintas (evidencia empírica de EXP-063, una semilla).
- **Resultados** (`experiments/cv/EXP-071_search.json`): la accuracy OOF sube con w de forma monótona hasta w = 0,9-1,0 (w 0,6: 0,8571; 0,8: 0,8575; 0,9 y 1,0: 0,8576). **Se elige w = 1,0, es decir, DINOv3 solo.** El min recall también es máximo con w = 1 (0,585 frente a 0,567 con w 0,6).
- **Conclusión:** **refuta la hipótesis.** Con 2,5 pp de diferencia entre los miembros (0,858 frente a 0,832) y DINOv2-B infraajustado, el modelo débil no aporta. La ganancia de EXP-063 venía de otro protocolo (una semilla, 1 875 imágenes de validación) y era de un tamaño parecido al ruido de aquella validación. El peso se elige y se mide en las mismas predicciones OOF, así que, si acaso, este resultado es optimista a favor del ensemble, y aun así no gana.

### EXP-072: Ajuste de logits por el prior de clases (fase 6 del plan)
- **Fecha:** 2026-10-29 · **Etapa:** entrega 5 · **Base:** EXP-071 (w = 1, es decir, EXP-067) · **Estado:** ejecutado
- **Cambio:** predicción argmax(log p − τ·log π), con π la frecuencia de clases de train y τ ∈ {0; 0,05; …; 1} [R51]. Con la métrica principal `acc`, solo se acepta un τ que no baje la accuracy OOF.
- **Resultados** (`experiments/cv/EXP-072_search.json`):

  | τ | 0 | 0,1 | 0,2 | 0,55 | 1,0 |
  |---|---|---|---|---|---|
  | Accuracy | **0,8576** | 0,8564 | 0,8557 | 0,8550 | 0,8483 |
  | Mean recall | 0,8754 | 0,8756 | 0,8770 | **0,8799** | 0,8792 |
  | Min recall | 0,5846 | 0,5769 | 0,5733 | 0,5534 | 0,5294 |

- **Conclusión:**
  - **Todo τ > 0 baja la accuracy, así que no se aplica (τ = 0).** Es lo esperado según [R51]: el ajuste de logits optimiza el error balanceado, no la accuracy, cuando el test tiene la misma distribución de clases que train.
  - La ganancia máxima de mean recall es de +0,45 pp (τ 0,55), a cambio de −0,26 pp de accuracy. Incluso así, el min recall baja: Truck pierde predicciones en favor de clases más raras (Bus, Dump truck). El ajuste no resuelve el error dominante.
  - **Sesgo:** τ se elige y se mide sobre las mismas predicciones OOF (un parámetro, 18 746 imágenes): la ganancia de mean recall es ligeramente optimista.

### EXP-078: Qué son los errores seguros de los vehículos (IDEA-035)
- **Fecha:** 2026-10-30 · **Etapa:** entrega 5 (diagnóstico) · **Base:** ninguna (análisis de las probabilidades OOF de EXP-067) · **Estado:** ejecutado
- **Hipótesis:** los errores de Truck, Small car, Bus y Dump truck son seguros (p media 0,66 de la clase elegida). Si en su mayoría son imágenes que no permiten decidir la clase, el techo del dataset está cerca y entrenar más no compensa.
- **Cambio:** solo medida, sin GPU (`tools/error_analysis.py`, nodo de acceso, ~3 min). Se toman los 99 errores OOF con mayor p(pred), con una cuota fija por par de confusión: 15 de cada uno de Truck → Small car, Truck → Dump truck, Truck → Bus, Dump truck → Truck y Bus → Truck; 10 de Small car → Truck; 5 de Bus → Small car; 4-5 de Dump truck → Bus y Bus → Dump truck. Hojas `errors_01..05.png`, más `reference.png`, con los 5 aciertos más seguros y los 5 menos seguros de cada vehículo.
- **Criterio de la revisión** (un solo revisor, Claude, sobre los recortes de 224 px; `verdicts.csv`):
  - *ilegible*: mancha oscura o borrosa sin forma reconocible;
  - *ambiguo*: se ve un vehículo, pero desde arriba podría ser de las dos clases;
  - *parece_pred*: se parece más a la clase predicha que a la etiqueta, y podría ser un error de etiqueta;
  - *error_modelo*: se ve claramente la clase de la etiqueta.
- **Resultados:**

  | Veredicto | n | % |
  |---|---|---|
  | Ilegible | 41 | 41 % |
  | Ambiguo | 47 | 47 % |
  | Parece la clase predicha | 10 | 10 % |
  | Error claro del modelo | 1 | 1 % |

  - **Truck → Small car** (15): 9 ilegibles y 6 ambiguos (vehículos compactos, probablemente pickups o furgonetas).
  - **Truck → Bus** (15): 5 parecen autobuses (rectángulos blancos largos con unidades en el techo), 5 ambiguos (un camión de caja blanca y un autobús desde arriba son casi iguales), 4 ilegibles y el único error claro (#43, se ve la cabina).
  - **Dump truck → Truck** (15): 8 ilegibles, 7 ambiguos.
  - **Bus → Dump truck** (5): 4 ilegibles.
  - **Hallazgo lateral** en `reference.png`: los Small car acertados con más seguridad (p 0,97) también son manchas oscuras sin forma. El modelo ha aprendido que «muy borroso/oscuro» significa Small car: la borrosidad delata cuánto se amplió el recorte, es decir, que el objeto era pequeño (la huella del reescalado de EXP-053). Los Truck que acaban en Small car son sobre todo de ese tipo. Algunos recortes tienen bandas negras de relleno (objetos en el borde de la escena).
- **Conclusión:**
  - **Casi 9 de cada 10 de los errores más seguros (88 %) no se pueden resolver con la imagen**, ni siquiera mirándolos: o no hay forma reconocible, o las dos clases son indistinguibles desde arriba. Un 10 % podría ser ruido de etiqueta. Solo 1 de 99 es un error claro del modelo.
  - **Confirma que el modelo está cerca del techo de estos recortes.** Más capacidad, más épocas o más resolución no arreglan estos casos, porque falta información: el tamaño real y la escena alrededor del objeto. Es coherente con que EXP-068 (448 px) y EXP-072 (τ) no ayudaran.
  - **Duplicados** (dHash de 64 bits en las 8 vistas D4, distancia de Hamming ≤ 4, solo entre las 8 538 imágenes de vehículos; `duplicates.json`, `duplicates_different_label.png`): 1 151 pares entre solo 412 imágenes, 592 de ellos con etiquetas distintas. Al revisarlos, **no son duplicados**: son recortes casi enteros de relleno negro (objetos en el borde de la escena), que el hash empareja porque los dos son negros. Con 64 bits de gradiente, una imagen casi plana da un hash degenerado; es una limitación conocida del método, no un hallazgo. No se buscan más duplicados.
- **Recortes con relleno negro** (fracción de píxeles exactamente 0; `black_fraction.npy`): 830 imágenes (4,4 %) tienen más de la mitad en negro, 594 de ellas Building. **No son un problema:** su accuracy OOF es 0,920 (resto: 0,855) y suman solo el 2,5 % de los errores. Con más del 75 % en negro: 330 imágenes, accuracy 0,885.
- **Límites:** un único revisor no experto en imágenes aéreas; la muestra son los errores *más seguros*, no una muestra aleatoria de los 918 errores de Truck (los menos seguros podrían ser más resolubles); sin acceso a las etiquetas originales de xView. Para el informe conviene que el usuario revise al menos una hoja.

### EXP-073: Envío de la entrega 5 con los 5 modelos de los folds de EXP-067 (fase 7 del plan)
- **Fecha:** 2026-10-29 · **Etapa:** entrega 5 · **Base:** EXP-067 (w = 1 por EXP-071, τ = 0 por EXP-072, 224 px por EXP-068) · **Estado:** ejecutado (zip verificado)
- **Cambio:** sin reentrenar. Media de las probabilidades de test de los 5 modelos de los folds (cada uno entrenado con el 80 % de las imágenes etiquetadas), argmax, `submissions/EXP-073/prediction.zip` en el formato de EXP-065 (`sweep.py sub73`, `submit_cv` de CHG-047). Es el primer uso del test en la entrega 5, y solo para generar el zip (DEC-020).
- **Comprobaciones previstas:** 2 365 predicciones, solo las 13 clases, concordancia con EXP-065 (entrega 4) y EXP-051 (entrega 3).
- **Ejecución:** trabajo 1353662 (L40S, commit `915e41d`), COMPLETED en 2 min 58 s; predijo los 5 folds sin errores.
- **Resultados (verificación del zip, no del modelo):**
  - `submissions/EXP-073/prediction.zip` contiene solo `prediction.json`, con 2 365 anotaciones de 2 365 imágenes distintas. Las etiquetas pertenecen a las 13 clases y aparecen todas.
  - Probabilidades (`experiments/ensembles/EXP-073_test_probs.npz`): sin NaN y suman 1.
  - **Concordancia: 93,7 % con EXP-065 (entrega 4) y 87,5 % con EXP-051 (entrega 3).** Es coherente con lo esperado: el modelo es de la misma familia que el de la entrega 4 y la diferencia en OOF es pequeña.
  - Según DEC-020, la distribución de clases predichas en test no se analiza.
- **Pendiente:** la nota del challenge (el usuario revisa el zip y decide si lo envía).

### EXP-068: Entrada a 448 px (fase 3 del plan)
- **Fecha:** 2026-10-29 · **Etapa:** entrega 5 · **Base:** EXP-067 (aceptado frente a EXP-066, así que el fold 1, lanzado con su receta, es válido) · **Estado:** fold 1 ejecutado; folds 2-5 no se lanzan
- **Hipótesis:** el preentreno de DINOv3 es a resoluciones altas [R75]. A 224 px, un vehículo pequeño ocupa unos pocos parches de 16 px, y a 448 cada objeto tiene 4 veces más tokens (789 = 1 + 4 + 28², frente a 201). Más detalle por objeto debería ayudar a separar Small car, Truck, Bus y Dump truck, el error dominante. **En contra:** los recortes originales son de 224 px, así que el reescalado bicúbico no añade información, solo tokens. Si gana, será porque el modelo aprovecha mejor la escala del preentreno, no por más detalle.
- **Cambio:** un solo factor, la resolución de entrada a la red (`input_res=448`, reescalado bicúbico dentro del modelo; CHG-047). Para que quepa en la GPU, batch 4 × acumulación de gradientes 8 = el mismo batch efectivo de 32. Es una consecuencia técnica, no un factor elegido, pero tiene dos efectos secundarios que se anotan: MixUp/CutMix mezclan dentro de micro-batches de 4, y la corrección de sesgo de Adam de Keras cuenta micro-pasos. La EMA se corrige por micro-paso.
- **Coste medido** (`tools/probe_448.py`, trabajos 1351939 y 1351945, A100 40 GB, float32): batch 32, 16 y 8 se quedan sin memoria; con batch 4, el pico es de 27,3 GiB y el entrenamiento cuesta 1 284 s por época (224 px: 295 s), unos **12,5 h por fold** con la validación y **~62 h de GPU los 5 folds**. Primero el fold 1 (límite de 14 h); con su tiempo real se decide si se lanzan los 4 restantes.
- **Resultados del fold 1** (trabajo 1351949, A100, COMPLETED en 12 h 32; `experiments/oof/EXP-068_dinov3_448_f1_*`), pareado con el fold 1 de EXP-067 (mismas 3 749 imágenes y semilla):

  | Fold 1 | EXP-067 (224 px) | EXP-068 (448 px) | Δ | IC 95 % de Δ (bootstrap pareado) |
  |---|---|---|---|---|
  | Accuracy | 0,8557 | 0,8571 | +0,13 pp | [−0,45; +0,77] |
  | Mean recall | 0,8698 | 0,8707 | +0,09 pp | — |
  | Min recall | 0,5928 | 0,5860 | −0,7 pp | — |

  - Mejor época 19 de 30; train 0,91. Sin NaN ni anomalías. Las predicciones coinciden en el 95,5 % de las imágenes.
  - Media de las dos resoluciones en este fold: 0,8589 (+0,32 pp sobre 224 px). Se anota pero no se usa: exigiría los 5 folds a 448.
- **Decisión: no se lanzan los folds 2-5.** La diferencia del fold 1 (+0,13 pp) está muy por debajo de la sd entre folds (~0,35 pp) y su IC es 5 veces más ancho que ella. Con la misma diferencia en los 5 folds, la regla de DEC-023 la daría como no concluyente o aceptada por muy poco, y costaría ~50 h de GPU más (4,2 veces el coste por fold de 224 px). El argumento en contra que se anotó en la hipótesis se cumple: reescalar recortes de 224 px no añade información. **No concluyente con un fold; se descarta por coste/beneficio, no porque esté refutado.**


### EXP-079: Media de los 8 modelos ya entrenados: entrega 4 + folds de EXP-067 (IDEA-037)
- **Fecha:** 2026-11-06 · **Etapa:** entrega 5 (paso 1 de 3: promedio → ablación de CutMix → reentreno con el 100 %) · **Base:** EXP-073 · **Estado:** ejecutado (zip verificado; nota pendiente)
- **Hipótesis:** las dos recetas de DINOv3-L (la de la entrega 4, Adam + stochastic depth, y la de EXP-067) se equivocan en imágenes en parte distintas: en OOF, EXP-066 acierta el 20,4 % de los 2 670 errores de EXP-067. Promediar modelos con errores poco correlacionados reduce la varianza [R55, R54].
- **Cambio:** sin reentrenar y sin GPU. p = 3/8·p(EXP-065) + 5/8·p(EXP-073), es decir, la media simple de los 8 modelos (3 de la entrega 4, entrenados con el 100 % de los datos; 5 de fold de EXP-067, con el 80 %). **El peso se fija por el número de modelos antes de mirar el test** (DEC-020), no se busca. `tools/combine_submissions.py EXP-079 EXP-065:test_tta:3 EXP-073:test:5` (CHG-050), en el nodo de acceso (1 s de CPU).
- **Evidencia previa (sustituto en OOF, porque EXP-065 no tiene validación):** misma mezcla con EXP-066 en lugar de EXP-065 (la misma receta, en los 5 folds), w = 3/8, frente a EXP-067:

  | | EXP-067 | EXP-066·3/8 + EXP-067·5/8 | Δ | IC 95 % (bootstrap pareado) |
  |---|---|---|---|---|
  | Accuracy | 0,8576 | **0,8602** | **+0,27 pp** | [+0,03; +0,53] |
  | Mean recall | 0,8754 | 0,8781 | +0,27 pp | — |
  | Min recall (Truck) | 0,5846 | 0,5932 | +0,9 pp | — |

  - Por fold: +0,21 · +0,32 · +0,51 · +0,29 · +0,00 pp (4 mejoran, 1 empata).
  - Antes, en exploración, se miraron w 0,3 / 0,5 / 0,7 (0,8598 / 0,8593 / 0,8557). El 3/8 no se eligió entre ellos: es el número de modelos. Aun así, el sustituto es optimista en lo que tenga de selección y no es idéntico al envío: los modelos de EXP-065 vieron el 100 % de los datos, los de EXP-066 el 80 %.
- **Resultados (verificación del zip, no del modelo):** `submissions/EXP-079/prediction.zip` con solo `prediction.json`, 2 365 anotaciones, las 13 clases presentes. Concordancia: 96,2 % con EXP-065, 97,4 % con EXP-073, 87,5 % con EXP-051. Probabilidades en `experiments/ensembles/EXP-079_test_probs.npz`. Según DEC-020, no se analiza la distribución de clases predicha.
- **Conclusión:** pasa la regla de DEC-023 en el sustituto (IC que excluye el 0), con una ganancia pequeña (~0,3 pp). Es el candidato de envío hasta que lo sustituyan los pasos 2 y 3. **Pendiente:** la nota del challenge (el usuario decide si lo envía).

### EXP-080: La receta de EXP-067 con MixUp en lugar de CutMix (IDEA-038)
- **Fecha:** 2026-11-06 · **Etapa:** entrega 5 (paso 2 de 3) · **Base:** EXP-067 (mismos 5 folds y semillas: comparación pareada) · **Estado:** enviado (`sweep.py cv80_f1..f5`; trabajos 1369197..1369201, L40S, 8 CPU, 16 GB, 3 h 30, commit `26d186a`)
- **Hipótesis:** CutMix pega una caja de otra imagen y reparte la etiqueta según el área [R50]. Los recortes de xView están centrados en el objeto, y un vehículo pequeño ocupa unos pocos píxeles del centro: si la caja lo cubre, la etiqueta conserva su parte de «Truck» sin que el Truck se vea. Es ruido de etiqueta en las clases del error dominante. MixUp funde las dos imágenes enteras y el objeto sigue visible [R49]. Indicio, no prueba: el paquete de EXP-067 subió la accuracy (+0,37 pp) pero bajó el recall de Truck en los 5 folds (−1,0 pp, no significativo), y cambiaba 7 factores a la vez. Que CutMix asuma que la etiqueta es proporcional al área es una limitación discutida en trabajos posteriores (p. ej. SaliencyMix, Uddin et al. 2021; cita sin verificar, no se usa como fundamento); el razonamiento sobre los recortes centrados es propio.
- **Cambio (un factor):** el tipo de mezcla. `cutmix_share` 0 (CHG-050): los batches que en EXP-067 usaban CutMix usan MixUp (α 0,8). Se mantienen la fracción de batches mezclados (`mix_prob` 0,5) y todo lo demás de EXP-067. Efecto secundario inevitable: la secuencia aleatoria de los batches diverge tras el primer batch que habría sido CutMix (CutMix consume más números aleatorios), como cualquier cambio de augmentation.
- **Configuración:** `experiments/configs/EXP-080_dinov3_nocutmix.json` (se escribe al lanzar).
- **Coste:** 5 trabajos de ~3 h (EXP-067: 2 h 47 – 3 h 06 por fold), en paralelo.
- **Éxito (DEC-023):** IC 95 % pareado de la accuracy OOF frente a EXP-067 que excluya el 0. Se mira también el recall de Truck, que motiva la hipótesis. Si empata, la receta ganadora sigue siendo EXP-067, y el modelo puede servir como miembro de ensemble (como EXP-079).
- **Ejecución:** trabajos 1369197..1369201 (L40S), todos COMPLETED con exit 0, 3 h 05 cada uno; empezaron en cuanto se enviaron. Sin NaN ni errores en los logs (solo los avisos de oneDNN y `cuStreamGetGreenCtx`, también presentes en EXP-067).
- **Resultados** (`tools/cv_eval.py summary` y `compare EXP-067_dinov3_recipe EXP-080_dinov3_nocutmix`; `experiments/cv/EXP-080_dinov3_nocutmix*.json`):

  | | OOF EXP-080 | IC 95 % | por fold (1 → 5) | Δ frente a EXP-067 | IC 95 % pareado de Δ | folds que mejoran |
  |---|---|---|---|---|---|---|
  | Accuracy | 0,8568 | [0,8515; 0,8617] | 0,858 · 0,853 · 0,856 · 0,860 · 0,858 | −0,08 pp | [−0,32; +0,17] | 3/5 (+0,2 · −0,6 · +0,2 · −0,3 · +0,1) |
  | Mean recall | 0,8723 | [0,8663; 0,8782] | 0,871 · 0,871 · 0,875 · 0,869 · 0,875 | **−0,31 pp** | [−0,61; −0,04] | 2/5 |
  | Min recall (Truck) | 0,5801 | [0,559; 0,602] | 0,570 · 0,577 · 0,572 · 0,618 · 0,563 | −0,45 pp | [−1,6; +0,7] | 2/5 |

  - **Recall por clase:** Cargo plane 0,99 · Small car 0,93 · Bus 0,73 · **Truck 0,58** · Motorboat 0,92 · Fishing vessel 0,85 · Dump truck 0,75 · Excavator 0,97 · Building 0,95 · Helipad 0,94 · Storage tank 0,96 · Shipping container 0,85 · Pylon 0,93. Predicciones iguales a las de EXP-067 en el 96,2 % de las imágenes.
  - **Épocas:** mejor época 22, 22, 22, 29 y 23 de 30 (EXP-067: 23-30); train 0,92 en la mejor época, como EXP-067.
  - **Como miembro de ensemble** (comprobación añadida, peso fijo 1/2 por número de modelos): EXP-067 + EXP-080 da 0,8570, −0,05 pp [−0,22; +0,12] frente a EXP-067. Con un 96 % de predicciones iguales, no aporta diversidad.
- **Conclusión:**
  - **La hipótesis queda refutada:** el recall de Truck no sube (0,58 en los dos) y la accuracy empata. El mean recall baja un poco, con un IC que excluye el 0. CutMix no es lo que frena a los vehículos; es coherente con EXP-078 (los errores seguros son sobre todo recortes ilegibles o ambiguos).
  - **La receta de EXP-067 sigue siendo la ganadora**, y es la que se usa en el paso 3 (EXP-081). EXP-080 tampoco entra en el envío.
  - Sus 5 pesos (~6 GB cada uno, 30 GB) se borraron el 2026-11-07 con la aprobación del usuario (como CHG-048). Las predicciones OOF, los historiales y la configuración se conservan.

### EXP-081: La receta de EXP-067 con todas las imágenes etiquetadas (IDEA-036)
- **Fecha:** 2026-11-07 · **Etapa:** entrega 5 (paso 3 de 3) · **Base:** EXP-067 (ganó a EXP-080) · **Estado:** ejecutado (zips verificados; nota pendiente). Enviado (`sweep.py full81_s1..s3`: trabajos 1369943..1369945, L40S, 8 CPU, 16 GB, 4 h 15; `sub81`: trabajo 1369946 con `afterok`; commit `2d8c743`)
- **Hipótesis:** cada modelo de fold de EXP-067 vio el 80 % de las imágenes (14 997). Con las 18 746 (+25 %) cada modelo debería mejorar: EXP-066, con un 11 % menos de datos que EXP-062, bajó 0,3 pp. Estimación por la curva de aprendizaje, no medida: +0,3-0,5 pp por modelo.
- **Cambio:** solo los datos de entrenamiento (`train_on_all`: las 18 746 imágenes). 3 semillas (1, 2, 3), cada una un modelo completo: deep ensemble [R55], no bagging (EXP-047: el bagging restaba frente a un ensemble de semillas). Receta de EXP-067 sin tocar; como no tiene early stopping, son las mismas 30 épocas con warmup + coseno hasta 0, y se guarda la última (pesos EMA). En EXP-067 la mejor época fue la 23-30 y la val acc de las 6 últimas variaba menos de 0,2 pp, así que tomar la última no pierde nada apreciable.
- **Aviso:** no queda validación (las métricas `val` de `experiments.csv` son sobre imágenes vistas). Solo se puede verificar el zip; la nota del test es la única medida, un solo envío (DEC-020).
- **Envío previsto, fijado antes de ver el test:** `sub81` guarda las probabilidades de test de los 3 modelos y el zip se construye con `tools/combine_submissions.py` como EXP-079, con los 3 de EXP-081 + los 3 de EXP-065 (peso por número de modelos: 1/2 y 1/2). Justificación: EXP-079 mostró en OOF que combinar las dos recetas suma +0,27 pp [+0,03; +0,53]. También se guarda el zip de EXP-081 solo, por si el usuario prefiere un modelo de una sola receta.
- **Coste:** 3 trabajos de ~3 h 45 (EXP-080 tardó 3 h 05 con 14 997 imágenes de train + 3 749 de validación; aquí 18 746 + 1 875) + la predicción (~5 min).
- **Ejecución:** trabajos 1369943..1369945 (L40S), COMPLETED con exit 0, 3 h 40 – 3 h 42 cada uno, 30 épocas completas; predicción 1369946, COMPLETED en 2 min, con los 3 modelos.
- **Comprobaciones del entrenamiento (no hay validación):** lr final ~5e-13 (el coseno llegó a 0); accuracy de entrenamiento en limpio con la última época 0,925 · 0,924 · 0,926, la misma que los modelos de fold de EXP-067 en su mejor época (0,92): sin memorización anómala ni divergencia. La accuracy de entrenamiento con mezcla y label smoothing es 0,81-0,83, como se espera.
- **Resultados (verificación de los zips, no del modelo):**

  | Zip | Modelos | Concordancia con EXP-065 (entrega 4) | con EXP-079 | con EXP-073 |
  |---|---|---|---|---|
  | `submissions/EXP-081_mix/` (**envío previsto**) | 3 de EXP-081 + 3 de EXP-065, 1/2 y 1/2 | 96,9 % | 98,3 % | 96,3 % |
  | `submissions/EXP-081_solo/` | 3 de EXP-081 | 93,3 % | 96,6 % | 98,1 % |

  Los dos: 2 365 anotaciones, las 13 clases presentes. Hechos con `tools/combine_submissions.py` (ids `EXP-081_mix` / `EXP-081_solo`, para no pisar `EXP-081_test_probs.npz`). Según DEC-020, no se analiza la distribución predicha.
- **Cambio frente a la entrega 4** (contado a petición del usuario el 2026-11-08, después de fijar el envío; descriptivo, no decide nada, DEC-020): `EXP-081_mix` cambia la clase de 73 de las 2 365 imágenes del test (3,1 %), el 70 % de ellas dentro de los vehículos (44: Truck, Small car, Bus, Dump truck) o dentro de los barcos (7). `EXP-081_solo` cambia 158 (6,7 %) y EXP-079, 91 (3,8 %).
- **Nota del challenge (dada por el usuario, 2026-11-08; el usuario envió los dos zips):**

  | Zip | Accuracy | Precision | Recall | Δ accuracy frente a la entrega 4 (85,20 %) |
  |---|---|---|---|---|
  | `EXP-081_mix` (**envío fijado de antemano**) | **86,64 %** | 87,40 % | 86,23 % | **+1,44 pp** (≈ +34 imágenes netas de las 73 que cambian) |
  | `EXP-081_solo` | 86,89 % | 87,56 % | 86,34 % | +1,69 pp (≈ +40 netas de 158) |

- **Lectura:**
  - **La mejora sobre la entrega 4 es clara:** +1,4-1,7 pp, unas 34-40 imágenes netas. Es mayor que lo estimado en la validación cruzada (+0,3-0,5 pp por la receta y +0,3 pp por los datos). Una explicación posible, sin probar: el test tiene otra distribución de clases (DEC-020) y la receta de EXP-067 (más regularizada, train 0,92 frente a 0,95-0,99) generaliza mejor a ese cambio. La nota ya no queda por debajo de la validación como en la entrega 4 (85,20 frente a 0,857).
  - **Mix frente a solo: 0,25 pp, unas 6 imágenes.** No es una diferencia fiable: el error estándar de una accuracy sobre 2 365 imágenes es de ~0,7 pp, y la comparación pareada solo se juega en las ~90 imágenes en que difieren los dos zips. Tampoco se puede usar para decidir (DEC-020): elegir el mejor de dos envíos es ajustarse al test.
  - **Resultado que se reporta: `EXP-081_mix`, 86,64 %**, el envío fijado antes de ver el test. El 86,89 % de `solo` se menciona como segundo envío, aclarando que se vio después.

### EXP-082: Top-2 de la receta de la entrega 4 y cómo falla el modelo (para el informe de las entregas 3 y 4)
- **Fecha:** 2026-11-07 · **Etapa:** entrega 4 (informe; diagnóstico) · **Base:** EXP-066 (la receta de EXP-062, la de la entrega 4, en 5 folds) · **Estado:** ejecutado
- **Por qué EXP-066 y no EXP-064:** el ensemble enviado (EXP-064/065) no guardó probabilidades de validación, y sus pesos de validación se borraron (CHG-048). EXP-066 es la misma receta (DINOv3-L, stochastic depth 0,2) y da probabilidades fuera de fold para las 18 746 imágenes, con un IC 4 veces más estrecho que las 1 875 de validación. Así lo dice el informe.
- **Cambio:** solo medida (`tools/topk_analysis.py EXP-066_dinov3_dp`, CHG-052; nodo de acceso, segundos de CPU). La top-k accuracy es la métrica estándar de ImageNet [R-pendiente: Russakovsky et al. 2015, verificar antes de citar]; aquí se usa como diagnóstico, no para decidir.
- **Resultados** (`experiments/analysis/EXP-082/topk_EXP-066_dinov3_dp.json`; IC 95 % por bootstrap, 1 000 remuestreos):

  | | Top-1 | Top-2 | Top-3 |
  |---|---|---|---|
  | Accuracy OOF | 0,854 [0,849; 0,859] | **0,949** [0,946; 0,952] | 0,982 |

  - Top-2 por fold: 0,946–0,952.
  - **De los 2 739 errores, 1 788 (65 %) tienen la clase correcta en segundo lugar** (+9,5 pp si contara la 2.ª opción).
  - **Por clase (top-1 → top-2):** Truck 0,59 → 0,89 (el 74 % de sus errores tiene la correcta 2.ª), Bus 0,72 → 0,90, Dump truck 0,74 → 0,91, Fishing vessel 0,84 → 0,98, Shipping container 0,86 → 0,94; el resto ≥ 0,91 → ≥ 0,955.
  - **Pares más frecuentes** entre esos errores: Truck → Dump truck 226, Dump truck → Truck 201, Truck → Bus 195, Truck → Small car 175, Bus → Truck 148, Bus → Small car 109.
  - **Falla con seguridad:** en los errores, la mediana de p(clase elegida) es 0,80 (aciertos: 0,998) y la diferencia mediana con la 2.ª opción en los errores con la correcta 2.ª es 0,65.
  - Con la receta de la entrega 5 (EXP-067, medido en esta sesión sin guardar): top-2 0,950, 65 % de los errores con la correcta 2.ª, margen mediano 0,42 (más bajo por el label smoothing).
- **Conclusión:** el modelo no está perdido: casi siempre duda entre dos vehículos concretos. Pero se equivoca con probabilidades altas, así que reajustar umbrales no recupera esos puntos (coherente con EXP-041 y EXP-072: el ajuste de logits baja la accuracy). Falta información que separe cada par (el tamaño real se pierde al reescalar a 224 px, EXP-053). Va al informe y a las slides de las entregas 3 y 4 como figura `topk_recall` (CHG-052).

### EXP-083: La receta de EXP-067 con volteos: el grupo D4 completo (IDEA-039)
- **Fecha:** 2026-11-08 · **Etapa:** entrega 5 (mejora de la receta) · **Base:** EXP-067 (mismos 5 folds y semillas: comparación pareada) · **Estado:** enviado (`sweep.py cv83_f1..f5`; trabajos 1370588..1370592, L40S, 8 CPU, 16 GB, 3 h 30; commit `124e368`) **2026-11-09, con la aprobación del usuario:** los trabajos aún en cola pasan de pedir una L40S a pedir cualquier GPU (`scontrol update Gres=gpu:1`), excluyendo los nodos V100 r2n[5-6] (menos memoria y más lentas: riesgo de quedarse sin memoria o de superar las 3 h 30). EXP-067 ya mezcló L40S y A100, así que el tipo de GPU no es un factor del experimento.
- **Hipótesis:** una foto aérea no tiene «arriba» ni lateralidad, así que las 8 transformaciones del grupo diedro D4 (4 rotaciones × espejo) conservan la etiqueta. EXP-067 solo usa las 4 rotaciones: la mitad de las vistas válidas. Añadir los volteos duplica las vistas distintas de cada imagen y debería reducir algo más la memorización [R8, §7.4]. En la ffNN (EXP-015), D4 y las rotaciones solas dieron casi lo mismo (0,656 frente a 0,654 de mean recall), así que se espera una ganancia pequeña; con el ViT nunca se probó.
- **Cambio (un factor):** `augment` = rotaciones de 90° + volteos horizontal y vertical aleatorios + desplazamientos de 7 px (antes, sin volteos). El resto, receta de EXP-067.
- **Coste:** 5 trabajos de ~3 h (L40S).
- **Éxito (DEC-023):** accuracy OOF que mejora con IC pareado que excluye el 0 o ≥ 4/5 folds que mejoran.
- **Ejecución:** trabajos 1370588..1370592, COMPLETED con exit 0, 2 h 48 – 2 h 50 (A100, r2n3 y r2n4), sin errores en los logs.
- **Resultados** (`tools/cv_eval.py summary` y `compare EXP-067_dinov3_recipe EXP-083_dinov3_d4`):

  | | OOF EXP-083 | IC 95 % | por fold (1 → 5) | Δ frente a EXP-067 | IC 95 % pareado | folds que mejoran |
  |---|---|---|---|---|---|---|
  | Accuracy | 0,8575 | [0,8523; 0,8623] | 0,855 · 0,857 · 0,853 · 0,861 · 0,862 | −0,01 pp | [−0,25; +0,23] | 1/5 |
  | Mean recall | 0,8757 | [0,8702; 0,8811] | | +0,03 pp | [−0,23; +0,29] | 1/5 |
  | Min recall (Truck) | 0,5774 | [0,556; 0,600] | | −0,72 pp | [−1,90; +0,46] | 1/5 |

  Recall por clase igual que EXP-067 (Truck 0,58); predicciones iguales en el 96,4 % de las imágenes.
- **Conclusión:** **no concluyente: se mantiene EXP-067.** Los volteos no añaden nada a las rotaciones, como en la ffNN (EXP-015). La razón más probable: con rotaciones de 90° y desplazamientos, el modelo ya es casi invariante a la orientación, y la lateralidad (espejo) de un vehículo visto desde arriba apenas aporta información.

### EXP-084: Cribado de 4 variantes de la receta de EXP-067 en 2 folds (IDEA-040)
- **Fecha:** 2026-11-08 · **Etapa:** entrega 5 (mejora de la receta) · **Base:** EXP-067, folds 1 y 2 (mismas imágenes y semillas) · **Estado:** ejecutado y validado (5 folds de `lr8e5` y `llrd09` analizados el 2026-12-29; resultados al final). Historial: enviado (`sweep.py scr84_<variante>_f1/f2`; trabajos 1370580-81 `ls0`, 1370582-83 `dp01`, 1370584-85 `lr8e5`, 1370586-87 `llrd09`, 1370889-90 `clsmean`, L40S, 8 CPU, 16 GB, 3 h 30; commit `124e368`) **2026-11-09, con la aprobación del usuario:** los trabajos aún en cola pasan de pedir una L40S a pedir cualquier GPU (`scontrol update Gres=gpu:1`), excluyendo los nodos V100 r2n[5-6] (menos memoria y más lentas: riesgo de quedarse sin memoria o de superar las 3 h 30). EXP-067 ya mezcló L40S y A100, así que el tipo de GPU no es un factor del experimento.
- **Motivación:** la receta de EXP-067 se copió de BEiT/MAE/DeiT [R80, R82] y nunca se ajustó a estos datos. Indicio de regularización excesiva: accuracy de entrenamiento 0,92 y mejor época casi siempre al final (23-30 de 30), en EXP-067 y en EXP-080. Probar cada variante en los 5 folds costaría ~15 h; un cribado en 2 folds (~6 h) descarta las que pierden claramente y reserva la confirmación para las prometedoras, la idea de las eliminatorias sucesivas de Hyperband [R83].
- **Variantes (cada una cambia un solo factor frente a EXP-067):**

  | Variante | Factor | EXP-067 | Variante | Por qué |
  |---|---|---|---|---|
  | `ls0` | label smoothing | 0,1 | 0 | menos regularización; además, el label smoothing comprime los logits [R39] |
  | `dp01` | stochastic depth | 0,2 | 0,1 | menos regularización [R76] |
  | `lr8e5` | lr pico | 5e-5 | 8e-5 | la lr suele ser el hiperparámetro más sensible del fine-tuning de ViT [R64] |
  | `llrd09` | LLRD por bloque | 0,85 | 0,9 | las capas bajas se mueven más (factor del bloque 0: 0,09 en vez de 0,024) |
  | `clsmean` (añadida el 2026-11-09, IDEA-041) | entrada de la cabeza | token CLS (1 024) | CLS concatenado con la media de los 196 tokens de parche, sin los 4 de registro (2 048) | es la entrada de la evaluación lineal de DINOv2/DINOv3 (Oquab et al. 2024; Siméoni et al. 2025 [R75]); MAE y BEiT hacen el fine-tuning con la media de los parches [R80]. La media resume todo el recorte; el CLS, lo más discriminativo. Con fine-tuning completo se espera poco (0 a +0,3 pp): los últimos bloques ya actúan como cabeza |

- **Regla de promoción (fijada antes de lanzar):**
  1. Se compara cada variante con EXP-067 en las imágenes de los folds 1 y 2 (`tools/cv_eval.py screen 1,2 …`).
  2. Pasan a los 5 folds (se lanzan sus folds 3-5) las variantes con Δ accuracy ≥ +0,2 pp, como mucho las 2 mejores; empates por mean recall. Si ninguna llega, ninguna pasa.
  3. La decisión final es la regla de DEC-023 sobre los 5 folds. Como los folds 1-2 sirvieron para elegir, se informa también de la diferencia en los folds 3-5 por separado, la única libre de ese sesgo de selección [R84].
  4. Si ganan dos variantes, combinarlas es otro experimento (no se supone que las ganancias se sumen).
- **Variante añadida después de lanzar las 4 primeras (2026-11-09, a petición del usuario):** `clsmean`. Entra con la misma regla de promoción, fijada antes de que haya ningún resultado del cribado. Comprobado al construir el modelo en CPU: con `vit_pool` 'cls' el modelo tiene 303 142 925 parámetros, igual que EXP-067; con 'cls_mean', 13 312 más (cabeza 2 048 × 13).
- **Límite del cribado:** en 2 folds (~7 500 imágenes) el IC pareado mide ±0,4-0,5 pp. Solo descarta lo que pierde claramente. Ejemplo de su ruido: EXP-067 frente a EXP-066 da −0,16 pp en los folds 1-2, pero +0,37 pp [+0,01; +0,71] en los 5.
- **Coste:** 8 trabajos de ~3 h (4 variantes × 2 folds) + los folds 3-5 de las promovidas (~9 h cada una).
- **Resultados del cribado** (`tools/cv_eval.py screen 1,2 EXP-067_dinov3_recipe …`, `experiments/cv/screen_EXP-067_dinov3_recipe_folds12.json`; base EXP-067 en los folds 1-2: 0,8572, 7 499 imágenes). Todos los trabajos COMPLETED con exit 0, sin errores en los logs; los de después del 2026-11-09 corrieron sobre todo en A100 (2 h 48 – 3 h 07).

  | Variante | Accuracy folds 1-2 | Δ accuracy | IC 95 % pareado | por fold | Δ mean recall | Δ min recall | Mejor época / train | ¿Pasa? |
  |---|---|---|---|---|---|---|---|---|
  | `lr8e5` | 0,8606 | **+0,35 pp** | [−0,01; +0,69] | +0,32 · +0,37 | +0,38 pp | +1,0 pp | 28 y 21 / 0,95 y 0,94 | **sí** |
  | `llrd09` | 0,8592 | **+0,20 pp** (+0,2000: 15 imágenes netas) | [−0,13; +0,57] | +0,24 · +0,16 | +0,19 pp | −1,1 pp | 15 y 23 / 0,91 y 0,93 | **sí** (justo en el umbral) |
  | `clsmean` | 0,8578 | +0,07 pp | [−0,21; +0,36] | −0,03 · +0,16 | +0,24 pp | 0 | 26 y 25 / 0,92 | no |
  | `dp01` | 0,8577 | +0,05 pp | [−0,35; +0,48] | +0,13 · −0,03 | +0,10 pp | +0,6 pp | 24 y 17 / 0,97 y 0,95 | no |
  | `ls0` | 0,8558 | −0,13 pp | [−0,41; +0,15] | −0,08 · −0,19 | −0,19 pp | 0 | 21 y 19 / 0,92 | no |

  (EXP-083, volteos, en los mismos folds 1-2: −0,12 pp; su evaluación es con los 5 folds, arriba.)
- **Lectura:**
  - **Pasan `lr8e5` y `llrd09`**, las dos variantes que dan más movimiento a la red (lr pico más alta; capas bajas menos frenadas). Las dos mejoran en ambos folds. `llrd09` pasa exactamente en el umbral de +0,2 pp.
  - `dp01` sube la accuracy de entrenamiento (0,95-0,97 frente a 0,92) sin mejorar la validación: menos regularización no ayuda por sí sola. `ls0` no cambia la de entrenamiento. La regularización excesiva no era el problema; lo que parece limitar es cuánto se mueve el backbone.
  - `clsmean` empata: con fine-tuning completo, la entrada de la cabeza no importa (lo esperado).
- **Siguiente paso (regla de promoción):** folds 3-5 de `lr8e5` y `llrd09` (6 trabajos, ~18 h de GPU), y la decisión con la regla de DEC-023 sobre los 5 folds, informando aparte de los folds 3-5.
- **Folds 3-5 enviados (2026-11-10, autorizado por el usuario):** `lr8e5` trabajos 1372481..1372483, `llrd09` 1372484..1372486; cualquier GPU sin V100 (`--gres=gpu:1 --exclude=r2n[5-6]`), 8 CPU, 16 GB, 3 h 30.
- **Resultados en 5 folds (analizados el 2026-12-29; los 6 trabajos COMPLETED el 2026-11-10).** Fuentes: `tools/cv_eval.py summary/compare/screen`; `experiments/cv/EXP-084_{lr8e5,llrd09}.json`, `compare_EXP-084_*_vs_EXP-067_dinov3_recipe.json` y `screen_EXP-067_dinov3_recipe_folds345.json`. Base EXP-067: OOF 0,858.

  | Variante | Accuracy OOF | Δ accuracy (5 folds) | IC 95 % pareado | Folds que mejoran | Δ mean recall | Solo folds 3-5 (sin sesgo de selección) | Regla DEC-023 |
  |---|---|---|---|---|---|---|---|
  | `lr8e5` (lr pico 8e-5) | 0,8603 | **+0,27 pp** | [+0,05; +0,49] | 4/5 | +0,25 pp [0,00; +0,51] | +0,22 pp [−0,07; +0,53] | **aceptada** (el IC excluye el 0) |
  | `llrd09` (LLRD 0,9) | 0,8595 | +0,20 pp | [−0,03; +0,41] | 4/5 | +0,16 pp | +0,20 pp [−0,10; +0,48] | aceptada (4/5 folds), IC con el 0 |

- **Lectura:**
  - `lr8e5` mejora la receta con la regla de DEC-023. En los folds 3-5, los únicos libres del sesgo de selección del cribado, la diferencia apunta en la misma dirección y con un tamaño parecido, pero su IC incluye el 0.
  - El efecto es pequeño (+0,27 pp, unas 50 imágenes de 18 746) y Truck sigue siendo la clase peor (recall 0,59).
  - **Confirma el diagnóstico del cribado:** lo que limita la receta es cuánto se mueve el backbone, no un exceso de regularización.
- **Decisión (2026-12-29, entrega final del trabajo, DEC-014 de image-detection):** **no se reentrena el modelo final.** El modelo de la fase 5 sigue siendo EXP-081_mix (test 86,64 %).
  - Aplicar `lr8e5` exigiría repetir EXP-081 (3 semillas con el 100 % de los datos, unas 9-10 h de GPU) por una ganancia esperada de unos +0,3 pp.
  - Queda como trabajo futuro (IDEA-040 → probada), y lo mismo combinar `lr8e5` + `llrd09`, que sería otro experimento.

## Registro de cambios (CHG)

### CHG-001: Infraestructura de la bitácora (2026-10-02)
Creados `CLAUDE.md`, `LOGBOOK.md`, `references/`, `.gitignore`, `.gitattributes`, `tools/` (textconv para diffs de notebooks y `setup.sh`), `.githooks/pre-commit` y, en `.claude/`, los hooks de Claude Code y los skills `log-experiment` y `next-ideas`. Repositorio git inicializado en esta carpeta. Ver DEC-001 a DEC-003.

### CHG-002: Instrumentación de runs en el notebook (2026-10-02)
No cambia el modelo ni el entrenamiento: solo guarda evidencias de cada run.
- Nueva celda antes de los callbacks: `EXP_ID`, `run_id` y `run_dir`; guarda `model_summary.txt` y la configuración del optimizador.
- Callbacks: se añade `CSVLogger` → `history.csv` (loss/accuracy/lr de train y val por época).
- `draw_confusion_matrix(..., save_path=None)` guarda el PNG de la matriz de confusión.
- Nueva celda tras las métricas de validación: guarda `confusion_matrix.csv` y `config.json`, y añade una fila resumen a `experiments/runs.csv` (`val_accuracy`, `val_mean_recall`, `val_mean_precision`, `val_min_recall`, `train_accuracy` en la mejor época, etc.).
- Probado con un modelo diminuto y datos sintéticos. Ejecutar dos veces la celda de resumen duplica la fila: se toma `run_id` como clave.

### CHG-003: Entrenamiento en GPU con Keras 3 sobre PyTorch (2026-10-03)
No cambia el modelo ni el entrenamiento: misma API de Keras, otro motor de cálculo. Resuelve ISS-003; la elección está en DEC-004.
- **Entorno:** nuevo `.venv/` en la raíz del proyecto (Python 3.12, no versionado) con `torch 2.6.0+cu124`, `keras 3.13.0`, `numpy 2.5.3`, `rasterio 1.5.2`, `scikit-learn 1.9.1`, `matplotlib 3.11.2` e `ipykernel`. Registrado como kernel de Jupyter **"Python 3.12 (image_recognition, GPU)"**. El Python global no se toca.
- **Notebook:** la primera celda fija `os.environ['KERAS_BACKEND'] = 'torch'` antes de importar Keras e imprime el backend y la GPU. Los imports `tensorflow.keras.*` de las celdas del modelo, el optimizador y los callbacks pasan a `keras.*`.
- **`.gitignore`:** se añade `.venv/`.
- **Probado** (2026-10-03): `torch.cuda.is_available()` devuelve `True` y los pesos se crean en `cuda:0`. Se ejecutaron todas las celdas de código hasta el resumen del run con un 2 % de train, 2 épocas de 10 pasos y salidas en una carpeta temporal: `fit` con el generador, `ModelCheckpoint`, `ReduceLROnPlateau`, `CSVLogger`, `load_weights`, la matriz de confusión y la fila de `runs.csv` funcionan. No se escribió nada en `experiments/`.
- **Rendimiento medido** con el modelo de EXP-000 y batch 16 (1 600 imágenes de train al azar, con las imágenes ya en memoria): un paso de entrenamiento tarda **13,8 ms en GPU frente a 26,4 ms en CPU** (×1,9). Pero cargar las 16 imágenes de un batch con `load_geoimage` cuesta 63 ms con la caché de disco caliente y 232 ms en frío, así que la carga domina el tiempo por paso (ver ISS-005).
- **Revertido en parte por CHG-004:** la celda 1 vuelve a la original. Los imports `keras.*`, el `.venv` y el kernel registrado se mantienen.

### CHG-004: Se restaura la celda 1 original (2026-10-03)
A petición del usuario, la celda 1 vuelve a ser `import tensorflow as tf` / `print(tf.config.list_physical_devices('GPU'))`, y se borra su salida anterior. El resto de CHG-003 se mantiene: los imports `keras.*` de las celdas del modelo, el optimizador y los callbacks, el `.venv` y el kernel registrado.
- **Efecto:** sin `KERAS_BACKEND`, Keras 3 usa su backend por defecto, TensorFlow [R14]. Con el kernel global (TF 2.20) el notebook vuelve a entrenar en CPU. En TF 2.20, `keras.*` y `tensorflow.keras.*` son el mismo Keras 3.13, así que el modelo es el mismo. Con el kernel del `.venv` no funciona: allí no está instalado TensorFlow.
- **Contexto:** justo antes, el notebook con CHG-003 se había ejecutado con el kernel global en lugar del `.venv`. La celda 1 detectó la GPU, pero la celda del optimizador falló con `TypeError: len() of unsized object` en `keras/src/backend/torch/core.py`, porque el torch 2.3.1 global no puede usar su numpy 2.2.6 ("Failed to initialize NumPy: _ARRAY_API not found"). Con el kernel del `.venv` ese error no ocurre (prueba de CHG-003).

### CHG-005: Ejecutor de notebooks sin interfaz en `tools/` (2026-10-03)
`tools/run_notebook.py` es la versión generalizada del ejecutor temporal con el que se corrió EXP-000. No toca el notebook ni el modelo.
- Ejecuta las celdas en orden desde la carpeta del notebook, con el kernel del intérprete indicado en `--python` y un kernelspec desechable en un directorio temporal: no toca los kernels de Jupyter del usuario. Imprime un log por celda y guarda una copia de progreso tras cada una.
- Colapsa los redibujados `\r`/`\b` de la barra de progreso de Keras, que si no inflarían el notebook. Conserva el `kernelspec` original.
- Solo sobrescribe el notebook si no cambió durante la ejecución. Si falla una celda, el notebook queda intacto y las salidas parciales quedan en el temporal.
- Dependencias: `nbclient` y `nbformat`, instaladas en el `.venv` (añadidas a las instrucciones de `CLAUDE.md` para recrearlo). El Python global no se toca.
- **Probado** (2026-10-03) con notebooks pequeños y el kernel global: éxito con barra de progreso (queda "step 5/5", el kernel es el Python global y el directorio de trabajo es el del notebook), fallo en la 2.ª celda (notebook intacto, exit 1) y notebook modificado durante la ejecución (no se sobrescribe). En Windows fija `WindowsSelectorEventLoopPolicy`, porque `zmq` no funciona con el event loop Proactor.

### CHG-006: El proyecto pasa a WSL2 con TensorFlow y GPU (2026-10-03)
Hecho por el usuario: clonó el repositorio en WSL2 (Ubuntu, `~/muia/vision-computer/image-recognition`) y creó un `.venv` con `pip install "tensorflow[and-cuda]"`. Al final de `.venv/bin/activate` se añadió un `export LD_LIBRARY_PATH` con las librerías CUDA que instala pip (`site-packages/nvidia/*/lib`). Sin él, TF no encuentra la GPU.
- **Entorno resultante:** Python 3.10.12, TensorFlow 2.21.0, Keras 3.12.4 (backend TensorFlow), cuDNN 9.27, RTX 4050 Laptop (6 GB) visible: `tf.config.list_physical_devices('GPU')` devuelve la GPU en la celda 1 del notebook. Se añadieron al `.venv` `rasterio 1.4.4`, `scikit-learn 1.7.2`, `matplotlib 3.10.9`, `pandas 2.3.3`, `nbclient 0.11.0` y `nbformat`.
- **Efecto:** la celda 1 original (CHG-004) ya entrena en GPU sin ningún cambio de código. Resuelve ISS-003. El backend torch de CHG-003/DEC-004 deja de ser necesario (en este `.venv` no está torch).
- **Dataset:** copiado por el usuario a `xview_recognition/` (ver ISS-006). WSL tiene 7,6 GB de RAM (unos 4–5 GB libres), así que la caché de 224 se lee con memmap (CHG-007).
- `CLAUDE.md` actualizado con el entorno nuevo.

### CHG-007: Caché del dataset e infraestructura de barridos (2026-10-03)
No cambia el modelo: cambia de dónde salen los píxeles y añade la maquinaria del plan de fases (DEC-006). Resuelve ISS-005 e IDEA-009.
- **`xview_data.py`:** lee cada TIF una sola vez con el mismo `load_geoimage` del notebook y lo guarda en `cache/train_<res>.npy` y `cache/test_<res>.npy` (`uint8`, no versionado). Las resoluciones menores se generan desde la de 224 con `tf.image.resize(method='area')`, que promedia los píxeles cubiertos, es decir, filtra paso bajo antes de submuestrear y evita el aliasing [R19, cap. 4]. También incluye el split (`train_test_split(..., random_state=1, stratify=labels)`) y la lista de test filtrada a `*.tif` (ISS-006).
- **`experiment_utils.py`:** `run_experiment(run_id, exp_id, phase, change, cfg)` construye el modelo a partir de un diccionario de configuración (`DEFAULT_CFG`), siembra todo (`keras.utils.set_random_seed`) con `tf.config.experimental.enable_op_determinism()` [R20], entrena con un `PyDataset` que lee de la caché y convierte a `float32` por batch (con augmentation, oversampling y pesos por muestra opcionales), y selecciona la mejor época por `cfg['monitor']` con `ModelCheckpoint`. La validación se calcula una vez por época en un callback (`EpochMetrics`), en batches de 256: `val_loss`, `val_accuracy` y `val_mean_recall`, el recall macro que es la métrica guía, para que EarlyStopping y ReduceLROnPlateau puedan vigilarlo. Al terminar evalúa con los pesos de la mejor época en validación **y en todo train** (en modo inferencia, sin dropout ni augmentation) para medir la brecha train-val. Escribe una fila en `experiments/experiments.csv`, el historial completo en `experiments/history/<id>.json` (con recall por clase y matriz de confusión) y el modelo en `experiments/models/<id>.keras`.
- **`plot_utils.py`:** `plot_learning_curves`, `plot_sweep`, `plot_capacity`, `plot_per_class_recall`, `plot_confusion_matrix` y `plot_bars`. Guardan en `experiments/plots/` con prefijo de fase.
- **`sweep.py`:** una función por fase; `python sweep.py phase1 phase2`. Salta los ids que ya están en el CSV, así que se puede reanudar.
- **Verificado:**
  - La caché es idéntica a leer los TIF (300 imágenes de train y 100 de test comparadas con `np.array_equal`). Construirla tarda 43 s (train y test, 224).
  - Determinismo: dos runs con la misma semilla dan métricas idénticas hasta el 4.º decimal.
  - Una época a 224 con el modelo de EXP-000 tarda 19 s (frente a 111–446 s en EXP-000). A 64 con `Dense(256)`, ~7 s: con batch 16 el límite ya no es la E/S sino la sobrecarga por paso de la GPU (~6 ms por paso de `fit`; ni `steps_per_execution` ni `tf.data` la bajan).
- **Diferencias con el generador del notebook:** el orden de barajado sale de otro RNG (`np.random.default_rng(seed)`) y dentro de cada batch las muestras se ordenan por índice (la lectura del memmap es más rápida), lo que no cambia el gradiente del batch. Por lo demás, mismos píxeles y mismas etiquetas.

### CHG-008: Se quita el ReLU tras `Flatten` y se usa `keras.Input` (2026-10-03)
Desde la fase 1, los modelos empiezan con `keras.Input(shape=(res, res, 3))`, lo que elimina el warning de Keras 3 por `input_shape`, y no llevan el `Activation('relu')` tras `Flatten`. Resuelve ISS-001. **Verificado con un run** (`CHG-008` en `experiments.csv`, base EXP-002): métricas idénticas a EXP-002 (val acc 0,418, mean recall 0,365, mismas épocas), como se esperaba, porque ReLU(x) = x para x ≥ 0.

### CHG-009: Fracción de unidades inactivas en cada run (2026-10-03)
`experiment_utils.inactive_units`: fracción de unidades de la primera capa oculta cuya preactivación es ≤ 0 para todas las imágenes de validación (con ReLU, unidades muertas, que no reciben gradiente [R8 §6.3.1]). `run_experiment` la guarda en `history/<id>.json` (`val.inactive_units`) desde la fase 4; no se añade al CSV para no cambiar sus columnas con la fase 3 escribiendo en él. Comprobado con `EXP-005_r16`: 0,281, igual que la medida manual de EXP-005. Las medidas de EXP-005 y EXP-006 se calculan aparte, con los modelos guardados.

### CHG-010: El notebook entregable pasa al modelo final (2026-10-03)
`ffNN_example.ipynb` mantiene su estructura (mismas secciones y celdas, en el mismo orden) y cambia lo necesario para entrenar el modelo de EXP-018, con una celda markdown breve antes de cada bloque modificado:
- Celda 1: semilla fija y `enable_op_determinism` (EXP-001). Split estratificado (EXP-001). Sin el comentario de "resampling" (ISS-004).
- Nueva celda con la caché a 16×16 (`xview_data.load_cache`, CHG-007).
- Modelo funcional `Input → Rescaling → Flatten → 4 × [Dense → BN → ReLU] → Dense(13)`; Adam lr = 3,6e-3, β₁ = 0,95.
- Callbacks sobre `val_mean_recall` (`EpochMetrics` de `experiment_utils`, que también calcula `val_loss` y `val_accuracy` en una sola pasada).
- El generador pasa a `CachedSequence` (caché + D4 + pesos de clase con raíz).
- Validación y test predichos por lotes (`predict_probs`); el test lee `cache/test_16.npy` y la lista de test filtra `*.tif` (ISS-006).
- Nueva tabla resumen del progreso por fase (sacada de `experiments.csv`).
- `EXP_ID = 'EXP-018'`.
- **Ejecutado** de arriba abajo sin interfaz (`tools/run_notebook.py`): reproduce exactamente el run `EXP-018_final` (ver EXP-018).
- `experiment_utils.py`: `set_memory_growth` se omite si TF ya está inicializado (el notebook importa el módulo después de usar la GPU; antes lanzaba `RuntimeError`).

### CHG-011: Sistema de entregas (informe + slides Beamer para Overleaf) y entrega 1 (2026-10-03)
No cambia el modelo ni los experimentos: lee `experiments/` (solo lectura) y LOGBOOK.md y genera los documentos de cada entrega del curso. Plan aportado por el usuario; decisiones de estilo en DEC-007.
- **Scripts** (`scripts/`): `build_results.py` (macros `\res{clave}` con coma decimal y tablas `booktabs` en `generated/`, más `results_index.json` con el origen de cada clave), `build_figures.py` (figuras redibujadas desde `experiments.csv` y `history/` según `figure_specs.yaml`, con `figure_log.md` de lo incluido y omitido), `plot_style.py`, `draft_sections.py` (instala los borradores de `drafts/` en `sections/` sin pisar los archivos editados a mano: hash en `.build_state.json`, y si hay edición, `.proposed.tex`), `check_bundle.py` (comprobaciones sin compilar: `\input`/`\includegraphics` existentes, `\res{}` definidas, llaves y entornos, `\ref`/`\label`, paquetes en lista blanca, caracteres no válidos en pdfLaTeX, 8–10 frames con `\note` y tiempo, estimación de páginas) y `pack_bundle.py` (zip). `Makefile`: `make results|figures|sections|check|refresh|bundle D=01`.
- **`plot_theme.py`:** el estilo de las gráficas (paleta, `rcParams`) se saca de `plot_utils.py` a un módulo común para que las figuras de las entregas y las de los experimentos sean iguales. `plot_utils.py` lo importa; sus gráficas no cambian.
- **Entrega 1** (`reports/delivery_01/`): `delivery.yaml` (qué variante representa cada fase y cada cifra), informe de ~5 páginas estimadas y 10 frames de contenido (10 min de notas), todo en español y con cifras solo a través de macros. Baseline EXP-001 (EXP-000 tiene otro split). `review_notes.md` recoge lo que hay que revisar en Overleaf, dos discrepancias con esta bitácora (ganancia de `Rescaling` +8,4 pp y no +8,3: aquí se restaron valores redondeados; aceleración del batch 256 ×16,4 con 3 semillas frente a ×15 con una) y las afirmaciones sin cifra directa en `experiments/`.
- **Plantilla** (`reports/template/`): la del usuario (extraída de su plantilla Beamer, ya compilada en Overleaf), sin cambios en `common/`, `slides.tex` ni `report.tex`: macros `\res`, `\safegraphics`, `\safetable`, `\todoslot`, `\speakernote`, `\decisionpoint`, `\decisionblock`, `\keymessage`, y secciones `slides_01..07` y `report_01..06`. Los scripts se adaptaron a ella (`meta.tex` con `\Delivery*`, tablas solo con el `tabular`, claves `best-*` y `n-experiments`; `check_bundle.py` bloquea si queda algún `\todoslot` y suma los minutos de `\speakernote`). Cambios respecto a su README, por DEC-007: figuras `figures/<id>.png` (no `<id>_<contexto>.pdf`) y pies generados (`\figcaption{id}`, que carga `results_macros.tex`). Primera versión de esta entrega sobre una plantilla reconstruida a partir de la descripción del plan, sustituida al recibir la del usuario. Comando `.claude/commands/new-delivery.md` para las entregas siguientes. Dependencia nueva en el `.venv`: `pyyaml`.
- **Verificado:** `make bundle D=01` → 0 errores; `check_bundle.py` detecta en una prueba negativa una macro sin definir, un carácter Unicode no válido, un entorno sin cerrar, una figura inexistente y un `\ref` sin `\label`; `draft_sections.py` conserva una sección editada y deja el borrador nuevo como `.proposed.tex`. No hay LaTeX local: la primera compilación será en Overleaf.

### CHG-012: Nombres del equipo (2026-10-03)
A petición del usuario: el equipo es Alex Sierra Alcalá, Roberto Inclán Alfonso y Mario Hernández Trillo. Se actualizan `\AuthorName` y `\AuthorShort` en `common/static_meta.tex` (plantilla y entrega 1) y los campos "Alumno 1/2/3" de la cabecera de `ffNN_example.ipynb` (solo esa celda markdown; el notebook no se vuelve a ejecutar). Paquete de la entrega 1 regenerado.

### CHG-013: Entrega 1 recortada a las fases 0-5 y notebook alineado con ella (2026-10-03)
Por DEC-008. Antes de recortar, el estado completo (entrega 1 con las fases 0-9 y notebook con EXP-018) se guardó en el commit `b72efda` con la etiqueta local `ffnn-full-plan`.
- **`ffNN_example.ipynb`:** vuelve al modelo de `EXP-010_bs256_sqrt_60ep` (16×16 `/255` → 4 × [`Dense(256, he_normal)` → LeakyReLU(0,3)] → `Dense(13)`; Adam AMSGrad, lr = 1,2e-3, β₁ = 0,95, clipnorm 1; batch 256; hasta 60 épocas con EarlyStopping 10 y ReduceLROnPlateau 4 sobre `val_mean_recall`), sin pesos de clase ni augmentation; `EXP_ID = 'EXP-010'`; markdown y tabla de progreso limitados a las fases 0-5. **Ejecutado** de arriba abajo: run `EXP-010_20261003-160510`, idéntico al run del barrido (mejor época 20 de 30, val acc 0,6091, mean recall 0,5736, min recall 0,2398). `model.keras` y `prediction.json` (2 365 imágenes) salen ahora de este modelo.
- **Entrega 1** (`reports/delivery_01/`): `delivery.yaml` con las fases 0-5 y final EXP-010; figuras nuevas `lr_sweep` (fase 5.1) y `stopping` (mean recall de validación por época de cada semilla del modelo final, con la mejor época y la parada); se quitan las de regularización, desbalance, augmentation y ablación. Texto reescrito para el alcance; 9 frames, ~5 páginas estimadas, `make bundle` sin errores.
- **Scripts:** `build_figures.py` con los tipos `group_sweep` y `stopping`; la tabla de ablación es opcional en `build_results.py`; `generated/tables/` y `figures/` se vacían antes de regenerarse.

### CHG-014: Diapositivas de la entrega 1 coherentes con sus figuras y pies que caben (2026-10-03)
A petición del usuario (en Overleaf, el texto de algunas diapositivas no correspondía a su figura y el pie se salía del frame).
- **Regla nueva** (también en la plantilla): las viñetas de cada frame solo afirman lo que se ve en su figura; lo demás va a la nota del orador.
- "Normalizar la entrada" tenía la figura de parada del modelo final: ahora usa una figura nueva, `normalisation` (pérdida de train por época de EXP-001 y EXP-002, escala log; solo train por ISS-007). La parada temprana pasa a su propio frame con la figura `stopping`. "Arquitectura" deja de dar mean recall y LeakyReLU (la figura es de accuracy) y "Resolución", las ReLU muertas (no se ven en la figura): van a las notas. 10 frames, 10 min.
- **Pies cortos para slides:** `caption_slides_es` en `figure_specs.yaml` → `\figcaptionshort{id}`; figuras con `height=0.62\textheight,keepaspectratio`. `check_bundle.py` estima la longitud de cada pie (con macros resueltas) y da error si pasa de ~2 líneas (80 caracteres en columna, 150 a todo el ancho), y aviso si una figura no tiene límite de altura. Probado en negativo con el pie largo anterior. Es una estimación: la comprobación real es compilar en Overleaf.
- `build_figures.py`: opciones `logy`, `show_val` y `criterion` en `learning_curves`.
- **Frame de parada rehecho** (segunda revisión del usuario: no tenía sentido). La figura de las 3 semillas solo mostraba dónde paraba cada una, no por qué. La nueva `stopping` usa la semilla 1 (el run del notebook): accuracy de train y de validación y mean recall de validación por época, con las bajadas de lr, la mejor época y la parada; sombreado lo posterior a la mejor época. Lectura, con macros `stop-*` sacadas del historial (`stopping_run` en `delivery.yaml`): hasta la época 19 suben juntas; la primera bajada de lr da la mejor época (20); después train pasa de 0,699 a 0,743 y validación se queda en 0,609-0,612 (brecha de 9,0 a 13,1 pp); EarlyStopping para en la 30. El frame deja el esquema hipótesis/evidencia/resultado, que aquí no encajaba, y la sección "Resultado final" del informe usa la misma lectura.
- **Informe** (tercera revisión del usuario: juntaba figuras sin relación y no todas las fases citaban su figura): se acaban los pares de figuras en un mismo flotante (resolución + capacidad, learning rate + parada). Ahora hay una figura por flotante (`[!htbp]`), colocada justo después del párrafo que la comenta, y cada una se cita en su texto: normalización (fase 1, figura nueva también en el informe), resolución (fase 2), capacidad (fases 3-4), learning rate (fase 5), y parada, progreso y recall por clase (resultado final). 7 figuras; ~5,5 páginas estimadas.

### CHG-015: Documentos de la entrega 2 (2026-10-03)
`reports/delivery_02/` con la plantilla del usuario: `delivery.yaml` (punto de partida EXP-010, final EXP-021; pasos: BatchNorm → rotaciones → entrenamiento más largo), `figure_specs.yaml` (curvas de train y validación entrega 1 frente a 2, curvas de validación de dropout y L2, BatchNorm, augmentation, progreso y recall por clase, con pies cortos para las slides), informe (~5 páginas estimadas) y slides (10 frames, 10 min), con las reglas de DEC-010 (mismas figuras y en el mismo orden en informe y slides; cada imagen del informe con su pie y su etiqueta). Cuadro de cambios sobre BN + rotaciones (EXP-020) generado como tabla de ablación. `make bundle D=02` sin errores.
- **Scripts** (compartidos con la entrega 1): `build_results.py` describe el modelo de partida desde su configuración (`describe_model`, `describe_training`), cabeceras genéricas en `baseline_vs_final`, macros por variante `<clave>-gap-acc` (train − val, pp) y `<clave>-l2`; `build_figures.py`, opción `logx` en las curvas de validación (`strength`).
- **Coordinación:** otra sesión de Claude (`image-recognition-10`) estaba modificando a la vez la entrega 1 y los scripts (pies cortos `\figcaptionshort`, límite de altura de figuras en slides, nueva figura de parada). La entrega 2 adopta esas convenciones; no se tocó `reports/delivery_01/`. Se le avisó de los cambios en los scripts compartidos.
- El notebook entregable sigue con el modelo de la entrega 1 (pendiente de decidir si se alinea con EXP-021). → Alineado en CHG-019.

### CHG-016: Informe y slides de la entrega 1 con las mismas figuras y en el mismo orden (2026-10-03)
Por DEC-010. El informe usaba 7 figuras y las slides 8, en distinto orden: `class_distribution` no estaba en el informe y la parada aparecía en la fase 1 de las slides pero en el resultado final del informe.
- **Informe:** `class_distribution` en "Objetivo y datos"; el análisis del punto de parada pasa del resultado final a la fase 1, como en las slides. Figuras relacionadas en la misma fila, cada una con su pie y su número (dos `minipage` con `\caption` y `\label` en un mismo flotante): normalización + parada (fase 1) y resolución + capacidad (fases 2-4). Las demás, solas. Pies del informe más cortos para esas cuatro. Orden común: class_distribution, normalisation, stopping, resolution_sweep, capacity, lr_sweep, progress, per_class_recall. ~5,6 páginas estimadas.
- **`check_bundle.py`** (funciones nuevas, sin cambiar las existentes): error si una figura está en un documento y no en el otro, o si el orden difiere; en el informe, error si un flotante tiene más de 2 imágenes o una figura no se cita con `\ref`, y aviso si dos imágenes comparten pie.
- Plantilla (`reports/template/README.md`): reglas añadidas.

### CHG-017: Unidades inactivas de la fase 2 en los historiales (2026-10-04)
`tools/backfill_inactive_units.py` añade `val.inactive_units` (la medida de CHG-009, con la misma función `experiment_utils.inactive_units`) al historial de los runs anteriores a CHG-009, calculada con el modelo guardado de cada run (`experiments/models/<id>.keras`). No cambia nada más del historial. Se aplicó a los 16 runs de EXP-005, los únicos de las fases 0-5 sin la medida (EXP-001 a EXP-004 no tienen capa oculta).
- **Comprobación:** recalculada con el script, la de `EXP-006_h256-256-256-256` da 0,3359375, igual que la guardada por `run_experiment`. La de `EXP-005_r16` (0,2812) coincide con la medida manual de EXP-005.
- **Por qué:** el informe de la entrega 1 decía "posiblemente por ReLU inactivas (no medido)" porque la medida de EXP-005 solo estaba en esta bitácora y no en `experiments/`. Ahora es evidencia, y la figura de la fase 4 la usa (CHG-018).
- **Resultado** (anotado en EXP-005): la fracción crece con la resolución y con la lr; con la mejor lr de cada tamaño queda en un 25-32 %. Fundamento: ReLU muertas [R8 §6.3.1]; paso de Adam ≈ lr por peso [R4 §2.1].

### CHG-018: Entrega 1 ampliada: más detalle de las fases 0-5, LeakyReLU con figura y slides en el orden del informe (2026-10-04)
A petición del usuario: ajustar las slides a sus cambios en el informe, explicar la elección de LeakyReLU con una gráfica del experimento y contar mucho más de lo que se hizo en las fases 0-5.
- **Ediciones del usuario adoptadas:** el usuario editó a mano las seis secciones del informe en `overleaf/sections/`. Esas versiones pasan a ser los borradores (`drafts/`) antes de ampliarlas, así que no se pierde ninguna edición. Sus cambios: la fase 1 separa en dos decisiones la normalización y los callbacks; el análisis de la parada pasa al resultado final; se marcan las decisiones tomadas con una semilla y dentro del ruido; la fase 5 indica que cambia a la vez β₁, el batch y la escala de la lr; se matiza el optimismo de las cifras.
- **Sus TODO, resueltos con datos:**
  - Pie de `class_distribution`: es el conjunto etiquetado completo, no solo train. Corregidos el pie y el eje.
  - `gain-normalisation`: es EXP-002 − EXP-001, y solo cambia `Rescaling`. Se añade `gain-phase1` para la fase completa.
  - Método de reducción: promedio por área, `tf.image.resize(method='area')`, un filtro paso bajo [R19].
  - Bajadas de la lr del modelo final: son tres, en las épocas 20, 25 y 29 (macros `stop-lr-drops`, `stop-later-lr-drops`).
  - "Truck probablemente se confunde": ahora con la media de las matrices de confusión de las 3 semillas: Small car 0,213, Bus 0,119, Dump truck 0,109.
  - "ReLU inactivas (no medido)": medido (CHG-017).
  - **Corregida** una frase del usuario en la fase 4, "no se separó el efecto de la activación del de la inicialización": la base ReLU (EXP-006) ya usaba `he_normal`, así que entre ReLU y LeakyReLU solo cambia la activación.
- **Informe ampliado:**
  - Fase 0: semilla y split.
  - Fase 1: el porqué de la pérdida desbordada (paso de Adam ≈ η·Σ|xᵢ| [R4]); la estandarización por canal (EXP-004, −3,8 pp; pérdida inicial 60,2 frente a 13,6); σ de la val acc en las 10 últimas épocas (0,067 → 0,002) y las tres métricas vigiladas.
  - Fase 2: capa oculta añadida; reducción por área; unidades inactivas (28 % → 93 %); las diez primeras épocas a 224 en la distribución a priori (pérdida 2,28 ≈ entropía de clases 2,31); la lr óptima y las inactivas con ella; 8×8 y 24×24.
  - Fase 3: rejilla de 12 arquitecturas; inactivas en todas (20-34 %).
  - Fase 4: subsección propia con la explicación de ReLU/LeakyReLU [R8 §6.3.1; R21], las 7 activaciones con su inicializador [R2; R24; R25] y la elección.
  - Fase 5: tres decisiones (optimizador y lr con momentum, Nesterov, β, RMSprop y el ruido entre semillas [R27]; batch con las reglas de la raíz y lineal [R28; R29; R30]; schedules y ajustes de Adam [R28; R31; R32]). Se añade el coste del límite de 20 épocas (−7,4 pp para la misma configuración y semilla) y el cuadro `phase5_variants` con 19 variantes.
  - Bibliografía del informe: de 5 a 19 entradas, todas de "Referencias externas".
- **Figura nueva `activation`** (fase 4, dos paneles). Izquierda: % de unidades inactivas según la resolución, una línea por lr (los 16 runs de EXP-005; rombos, la mejor lr de cada tamaño). Derecha: mean recall de validación y de train de las 7 activaciones, con el % de inactivas de cada modelo.
- **Slides** en el orden del informe (DEC-010): fases 1, 2, 3, 4 (frame nuevo de LeakyReLU con la figura `activation`) y 5, progreso, parada (pasa al bloque de resultados, como en el informe, con la decisión de los callbacks de la fase 1), resultado final y conclusiones. Viñetas y notas actualizadas con las matizaciones del usuario. Referencias de las slides: 6.
- **Scripts** (compartidos con la entrega 2; `make results`, `make figures` y `make check` de la entrega 2 dan las mismas tablas y ninguna macro desaparece):
  - `build_results.py`:
    - `Data.runs` acepta una lista de runs, para las semillas registradas con otro id (SGD con momentum 0,9).
    - Macros nuevas por variante: `-inactive`, `-train-mean-recall`, `-actual-epochs`, `-inputs`, `-width`, `-leaky-alpha`.
    - Secciones opcionales en `delivery.yaml`: `history_values` (valores del historial: época concreta, mediana de las primeras épocas, σ de las últimas, mín./máx. sobre un experimento), `confusions` (proporciones de la matriz de confusión del modelo final) y `tables` (cuadros de variantes).
    - Macro `class-entropy` y las bajadas de la lr del run de parada.
  - `build_figures.py`: tipo `activation`; el eje de `class_distribution` dice "labelled images (train + validation)".
- **`make bundle D=01`:** 0 errores y 3 avisos.
  - Informe estimado en ~9,5 páginas (la plantilla pide 4-6).
  - Slides: 11 frames con 11,5 min de notas (la plantilla pide 8-10 frames y unos 10 min).
  - Se deja así porque el usuario pidió más detalle. Recortar o no lo decide el usuario.

### CHG-019: El notebook entregable pasa al modelo de la entrega 2 (EXP-021) (2026-10-15)
A petición del usuario ("preparar todo lo relativo a la segunda entrega"; `review_notes.md` de la entrega 2 lo tenía pendiente). Por DEC-009, cada entrega parte del modelo final de la anterior, y el notebook es el código entregable.
- **`ffNN_example.ipynb`**, solo lo que separa EXP-010 de `EXP-021_final` (su `config` en `experiments.csv`): BatchNorm antes de LeakyReLU en las 4 capas ocultas, con `Dense(use_bias=False)` porque β de BN sustituye al sesgo [R6 §3.2]; lr 3,6e-3 [EXP-013]; rotaciones aleatorias de 90° en el generador de train (`augment=['rot90']`, EXP-019); paciencias 25 / 8 y hasta 300 épocas (EXP-021); `EXP_ID = 'EXP-021'`; `config.json` del run con `augment` y `batchnorm`. Markdown del modelo y del entrenamiento y tabla de progreso con los pasos de las dos entregas.
- **Ejecutado** de arriba abajo (`tools/run_notebook.py`, log en `experiments/logs/notebook_EXP-021.log`): run `EXP-021_20261015-165309`, **idéntico** al run del barrido `EXP-021_final` (semilla 1): mejor época 82 de 107, val acc 0,6421, mean recall 0,6600, min recall 0,2941. `model.keras` y `prediction.json` (2 365 imágenes) salen ahora de este modelo; `prediction.json` se copia a `reports/delivery_02/` (el de la entrega 1 sigue en `reports/delivery_01/`). La versión del notebook de la entrega 1 queda en el commit `d557b09`.
- Antes de esta tarea, el notebook tenía un cambio sin commitear que era solo de formato (VS Code guardó las celdas como listas de líneas): sin cambios de código ni de salidas.

### CHG-020: Entrega 2 ampliada al nivel de detalle de la entrega 1 (2026-10-15)
El borrador de CHG-015 (~940 palabras, 10 frames) era anterior a la ampliación de la entrega 1 (CHG-018, 11 páginas entregadas). Se amplía con el mismo esquema, sin experimentos nuevos (todo sale de EXP-013, EXP-019..EXP-021).
- **Informe** (~2 430 palabras, ~8,5 páginas estimadas):
  - Objetivo: cómo se mide la brecha (accuracy de train en modo inferencia, sin augmentation).
  - Punto de partida: la pregunta de la entrega, ¿varianza o sesgo? Se apoya en la brecha, en la capacidad (EXP-006, 1024-512-256) y en la parada.
  - Cada técnica con su fundamento:
    - Dropout [R5; R8 §7.12].
    - L2 como weight decay y MAP gaussiano [R8 §7.1.1, §5.6.1], y por qué con Adam no equivale a weight decay [R32].
    - BatchNorm antes de la activación [R6], que permite una lr mayor [R6; R35].
    - Augmentation: el grupo D4 son permutaciones exactas sobre la rejilla [R8 §7.4].
  - Combinaciones: Dropout + BN (desplazamiento de varianza [R34], dado como posible causa) y L2 delante de BN, que no restringe la función [R33].
  - Tres cuadros de variantes con train acc y brecha: `phase1_variants` (EXP-013), `augmentation_variants` (EXP-019) y `combine_variants` (EXP-020).
  - Recall por clase: Helipad en 0 con dropout 0,5. Con rotaciones, Cargo plane, Motorboat y Dump truck mejoran y Truck empeora.
  - Resultado final: análisis del punto de parada de la semilla 1 con la figura nueva `stopping`. La primera bajada de la lr llega en la época 71 (en la entrega 1, en la 20) y la mejor época es la 82.
  - Por clases: Helipad pasa de 0,303 a 0,697 (11 imágenes: muy ruidoso). Truck baja a 0,258 y se confunde con Small car, Dump truck y Bus.
  - Bibliografía: de 6 a 10 entradas.
- **Slides**: 11 frames y 11 min de notas, en el orden del informe (DEC-010), con el esquema pregunta / qué vemos / decisión de la entrega 1. Frames nuevos: el del punto de parada; se quita el frame "L2 y combinaciones", que pasa a las notas.
- **Scripts:**
  - `build_results.py`: sección opcional `class_recalls` (macros `<clave>-recall-<clase>` y `valid-count-<clase>`) y columna `gap` en los cuadros de variantes.
  - `check_bundle.py`: error si un `\res{}` cuyo valor ya lleva `$...$` va dentro de modo matemático (ISS-010). Probado en negativo. La entrega 1 sigue con 0 errores.
- **`make bundle D=02`:** 0 errores y 2 avisos de longitud, como en la entrega 1; recortar lo decide el usuario. `review_notes.md` reescrito.

### CHG-021: Las entregas pasan a un único proyecto de Overleaf, `reports/overleaf/` (2026-10-15)
Por DEC-011. No cambia el contenido de ninguna entrega.
- **Migración** (con `git mv`, para conservar la historia):
  - `common/` estaba repetido, idéntico, en la plantilla y en las dos entregas. Queda una sola copia, en `reports/overleaf/common/`.
  - `figures/`, `generated/` y `sections/` de cada entrega pasan de `reports/delivery_NN/overleaf/` a `reports/overleaf/delivery_NN/`.
  - Los `report.tex` y `slides.tex` de cada entrega pasan a `reports/overleaf/delivery_NN_report.tex` y `delivery_NN_slides.tex`, con las dos líneas de rutas de búsqueda.
  - Las fuentes de cada entrega (`delivery.yaml`, `drafts/`, `figure_specs.yaml`, notas, `.build_state.json`) siguen en `reports/delivery_NN/`.
  - El `confusion_matrix.png` sin versionar de la entrega 1 se movió con su carpeta.
  - `ablation.tex` de la entrega 2 estaba borrado desde CHG-020 y se quita del índice.
- **Scripts:**
  - Módulo nuevo `scripts/project_paths.py`: la estructura del proyecto y la generación de los documentos principales desde la plantilla, sin sobrescribir.
  - `build_results.py`, `build_figures.py` y `draft_sections.py` escriben en `reports/overleaf/delivery_NN/`. `draft_sections.py` crea además los documentos principales que falten.
  - `check_bundle.py` resuelve las rutas como LaTeX (la raíz y después el `\input@path` del documento). Da error si un documento principal no incluye su carpeta o si hay `sections/`, `generated/` o `figures/` en la raíz.
  - `pack_bundle.py` genera `reports/overleaf_project.zip` con todo el proyecto, e indica qué subir para añadir la entrega a un proyecto existente.
  - Se borran los zips por entrega; `.gitignore` ignora `reports/*.zip`.
- **Documentación:** `reports/template/README.md`, `.claude/commands/new-delivery.md`, `Makefile` y CLAUDE.md.
- **Verificado:** primera compilación real de los documentos. Los cuatro compilan desde el zip con Tectonic 0.15 (motor XeTeX, descargado solo en el scratchpad de la sesión; Overleaf usará pdfLaTeX), sin marcas de figura, tabla ni macro ausente.
  - Informe de la entrega 1: 11 páginas, igual que el PDF entregado.
  - Informe de la entrega 2: 9 páginas.
  - Slides: 14 páginas cada una. El PDF entregado de la entrega 1 tiene 13 y no tiene el frame de referencias, así que esa edición se hizo en Overleaf y no está en el repositorio.
  - `check_bundle.py`: mismos resultados que antes de migrar en las dos entregas. Generar los documentos principales de una entrega nueva (prueba con `delivery_99`, borrada después) funciona y no sobrescribe.
- **Compilar destapó ISS-011**, resuelta aquí.

### CHG-022: Label smoothing, promedio de modelos y diapositiva de la matriz de confusión (2026-10-15)
- **`experiment_utils.py`:** clave nueva `label_smoothing` (por defecto 0). Si vale 0, la pérdida sigue siendo la cadena `'categorical_crossentropy'`, así que los runs anteriores se reproducen igual. `sweep.py`: fase `d2_label_smoothing` (EXP-022).
- **`tools/ensemble_eval.py`** (nuevo): promedia las probabilidades de los modelos guardados en validación y train, con las mismas métricas que `run_experiment`, y recalcula cada modelo por separado para comprobar que coincide con `experiments.csv`. Escribe en `experiments/ensembles/<id>.json` (EXP-023).
- **Scripts de entregas:**
  - `build_results.py`: sección opcional `ensembles` (macros `<clave>-mean-recall`, `-gain`, `-best-member-mean-recall`…).
  - `build_figures.py`: la figura `confusion` acepta `select: {variant: ...}`, que dibuja la media de las matrices de las semillas normalizadas por filas.
  - `check_bundle.py`: da error si el frame anterior a "Conclusiones…" no muestra solo `figures/confusion.png` (DEC-012).
- **Plantilla:** frame de la matriz de confusión al final de `slides_05_final.tex`, la figura al final de `report_05_final.tex`, la regla 11 del README y el `figure_specs.example.yaml` con `variant`.
- **Entrega 2:**
  - Figura `confusion` (media de las 3 semillas de EXP-021): diapositiva propia, la 13 de 16, justo antes de las conclusiones, y en el informe al final del resultado final, con un párrafo sobre los dos grupos de errores (vehículos entre sí; Building recoge Storage tank en 0,20).
  - Subsección y cuadro `ls_variants` de label smoothing (EXP-022).
  - Párrafo del promedio de semillas (EXP-023) en el resultado final.
  - Frame "Dos pruebas más" y conclusiones actualizadas. Bibliografía: + [R38], [R39].
- **Verificado:** `make bundle D=02`: 0 errores y 3 avisos de longitud (~9,7 páginas estimadas, 13 frames y 13 min de notas). Compilado con Tectonic: informe de 10 páginas y slides de 16, sin desbordes ni marcas de contenido ausente. Las diapositivas nuevas caben (revisadas como imagen). La entrega 1 sigue compilando (11 páginas).

### CHG-023: Las figuras de BatchNorm y augmentation de la entrega 2 pasan de barras a dumbbell (2026-10-16)
A petición del usuario: no le gustaba cómo comparaban visualmente las dos figuras.
- **Qué fallaba en las barras:**
  - Empezaban en 0, así que diferencias de 1-4 pp de mean recall se veían planas.
  - El train era un trazo discontinuo flotando sobre cada barra, sin unirse a ella.
  - La leyenda ocupaba un tercio del ancho y las etiquetas estaban giradas.
  - La brecha train-val, que es de lo que trata la entrega, no se leía.
- **Ahora** (tipo nuevo `dumbbell` en `build_figures.py`):
  - Una fila por variante: validación como punto relleno (media de 3 semillas) más un punto pequeño por semilla, y train como punto hueco, unidos por una línea cuya longitud es la brecha.
  - Al ser puntos, el eje no necesita empezar en 0.
  - La fila de referencia, en gris, marca una vertical punteada en su validación. La variante elegida va en negrita. Etiquetas horizontales y leyenda en una fila encima.
  - Las semillas sustituyen a la barra de error: con 3 semillas, mostrarlas es más honesto que una desviación típica.
- **Sin cifras de brecha en la figura:** se miden en mean recall y el texto cita la brecha en accuracy (p. ej. 15,1 frente a 14,0 pp para el mismo modelo), así que pondrían dos definiciones a la vez. El pie dice que la brecha es en mean recall.
- **Slide de augmentation:** la viñeta pasa de la accuracy de train al mean recall de train, que es lo que muestra la figura (regla de CHG-014).
- **Verificado:** `make bundle D=02`: 0 errores. Compilado con Tectonic: informe de 11 páginas y slides de 16, sin desbordes; la slide de augmentation revisada como imagen. En esas imágenes, "¿" sale como "£": es un artefacto de Tectonic (XeTeX con `T1` e `inputenc`). En Overleaf, con pdfLaTeX, la entrega 1 lo mostraba bien con los mismos paquetes.

### CHG-024: Capacidad × regularización, desplazamientos y TTA, en el código y en la entrega 2 (2026-10-16)
- **`experiment_utils.py`:** op de augmentation `shiftK` (desplazamiento aleatorio de hasta K píxeles con relleno por reflejo; probada sobre un array pequeño) y clave `pool` (`AveragePooling2D` delante de `Flatten`). Las dos tienen valores por defecto que no cambian los runs anteriores.
- **`sweep.py`:** fases `d2_capacity_reg` (EXP-024), `d2_shift` (EXP-025) y `d2_subpixel_shift` (EXP-027).
- **`tools/ensemble_eval.py`:** opción `--tta rot90` (EXP-026).
- **Scripts de entregas:**
  - `build_figures.py`: tipo `capacity_reg`, con dos paneles: mean recall de validación y brecha según la anchura, una línea por regularizador.
  - `build_results.py`: sección `ensemble_groups`, con la media ± desviación de varias evaluaciones de `ensembles/` (la TTA por semilla).
- **Entrega 2, como continuación lógica:**
  - **Informe:**
    - La sección de técnicas abre con el orden de las preguntas: cada técnica sola, augmentation, combinaciones, label smoothing, capacidad (¿fallaba Dropout por la red pequeña?) y desplazamientos (¿se le puede enseñar la traslación como la orientación?).
    - Subsecciones nuevas «Capacidad y regularización», con la figura `capacity_reg`, y «Desplazamientos», con el cuadro `shift_variants`.
    - La TTA va junto al promedio de semillas en el resultado final.
    - Resumen y conclusiones actualizados; la bibliografía añade [R40].
  - **Slides:** frames «¿Y con una red más grande?» y «Desplazamientos», en el mismo orden que el informe; conclusiones actualizadas.
  - **Corregida una afirmación demasiado amplia del borrador:** decía que label smoothing tampoco ayudaba con redes más anchas, pero solo se probó con 4 × 256.
- **Verificado:** `make bundle D=02`: 0 errores y 3 avisos de longitud (~11,4 páginas estimadas, 15 frames, 15 min). Compilado con Tectonic: informe de 12 páginas y slides de 18, sin marcas de contenido ausente. Se arregló un frame que se salía 14 pt de alto (figura de 0,5 a 0,42 de la altura). Queda el desborde conocido de 7 pt de `phase_summary`. Las slides nuevas, revisadas como imagen.
- **Sin cambios:** el modelo final (EXP-021), el notebook y `prediction.json`.

### CHG-025: Slides de la entrega 2 recortadas a 10 frames y 10 minutos (2026-10-16)
A petición del usuario: adaptar la presentación a 10 min con los resultados más importantes. Tenía 15 frames y 15 min tras CHG-024. El informe no cambia.
- **Sin quitar ninguna figura:** las 10 siguen en las slides, en el mismo orden que en el informe (DEC-010).
- **Fusiones:**
  - Objetivo con punto de partida.
  - Dropout con L2: un frame con las dos curvas de validación.
  - Progreso con brecha: un frame con las dos figuras.
- **Frames eliminados:** «Dos pruebas más» (label smoothing y promedio de semillas) y «Desplazamientos», con sus tablas. Sus resultados pasan a una línea de las conclusiones («No funcionan»: label smoothing −2,8 pp, desplazamientos −6,0 pp con 1 px, promediar al predecir poco o nada) y a las notas del orador. Siguen completos en el informe.
- **Orden:** objetivo y punto de partida → Dropout y L2 → BatchNorm → augmentation → capacidad × regularización → progreso y brecha → parada → resultado final → matriz de confusión (sola, justo antes de las conclusiones: DEC-012) → conclusiones.
- **Notas:** 10 min en total; 1,25 min en los frames con más contenido (Dropout y L2, capacidad, conclusiones) y 0,75 en parada, resultado final y matriz.
- **Verificado:** `make bundle D=02`: 0 errores, y ya ningún aviso de las slides; queda el de longitud del informe. Compilado con Tectonic: 13 páginas (portada, 10 de contenido, referencias y portada final). Un desborde de 5 pt en «Progreso y brecha», arreglado con figuras de 0,5 de la altura. Todas las slides revisadas en una hoja de contactos.
- La versión de 15 frames nunca llegó a commitearse. Solo queda una copia temporal en el scratchpad de esta sesión; los frames eliminados se pueden reconstruir a partir de CHG-022 y CHG-024 y de las secciones del informe.

### CHG-026: Convención de métricas única y el salto del modelo final explicado, en la entrega 2 (2026-10-16)
A petición del usuario: «me quiero mantener consistente» (sin cambiar conclusiones) y «no queda claro cómo se hace el salto de 61 a 64».
- **Convención** (regla 12 de la plantilla y memoria):
  - Las variantes se comparan por mean recall, de validación y de train.
  - La brecha y las curvas por época van en accuracy, la única métrica de train registrada por época.
  - Se dice una vez en «Objetivo y datos» y en los pies de las curvas por época.
- **Cambios en la entrega 2:**
  - `build_figures.py`: el tipo `strength` acepta `options.metric`. Las curvas de Dropout y L2 pasan a mean recall: misma historia, train y validación bajan juntos.
  - Los pies de los dumbbells hablan de «distancia en mean recall» y no de «brecha».
  - Cinco pasajes del informe que describían el nivel de train de una variante pasan a mean recall (Dropout, L2, BatchNorm, augmentation y desplazamientos); macro nueva `gain-bn-train-mr`. Las brechas siguen en accuracy.
- **Salto 0,617 → 0,646 (EXP-028):**
  - **Informe:** el resultado final abre con el mecanismo (el ruido de la validación con rotaciones disparaba la bajada de la lr), las épocas de la primera bajada por semilla y la ablación (cuadro nuevo `patience_variants`).
  - El paso 3 de la tabla de pasos se llamaba «entrenamiento más largo; sin dropout ni L2»; ahora es «la learning rate baja más tarde (paciencia de ReduceLROnPlateau 6 → 8)».
  - Resumen y conclusiones corregidos.
  - **Slides:** el frame de parada pasa a «De 0,617 a 0,646: la learning rate bajaba demasiado pronto» (1 min); las conclusiones bajan a 1 min. Siguen siendo 10 frames y 10 min.
- **Scripts:** `build_results.py`, op `first_drop` en `history_values` (primera época con la lr reducida).
- **Verificado:** `make bundle D=02`: 0 errores y 1 aviso (longitud del informe, ~12,2 páginas estimadas). Compilado con Tectonic: informe de 12 páginas y slides de 13, sin desbordes nuevos ni marcas de contenido ausente.

### CHG-027: La brecha de las redes anchas, interpretada como ruido (2026-10-17)
El usuario preguntó si 4 × 1024 no era mejor modelo, al tener la misma validación y menos brecha (8,8 frente a 12,1 pp).
- **No lo es.** La brecha es un diagnóstico, no el objetivo: con la misma validación, una brecha menor solo significa que se ajusta menos el train. Además, aquí la diferencia es ruido: la de 4 × 256 se debe sobre todo a la semilla 1 (17,2 pp; las otras dos, 9,6 y 9,5 pp) y depende de la época conservada. La elección de 4 × 256 se justifica por ser el modelo más simple con la validación empatada.
- **Entrega 2:**
  - Informe: la sección de capacidad deja de decir «la red más ancha no memoriza más» y explica que la diferencia de brecha es ruido, con las brechas por semilla (variantes de una semilla `final-s1..3` en `delivery.yaml`). La decisión se argumenta por simplicidad (400 653 frente a 3 961 869 parámetros).
  - Slide de capacidad: «empatan en validación: se elige la más simple».
- **Bitácora:** corrección añadida a EXP-024.

### CHG-028: Infraestructura para las CNN de la entrega 3 (2026-10-17)
Fase 0 del plan (DEC-017). Ningún resultado anterior cambia: todas las claves nuevas tienen un valor por defecto que mantiene el comportamiento de las entregas 1-2.
- **`experiment_utils.py`:**
  - Clave `arch`: `'mlp'` (por defecto, el código anterior pasa intacto a `_build_mlp`), `'cnn'` o una arquitectura conocida.
  - Claves de la CNN propia: `conv_blocks`, `convs_per_block`, `kernel`, `downsample` (`max`, `avg` o `stride`), `head` (`gap` o `flatten`), `head_dense` y `head_dropout`. La salida es `Dense(13)` en float32.
  - Pérdida `logit_adjust` (`la_tau`): clase `LogitAdjustedCE` [R51], serializable. Con una prior uniforme da exactamente ln 13, igual que la entropía cruzada.
  - `precision` (`float32` o `mixed_float16`) y `eval_batch_size`.
  - Augmentation nueva: `rcrop` (recorte del 80-100 % del lado, reescalado), `jitter` (brillo, contraste, saturación y ganancia por canal, suaves) y `erase` (Random Erasing [R47]: p 0,5, 2-10 % del área). Las traslaciones ya existían (`shiftK`: relleno por reflejo y recorte).
  - Mezcla en el lote: `mix` = `mixup` [R49] o `cutmix` [R50] (`mix_alpha`). Mezcla imágenes, etiquetas y pesos de muestra.
- **`architectures.py`** (nuevo):
  - `custom_cnn`: bloques [Conv → BN → activación] × n + reducción espacial; cabeza GAP [R45] o Flatten.
  - `known`: VGG16, ResNet50, InceptionV3 y MobileNetV2 de `keras.applications`, con `weights=None` y `pooling='avg'` (DEC-015).
- **`sweep.py`:** `run_isolated`, que lanza cada run en un proceso nuevo para que la memoria de la GPU se libere entera entre runs; fase `d3_conv` (EXP-029).
- **Verificado:**
  - **Regresión:** con el código nuevo, la config de `EXP-021_final` (semilla 1) da un historial idéntico, época a época, en las 107 épocas (pérdida, accuracy, métricas de validación y lr).
  - Todas las arquitecturas se construyen y dan salidas (n, 13) que suman 1. Las augmentations nuevas conservan forma y rango, y MixUp y CutMix conservan la suma de las etiquetas.
- **Prueba de humo** (3 épocas; s/época de la 2.ª en adelante; pico de memoria de GPU):

| Modelo (entrada) | float32 | mixed_float16 | Pico (float32) | Observación |
|---|---|---|---|---|
| CNN propia (64) | 13,8 s | 10,7 s (×1,29) | 0,4 GB | dos runs iguales → historial idéntico |
| CNN propia (112) | 39,3 s | 33,9 s (×1,16) | 1,3 GB | |
| VGG16 (112) | 66,7 s | 38,2 s (×1,75) | 2,4 GB | en mixed **no entrena**: pérdida 2,32 ≈ entropía de clases, val en el azar |
| ResNet50 (112) | 83,9 s | 75,9 s (×1,10) | 2,6 GB | |
| InceptionV3 (112) | 70,2 s | 60,9 s (×1,15) | 2,5 GB | |
| MobileNetV2 (112) | sin memoria | 56,5 s | 3,1 GB | en mixed se queda en el azar |

- **Decisiones tomadas con estos datos:**
  - **Se trabaja en float32.** La precisión mixta solo pasa de 1,5× en VGG16, y ahí rompe el entrenamiento.
  - **El determinismo se mantiene**, aunque cuesta un ~25 %. Sin él, ResNet50 baja de 83,8 a 60,1 s/época y la CNN de 64, de 14,8 a 11,4. XLA no lo compensa: con `enable_op_determinism`, Keras desactiva `jit_compile` («Model doesn't support jit_compile=True»).
  - **La carga de datos no es el cuello de botella:** 0,4 s por época a 64 y 0,8 s a 112, con rotaciones.
  - **MobileNetV2 sale de la comparación:** era opcional, se quedó sin memoria en float32 tras 10 runs en el mismo proceso y no entrenó en mixed. El agotamiento de memoria tras muchos runs motiva `run_isolated`.
- **Presupuesto estimado** (con unas 80-90 épocas por run, en float32 determinista):
  - CNN propia a 64: unos 20 min por run.
  - CNN propia a 112: unos 55 min por run.
  - Arquitecturas conocidas: 1,5-2 h por run.
  - Se ajusta el plan: la criba de lr de las conocidas se hará con un tope de épocas corto.

### CHG-029: El proyecto pasa a Magerit (CeSViMa, UPM) con SLURM (2026-10-23)
No cambia el modelo ni el código de entrenamiento: cambia dónde y cómo se ejecuta. Resuelve ISS-015. Las normas del centro están en la guía oficial [R53], y las reglas generales para Claude, en `~/.claude/CLAUDE.md` (fuera del repositorio).
- **Entorno:** nodo de acceso `login3.hpc.lan` (CentOS 8, sin CUDA, 10 min de CPU por proceso [R53, "Descripción general"]). Los runs van por SLURM a las GPU de `standard-gpu`: A100, L40S o V100. La cuenta `y404` tiene acceso a `debug`, `debug-gpu`, `standard` y `standard-gpu`, y la QoS `standard` permite como máximo 8 GPU y 6 d 16 h (comprobado con `sacctmgr`).
- **`.venv`** recreado con el módulo `Python/3.13.5-GCCcore-14.3.0` y un `requirements.txt` nuevo, con las versiones de CHG-006 fijadas: TF 2.21.0, Keras 3.12.4, cuDNN 9.27, rasterio 1.4.4, scikit-learn 1.7.2, matplotlib 3.10.9, pandas 2.3.3 y nbclient 0.11.0. Además, numpy 2.5.4 y pyyaml. `activate` añade al `LD_LIBRARY_PATH` las librerías CUDA de pip, igual que en CHG-006. Comprobado en el nodo de acceso con un entorno vacío (`env -i`), sin el módulo cargado: importan TF, Keras, rasterio, sklearn, pandas, nbclient y yaml.
- **Datos:** `xview_recognition` es ahora un enlace simbólico a `/home/y404/PROJECT/xview_recognition`, el dataset del curso en solo lectura, para no gastar la cuota de 1 TB del grupo [R53]. `cache` es un enlace simbólico a `/home/y404/SCRATCH/y404034/image-recognition-cache` (permisos 700), porque la caché se regenera con `xview_data.load_cache` (CHG-007). En `.gitignore`, `xview_recognition/` y `cache/` pasan a `xview_recognition` y `cache`: el patrón con barra final no ignora un enlace simbólico.
- **`slurm/run.sbatch`:** `python <args>` dentro del `.venv` en `standard-gpu`, con 1 L40S, 8 CPU, 4 GB por CPU y 2 h; se ajusta desde la línea de `sbatch`. El log va a `experiments/logs/%x-%j.out` y empieza con el nodo, la GPU, el driver y el commit. Sirve tanto para `tools/run_notebook.py` como para `sweep.py`.
- **`slurm/gpu_check.sbatch`:** prueba de 10 min en `debug-gpu` que imprime las versiones, `nvidia-smi` y las GPU que ve TF, y cronometra una convolución. **Ejecutada:** trabajo `1344317`, COMPLETED en 26 s en `r2n2`; log en `experiments/logs/gpu_check-1344317.out`.
  - SLURM asignó una A100-PCIE-40GB con `--gres=gpu:1`. El driver es el 545.23.08 (CUDA 12.3).
  - TF 2.21.0 está compilado con CUDA 12.5.1 y las librerías de pip son de CUDA 12.9. Aun así, `list_physical_devices('GPU')` devuelve la GPU y 20 Conv2D 3×3 (64×224×224×3 → 64) tardan 0,61 s en `GPU:0`.
  - El aviso `Could not load symbol cuStreamGetGreenCtx` aparece porque ese símbolo no existe en el driver 12.3, y no impidió ejecutar en GPU. Funciona gracias a la compatibilidad entre versiones menores de CUDA 12 (NVIDIA, *CUDA Compatibility*).
  - Riesgo no comprobado: si algo compila PTX con el `ptxas` 12.9 de pip (XLA, `jit_compile`), el driver 12.3 podría rechazarlo. Ahora no aplica, porque `enable_op_determinism` desactiva `jit_compile` (DEC-018).
- **`tools/setup.sh`** ejecutado: el hook pre-commit y el textconv de notebooks vuelven a estar activos.
- **`CLAUDE.md`:** se reescribe la sección "Entorno" (Magerit, venv, SLURM, enlaces; WSL queda como antecedente) y la forma de ejecutar el notebook sin interfaz.
- **Comparabilidad con los runs de WSL (EXP-001..EXP-039):** con otra GPU y otro numpy no se espera reproducir los resultados bit a bit, porque `enable_op_determinism` solo garantiza el determinismo con el mismo hardware y software [R20]. Hay que comparar dentro de un mismo entorno, o medir la deriva con un run de referencia (p. ej. relanzar `EXP-035_shift2` con la semilla 1). Los tiempos por época de DEC-018 también quedan por volver a medir.
- **Run de referencia** (`sweep.py magerit_ref`): el run `CHG-029_ref_EXP-035_shift2` repite `EXP-035_shift2` (semilla 1) sin ningún cambio. Antes de lanzarlo se comprobó que su configuración, ya fusionada con `DEFAULT_CFG`, es idéntica clave a clave a la que `experiments.csv` guarda para `EXP-035_shift2`. Lo que se compara: mean recall, val acc y épocas frente a WSL (0,8159 / 0,7755, 70 épocas con la mejor en la 45, 365,5 s). Una diferencia del orden del σ entre semillas (~0,7 pp en EXP-035) se tomará como deriva tolerable. Es un umbral heurístico, sin base teórica. **Ejecutado:** trabajo `1344320` en `r2n2` con una A100, COMPLETED en 34 min 22 s; log en `experiments/logs/CHG-029_ref-1344320.out`; fila en `experiments.csv` (configuración idéntica a la de `EXP-035_shift2`, comprobado con `==` sobre el JSON).
  - **Resultado:** mean recall 0,8125 frente a 0,8159 (−0,34 pp), val acc 0,7808 frente a 0,7755 (+0,53 pp), min recall 0,371 frente a 0,330, val loss 0,676 frente a 0,696. Mejor época 62 de 87, frente a 45 de 70.
  - **Conclusión:** como se esperaba [R20], el run no coincide bit a bit (otra trayectoria de entrenamiento), pero las métricas quedan dentro del ruido entre semillas (σ ≈ 0,7 pp en EXP-035). **Los runs de Magerit se pueden comparar con los de WSL** al nivel de varias semillas. Para comparaciones finas, conviene que la base y la variante corran en el mismo entorno.
  - **Tiempos:** 4,17 s/época frente a 5,17 en la RTX 4050, solo ×1,24 más rápido: a 32 px y batch 128 domina la sobrecarga por paso, no el cómputo (ver CHG-007). Construir la caché tardó unos 27 min (de 12:52 a 13:19), frente a 43 s en WSL. Leer los 18 746 TIF uno a uno desde BeeGFS es lento, pero solo pasa una vez: la caché queda en SCRATCH. **Riesgo:** si SCRATCH se purga, el siguiente run vuelve a tardar ~30 min más.

### CHG-030: Reanálisis por val accuracy y fases nuevas de `sweep.py` (2026-10-23)
- **`tools/reselect_by_accuracy.py [fase ...]`:** para cada run, toma la época con la `val_accuracy` máxima del historial y la compara con la que se eligió al entrenar. Agrega por variante (el id sin `_seedN`), con media ± desviación entre semillas. Escribe `experiments/reselect_by_accuracy.csv` (por variante) y `experiments/reselect_by_accuracy_runs.csv` (por run). Resultados en DEC-019.
- **`sweep.py`:** `D3A_B4_128` es `D3_B4_128` con `monitor='val_accuracy'`, y `d3acc_32` lanza EXP-040..EXP-042. `d3acc_32_s1`, `_s2` y `_s3` lanzan una semilla cada una, para repartirlas en trabajos de SLURM distintos. Antes de lanzarlos se comprobó contra `experiments.csv` (configuraciones fusionadas con `DEFAULT_CFG`) que EXP-040 solo cambia `monitor` respecto a `EXP-032_bs128` y que EXP-042 solo cambia `augment` respecto a EXP-040.

### CHG-031: Cerrojo para escribir `experiments.csv` desde varios trabajos (2026-10-23)
Resuelve ISS-016. `experiment_utils.csv_lock()` crea `experiments.csv.lock` con `os.mkdir`, que es atómico en POSIX y también en BeeGFS. No se usa `flock` porque BeeGFS solo lo respeta entre nodos si el servidor lo activa. El cerrojo envuelve la lectura, la modificación y la escritura del CSV. La escritura va a `experiments.csv.tmp` y después se hace `os.replace`, así que el CSV nunca queda a medias. Un cerrojo con más de 10 min se considera abandonado. **Verificado:** con 8 procesos × 20 escrituras simultáneas sobre BeeGFS (`SCRATCH`) se obtienen 160 de 160 filas, dos veces. La primera versión perdía 20 filas: si el cerrojo se liberaba entre `mkdir` y `getmtime`, saltaba `FileNotFoundError` y el proceso moría. Se corrigió antes de usarla. No cambia ningún resultado.

### CHG-032: Caché segura con varios trabajos y fases a 112 px de `sweep.py` (2026-10-23)
- **`xview_data._build_cache`:** el temporal pasa a llamarse `<split>_<res>.npy.<host>-<pid>.tmp.npy`, uno por proceso, y se sigue terminando con `os.replace`, que es atómico. Si varios trabajos construyen la misma caché a la vez, todos producen los mismos bytes (es determinista: el mismo `area` resize sobre la caché de 224) y nadie ve nunca un archivo a medias. Resuelve el segundo riesgo de ISS-016. No cambia el contenido de ninguna caché.
- **`sweep.py`:** `D3A_FINAL32` (= configuración de EXP-042) y `D3A_FINAL112` (`D3_FINAL112` sin *logit adjustment*, con monitor `val_accuracy`). `d3acc_112` lanza EXP-043 y EXP-044 con `run_isolated`; `d3acc_112_s1`, `_s2` y `_s3` lanzan una semilla cada una.

### CHG-033: VGG16 con BatchNorm (`arch='vgg16_bn'`) (2026-10-23)
`architectures.vgg16_bn`: las 13 convoluciones de la configuración D de VGG [R41], igual que `keras.applications.VGG16` (anchuras 64-128-256-512-512, 3×3 `same`, ReLU, inicialización Glorot, MaxPool 2×2 después de cada bloque). Añade BatchNormalization después de cada convolución y quita el sesgo de las convoluciones, porque la β de la BN lo sustituye. La cabeza es GAP, como en las demás arquitecturas. `build_model` la acepta como `arch='vgg16_bn'`, y `sweep.d3acc_vgg_bn` (`_s1`..`_s3`) lanza EXP-045. **Verificado:** las 13 convoluciones coinciden con las de VGG16 en filtros, kernel, padding e inicialización, y solo difieren en `use_bias`. Tiene 13 BN y 5 MaxPool, y 14,73 M de parámetros frente a 14,72 M.

### CHG-034: El notebook entregable pasa a la CNN propia a 112 px (entrega 3) (2026-10-24)
`xview_recognition.ipynb` mantiene su estructura, igual que en CHG-010: mismas secciones y celdas, en el mismo orden, y la única celda nueva es una tabla. Pasa de entrenar la ffNN de la entrega 2 (EXP-021) a la CNN propia de **EXP-043** (semilla 1), elegida por el usuario de entre los empatados de EXP-043..EXP-045: empata con las arquitecturas conocidas, es la más ligera (4,7 M de parámetros) y la más estable entre semillas.
- **Caché:** `RES = 112`.
- **Modelo:** `Rescaling → 5 × [2 × (Conv 3×3 sin sesgo, He → BN → LeakyReLU 0,3) → MaxPool] → GAP → Dense(13)`, escrito con capas de Keras, igual que `architectures.custom_cnn`. Lleva `keras.utils.set_random_seed(1)` justo antes de construir el modelo, como `run_experiment`.
- **Optimizador:** Adam con lr 1,8e-3 (batch 64).
- **Callbacks:** vigilan `val_accuracy` (DEC-019), y `EpochMetrics` valida en lotes de 128, como `eval_batch_size` en el barrido.
- **Datos de entrenamiento:** batch 64, augmentation `rot90` + `shift7`.
- **Tracking:** `EXP_ID = 'EXP-043'`; la mejor época se elige por `val_accuracy`, y `config.json` lo registra.
- **Markdown:** se actualizan las celdas del modelo, los callbacks y los cambios de entrenamiento, con las referencias a EXP-029..EXP-045 y DEC-019.
- **Resumen:** tres filas nuevas (3-1..3-3) en la tabla de progreso, comprobadas contra `experiments.csv`. Una celda nueva calcula desde `experiments.csv` la comparación con VGG16-BN, ResNet50, InceptionV3 y VGG16, sin cifras escritas a mano.
- **Primera ejecución** (trabajo `1344939`, L40S, `experiments/logs/EXP-043_nb-1344939.out`):
  - **El entrenamiento reproduce exactamente `EXP-043_cnn112`:** 88 épocas con la mejor en la 63, val acc 0,7968, mean recall 0,7994. El `history.csv` del run `EXP-043_20261024-002748` coincide época a época con el del barrido (diferencia máxima de val accuracy 6·10⁻¹⁷ y de loss 2·10⁻¹⁶, puro redondeo). Ha tardado 1 175 s, frente a 1 166.
  - **El trabajo falló después, en la celda de la tabla de progreso** (ISS-017: falta `jinja2`). El notebook no se sobrescribió (`run_notebook.py` solo escribe al terminar), así que sus salidas siguen siendo las de la ejecución interactiva del usuario (celdas 1-12). Ya se escribieron la fila de `runs.csv` y `experiments/runs/EXP-043_20261024-002748/`.
- **Segunda ejecución** (trabajo `1345000`, L40S, COMPLETED en 23 min, `experiments/logs/EXP-043_nb-1345000.out`):
  - El notebook se ejecuta completo, sin errores en ninguna celda, y `run_notebook.py` escribe las salidas en `xview_recognition.ipynb`.
  - Vuelve a reproducir `EXP-043_cnn112`: mejor época 63 de 88, val acc 0,7968, mean recall 0,7994. Es el run `EXP-043_20261024-010622`, última fila de EXP-043 en `runs.csv`.
  - Construir `cache/test_224.npy` y `cache/test_112.npy` desde los 2 365 TIF de test tardó 199 s.
  - `prediction.json` (no versionado) tiene las 2 365 predicciones de test. Las clases más predichas son Small car (494), Building (403) y Motorboat (342).

### CHG-035: TTA con desplazamientos, bagging (`bootstrap`) y sus fases en `sweep.py` (2026-10-24)
- **`tools/ensemble_eval.py`:** nuevo modo `--tta rot90_shiftK`, que promedia 4 rotaciones × 5 posiciones (centro y ±K px en cada eje, con borde reflejado como la augmentation `shiftK` del entrenamiento). Nueva opción `--no-train`, que no predice el train porque con 20 vistas es lo lento. `main()` devuelve el resultado. Verificado con un array de prueba: desplazar +2 filas da la fila 2 del original.
- **`experiment_utils`:** clave nueva `bootstrap` (False por defecto). Si es True, `run_experiment` entrena con N índices de train tomados con reemplazo, con un generador propio (`default_rng([seed, 2])`) para no alterar la secuencia aleatoria del resto del run. La métrica final de train se calcula ahora siempre sobre el train completo (`data['train']`), y no sobre los índices de entrenamiento. Sin bootstrap son los mismos, así que los runs anteriores no cambian; con bootstrap, así la brecha train-val es comparable. Verificado: las muestras de las semillas 1-3 tienen 63,1 / 63,4 / 63,7 % de imágenes únicas (lo esperado, 1 − 1/e = 63,2 %) y ninguna toca validación.
- **`sweep.py`:** `d3acc_bag` (`_s1`..`_s3`) lanza EXP-047. `eval_tta_cnn112` lanza EXP-046 y `eval_bag_cnn112` evalúa el ensemble de EXP-047. Comprobado contra `experiments.csv`: EXP-047 solo cambia `bootstrap` respecto a `EXP-043_cnn112`.

### CHG-036: El notebook predice con test-time augmentation (EXP-046) (2026-10-24)
Decisión del usuario, opción (a): un solo modelo con TTA, sin pasar a un ensemble.
- **`experiment_utils`:** `shifted` y `predict_tta` (CHG-035) pasan de `tools/ensemble_eval.py` a `experiment_utils`, para que el notebook las use. `ensemble_eval` las importa de ahí, sin cambiar su comportamiento: comprobado con un modelo de prueba.
- **`xview_recognition.ipynb`:**
  - La predicción de validación (celda 23) y la de test (celda 32) usan `predict_tta(..., 'rot90_shift4')`: la media de 4 rotaciones × 5 posiciones.
  - El markdown de "Validation" lo explica.
  - `EXP_ID = 'EXP-046'` (modelo de EXP-043 + TTA), y `config.json` guarda `tta`.
  - Nueva fila 3-4 en la tabla de progreso: 0,819 ± 0,004 / 0,808 ± 0,005, las medias de las 3 semillas en `ensembles/EXP-046_rot90_shift4_*`.
  - El entrenamiento no cambia.
- **Ejecutado** (trabajo `1349166`, L40S, `experiments/logs/EXP-046_nb-1349166.out`, run `EXP-046_20261026-174926`):
  - Sin errores. El entrenamiento es el de EXP-043: mejor época 63 de 88, con val acc sin TTA de 0,7968 en el log de `fit`.
  - **Con TTA, val acc 0,8059, mean recall 0,8170, mean precision 0,8347 y min recall 0,430.** Es exactamente lo que dio `EXP-046_rot90_shift4_EXP-043_cnn112`.
  - La predicción con 20 vistas tarda 14 s en validación y 17 s en test.
  - `prediction.json` (no versionado) tiene las 2 365 predicciones de test, hechas con TTA.
  - **Nota del challenge con este envío** (dato del usuario, 2026-10-27): **test accuracy 78,65 %**, precision 78,29 %, recall 76,73 %, frente a 80,59 / 83,47 / 81,70 en validación. El primero del challenge tiene 82,16 / 82,72 / 80,14. La diferencia de ~2 pp entre validación y test es mayor que el error típico de cada medida (~0,9 pp con ~2 000 imágenes). Causas probables: el sesgo de selección sobre una validación muy reutilizada y, como hipótesis, otra distribución de clases en el test (DEC-020; no se usa para decidir).
  - `prediction.zip`, para subir a la competición, contiene solo ese `prediction.json`: 2 365 imágenes con ids únicos y las 13 categorías válidas, comprobado. Tampoco se versiona: se añade a `.gitignore`.

### CHG-037: Evaluación del ensemble heterogéneo en `sweep.py` (2026-10-27)
`sweep.eval_hetero_ensemble` (EXP-048):
- Cada uno de los 12 modelos predice validación y test una sola vez, sin y con TTA. Sus probabilidades se guardan en `experiments/ensembles/EXP-048_probs/<run>.npz`, y si un `.npz` ya existe se salta: un trabajo cortado por tiempo se puede relanzar.
- Después calcula, solo en validación, el candidato (12 modelos) y los diagnósticos (cada arquitectura sola, y el ensemble sin cada arquitectura). Escribe `experiments/ensembles/EXP-048.json`.
- Usa `predict_tta` de `experiment_utils` (CHG-036).

### CHG-038: Especialistas con clases agrupadas y combinación con el general (2026-10-27)
- **`experiment_utils`:**
  - Clave `class_map` (None por defecto) y `CLASS_GROUPS['vehicles5']`. `group_labels` convierte las 13 etiquetas en Small car, Truck, Bus, Dump truck y Other.
  - `run_experiment` entrena con esas etiquetas, con las mismas imágenes y el mismo split.
  - El número de clases deja de estar fijo en 13: `build_model(..., n_classes)`, `CachedSequence(..., n_classes)`, `class_weights(..., n_classes)`, el prior del logit adjustment, y `classification_metrics`, que lo toma de la salida.
  - El history guarda los nombres de clase reales.
  - Para los runs de 13 clases no cambia nada. Comprobado: los recuentos agrupados son 3 324 / 2 210 / 1 768 / 1 236 / 10 208 y el modelo sale con 5 clases.
- **`sweep.py`:**
  - `SPEC_ARCHS` (la receta de cada arquitectura a 112 px) y `d3acc_spec_<arch>`, que lanza las 3 semillas de una arquitectura.
  - `eval_specialists` predice con los 12 especialistas, con y sin TTA, y guarda `EXP-049_probs/`; se puede reanudar.
- **`tools/specialist_combine.py`:** las variantes (a)-(c) de EXP-050, con métricas solo en validación y `--submission {b,c}` para generar el envío.
  - Verificado con un especialista simulado que copia al general: (b) reproduce (a) hasta 2·10⁻⁸ y la capa aprendida da pesos ≈ 0.
  - Con un especialista simulado informativo, la capa aprende pesos de 0,6-0,7 y sube la accuracy.

### CHG-039: Entrenamiento con train + validación y schedule de bajadas fijas (2026-10-27)
- **`experiment_utils`:**
  - Claves nuevas `train_on_all` (False por defecto) y `lr_drops`, y schedule `'drops'`: la lr se multiplica por `rlr_factor` desde cada época de `lr_drops`, contadas desde 1.
  - Con `train_on_all`, el conjunto de entrenamiento es train + validación; no hay EarlyStopping ni ReduceLROnPlateau, y ModelCheckpoint guarda cada época, de modo que se queda la última.
  - Sin `train_on_all`, todo queda igual.
  - Verificado con una ffNN mínima redirigida al scratchpad: 3 épocas fijas, modelo final guardado, lr 1e-3 → 1e-4 en la época 3.
- **`sweep.py`:**
  - `full_cfg(ref)` toma la configuración de `ref` desde `experiments.csv`, y su mejor época y sus bajadas de lr desde su history.
  - `d3acc_full_s1`..`_s3` entrenan los 4 modelos de una semilla.
  - `submit_full` predice el test con los 12 modelos y TTA y escribe `submissions/EXP-051/prediction.zip`, sin analizar las predicciones.

---

### CHG-040: Infraestructura de transfer learning (2026-10-28)
No cambia ningún run anterior: todas las claves nuevas tienen como valor por defecto el comportamiento de antes.
- **`architectures.py`:**
  - `KNOWN` incluye además DenseNet121 [R67], EfficientNetV2-S [R68] y ConvNeXt-T [R69].
  - `known(..., weights, bn_mode)`: con `weights='imagenet'` antepone `ChannelAffine`, que reproduce el `preprocess_input` de cada módulo sobre píxeles en [0, 255] ('caffe': BGR y la media de ImageNet restada; 'tf': [−1, 1]; 'torch': media y desviación de ImageNet). EfficientNetV2 y ConvNeXt ya traen la suya dentro. Verificado en el nodo de acceso: diferencia máxima con el oficial de 0 (VGG16, ResNet50), 1,2e-7 (InceptionV3) y 4,8e-7 (DenseNet121).
  - `ChannelAffine` es una capa registrada (`xview>ChannelAffine`), así que los `.keras` se cargan sin `safe_mode=False`.
  - `HUB`: ViT-B/16 [R61] y DINOv2-B [R63] de keras-hub, siempre preentrenados. La feature es el token de clase de la última capa.
  - `bn_mode='frozen'` llama a la base con `training=False`: la BatchNorm conserva las estadísticas de ImageNet aunque se hagan fine-tuning de sus pesos (guía de transfer learning de Keras [R70]). Con `'train'` se adaptan al dominio nuevo, que es la idea de AdaBN [R66]. Es un factor que se probará, no una decisión.
  - `backbone_of(model)` devuelve la base anidada.
- **`experiment_utils.py`:** claves nuevas `weights`, `freeze` (solo se entrena la cabeza), `bn_mode` e `init_from` (inicializa con los pesos de otro run: la segunda fase de LP-FT [R60]).
- **Entorno:**
  - `keras-hub==0.25.1` en el venv. Es la última versión compatible con Keras 3.12.4: la 0.32 obligaba a pasar a Keras 3.15.1, y se descartó para no romper la comparabilidad con CHG-006. Trae `tensorflow-text==2.21.1`. `pip check` sin conflictos.
  - Pesos de ImageNet de las 6 arquitecturas en `~/.keras/models` (444 MB).
  - Presets de ViT-B/16, CLIP ViT-B/16 y DINOv2-B en `SCRATCH/y404034/kagglehub` (1,6 GB, se pueden volver a descargar), descargados desde el nodo de acceso. No se da por hecho que los nodos de cómputo tengan internet.
- **`tools/tl_smoke.py`:** prueba rápida en GPU de cada backbone (normalización, pesos cargados frente a aleatorios, paso de entrenamiento congelado y sin congelar con determinismo, `.keras` guardado y cargado, tiempo por paso para estimar el coste por época).
  - **Primer intento (1350736):** falló en los 8 por dos bugs, que se corrigieron: el test leía la salida de la base anidada fuera del grafo (KeyError de Keras 3), y la carpeta del preset chocaba con los marcadores `N.complete` de kagglehub (`architectures.preset_path`).
  - **Segundo intento (1350740, A100):** los 8 pasan. Normalización igual a la oficial; base congelada sin cambios tras un paso; `.keras` guardado y cargado con las mismas predicciones (DINOv2: 1,1e-4).
  - **Coste estimado por época** (16 871 imágenes, batch 64, 224 px, en A100; en L40S, la CNN de la entrega 3 iba 2,2 veces más rápida): VGG16 37 s, InceptionV3 44 s, ResNet50 54 s, DenseNet121 76 s, EfficientNetV2-S 81 s, ViT-B/16 92 s, DINOv2-B 116 s, ConvNeXt-T 131 s.
- **DINOv3 (añadido el 2026-10-28):** `HUB` incluye `dinov3_l_web` (LVD-1689M) y `dinov3_l_sat` (SAT-493M), dos ViT-L/16 de 303 M de parámetros con la misma arquitectura [R75]. La normalización de todos los presets de `HUB` se lee ahora de su `image_converter.json`: la versión de satélite tiene media y desviación propias. Están en la lista final de EXP-052. Aún no se ha probado su fine-tuning.
- **Herramientas de exploración:** `tools/layer_probe.py` (EXP-052), `tools/scale_fingerprint.py` (EXP-053) y `tools/clip_zeroshot.py` (EXP-054).

### CHG-041: BatchNorm congelada con `trainable=False` (2026-10-28)
- Resuelve ISS-021. Con `bn_mode='frozen'`, `_call_backbone` pone `trainable=False` en todas las `BatchNormalization` del backbone antes de llamarlo. En Keras 3 eso las pone en modo inferencia (estadísticas de ImageNet) y congela también gamma y beta, como en la guía de Keras [R70]. Comprobado en CPU con ResNet50 a 64 px: tras un paso de entrenamiento no cambian ni las medias móviles ni gamma (con `'train'`, sí), y los pesos entrenables bajan de 214 a 108.
- `sweep.py d4_bnfrozen` usa un id nuevo (`EXP-057_resnet50_bnfrozen_fix`) para no pisar la fila inválida.

### CHG-042: Stochastic depth en los ViT y ensembles con varias resoluciones (2026-10-28)
- `drop_path` en `DEFAULT_CFG` (0 por defecto, sin cambio en los runs anteriores): `architectures.hub` lo pasa como `drop_path_rate` a la configuración del backbone de keras-hub, que lo reparte linealmente entre 0 y ese valor a lo largo de los bloques [R76]. Comprobado en CPU sin pesos: DINOv3-L con 0,2 crea 23 capas `DINOV3DropPath` (el primer bloque tiene tasa 0).
- `tools/ensemble_eval.py`: cada miembro lee la caché de su propia resolución (112 px las CNN, 224 px los ViT). El split no depende de la resolución (`split_indices` solo usa las etiquetas), así que las predicciones se pueden promediar.
- `sweep.py`: `d4_vit_lr` (EXP-061), `d4_vit_dp` (EXP-062) y `eval_d4_ensembles` (EXP-063).

### CHG-043: Drop path correcto para DINOv2 / DINOv3 (2026-10-28)
- Resuelve ISS-022. `architectures.py` sustituye `build` y `call` de `DINOV2DropPath` y `DINOV3DropPath` (parche en el proyecto; el paquete instalado no se toca). La forma del ruido es `(batch dinámico, 1, 1)` y la máscara es `floor(keep + U[0, 1))`, escalada por 1 / keep [R76]. Hay un `SeedGenerator` por capa, sembrado por `keras.utils.set_random_seed`.
- Comprobado en CPU dentro de un `tf.function` con tasa 0,5: salidas solo 0 o 2, el 52,4 % de las muestras se anulan, y en inferencia la capa es la identidad.

### CHG-044: Envío del test generalizado (2026-10-28)
- `sweep.py`: la predicción del test y el zip de `submit_full` (EXP-051) pasan a `_submit(exp_id, runs, res, tta)`, que también usa `submit_d4` (EXP-065). Para EXP-051 hace lo mismo que antes: mismos modelos, TTA `rot90_shift4`, mismo formato y mismas rutas.
- Funciones nuevas: `d4_bag_s1..s3` y `eval_d4_bag` (EXP-064), `d4_full_s1..s3` y `submit_d4` (EXP-065).

### CHG-045: Validación cruzada de 5 folds, OOF y pesos solos (2026-10-29)
- `tools/make_folds.py` → `experiments/folds_5.json` (versionado): `StratifiedKFold(5, shuffle=True, random_state=2026)` sobre las 18 746 imágenes, en el orden de `load_train_annotations`. Folds de 3 749-3 750 imágenes, 22-23 Helipad cada uno. El script se niega a sobrescribir el archivo.
- `experiment_utils.py`, claves nuevas con valores por defecto que dejan igual los runs anteriores:
  - `fold` (None = el split 90/10 de siempre; k = el fold k es la validación). `get_data(res, stratify, fold)`.
  - `save` ('keras' = como antes; 'weights' = `.weights.h5`, ~1,2 GB en vez de ~4,6 GB por DINOv3-L, porque no guarda el estado del optimizador).
  - Con `fold`, las probabilidades de validación de la época elegida → `experiments/oof/<run>_probs.npy` e `_idx.npy`.
  - El historial guarda `slurm` (job id, nodo, GPU).
  - La caché de 448 px también se abre con memmap (`res >= 224`; antes `== 224`, sin efecto en los runs anteriores).
- `tools/cv_eval.py`:
  - métricas OOF y por fold;
  - IC al 95 % por bootstrap de imágenes (2 000 remuestreos) [R78];
  - matriz de confusión en CSV y PNG (`experiments/cv/`);
  - comparación pareada: diferencia por fold, folds que mejoran, IC bootstrap pareado de la diferencia OOF;
  - la regla de decisión de DEC-023. `PRIMARY = 'acc'`.
- `sweep.py`: `cv_runs(prefix, ...)` (5 runs `<prefix>_f1..f5`, config completa en `experiments/configs/<prefix>.json`) y `cv66_f1..f5`.
- Probado en CPU: `cv_eval` con OOF sintéticas, y un run mínimo (CNN de 32 px, 1 época, fold 3) con salidas redirigidas al scratchpad. Escribe `T_f3.weights.h5` y las OOF (3 749 × 13), sin intersección entre train y validación.

### CHG-046: Receta de fine-tuning del ViT (2026-10-29)
- `experiment_utils.py`, todo detrás de claves nuevas que los runs anteriores no usan:
  - `LayerwiseAdamW` (optimizador `adamw_llrd`, claves `llrd`, `ema`, `grad_accum`):
    - lr por variable igual a lr × llrd^(último bloque − bloque), dentro de `update_step`;
    - el bloque sale de la ruta `encoder/layers_i/`; los embeddings cuentan como el bloque 0; la norma final y la cabeza, como el último;
    - weight decay desacoplado con la misma lr escalada;
    - `no_decay` = variables 1-D + tokens (`cls_token`, `register_tokens`, `mask_token`, `position_embedding`);
    - escribe en el log las escalas por bloque y la lista de variables sin decay;
    - se detiene con un error si con llrd ≠ 1 no encuentra bloques.
  - `EMASwap`: primer callback; pone los pesos EMA antes de `EpochMetrics` y `ModelCheckpoint` y devuelve los de entrenamiento al empezar la época siguiente. El intercambio es exacto, con copia. `keras.callbacks.SwapEMAWeights` intercambia con sumas y pierde bits, y no prevé una validación propia.
  - `StepWarmupCosine` (schedule `warmup_cosine_step`): warmup lineal por paso + coseno a 0. `EpochLR` no actúa con este schedule.
  - `mix='mixup_cutmix'` con `mix_prob` y `cutmix_alpha`: los runs con `mix` = 'mixup' o 'cutmix' consumen el RNG igual que antes.
- `tools/test_d5_recipe.py`, sobre un DINOv3 aleatorio de 4 bloques en CPU. Pasan los 6 tests:
  - **LLRD:** |actualización| / lr por bloque = 0,614 / 0,722 / 0,850 / 1,000, y 1,000 en la cabeza. Razón entre bloques consecutivos: 0,85 exacta.
  - **Weight decay:** las 55 variables 1-D y los 3 tokens no cambian con gradiente 0; las demás cambian exactamente −lr·escala·wd·w.
  - **EMA:** accuracy 0,2422 con los pesos de entrenamiento frente a 0,2402 con los EMA; los de entrenamiento se restauran bit a bit.
  - **Mix:** se mezcla el 45 % de los batches y las etiquetas suman 1.
  - **DropPath:** el parche de ISS-022 sigue activo.
  - **Schedule:** pico 5e-5 al final de la época 2 y ~0 al final.
- `sweep.py`: `D5_VIT` y `cv67_f1..f5`.

### CHG-047: Entrada a 448 px, sondeo de memoria, ajustes post-hoc y envío desde los folds (2026-10-29)
- `experiment_utils.py`:
  - clave `input_res` (EXP-068): reescalado bicúbico dentro del modelo, en GPU y recortado a [0, 255], antes de la normalización del backbone. La caché, las aumentaciones (desplazamientos de 7 px a 224, es decir, 14 px a 448) y los datos siguen a 224. Así no hace falta una caché de 11 GB a 448, y lo único que cambia es la resolución que ve la red.
  - Con `grad_accum`, la EMA usa decay^(1/accum). Keras actualiza la EMA en cada micro-paso, incluidos los que no cambian los pesos, así que se mantiene el horizonte de ~1 000 actualizaciones reales.
  - Conocido y sin corregir: con acumulación, la corrección de sesgo de Adam de Keras cuenta micro-pasos, lo que amortigua solo las primeras actualizaciones.
- `tools/probe_448.py`: memoria pico y s/paso de DINOv3-L con la receta de EXP-067 a 224 (batch 32) y a 448 (batch 32 / 16 / 8 con acumulación hasta 32). Cada configuración corre en un proceso aparte, para que un OOM no afecte a la siguiente.
- `tools/cv_ensemble.py` (fase 6):
  - EXP-071: peso w ∈ {0; 0,1; …; 1} del promedio de probabilidades OOF;
  - EXP-072: ajuste de logits log p − τ·log prior, τ ∈ {0; 0,05; …; 1}. Con la métrica principal `acc`, solo se acepta un τ que no baje la accuracy OOF; los empates se resuelven por mean recall [R51].
  - Probado con OOF sintéticas.
- `sweep.py`:
  - `cv_test_probs(prefix)`: media de las probabilidades de test de los 5 modelos de los folds, reconstruidos desde `experiments/configs/<prefix>.json` y su `.weights.h5`;
  - `submit_cv(exp_id, prefixes, w, tau)` (EXP-073): mismo formato de zip que EXP-065. Es código nuevo; `_submit` no se toca.

### CHG-049: Informe y slides conjuntos de las entregas 3 y 4, y ampliación de las herramientas de informes (2026-11-06)
- **Qué:** `reports/delivery_03_04/` (DEC-021) con `delivery.yaml`, `figure_specs.yaml`, `drafts/` y `review_notes.md`; `make bundle D=03_04` da 0 errores. Informe de ~9,3 páginas estimadas (el usuario pidió 8-10) y slides de 9 frames de contenido con 9,8 min de notas (presentación de 10 min).
- **Historia:** ffNN de la entrega 2 (0,643) → CNN propia (convolución, resolución × profundidad, desplazamientos) → arquitecturas conocidas desde cero, empatadas hacia 0,80 → TTA y ensemble (envío de la entrega 3, test 81,65 %) → espectro de transferencia → fine-tuning → DINOv3-L con stochastic depth (0,857; envío EXP-065, test 85,20 %). El TL llega hasta la entrega 4; la entrega 5 queda fuera (decisión del usuario).
- **7 figuras**, todas nuevas o redibujadas: `progress`, `res_depth`, `scratch_archs`, `transfer_spectrum`, `convergence`, `per_class_recall` y `confusion` (del ensemble enviado, DEC-012).
- **Cambios en `scripts/`**, todos opcionales; las entregas 1 y 2 regeneran exactamente igual que antes de tocarlos (comprobado comparando `generated/` y las figuras):
  - `build_results.py`:
    - `json_values` (un número de cualquier json de `experiments/` por ruta con puntos);
    - `constants` (cifras de fuera de `experiments/`, como las notas del challenge, con `source` obligatorio);
    - `run_scope` (ISS-025) y `seed-noise-acc-pp`;
    - `confusion_ensemble`;
    - ensembles sin métricas de train;
    - modelo final de una sola semilla.
  - `build_figures.py`:
    - tipo nuevo `transfer_spectrum` (desde cero / sonda lineal / fine-tuning por backbone);
    - `confusion` y `per_class_recall` desde un ensemble;
    - `progress` con nombres de paso, separadores y etiquetas de accuracy;
    - `group_sweep` con varios `exp_id`, grupos de tipo lista, métrica de accuracy y media de semillas;
    - leyenda arriba en `per_class_recall`.
- **Pendiente** (`review_notes.md`): el notebook de la entrega 4 debe reproducir el modelo de EXP-065; compilar en Overleaf.

### CHG-048: Borrado de los pesos que ya no se necesitan (2026-10-29)
- **Por qué:** `experiments/models/` ocupaba 135,6 GB de la cuota de 1 TB del grupo, que no tiene copia de seguridad. Los pesos no se versionan (DEC-003). A petición del usuario («borra los pesos de los modelos que no tengan sentido mantener»).
- **Borrados (17 ficheros, 65 GB):**
  - EXP-066 f1-f5: línea base superada por EXP-067; quedan su OOF, sus historias y `cv/`.
  - EXP-068 f1: descartado; quedan su OOF y su historia.
  - EXP-070 f1-f5: no entra en el envío (EXP-071, w = 1); queda su OOF.
  - EXP-064 (3 miembros): el ensemble de validación de la entrega 4; quedan sus métricas y matrices de confusión en `history/` y `ensembles/EXP-064_ens_bag.json`. El modelo enviado es EXP-065.
  - EXP-060 `dinov3_l_sat` / `dinov3_l_web` y EXP-061: exploración de la entrega 4, con resultados en `history/`.
- **Se conservan (62 GB):**
  - EXP-067 f1-f5: modelo del envío EXP-073.
  - EXP-065 (3): envío de la entrega 4.
  - EXP-051: envío de la entrega 3.
  - EXP-062: el mejor ViT único validado en el split 90/10, para análisis del informe conjunto (IDEA-028).
  - Todos los modelos de menos de 1,5 GB (CNN propias, VGG, ResNet, Inception, ViT-B, DINOv2-B de EXP-060).
- **Consecuencia:** los runs borrados ya no se pueden reevaluar sin reentrenarlos (sus configs siguen en `history/` y `configs/`). Ningún código vigente los carga: `ensemble_eval.py` y los `_submit` de `sweep.py` solo los usaban para EXP-048, EXP-050, EXP-051 y EXP-063-065.

### CHG-050: Opción `cutmix_share`, combinación de envíos guardados y `cv80` (2026-11-06)
- **Qué:**
  - `experiment_utils.py`: clave `cutmix_share` (por defecto 0,5) para `mix='mixup_cutmix'`: fracción de los batches mezclados que usan CutMix. **Con 0,5 el comportamiento es idéntico al de EXP-067**: se comprobó con datos sintéticos que los batches y las etiquetas generados son iguales byte a byte a los del código anterior. Con 0, todos los batches mezclados usan MixUp.
  - `tools/combine_submissions.py`: media ponderada (por número de modelos) de las probabilidades de test ya guardadas en `experiments/ensembles/`, y zip en el formato de EXP-065. Solo CPU; no lee ni analiza nada del test salvo para escribir el zip (DEC-020).
  - `sweep.py`: `cv80` / `cv80_f1..f5` (EXP-080).
- **Por qué:** pasos 1 y 2 del plan del usuario (2026-11-06): EXP-079 y EXP-080.
- **Efecto en runs anteriores:** ninguno (valor por defecto = comportamiento anterior).

### CHG-051: Entrenamiento con todos los datos y predicción de modelos de solo pesos (2026-11-07)
- **Qué:** `sweep.py`: `full81` / `full81_s1..s3` (EXP-081: receta `D5_VIT` con `train_on_all`, pesos solo), `full_test_probs` (reconstruye cada modelo desde su `config` de `experiments.csv` y carga sus `.weights.h5`, como `cv_test_probs` hace con los folds) y `sub81` (guarda las probabilidades de test de EXP-081; el zip lo hace `tools/combine_submissions.py`, CHG-050).
- **Por qué:** paso 3 del plan del usuario. Desde CHG-045 los ViT guardan solo los pesos, así que `_submit` (que carga `.keras`) no sirve para ellos.
- **Efecto en runs anteriores:** ninguno.

### CHG-052: Frame y párrafo de top-2 en el informe y las slides de las entregas 3 y 4 (2026-11-07)
- **Qué:**
  - `tools/topk_analysis.py`: top-1/2/3 con IC bootstrap, errores con la clase correcta 2.ª, márgenes y pares, desde las probabilidades OOF de un modelo de 5 folds (EXP-082).
  - `scripts/build_figures.py`: tipo `topk_recall` (barras apiladas por clase: top-1 + ganancia de la 2.ª opción), leído de ese JSON.
  - `reports/delivery_03_04/`: figura `topk_recall` en `figure_specs.yaml`, 18 macros `topk-*` en `delivery.yaml` (`json_values`), un frame nuevo en `slides_05_final.tex` entre el modelo final y la matriz de confusión (que sigue justo antes de las conclusiones, DEC-012) y un párrafo con la figura en `report_05_final.tex`. La nota del frame de la matriz se acorta (0,8 → 0,5 min) porque el frame nuevo ya cuenta los pares.
- **Por qué:** petición del usuario: mencionar la top-2 y cómo se equivoca el modelo, sin rehacer el informe.
- **Verificación:** `make bundle D=03_04`: 0 errores; slides 10 frames de contenido y 10,1 min de notas; informe ~10,0 páginas estimadas (aviso esperado, el usuario pidió 8-10). Mismo orden de figuras en informe y slides.
- **Efecto en runs anteriores:** ninguno. Entregas 1 y 2: el tipo de figura nuevo no cambia los existentes.

### CHG-052: Cribado en un subconjunto de folds y variantes de la receta (2026-11-08)
- **Qué:**
  - `tools/cv_eval.py screen <folds> <base> <candidatas…>`: diferencia pareada de cada candidata frente a la base, solo en las imágenes de los folds indicados, con IC bootstrap pareado. No da veredicto: la regla de promoción está en la bitácora (EXP-084). Comprobado con EXP-066 y EXP-080 frente a EXP-067 en los folds 1-2: las diferencias por fold coinciden con las de `compare`.
  - `sweep.py`: `cv83` / `cv83_f1..f5` (EXP-083) y `scr84` / `scr84_<variante>_f<k>` con el diccionario `SCREEN84` (EXP-084). Se comprobó que cada configuración difiere de `D5_VIT` exactamente en el factor declarado.
- **Por qué:** IDEA-039 e IDEA-040, aprobadas por el usuario el 2026-11-08.
- **Efecto en runs anteriores:** ninguno.

### CHG-053: Opción `vit_pool` para la entrada de la cabeza de los ViT (2026-11-09)
- **Qué:** `architectures.hub(..., pool)` y la clave `vit_pool` de `DEFAULT_CFG` ('cls' por defecto, el comportamiento anterior; 'cls_mean': token CLS concatenado con la media de los tokens de parche, sin los de registro, que se leen de `num_register_tokens` del backbone de keras-hub). `sweep.py`: variante `clsmean` en `SCREEN84` (EXP-084).
- **Comprobación:** construido en CPU sin entrenar: con 'cls', mismo número de parámetros que EXP-067 (303 142 925); con 'cls_mean', cabeza de 2 048 × 13. Los trabajos de EXP-083/084 que ya estaban en cola usan el valor por defecto, sin cambios. Las configuraciones guardadas sin esta clave se reconstruyen con 'cls'.
- **Por qué:** IDEA-041.

### CHG-054: Notebooks de las fases 4 y 5 para la entrega final (2026-12-29)
- **Qué:** `xview_recognition_d4.ipynb` (EXP-065) y `xview_recognition_d5.ipynb` (EXP-081_mix), con la estructura del notebook del profesor (Training / Validation / Testing) y sus métricas y matriz de confusión.
  - Con `TRAIN = True` entrenan con el mismo código (`sweep.d4_bag`/`d4_full`; `sweep.cv67`/`full81`).
  - Por defecto reutilizan los runs guardados. Muestran las curvas de `experiments/history/` y la validación:
    - **fase 4:** la del ensemble EXP-064 guardada en `experiments/ensembles/EXP-064_ens_bag.json` (sus pesos no se conservaron);
    - **fase 5:** la OOF de la receta EXP-067, recalculada con `cv_eval.load_oof` / `summarize` desde las predicciones guardadas.
  - Recalculan en la GPU la predicción de test de las redes enviadas: 3 de EXP-065 en la fase 4; 3 de EXP-081 + 3 de EXP-065 con peso 1/2 y 1/2 en la fase 5.
  - Escriben `submissions/notebook_d4|d5/prediction.zip` y la concordancia con el zip enviado a Codabench.
- **Por qué:** el enunciado de la entrega final pide un notebook por fase con la implementación y los resultados del mejor modelo de cada fase (DEC-014 de `../image-detection`). Los modelos enviados en las fases 4 y 5 se entrenaron con train + validación, así que su validación es la de su contraparte sin reentrenar: EXP-064 en la fase 4 y la OOF de EXP-067 en la fase 5.
- **Ejecución:** trabajos 1442483 (fase 4) y 1442484 (fase 5), `standard-gpu`, L40S. **Criterio:** concordancia ≈ 100 % con `submissions/EXP-065/` y `submissions/EXP-081_mix/`.

### CHG-055: Notebooks de entrega sin referencias a la bitácora (2026-12-29)
- **Qué:** en `xview_recognition_d4.ipynb` y `xview_recognition_d5.ipynb`, y en las copias de las fases 1-3 de `../image-detection/final_delivery/notebooks/`, ni el texto ni los comentarios, los títulos de las figuras o los mensajes citan IDs de la bitácora (EXP, CHG, ISS, DEC) ni `LOGBOOK.md`. Cada decisión se explica en el propio texto.
  - **Fases 4 y 5:**
    - se quita `EXP_ID`, que ninguna celda usaba;
    - los nombres de los runs guardados quedan en una sola celda de configuración, porque son los nombres de los ficheros que se cargan (`BAG_RUNS`, `FULL_RUNS`, `VAL_RESULTS`, `SUBMITTED`; `CV_PREFIX`, `FULL81`, `FULL65`);
    - `plot_curves` admite etiquetas: la leyenda dice `member 1..3`, `fold 1..5` o `seed 1..3` en lugar del nombre del run;
    - cada notebook termina con un «Summary of the experiments» de su fase, con las cifras de validación. En la fase 4: el espectro de transferencia. En la fase 5: el protocolo de 5 folds, la receta aceptada, las variantes descartadas y el techo.
  - **Fases 1-3** (copias ya ejecutadas):
    - cambian solo el texto, los comentarios y las etiquetas de la tabla estática de resumen. Las etiquetas se cambian en el código y en su salida renderizada, con las mismas cadenas;
    - «delivery N» pasa a «phase N»;
    - la etiqueta del último paso de la fase 2 pasa de «longer training» a «patience 25/8 (later lr drops)», como corrigió EXP-028;
    - las salidas que imprimen el nombre del run (`Run: EXP-0NN_…`) se dejan como están, porque son el registro de la ejecución.
- **Por qué:** petición del usuario (2026-12-29). Los notebooks se entregan a lectores que no tienen la bitácora y deben leerse como una historia autocontenida. No tiene fundamento teórico: es un cambio de presentación, sin efecto en ningún modelo ni en ninguna cifra.
- **Comprobado:**
  - todas las celdas de código compilan;
  - en el nodo de acceso se ejecutaron, con un `sweep` simulado, las celdas ligeras que cambiaron en los notebooks de las fases 4 y 5 (curvas, bucles y matriz de validación), y las leyendas salen bien;
  - las predicciones de test se ejecutarán en los trabajos 1442483 y 1442484, que siguen en cola.

## Incidencias (ISS)

### ISS-001: El ReLU tras `Flatten` no hace nada · resuelta (→ CHG-008)
`Activation('relu')` se aplica directamente a los píxeles, que son `uint8` en [0, 255] (verificado en 200 imágenes de train). ReLU(x) = x para x ≥ 0, así que no hay ninguna no linealidad y el modelo es lineal (EXP-000). Probablemente faltaba una `Dense` antes del ReLU. **Resolución:** IDEA-002.

### ISS-002: Los callbacks no llegan a actuar con 20 épocas · resuelta (→ EXP-003)
`EarlyStopping(patience=40)` no puede dispararse con `epochs=20`. `ReduceLROnPlateau(patience=10)` puede actuar como mucho una vez (en la época 11 o más tarde). Además, ambos vigilan `val_accuracy`, que es una señal ruidosa y escalonada. Vigilar `val_loss` es más suave. **Confirmada en EXP-000:** la lr fue 1e-3 las 20 épocas. La mejor val acc llegó en la época 17, así que ReduceLROnPlateau no tuvo margen para actuar, y EarlyStopping no podía. **Resolución:** IDEA-004.

### ISS-003: No hay GPU · resuelta (→ CHG-006: WSL2 + TF 2.21 con CUDA)
`tf.config.list_physical_devices('GPU')` devuelve `[]`. TensorFlow 2.10 fue la última versión con soporte de GPU en Windows nativo [R13], y el kernel usa TF 2.20, así que todo se entrena en CPU aunque CUDA 12.5 esté instalado. Esto condiciona el coste de cada experimento. **Opciones:** Google Colab (el notebook viene de Colab según sus metadatos), WSL2 con `tensorflow[and-cuda]`, o reducir el coste por época (IDEA-006). **Resolución:** Keras 3 sobre PyTorch con CUDA (CHG-003, DEC-004). El `torch 2.3.1+cu118` del Python global sí veía la GPU, pero falla al importar con su `numpy 2.2.6` ("A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.6"), por eso se usa un entorno aparte. **Reabierta** porque CHG-004 restaura la celda 1 original, que ya no activa el backend torch. Para volver a la GPU hay que fijar `os.environ['KERAS_BACKEND'] = 'torch'` antes del primer `import keras` y usar el kernel del `.venv`.

### ISS-004: Comentario engañoso sobre "resampling" · resuelta (→ CHG-010)
En la celda que construye `anns` aparece `# Resampling strategy to reduce training time`, pero no hay ningún remuestreo implementado. Hay que eliminarlo o implementar lo que promete (relacionado con IDEA-005).

### ISS-005: La carga de imágenes domina el tiempo de entrenamiento · resuelta (→ CHG-007)
El generador abre con rasterio cada TIF de 224×224 en cada batch y en cada época, en el mismo hilo que el entrenamiento. Medido (CHG-003): 63 ms por batch de 16 con la caché de disco caliente y 232 ms en frío, frente a 13,8 ms del paso de entrenamiento en GPU. Por la ley de Amdahl [R16], acelerar solo el cálculo da como mucho (63 + 26,4) / (63 + 13,8) ≈ ×1,16 por paso con la caché caliente, aunque la GPU haga el cálculo ×1,9 más rápido. En la prueba de CHG-003, con lecturas en frío, el paso completo fue de unos 240 ms. Mientras no se resuelva, la GPU apenas acorta las épocas de esta ffNN. Con modelos más pesados (un MLP grande o una CNN) el cálculo pesará más y la GPU se notará más, pero la carga seguirá costando unos 63 ms por paso. **Medido en EXP-000** (CPU, TF 2.20, 1,5 GB de RAM libre): de 105 a 422 ms por paso según la época, y 70 min en total. Las épocas varían mucho (111–446 s) sin ningún cambio en el cálculo, lo que delata que el tiempo lo marca la E/S y la caché de disco. **Resolución:** IDEA-009.

### ISS-006: Archivos `:Zone.Identifier` en la copia del dataset · resuelta (→ CHG-007)
Al copiar el dataset desde Windows a WSL, cada TIF llegó acompañado de un `<nombre>.tif:Zone.Identifier` (el flujo alternativo "Mark of the Web" de NTFS convertido en archivo): 21 112 archivos de más. La celda de test del notebook recorre `xview_test/` con `os.walk` sin filtrar la extensión, así que habría contado 4 730 imágenes de test y fallado al abrir los `Zone.Identifier` con rasterio. **Resolución:** el usuario pidió borrarlos (`find xview_recognition -name '*:Zone.Identifier' -delete`; quedan 18 746 + 2 365 TIF y el JSON) y, además, `xview_data.list_test_files()` filtra por `*.tif`. El mismo filtro se aplica en la celda de test del notebook desde CHG-010.

---

### ISS-007: La `val_loss` de `EpochMetrics` no es comparable con la pérdida de train cuando la softmax se satura · abierta (menor)
`experiment_utils.classification_metrics` recorta las probabilidades a 1e-7 antes del logaritmo, así que la `val_loss` de cada época no puede superar −ln(1e-7) ≈ 16,1. La pérdida de train la calcula Keras sin ese tope (desde los logits). En EXP-001 la pérdida de train es ~3 300 y la de validación ~10: la diferencia es del cálculo, no del modelo. Con la softmax no saturada (desde EXP-002) el efecto es pequeño, y ninguna decisión usó `val_loss` salvo EXP-003_val_loss (vigilar la pérdida), cuyo efecto no se puede separar. **Detectado** al dibujar la figura de normalización de la entrega 1, que por eso muestra solo la pérdida de train. **Resolución propuesta:** calcular la `val_loss` con `keras.losses.categorical_crossentropy` sobre las mismas predicciones (afecta solo a runs futuros).

### ISS-008: EXP-005 describía como permanente el colapso a 224×224 · resuelta (→ corrección en EXP-005)
EXP-005 decía que a 224×224 "la pérdida de train se queda en ≈ 2,28 desde la época 2 y la accuracy en ≈ 0,21". El historial (`history/EXP-005_r224.json`) muestra que eso dura unas 11 épocas: después la pérdida baja a 2,03 y la train acc llega a 0,315 (el valor de `experiments.csv`). **Detectado** al redactar la fase 2 de la entrega 1 (CHG-018), que ahora habla de "las diez primeras épocas" con la mediana de esas épocas. La conclusión (problema de optimización, no de varianza) no cambia.

### ISS-009: La tabla de combinaciones de la entrega 2 decía "Quitando" · resuelta (→ CHG-020)
La tabla de EXP-020 en la entrega 2 se generaba con `write_ablation`, pensada para la ablación de la entrega 1. Su cabecera de columna es "Quitando", pero la mayoría de sus filas *añaden* técnicas ("+ Dropout 0,1"). Además, no mostraba la accuracy de train ni la brecha, que son lo que se discute en esta entrega. Se sustituye por el cuadro de variantes `combine_variants`. `write_ablation` no cambia.

### ISS-010: `check_bundle.py` no detectaba `\res{}` con `$` dentro de modo matemático · resuelta (→ CHG-020)
Algunas macros ya traen su propio modo matemático, como la lr (`$3{,}6\cdot 10^{-3}$`) o el factor L2. Escribirlas dentro de `$...$` anida los `$` y rompe la compilación en pdfLaTeX, y la comprobación no lo veía. Apareció al redactar la entrega 2 (`$\lambda = \res{l2-1e-5-l2}$`). También se evitan los números con coma decimal dentro de `$...$` (`$p = 0,5$`), porque en modo matemático la coma añade un espacio.

### ISS-011: Las tablas de variantes de la entrega 2 se salían del margen · resuelta (→ CHG-021)
Se vio al compilar por primera vez. `phase1_variants`, `augmentation_variants` y `combine_variants` tienen 7 columnas y se salían del margen derecho entre 55 y 71 pt, incluso con `\scriptsize`; `baseline_vs_final` se salía 27 pt. Se escalan al ancho del texto con `\resizebox{\linewidth}{!}{...}` en los borradores. Queda un desborde de 7 pt en `phase_summary`, inapreciable. `check_bundle.py` no mide anchos: solo se ven compilando.

### ISS-012: EXP-021 cambiaba dos factores a la vez y su ganancia se atribuía a «entrenar más» · resuelta (→ EXP-028, CHG-026)
EXP-021 cambió las paciencias de EarlyStopping (15 → 25) y de ReduceLROnPlateau (6 → 8) a la vez. Eso rompe la regla de un factor por experimento, y la bitácora, el informe y las slides atribuían la ganancia a un entrenamiento más largo. El usuario preguntó de dónde salía el salto. La ablación (EXP-028) lo atribuye entero a la paciencia de ReduceLROnPlateau.

### ISS-013: Un reinicio de WSL cortó `EXP-039_inception_v3_seed3` a mitad de entrenamiento · resuelta (→ relanzado, EXP-039)
- **Fecha:** 2026-10-19. El run empezó a las 16:51 y su último checkpoint es de las 17:32. WSL se reinició hacia las 17:50 (los procesos del sistema arrancan a las 17:51), por causa desconocida, y el proceso de `sweep.py d3_known` murió sin escribir su fila en `experiments.csv` ni su history.
- **Impacto:** solo ese run. Como `run_isolated` lanza cada run en su propio proceso y `sweep.py` se salta los ids que ya están en el CSV, los 8 runs anteriores quedaron intactos.
- **Solución:** relanzar `sweep.py d3_known` (log en `experiments/logs/d3_known_resume.log`). Se saltó los 8 runs hechos y entrenó el que faltaba desde cero, sobrescribiendo el checkpoint a medias; terminó a las 20:15 (105 épocas, 8 375 s). No se reanuda desde el checkpoint a mitad de run: el estado del optimizador y de los callbacks no se guarda, y reanudar cambiaría el run respecto a sus semillas hermanas.

### ISS-014: `EXP-039_vgg16_seed3` colapsa a una sola clase con lr 1e-3 · resuelta (→ EXP-045)
- **Fecha:** 2026-10-19. Con la misma lr y receta que las semillas 1 y 2 (0,756 / 0,760), la semilla 3 no aprende: la pérdida de train se queda plana en 2,314 desde la época 2, prácticamente la entropía de las clases (2,31), y la red predice siempre Excavator (val acc 0,042, mean recall 0,077 = 1/13). El early stopping la cortó en la época 26 con la mejor en la 1.
- **Causa probable:** el mismo colapso que EXP-038 vio con lr 3e-4 y 3e-3: VGG16 sin BatchNorm solo entrena en una ventana estrecha de lr, y 1e-3 está en el borde de esa ventana, de modo que depende de la inicialización. Es el problema de entrenar VGG profundas desde cero sin normalización [R41], que BN resuelve [R6].
- **Impacto:** VGG16 queda con 2 semillas válidas en EXP-039. Se cumple la condición que EXP-038 fijó para el plan B (añadir la variante con BN).
- **Pendiente de decisión del usuario:** relanzar la semilla 3 (~1-1,5 h; no arregla la fragilidad), aplicar el plan B con BN, o dejar VGG16 con 2 semillas y el colapso documentado.
- **Decisión del usuario (2026-10-23):** no relanzar la semilla 3 con el criterio antiguo. VGG16 se reentrena con 3 semillas y el criterio de DEC-019, junto con ResNet50 e InceptionV3. Si alguna semilla vuelve a colapsar, se aplica el plan B (VGG16 con BN).
- **2026-10-23:** con la receta de accuracy, VGG16 colapsa en las semillas 1 y 2 (EXP-044). Se prepara el plan B (EXP-045, CHG-033).
- **Resolución:** con BN después de cada convolución (EXP-045), las 3 semillas entrenan (0,805 ± 0,003). VGG16-BN sustituye a VGG16 en la comparación de la entrega 3.

### ISS-015: El entorno del proyecto no funcionaba en Magerit · resuelta (→ CHG-029)
- **Fecha:** 2026-10-23. Al clonar el repositorio en Magerit:
  - **El `.venv` era de Python 3.14.2 y solo tenía el kernel de Jupyter.** PyPI no tiene TensorFlow para 3.14 (`pip index versions tensorflow` → "No matching distribution"), así que la celda 1 fallaba en VS Code con `ModuleNotFoundError: No module named 'tensorflow'`, y esa salida quedó guardada en el notebook de trabajo.
  - **Faltaba el dataset `xview_recognition/`.**
  - **El primer `pip install` falló** con `OSError: [Errno 28] No queda espacio en el dispositivo`: `/tmp` del nodo de acceso es un disco local de 8 GB con 1,2 GB libres. Se resolvió con `TMPDIR` en SCRATCH.
  - **El módulo `Python/3.12.3` no lleva RPATH:** su venv no arranca sin el módulo cargado (`libpython3.12.so.1.0: cannot open shared object file`), así que no sirve como kernel de VS Code. 3.13.5 sí lleva RPATH (`readelf -d`) y tiene TF 2.21.
- **Efecto secundario:** la caché de pip llegó a 4,5 GB en `~/.cache/pip`, que cuenta en la cuota del grupo. Se vació con `pip cache purge`.

### ISS-016: Varios trabajos pueden perder filas de `experiments.csv` · resuelta (→ CHG-031)
- **Fecha:** 2026-10-23, detectada al leer el código antes de lanzar trabajos en paralelo en Magerit. `run_experiment` lee todo el CSV, añade la fila y lo reescribe. Si dos procesos lo hacen a la vez, la escritura del segundo borra la fila del primero. Hasta ahora no ocurría porque los runs eran secuenciales en una sola GPU. El historial (`history/<id>.json`) va en un archivo por run y no se ve afectado, así que una fila perdida se podría reconstruir.
- **Riesgo parecido, resuelto en CHG-032:** `xview_data._build_cache` usaba un temporal con nombre fijo (`<split>_<res>.npy.tmp.npy`). Dos trabajos que construyeran la misma caché a la vez (por ejemplo la de 112, en los 3 trabajos de EXP-043/EXP-044) se habrían pisado.
- **Comprobado en uso:** los 3 trabajos paralelos de EXP-040..EXP-042 escribieron sus 12 filas sin pérdidas ni duplicados.

### ISS-017: Faltaba `jinja2` en el `.venv` de Magerit · resuelta (→ `requirements.txt`)
- **Fecha:** 2026-10-24. La celda de la tabla de progreso usa `progress.style.hide(axis='index')`, y el `.style` de pandas necesita `jinja2`, que es una dependencia opcional de pandas. En WSL estaba instalado como dependencia de otro paquete; en el `.venv` de CHG-029 no. Por eso el notebook falló en esa celda: `AttributeError: The '.style' accessor requires jinja2` (trabajo `1344939`).
- **Resolución:** `jinja2==3.1.6` se instala en el `.venv` y se fija en `requirements.txt`. La celda que fallaba se ejecuta bien en el nodo de acceso (solo pandas). Ahora `requirements.txt` recoge todo lo que necesita el notebook.

### ISS-018: El diff de notebooks fallaba fuera del `.venv` · resuelta (→ `tools/setup.sh`)
- **Fecha:** 2026-10-24. `tools/setup.sh` configuraba `diff.ipynb.textconv` como `python tools/nb_textconv.py`. En Magerit no hay `python` fuera del `.venv`, y el `python3` del sistema es 3.6, donde `nb_textconv.py` falla (`sys.stdout.reconfigure` no existe). Así, `git diff` de un `.ipynb` daba "unable to read files to diff" si no se activaba antes el entorno.
- **Resolución:** `setup.sh` usa `.venv/bin/python` si existe. Comprobado con `env -i PATH=/usr/bin:/bin git diff xview_recognition.ipynb`.

### ISS-019: El combinador de EXP-050 no aprendía con probabilidades en float32 · resuelta (→ `tools/specialist_combine.py`)
- **Fecha:** 2026-10-27. En la primera ejecución, (c) daba los 9 pesos exactamente 0, incluso sin regularización y aunque el gradiente de la pérdida en 0 no era nulo (hasta 0,016). Desde otro punto inicial acababa con los 9 pesos iguales.
- **Causa:** las probabilidades guardadas en los `.npz` están en float32. L-BFGS-B estima el gradiente por diferencias finitas con pasos de ~1e-8, por debajo de la precisión de float32, así que veía un gradiente nulo y se paraba. La prueba previa con un especialista simulado informativo funcionó porque allí los datos se habían pasado a float64 a mano.
- **Resolución:** `mean_probs` convierte a float64. El combinador se mueve (los pesos de EXP-050) y el resultado de (c) pasa de 0,8251 a 0,8277. Las conclusiones de EXP-050 se sacan solo de la ejecución corregida.

---

### ISS-020: La normalización de entrada de la entrega 3 no vale para pesos de ImageNet · resuelta (→ CHG-040)
`build_model` escalaba la entrada a [0, 1] (`norm='scale'`) para todas las arquitecturas. Era correcto desde cero, pero cada checkpoint de ImageNet espera la normalización con que se entrenó (VGG16 y ResNet50: BGR con la media restada, en [0, 255]; InceptionV3: [−1, 1]; DenseNet: media y desviación de ImageNet). Con [0, 1], las features preentrenadas empezarían degradadas y el transfer learning se infravaloraría. Resolución: los modelos preentrenados usan `norm='raw'` y su `ChannelAffine` (CHG-040), verificada contra el `preprocess_input` oficial.

### ISS-021: `bn_mode='frozen'` no tenía efecto durante el fine-tuning · resuelta (→ CHG-041)
Detectada porque EXP-057 salió idéntico a EXP-055_resnet50, época a época. `architectures._call_backbone` llamaba al backbone con `training=False` al construir el modelo funcional, como en la guía de Keras [R70]. Pero en Keras 3 el modelo funcional vuelve a inyectar en cada capa el `training` de la llamada exterior (`keras/src/models/functional.py`, `operation_fn`), y `fit` pasa `training=True`. El `training=False` solo funcionaba con el backbone congelado, porque una BatchNorm con `trainable=False` ya va en modo inferencia. Afecta solo a EXP-057: las sondas (EXP-052, EXP-054) se calculan en inferencia y el resto de runs usa `bn_mode='train'`.

### ISS-022: El drop path de DINOv2 / DINOv3 en keras-hub 0.25.1 no funcionaba · resuelta (→ CHG-043)
EXP-062 (trabajo 1351297) falló a los 49 s: `DINOV3DropPath` fija la forma del ruido en `build` con el tamaño de batch estático (`None` en el grafo de `fit`) y `random.uniform` no acepta `None`. Al leer el código salió un segundo bug, más grave: no hay `floor`, así que la capa no se salta ninguna rama residual, sino que la multiplica por ruido uniforme en [1, 1 / keep]. Eso no es stochastic depth [R76]. `DINOV2DropPath` tiene el mismo código. No afecta a ningún run anterior: las capas solo existen con `drop_path_rate > 0`, y hasta EXP-062 siempre era 0.

### ISS-023: `--gres=gpu:1` puede asignar una V100 de 16 GB, donde DINOv3-L no entrena · resuelta (pedir `gpu:a100:1` o `gpu:l40s:1`)
El trabajo 1351925 (EXP-066 fold 2) cayó en r2n5, con una Tesla V100-PCIE-16GB, y falló en el primer paso: cuDNN no encontró ningún algoritmo para la convolución del patch embedding («No algorithm worked», estado 5003). La causa probable es la falta de memoria (DINOv3-L, float32, batch 32) o la compatibilidad de esa arquitectura con TF 2.21. En la entrega 4 siempre había tocado una A100 por azar. **Resolución:** los trabajos de DINOv3-L piden el tipo de GPU de forma explícita. El fold 2 se reenvió como 1351931 (A100).

### ISS-025: Las cifras globales de un informe cambian al añadir experimentos · resuelta para las entregas nuevas (→ CHG-049, `run_scope`)
Al regenerar las entregas 1 y 2 (2026-11-06) cambiaban:
- `n-runs` / `n-experiments` (236 → 525);
- `seed-noise-pp` (1,5 → 5,1 pp);
- un min recall en la tercera cifra (0,243 → 0,244).

`build_results.py` calculaba el ruido entre semillas y el número de runs sobre todo `experiments.csv`, y los runs posteriores (incluido el colapso de VGG16, con std 0,32) inflan el ruido. **Resolución:**
- las entregas 1 y 2 **no se regeneran** (se deshizo la regeneración con `git checkout`; su `generated/` publicado no cambia);
- las entregas nuevas declaran `run_scope: {from, to}` en `delivery.yaml`.

Aun con el rango 29-65, el ruido global de accuracy sale 6,9 pp por el colapso de VGG16, así que el informe 03_04 no lo cita: usa la desviación de cada variante. El 0,243 → 0,244 viene de una fila de `experiments.csv` reescrita después, y no se corrige.

### ISS-024: La LLRD no encontraba los bloques de DINOv3 en el modelo real · resuelta (→ CHG-046, corrección de `llrd_block`)
Los trabajos 1351935 y 1351936 (EXP-067, folds 4 y 5) se pararon al construir el optimizador. Fue la salvaguarda de CHG-046 («no encoder blocks found»), no un fallo del entrenamiento: no llegó a correr ningún paso. Causa: `from_preset` crea el backbone con el nombre `dinov3_backbone`, y keras-hub antepone ese nombre a sus capas (`dinov3_backbone_encoder/layers_i/…`, `dinov3_backbone_embeddings/…`). El test usaba un backbone sin nombre, con rutas `encoder/…`, y el patrón solo aceptaba `encoder/` al principio de la ruta o después de una `/`. **Resolución:** el patrón acepta también `_encoder/` y `_embeddings/`, y el test construye el backbone con `name='dinov3_backbone'`, como `from_preset`; los 6 tests vuelven a pasar. Los folds 4 y 5 se reenviaron (1351942 y 1351943); los folds 1-3, todavía en cola, arrancarán con el código corregido. **Lección**, la misma que la de ISS-022: el test tiene que reproducir el objeto real, no uno parecido.

### ISS-026: El commit `35fa6a4` incluye trabajo de otra sesión con un mensaje que no lo describe · aceptada (no se reescribe la historia)
- **Qué pasó (2026-11-07):** el commit `35fa6a4` («EXP-080: borrados sus 5 pesos») se hizo con `git commit -a` mientras otra sesión tenía cambios sin commitear. Se llevó, además del cambio de la bitácora sobre los pesos de EXP-080, el trabajo de EXP-082 (análisis top-k para el informe de las entregas 3 y 4): su entrada en LOGBOOK.md, `reports/delivery_03_04/` (`delivery.yaml`, `figure_specs.yaml`, `figure_log.md`, drafts y sections `*_05_final.tex`, `generated/`, `results_index.json`, `.build_state.json`) y `scripts/build_figures.py`. 13 archivos, 329 líneas.
- **Impacto:** ninguno en el contenido (los cambios son los que había en disco); solo el mensaje del commit no describe lo que contiene. Quedaron sin commitear `tools/topk_analysis.py`, `experiments/analysis/EXP-082/`, la figura `topk_recall.png` y un cambio posterior de `figure_specs.yaml` (el título de esa figura); commiteados el 2026-12-29, junto con `experiments/probes/EXP-053_band_features.npy` (salida de `tools/scale_fingerprint.py`, EXP-053).
- **Decisión del usuario (2026-11-08):** no reescribir la historia; queda documentado aquí. Para quien busque EXP-082 en git: está en `35fa6a4`.
- **Prevención:** con varias sesiones abiertas, commitear con `git add <archivos>` explícitos, nunca `git commit -a`.

## Ideas pendientes (backlog)

Prioridad = impacto esperado / coste. Al probar una idea se crea su EXP y la idea pasa a *probada → EXP-###*.

### IDEA-001: Normalizar la entrada · probada → EXP-002, EXP-004
- **Qué:** escalar los píxeles a [0, 1], o estandarizar por canal con la media y la desviación típica de train.
- **Por qué:** (1) si todas las entradas son positivas, los gradientes de los pesos que llegan a una neurona tienen todos el mismo signo y el descenso avanza en zigzag; centrar en cero mejora el condicionamiento [R1 §4.3]. Adam reescala cada parámetro (precondicionador diagonal), lo que compensa la escala pero no la correlación que introduce una media no nula. (2) Con `glorot_uniform` y 150 528 entradas, la desviación típica inicial de los logits es ≈ 110 con píxeles crudos frente a ≈ 1,4 con entradas estandarizadas (estimación con las estadísticas reales: media ≈ 62, desviación ≈ 47,5). Con logits ≈ 10² la softmax está saturada desde el principio.
- **Éxito:** la pérdida inicial ≈ ln 13 ≈ 2,56 y una convergencia más rápida que en EXP-000.
- **Evidencia de EXP-000:** pérdida de ~3 000 durante las 20 épocas, val acc oscilando ±5 pp y dos clases frecuentes que nunca se predicen. Es lo esperable con logits saturados (análisis en la conclusión de EXP-000). Es el cambio de mayor impacto esperado. Además de lo anterior, comprobar que la val acc deja de oscilar (σ entre épocas ≪ 0,048).

### IDEA-002: Añadir capas ocultas reales (MLP) e inicialización He · probada → EXP-005, EXP-006
- **Qué:** `Flatten → Dense(n) → ReLU → … → Dense(13) → softmax`, con `kernel_initializer='he_normal'`.
- **Por qué:** sin capa oculta el modelo es lineal. Un MLP con una sola capa oculta ya es un aproximador universal [R3; R8 §6.4.1]. Para ReLU, la inicialización He conserva la varianza de las activaciones entre capas [R2]; `glorot_uniform` (la de Keras por defecto) está pensada para activaciones simétricas.
- **Cuidado:** con 150 528 entradas, una capa de 512 neuronas tiene ≈ 77 M de parámetros frente a 16 871 imágenes de train: hay alto riesgo de overfitting. En float32, entre pesos, gradientes y los tres estados de Adam con AMSGrad, ocupa ≈ 5 × 308 MB ≈ 1,5 GB, que caben en los 6 GB de la GPU (CHG-003). Combinar con IDEA-006 e IDEA-007.

### IDEA-003: Semilla fija y split estratificado · probada → EXP-001
- **Qué:** `keras.utils.set_random_seed(...)` al inicio y `train_test_split(..., stratify=<labels>)`.
- **Por qué:** sin semilla, la inicialización y el barajado cambian entre runs, y diferencias de ~1 pp pueden ser solo ruido [R9]. Con un split no estratificado, Helipad (111 imágenes en total) tiene unas 11 en validación: la desviación típica de su recall estimado es √(p(1−p)/n) ≈ 0,15 para p = 0,5, así que las métricas por clase son muy ruidosas.
- **Ojo:** estratificar cambia el conjunto de validación, así que el primer run con este cambio (EXP-001) es la **nueva base** y sus números no se comparan con los de EXP-000.
- **En GPU** (CHG-003): con el backend torch, `keras.utils.set_random_seed` también siembra `torch` (lo hace `keras/src/utils/rng_utils.py`). Aun así, algunas operaciones de CUDA no son deterministas; `torch.use_deterministic_algorithms(True)` lo fuerza a costa de velocidad [R15].

### IDEA-004: Ajustar callbacks y número de épocas · probada → EXP-003
- **Qué:** `EarlyStopping(monitor='val_loss', patience≈5–8, restore_best_weights=True)`, `ReduceLROnPlateau(monitor='val_loss', patience≈3)` y `epochs` lo bastante grande para que sea EarlyStopping quien termine.
- **Por qué:** ISS-002. La parada temprana es una forma de regularización [R8 §7.8].

### IDEA-005: Tratar el desbalance de clases · probada → EXP-014
- **Qué:** `class_weight` inversamente proporcional a la frecuencia (o según el "effective number" [R11]), u oversampling de las clases minoritarias en el generador.
- **Por qué:** el desbalance es de 32:1 (Building 3 594 frente a Helipad 111). Sin corregirlo, la pérdida está dominada por las clases frecuentes. En CNNs, el oversampling suele ser la estrategia más robusta [R10]. La métrica guía debe ser el mean recall (balanced accuracy), no la accuracy.
- **Evidencia de EXP-000:** Helipad (minoritaria) tiene recall 0, pero también Truck, que es la 3.ª clase más frecuente. No todo es desbalance: aplicar esta idea después de IDEA-001 para no confundir los dos efectos.

### IDEA-006: Reducir la resolución de entrada para la ffNN · probada → EXP-005
- **Qué:** redimensionar a 64×64 o 32×32 antes de `Flatten`.
- **Por qué:** divide la dimensión de entrada por ≈ 12 o ≈ 49, y con ella los parámetros de la primera capa: menos varianza (mejor relación datos/parámetros) y menos cálculo por paso. Esto último importa poco ahora que hay GPU (CHG-003) y que la carga de imágenes domina el tiempo por paso (ISS-005), porque el redimensionado se hace después de leer cada imagen. **Coste:** se pierde detalle en objetos pequeños (Small car, Pylon).

### IDEA-007: Regularización (dropout, L2, BatchNorm) · probada → EXP-013
- **Por qué:** cuando el MLP tenga capacidad de sobreajustar (hueco entre `train_accuracy` y `val_accuracy` en `runs.csv`). Dropout [R5], penalización L2 [R8 §7.1], BatchNorm para estabilizar y acelerar el entrenamiento [R6].

### IDEA-008: Data augmentation con rotaciones de 90° y flips · probada → EXP-015
- **Por qué:** en imágenes aéreas no hay un "arriba" canónico, así que las 8 transformaciones del grupo diedral D4 conservan la etiqueta. Es aumentar los datos codificando una invarianza conocida [R8 §7.4]. Para una ffNN, que no comparte pesos espacialmente, el beneficio será menor que en una CNN.

### IDEA-009: Leer cada imagen una sola vez (caché del dataset) · hecha → CHG-007
- **Qué:** (a) volcar las imágenes a un único `.npy` en `uint8` y leerlo con `np.load(..., mmap_mode='r')`, o cargarlo entero en RAM. Ocupa 18 746 × 150 528 B ≈ 2,8 GB. (b) Como alternativa, o además, pasar el generador a `keras.utils.PyDataset` con `workers > 1` para que la carga se solape con el cálculo.
- **Por qué:** ISS-005. La parte serie (la E/S) limita la aceleración total [R16]. Con la caché, el paso bajaría hacia los ~14 ms del cálculo en GPU: unas 1 055 × 14 ms ≈ 15 s de entrenamiento por época, más la validación.
- **Coste/riesgo:** 2,8 GB de disco para el `.npy`. El equipo tiene 15,7 GB de RAM, pero solo había unos 2,5 GB libres al medir, así que es mejor memmap que cargarlo todo. Es un cambio del pipeline, no del modelo (CHG): hay que comprobar que los batches salen idénticos (mismos píxeles, mismo orden con la misma semilla) para que los runs sigan siendo comparables.
- **Éxito:** tiempo por paso cercano a 14 ms en GPU, medido en la barra de progreso de `fit` o en `history.csv`.

### IDEA-010: Volver a probar la estandarización por canal con la lr ajustada · prioridad baja
- **Qué:** repetir EXP-004 sobre el mejor modelo de la fase 5 (lr ya ajustada).
- **Por qué:** EXP-004 empeoró porque, con Adam a lr = 1e-3, una entrada de mayor magnitud satura antes la softmax. No se probó la ventaja de centrar en cero [R1 §4.3] en igualdad de condiciones. Con capas ocultas y BatchNorm el efecto puede ser distinto.
- **Coste:** un run. **Éxito:** mean recall ≥ el de `/255` con la misma configuración.

### IDEA-011: Entrenar el modelo final con batch pequeño · probada → EXP-016 (refutada)
- **Qué:** reentrenar la configuración final con batch 16 (lr reescalada por la regla de la raíz) y 3 semillas, y compararla con batch 256.
- **Por qué:** EXP-007 con batch 16 da 0,587 ± 0,004 frente a 0,578 ± 0,007 con batch 256 (EXP-012). Puede ser el efecto regularizador del ruido de los batches pequeños [R30]. Con regularización explícita (fase 6) o augmentation (fase 8) la diferencia podría desaparecer.
- **Coste:** ~8 min por run con batch 16. **Éxito:** > 1 pp por encima del batch 256 con 3 semillas.

### IDEA-012: Test-time augmentation con las 4 rotaciones de 90° · probada → EXP-026 (sin mejora)
- **Qué:** promediar las predicciones de cada imagen y de sus 3 rotaciones, con el modelo de EXP-021 y, combinado con EXP-023, con los 3 modelos.
- **Por qué:** el modelo se entrenó con rotaciones, y promediar sobre ellas impone también en la predicción la invarianza que se le enseñó. Krizhevsky et al. 2012 promediaban la predicción de 10 recortes de cada imagen de test [R40].
- **Coste/riesgo:** no hay que entrenar; unos segundos de inferencia. **Éxito:** más de +1 pp de mean recall sobre el mismo modelo sin TTA.

### IDEA-013: Traslaciones aleatorias de ±1-2 píxeles como augmentation · probada → EXP-025, EXP-027 (refutada)
- **Qué:** una transformación nueva en `augment_batch` que desplaza la imagen de 16×16 (con reflejo en el borde), sobre EXP-021, con 3 semillas.
- **Por qué:** es la invarianza que más le falta a una red densa [R8 §9.2], y es la única propuesta que ataca su sesgo y no su varianza. Data augmentation: [R8 §7.4].
- **Coste/riesgo:** ~2 min por run en GPU. Los objetos están centrados en el recorte, así que un desplazamiento grande puede sacar parte del objeto. **Éxito:** más de +1,5 pp de mean recall con 3 semillas.

### Etapas futuras del curso (para no perderlas de vista)
- **CNN:** conectividad local, compartición de pesos y equivarianza a traslaciones reducen los parámetros en órdenes de magnitud frente a la ffNN [R8 §9.2].
- **Arquitecturas conocidas desde cero frente a transfer learning:** la transferibilidad de las features baja con la distancia entre dominios [R12]. El paso de ImageNet (fotos naturales) a imágenes aéreas es un salto de dominio grande, así que conviene comparar congelar capas frente a fine-tuning completo.

### IDEA-014: Test-time augmentation sobre la CNN a 112 px (rotaciones y desplazamientos) · probada → EXP-046 (confirmada: +1,0 pp)
- **Qué:** predecir cada imagen con las 4 rotaciones de 90°, o con 4 rotaciones × 5 posiciones (centro y ±4 px), y promediar las probabilidades. Se aplica a los 3 modelos guardados de EXP-043, sin reentrenar (`tools/ensemble_eval.py`). Propuesta del usuario (2026-10-24).
- **Por qué:** promediar la predicción sobre transformaciones que no cambian la clase reduce su varianza [R40, §4.1]. En la ffNN (EXP-026) no ayudó, pero aquella red no se entrenó con desplazamientos. La CNN de EXP-043 sí, con ±7 px, y tiene otro sesgo inductivo.
- **Coste/riesgo:** sin entrenamiento; un trabajo de ≤ 20 min en `debug-gpu`. Multiplica por 4 o por 20 el coste de predecir.
- **Éxito:** +≥ 0,5 pp de val accuracy en las 3 semillas (pareado, con el mismo modelo con y sin TTA).

### IDEA-015: Bagging de la CNN a 112 px · probada → EXP-047 (refutada: −1,9 pp frente al ensemble de semillas)
- **Qué:** entrenar K = 3 CNN con la receta de EXP-043, cada una con una muestra bootstrap del train (N con reemplazo, ~63,2 % de imágenes únicas), y promediar sus probabilidades. Se compara con el promedio de las 3 semillas de EXP-043, entrenadas con todo el train: el único factor que cambia es el bootstrap. Propuesta del usuario (2026-10-24).
- **Por qué:** el bagging reduce la varianza de predictores inestables [R54]. **Riesgo conocido:** en redes profundas, el ensemble de inicializaciones distintas con todos los datos suele igualar o superar al bagging, porque cada miembro del bagging ve menos ejemplos únicos [R55]. El experimento lo medirá aquí.
- **Coste/riesgo:** 3 entrenamientos de ~20 min en L40S y una clave nueva, `bootstrap`, en `run_experiment`. El entregable pasaría a ser un ensemble.
- **Éxito:** que el ensemble bootstrap supere en val accuracy al ensemble de semillas con todos los datos.

### IDEA-016: Ensemble heterogéneo de los 12 modelos de 112 px con TTA · probada → EXP-048 (confirmada: +1,3 pp, val acc 0,825)
- **Qué:** media de las probabilidades, con TTA `rot90_shift4`, de los 12 modelos ya entrenados: 3 semillas × (CNN propia EXP-043, VGG16-BN EXP-045, ResNet50 y InceptionV3 EXP-044). Sin entrenar.
- **Por qué:** arquitecturas distintas tienen sesgos distintos y sus errores están menos correlacionados que los de semillas de una misma arquitectura. El promedio reduce más la varianza [R8, §7.11; R55].
- **Coste/riesgo:** sin entrenamiento; la predicción cuesta 12 × 20 vistas por imagen. **Candidato fijado antes de ejecutar (DEC-020):** los 12 modelos con pesos iguales, frente al ensemble de 3 CNN con TTA (0,812). Los ensembles por arquitectura y los que quitan una arquitectura se calculan solo como diagnóstico, no para elegir.
- **Éxito:** val acc del candidato > 0,812.

### IDEA-017: Media móvil exponencial (EMA) de los pesos de la CNN a 112 px · prioridad media
- **Qué:** `use_ema=True` en Adam, validando cada época con los pesos promediados. Requiere un callback que intercambie los pesos antes de `EpochMetrics`.
- **Por qué:** con lr 1,8e-3, la val acc oscila entre 0,71 y 0,75 durante unas 50 épocas, y solo sube cuando ReduceLROnPlateau baja la lr (EXP-043). Promediar los pesos de las últimas iteraciones da un punto mejor que el último (Polyak y Juditsky, 1992; SWA, Izmailov et al., 2018).
- **Coste/riesgo:** 3 runs × ~20 min en L40S, más un callback nuevo. **Éxito:** +0,5 pp de val acc en las 3 semillas.

### IDEA-018: Schedule coseno de la lr en la CNN a 112 px · prioridad baja
- **Qué:** decaimiento coseno con un número fijo de épocas, en lugar de ReduceLROnPlateau.
- **Por qué:** con el plateau se pasan unas 50 épocas a lr alta y ruidosa (EXP-043). En la ffNN el schedule no ayudó (EXP-011), así que es una apuesta incierta.
- **Coste:** 3 × ~20 min. **Éxito:** +0,5 pp.

### IDEA-019: Modelo final entrenado con train + validación · probada → EXP-051
- **Qué:** reentrenar el modelo o los modelos elegidos con los 18 746 recortes (+11 % de datos), con la receta y el número de épocas ya validados (sin early stopping, porque no hay validación).
- **Por qué:** más datos reducen la varianza del estimador. Es una heurística habitual en competiciones, sin una base teórica más fuerte; su efecto no se puede medir en validación, solo en el envío final (DEC-020).
- **Coste:** ~22 min por modelo.

### IDEA-020: Corregir el cambio de distribución de clases del test con EM · descartada (DEC-020)
- **Qué era:** estimar con EM las proporciones de clase del test a partir de las probabilidades del modelo y reajustar las predicciones (Saerens et al., 2002).
- **Por qué se descarta:** adapta el modelo al conjunto de test, aunque sin etiquetas. Además, nace de haber mirado el test (DEC-020). La nota resultante dejaría de medir la generalización.

### IDEA-021: Especialistas de vehículos con 5 clases (4 vehículos + "Other"), por arquitectura · probada → EXP-049 (refutada: peor que el general)
- **Qué:** modelos que distinguen Small car, Truck, Bus, Dump truck y "Other" (el resto de clases juntas), entrenados con todo el train. Las 4 arquitecturas de 112 px × 3 semillas. Propuesta del usuario (2026-10-27), que pidió también comparar arquitecturas para el especialista.
- **Por qué:** en el ensemble EXP-048, **187 de sus 328 errores de validación (57 %) son confusiones entre esos 4 vehículos**, y dentro del grupo acierta el 76,8 %. Los especialistas para grupos de clases confusas, con una clase "cajón" para el resto, son los de Hinton et al. [R56, §5]. Con la clase "Other", el especialista también opina sobre *si* es un vehículo, no solo sobre *cuál* (lo pidió el usuario).
- **Riesgo:** el especialista ve las mismas imágenes, con la misma falta de información: borrosas y sin el tamaño real. En [R56] las ganancias fueron modestas. Se estima que corrija el 5-10 % de los errores del grupo (+0,5-1 pp).
- **Coste:** 12 runs del tamaño de los generales (~4,6 h de GPU en L40S).

### IDEA-022: Combinar el general y el especialista: jerárquica y aprendida (stacking) · probada → EXP-050 (refutada: +0,27 pp no significativo y no debido al especialista)
- **Qué:**
  - (b) jerárquica: P(vehículo) del general × P(cuál | vehículo) del especialista [R58]. Equivale a un general de 10 clases con los 4 vehículos unidos (idea del usuario), sin reentrenarlo.
  - (c) una capa que aprende a combinar las dos salidas [R57]. Solo se aprenden los términos donde el especialista aporta (sus 4 vehículos y su "Other"); las demás salidas del general pasan sin aprender (petición del usuario).
- **Por qué:** dejar que la probabilidad de cada vehículo, y la de no ser vehículo, dependa de los dos modelos.
- **Riesgo:** la capa solo puede entrenarse con predicciones sobre imágenes que los modelos no vieron, es decir, con la validación. Por eso tiene 9 parámetros con L2 fijo, y su accuracy se mide con validación cruzada de 5 particiones dentro de la validación.
- **Éxito:** superar al general solo (0,825).

---

### IDEA-023: La comparación que pide el curso: VGG16, ResNet50 e InceptionV3 preentrenadas frente a desde cero · probada → EXP-055..EXP-058 (las tres superan a desde cero: +0,6 a +1,7 pp, y VGG16 con lr 1e-4)
- **Qué:** las tres arquitecturas de la entrega 3 con pesos de ImageNet, con la receta de fine-tuning que salga de EXP-052 y de una prueba de LP-FT [R60] en ResNet50: primero solo la cabeza y después todo con una lr menor, y BN congelada o adaptada [R66, R70]. Se comparan con sus runs desde cero (EXP-044/045, 3 semillas cada uno), con una semilla por variante (DEC-022).
- **Por qué:** es el núcleo del enunciado de la entrega 4. La transferibilidad baja con la distancia entre dominios [R12], y de ImageNet a imágenes aéreas hay mucha.
- **Coste/riesgo:** ~45 min por run a 224 px (estimación: hay que confirmarla con `tl_smoke`). **Éxito:** se informa la ganancia por arquitectura; no hay umbral.

### IDEA-024: Sondas lineales por profundidad · probada → EXP-052 (la última etapa transfiere peor que la cuarta: adaptar las capas altas)
- **Qué / por qué:** ver EXP-052. Decide cuánto congelar con un dato, no por convención [R12, R59].

### IDEA-025: Recuperar la escala perdida desde la huella del reescalado · en prueba → EXP-053
- **Qué / por qué:** ver EXP-053. Heurística propia que ataca el error dominante (las confusiones entre vehículos).

### IDEA-026: CLIP zero-shot como extremo del espectro de transferencia · en prueba → EXP-054
- **Qué / por qué:** ver EXP-054 [R62].

### IDEA-027: Dominio del preentreno: web frente a satélite con la misma arquitectura · probada → EXP-052 (sonda, satélite −6,4 pp) y EXP-060 (fine-tuning, satélite −2,5 pp)
- **Confirmado por el usuario (2026-10-28):** se pueden usar preentrenos de otras bases de datos, no solo ImageNet.
- **Qué:** DINOv3 ViT-L/16 preentrenado en 1 689 M imágenes web (LVD) frente al mismo modelo preentrenado en 493 M imágenes de satélite (SAT-493M) [R75]. Los dos están en keras-hub. La arquitectura, el método (DINOv3) y el tamaño son idénticos: solo cambian los datos del preentreno. Es el único factor, así que la diferencia mide el dominio. Primero con sonda lineal (EXP-052) y, si la diferencia es clara, con fine-tuning.
- **Alternativas descartadas por ahora:** SatMAE/fMoW [R65, R71] y Satlas (Swin-v2 sobre NAIP) solo existen en PyTorch y no tienen una pareja de ImageNet con la misma arquitectura. RemoteCLIP (preentreno sobre DOTA, DIOR y otros 8 conjuntos de detección; xView no está entre ellos) tampoco está en keras-hub.
- **Riesgo de solapamiento:** SAT-493M son imágenes de Maxar, y xView también (WorldView-3) [R72]. Puede que alguna escena del test esté entre las imágenes sin etiquetar del preentreno. No hay fuga de etiquetas, pero sí una posible ventaja transductiva: se dirá en el informe. Coste: ViT-L de 303 M de parámetros. La sonda es barata; el fine-tuning, unas 3-4 veces ViT-B (estimación).

### IDEA-028: CNN frente a ViT, más allá de la accuracy · prioridad media
- **Qué:** con la mejor CNN y el mejor ViT preentrenados y con fine-tuning: (a) en qué se fijan (Grad-CAM [R74] en la CNN, mapas de atención del token de clase en el ViT): ¿el objeto o su contexto?; (b) consistencia de la predicción entre las 4 rotaciones, porque una imagen aérea no tiene "arriba" y ImageNet sí.
- **Por qué:** ViT tiene menos sesgo inductivo de localidad [R61] y representaciones más uniformes entre capas [R73]. Con 18 000 imágenes, solo funciona preentrenado y con augmentation fuerte [R64].
- **Coste/riesgo:** ViT-B tiene 86 M de parámetros, unas 2-3 veces el coste de ResNet50 (pendiente de `tl_smoke`). **Éxito:** es un análisis; cualquier resultado sirve para el informe.

### IDEA-029: Destilar el mejor modelo preentrenado en la CNN propia de 112 px · prioridad media
- **Qué:** la CNN de la entrega 3 (EXP-043) aprende de las probabilidades suavizadas del mejor modelo de la entrega 4, además de las etiquetas [R56].
- **Por qué:** si mejora, el conocimiento de ImageNet llega a una red que nunca lo vio. Une las entregas 3 y 4 en el informe único (DEC-021).
- **Coste/riesgo:** hace falta predecir train con el profesor (con TTA, que no toca validación) y añadir la pérdida de destilación a `run_experiment`. **Éxito:** +≥ 1 pp de val accuracy sobre EXP-043 con la misma receta.

### IDEA-030: Más épocas con la receta de EXP-067 · prioridad baja
- **Qué:** la receta de EXP-067 con 45-60 épocas en lugar de 30 (mismo warmup; el coseno se estira).
- **Por qué:** la mejor época de EXP-067 es la última o casi (23-30 de 30) y la de EXP-070 (DINOv2-B) es la 30 en 3 folds, con train 0,87. MixUp/CutMix suelen necesitar entrenamientos más largos [R49, R50]; DeiT entrena 300 épocas [R82].
- **En contra:** en EXP-067, la val accuracy de las 6 últimas épocas varía menos de 0,2 pp por fold. Que la mejor época sea la última se explica sobre todo por el coseno (la lr llega a 0 al final) y por la EMA, que suaviza los últimos pasos; la curva no sigue subiendo. La ganancia esperada para DINOv3-L es pequeña (≤ 0,3 pp, estimación) y cuesta +50-100 % de GPU (~15 h más los 5 folds). Para DINOv2-B la ganancia puede ser mayor, pero EXP-071 muestra que no aporta al ensemble ni siquiera como segundo miembro.
- **Éxito:** regla de DEC-023 frente a EXP-067.

## Decisiones (DEC)


### IDEA-031: Cabeza sobre CLS + media de los parches, con el backbone de EXP-067 congelado · descartada por el usuario antes de ejecutarla (2026-10-30)
- **Qué:** con cada modelo de fold de EXP-067 congelado, extraer el token CLS y la media de los 196 tokens de parche (sin los 4 de registro), concatenarlos (2 × 1 024) y entrenar una cabeza lineal nueva con el train del fold. Se evalúa en el fold de validación → OOF.
- **Control obligatorio:** la misma cabeza reentrenada solo con el CLS. Sin él, la comparación con EXP-067 mezcla dos factores: reentrenar la cabeza y añadir la media de los parches.
- **Por qué:** las evaluaciones lineales de DINOv2 concatenan el CLS con la media de los parches [R-pendiente: Oquab et al. 2023, verificar la sección antes de citar]. La media resume el objeto entero; el CLS puede centrarse en lo más discriminativo.
- **En contra:** el backbone se ajustó para el CLS, y los parches no recibieron gradiente directo de la tarea. Además, la cabeza se entrena con features de imágenes que el backbone ya memorizó (train 0,92), más separables que las de validación.
- **Coste:** solo inferencia (~3 min por fold para 18 746 imágenes) + regresión logística. **Éxito:** regla de DEC-023 frente al control de solo CLS.

### IDEA-032: TTA D4 (4 rotaciones × 2 reflexiones) sobre EXP-067 · descartada por el usuario antes de ejecutarla (2026-10-30)
- **Qué:** media de las 8 vistas del grupo diedro D4 en la predicción de cada fold de validación → OOF completo.
- **Por qué:** una imagen aérea no tiene orientación privilegiada, así que las 8 vistas son igual de válidas [R8 §7.11].
- **En contra:** EXP-067 entrenó con `rot90` (sin reflexiones), así que ya es casi invariante a las 4 rotaciones. En la entrega 4, la TTA `rot90_shift4` sobre DINOv3 dio −0,1 pp (EXP-063). Se espera ≈ 0.
- **Coste:** 8 vistas × 3 750 imágenes por fold, ~5 min por fold.

### IDEA-033: Inferencia a 320 px con los modelos de EXP-067, sin reentrenar · descartada por el usuario antes de ejecutarla (2026-10-30)
- **Qué:** reescalado bicúbico a 320 px dentro del modelo (CHG-047). Los pesos cargan igual porque DINOv3 usa RoPE, sin embeddings de posición aprendidos.
- **En contra:** FixRes [R-pendiente: Touvron et al. 2019, verificar] muestra que probar a más resolución ayuda cuando el entrenamiento usa RandomResizedCrop, que hace ver los objetos más grandes de lo que se ven en test. EXP-067 no tiene augmentation de escala: a 320 px los objetos se verían 1,43 veces más grandes que en entrenamiento. Se espera una bajada. El reescalado no añade información, y EXP-068, reentrenado a 448, solo dio +0,13 pp en el fold 1.
- **Coste:** ~2,2 veces la inferencia a 224 px; minutos.

### IDEA-034: Ensemble de EXP-067 con modelos de familias distintas · descartada por el usuario antes de ejecutarla (2026-10-30)
- **Qué:** promedio ponderado de EXP-067 con otro modelo que se equivoque en imágenes distintas.
- **Limitaciones:**
  1. EXP-060 no es un modelo de validación cruzada: solo tiene validación limpia en las 1 875 imágenes del split 90/10, con un IC de ±1,6 pp que no detecta ganancias de menos de 1 pp.
  2. Los pesos de EXP-060 DINOv3-L web y sat se borraron (CHG-048). Quedan ViT-B/16 y DINOv2-B de EXP-060, EXP-062 (DINOv3-L) y las CNN de EXP-059 (ConvNeXt-T, EfficientNetV2-S, DenseNet121).
  3. EXP-071 ya muestra que DINOv2-B no aporta (w = 1).
- **Propuesta:** un cribado barato en esas 1 875 imágenes (OOF de EXP-067 + validación de cada candidato), midiendo qué fracción de los errores de EXP-067 acierta cada candidato. Solo si alguno complementa claramente, entrenarlo en 5 folds para hacer la búsqueda de peso en OOF, como EXP-071.

### IDEA-035: Análisis de errores de los vehículos (ruido de etiqueta frente a error del modelo) · probada → EXP-078 (88 % de los errores más seguros, irresolubles con la imagen)
- **Qué:** revisar a mano unos 100 errores OOF de EXP-067 entre Truck, Small car, Bus y Dump truck en los que el modelo esté más seguro. Clasificar cada uno como etiqueta dudosa o errónea, ambiguo a 224 px o error claro del modelo. Además, buscar recortes casi duplicados con etiquetas distintas.
- **Por qué:** el 87 % de los errores de Truck caen en esas tres clases, y son errores seguros (p media 0,66 de la clase elegida). Si la mayoría son ambigüedad o ruido, el techo está cerca y entrenar más no compensa; eso también es un resultado para el informe. Sin GPU.

### IDEA-036: Modelos finales con el 100 % de los datos etiquetados, receta de EXP-067 · probada → EXP-081 (zips verificados; sin validación posible)
- **Qué:** como EXP-065: N semillas de EXP-067 entrenadas con las 18 746 imágenes, 30 épocas fijas (la receta no usa early stopping), sustituyendo a los 5 modelos de fold, que vieron el 80 %.
- **Por qué:** EXP-066 (89 % de los datos de EXP-062) bajó 0,3 pp, así que pasar del 80 % al 100 % debería aportar unos +0,3-0,5 pp por modelo (estimación por la curva de aprendizaje). Parte de esa ganancia ya la da el promedio de 5 modelos.
- **Limitación:** no tiene validación posible; solo se puede verificar el zip, no se decide con el test (DEC-020). **Coste:** ~3,6 h de GPU por semilla.
- **2026-11-06:** el usuario la aprueba como paso 3 de 3, después de EXP-080: se entrena con la receta ganadora (EXP-067 o EXP-080), 3 semillas.

### IDEA-037: Ensemble de las dos recetas de DINOv3-L ya entrenadas · probada → EXP-079 (sustituto OOF: +0,27 pp [+0,03; +0,53])
- **Qué / por qué:** ver EXP-079. Sin coste de GPU; las dos recetas se equivocan en imágenes en parte distintas.

### IDEA-038: Sustituir CutMix por MixUp en la receta de EXP-067 · probada → EXP-080 (refutada: −0,08 pp, Truck sin cambios)
- **Qué / por qué:** ver EXP-080. Ataca el error de los vehículos: CutMix puede tapar el objeto pequeño centrado sin quitarle su parte de la etiqueta.

### IDEA-039: Volteos además de las rotaciones (grupo D4 completo) en la receta del ViT · probada → EXP-083 (no concluyente: −0,01 pp)
- **Qué / por qué:** ver EXP-083. Barata y con fundamento: las 8 vistas D4 de una foto aérea son igual de válidas.

### IDEA-040: Ajustar los hiperparámetros de la receta de EXP-067 por eliminatorias · probada → EXP-084 (lr8e5 aceptada, +0,27 pp; sin reentrenar el modelo final)
- **Qué / por qué:** ver EXP-084. Cribado en 2 folds y confirmación en 5 de las variantes prometedoras. Riesgo explícito: con muchas pruebas sobre los mismos folds alguna puede ganar por azar; por eso hay una regla fijada de antemano y se informa de los folds 3-5 por separado.

### IDEA-041: Cabeza sobre el token CLS + la media de los parches, entrenada con fine-tuning completo · probada → EXP-084 (`clsmean`: +0,07 pp en el cribado, no pasa)
- **Qué / por qué:** ver EXP-084. Distinta de IDEA-031 (descartada): aquella reentrenaba solo la cabeza sobre el modelo ya ajustado y congelado; aquí la cabeza nueva se entrena desde el principio junto con todo el modelo.

### DEC-001: La raíz del proyecto es `image_recognition/` (2026-10-02)
Aquí están el repositorio git, `CLAUDE.md`, la bitácora y la documentación. No se usa material de la carpeta padre: la documentación necesaria se añade a `references/`.

### DEC-002: Tracking de runs en CSV, no MLflow/W&B (2026-10-02)
Un CSV y una carpeta por run: sin dependencias, versionable y legible por Claude. Se revisará si el número de runs lo hace inmanejable (alternativa: TensorBoard o MLflow).

### DEC-003: Qué no se versiona (2026-10-02)
El dataset (`xview_recognition/`, se descarga del enlace del enunciado), los pesos (`*.keras`, `*.h5`), `prediction.json` y los PDF de `references/` (copyright). Las evidencias ligeras de cada run (`experiments/`) sí se versionan.

### DEC-004: GPU con Keras 3 sobre PyTorch en un `.venv` del proyecto (2026-10-03)
**Decisión:** entrenar con Keras 3 usando el backend PyTorch (`KERAS_BACKEND=torch`) y `torch 2.6.0+cu124`, en un `.venv` propio del proyecto. CUDA 12.4 es compatible con el driver 555.85 (CUDA 12.5).
**Por qué:** PyTorch publica ruedas con CUDA para Windows nativo, y Keras 3 ejecuta el mismo código con TensorFlow, JAX o PyTorch [R14]. El enunciado pide Keras, y el código del notebook sigue siendo Keras; solo cambian los imports. Como aún no hay ningún run, cambiar de backend ahora no rompe la comparabilidad entre experimentos.
**Alternativas descartadas:**
- **WSL2 con `tensorflow[and-cuda]`** [R13]: mantiene TensorFlow, pero obliga a montar otro Python en Ubuntu, conectar VS Code a WSL y leer el dataset desde `/mnt/c` (lento con miles de archivos pequeños) o copiarlo.
- **Google Colab:** GPU gratis, pero con sesiones limitadas y el dataset que subir en cada sesión.
- **Bajar a TF 2.10**, la última versión con GPU en Windows nativo [R13] (evaluado el 2026-10-03 a propuesta del usuario). En PyPI solo hay ruedas de `tensorflow 2.10.1` para cp37–cp310, así que hace falta instalar Python 3.10 (aquí solo hay 3.11 y 3.12). Trae Keras 2.10 en lugar de Keras 3 (`keras<2.11`). Hay que instalar aparte CUDA 11.2 y cuDNN 8.1 [R13], y es anterior a numpy 2, así que en la práctica exige numpy 1.x: sigue haciendo falta un entorno aparte. Además, la RTX 4050 (arquitectura Ada) es posterior a CUDA 11.2, así que dependería de que el driver compile el PTX (sin verificar). El código actual sí funcionaría: en Keras 2.10, `model.keras` se guarda como HDF5 (`is_hdf5_filepath` en `keras/saving/saving_utils.py`). Pero quedaría anclado a una API de 2022 durante el resto del curso.
- **Actualizar el torch del Python global:** `torchvision 0.18.1` y `torchaudio 2.3.1` fijan `torch==2.3.1+cu118`, así que habría que actualizarlos también, y podría afectar a otros proyectos que usan ese Python.

**Riesgo:** si la asignatura exige TensorFlow como motor y no solo la API de Keras, hay que pasar a WSL2. El código no cambia: basta con quitar `KERAS_BACKEND` y volver a `tensorflow.keras`.

### DEC-005: Repositorio remoto en GitHub (2026-10-03)
El remoto es `https://github.com/alexsierra45/image-recognition` (público), elegido por el usuario. Ya tenía un commit inicial con `LICENSE`: el primer commit local se hizo encima de él, sin forzar el push. Al ser público, todo lo versionado (notebook con salidas, bitácora, evidencias de los runs) queda visible. El dataset, los pesos y los PDF siguen fuera (DEC-003).

### DEC-006: Se adopta el plan de mejora de la ffNN en 9 fases (2026-10-03)
El usuario aporta un plan de mejora de la ffNN en 9 fases y pide ejecutarlo junto con la recomendación previa (IDEA-009 → EXP-001 → normalizar). Decisiones para encajarlo en este proyecto:
- **Restricciones del plan:** solo capas densas (`Dense`, `Flatten`, `Dropout`, `BatchNormalization`, `Rescaling`, `Resizing`, activaciones, regularizadores), optimizadores, schedulers, class weights y augmentation con numpy. Sin convoluciones ni modelos preentrenados. **El test no se usa para decidir nada**; solo genera `prediction.json` al final.
- **Métrica guía:** mean recall (macro) en validación, porque las clases están desbalanceadas. Secundarias: accuracy, `val_loss`, recall por clase (Helipad, Pylon, Cargo plane), parámetros y tiempo por época. Se mide además la brecha con train para diagnosticar subajuste o sobreajuste (`train_acc` y `train_mean_recall`, evaluados en modo inferencia).
- **Split estratificado** (`stratify=labels`, `random_state=1`). El plan pedía no tocar el split, pero el usuario eligió la recomendación EXP-001 = IDEA-003. Por eso el baseline se vuelve a ejecutar con el split nuevo (EXP-001), y es la referencia de todo lo que sigue. EXP-000 deja de ser comparable.
- **Backend:** el plan suponía Keras sobre torch; tras CHG-006 se usa TensorFlow con GPU en WSL2. La semilla se fija con `keras.utils.set_random_seed`, que siembra `random`, numpy y TF; `torch.manual_seed` no aplica.
- **Archivos** (nombres en inglés, como pide el plan), todos dentro de `experiments/` para no dispersar las evidencias: `experiments.csv`, `history/<id>.json`, `models/<id>.keras` (no versionados, regla `*.keras`), `plots/phase<N>_*.png` y `logs/`. Código: `xview_data.py`, `experiment_utils.py`, `plot_utils.py`, `sweep.py`, `hyperparameter_sweep.ipynb` (notebook auxiliar con gráficas e interpretación por fase). `experiments/runs.csv` sigue siendo el registro de los runs del notebook entregable.
- **IDs:** una entrada EXP por barrido de un solo factor (por ejemplo, "anchura de la capa oculta"), y una fila por variante en `experiments.csv`, con id `EXP-###_<variante>`. Los cambios que no deberían alterar el resultado (por ejemplo quitar el ReLU tras `Flatten`) son CHG, pero se verifican igual con un run.
- **Fase 1 en escalera:** el plan aplica juntas todas las correcciones de base, pero la regla de la bitácora es un factor por experimento. Se encadenan (EXP-002 normalizar → CHG-008 quitar el ReLU → EXP-003 callbacks → EXP-004 estandarizar), cada paso sobre el anterior, de modo que también se ve el efecto acumulado frente a EXP-001.
- **Elección entre variantes:** la de mayor mean recall. Con una sola semilla, diferencias de ~1 pp no son concluyentes [R9]; en ese caso se prefiere la variante más simple o con menos parámetros, y se dice. La mejor época se elige y se mide sobre la misma validación, así que todas las cifras son algo optimistas [R18]; afecta igual a todas las variantes. La fase 9 repite el modelo final con 3 semillas.
- **Commits:** uno por fase (elección del usuario), sin push.
- **Notebook entregable:** se mantiene su estructura y se actualiza en la fase 9 con el modelo final (caché, `Rescaling`, predicción por lotes, filtro `*.tif`) y una tabla resumen. Los barridos viven fuera (`sweep.py` + notebook auxiliar).

### DEC-007: Estilo de las figuras de las entregas (2026-10-03)
**Decisión del usuario:** las figuras del informe y de las slides usan el **mismo estilo que las de los experimentos** (`plot_theme.py`), con **textos en inglés** y en **PNG** (200 dpi), y se insertan así en LaTeX. Sustituye a lo que pedía el plan de entregas (etiquetas en español, estilo propio por contexto informe/slides y PDF vectorial), que se llegó a implementar y se descartó. Consecuencias: un solo PNG por figura para los dos documentos (cambia solo el ancho de inclusión); los nombres de clase se dejan en inglés también en tablas y texto, para que coincidan con las figuras; los pies de figura y el texto siguen en español.

### DEC-008: Alcance de la entrega 1: fases 0-5 (2026-10-03)
**Decisión del usuario.** El enunciado de la primera entrega pide diseñar y entrenar una ffNN eligiendo arquitectura, algoritmo de optimización y parámetros de entrenamiento, con un conjunto de validación para ajustar los hiperparámetros y decidir el punto de parada. Entran las fases 0-5 (baseline; normalización, callbacks y parada; resolución; arquitectura; activación; optimizador y batch). Quedan fuera las fases 6 (regularización), 7 (desbalance), 8 (augmentation) y 9 (ablación y EXP-018): sus experimentos y entradas de la bitácora no se tocan y servirán para una entrega posterior. El modelo final de la entrega es `EXP-010_bs256_sqrt_60ep` (0,578 ± 0,007 de mean recall); EXP-007 con batch 16 (0,587 ± 0,004) se cita como referencia del coste del batch grande. El notebook entregable se alinea con este modelo (CHG-013).
**Alternativas descartadas:** fases 0-6 (incluir la regularización y BatchNorm, final EXP-013, 0,590 ± 0,009) y mantener todo con las fases 7-9 como extras.

### DEC-009: Calendario de entregas del curso y reparto del trabajo ya hecho (2026-10-03)
El usuario aporta el enunciado de las cinco entregas: (1) ffNN: arquitectura, optimizador y parámetros de entrenamiento, con la validación para ajustar hiperparámetros y decidir la parada; (2) regularización de esa ffNN (penalizaciones de norma, Dropout, BatchNorm, data augmentation; sin CNN ni transfer learning); (3) CNN propias desde cero frente a arquitecturas conocidas (GoogLeNet, VGG, ResNet…) desde cero; (4) transfer learning con esas arquitecturas frente a la entrega 3; (5) experimentos pendientes y modelo final refinado.
**Reparto del plan de 9 fases (DEC-006):** fases 0-5 → entrega 1 (DEC-008); fase 6 (dropout, L2, BatchNorm) y fase 8 (augmentation) → entrega 2, con la ablación de la fase 9 como apoyo; fase 7 (desbalance de clases) e IDEA-010 → entrega 5.
**Entrega 2 (decidido por el usuario siguiendo la recomendación):** EXP-015 (augmentation) se midió sobre el modelo con pesos de clase (EXP-014); para presentar la augmentation solo como regularización se repite sobre el ganador de la fase 6 (EXP-013, sin pesos de clase): EXP-019 en adelante. **El desbalance de clases (fase 7) pasa a la entrega 5.**
**Consecuencia para la entrega 3:** la entrada de 16×16 (EXP-005) es una decisión propia de la ffNN; las CNN eligen su resolución de nuevo (la caché de 224×224 ya existe).
**Actualización (2026-10-17, el usuario):** el tratamiento del desbalance de clases no está reservado a la entrega 5: «se puede usar normal». Pasa a ser una fase de la entrega 3, sobre la CNN (D3-5 del plan de DEC-017). Ese mismo día, una sesión paralela lo había probado sobre la ffNN de la entrega 2 (EXP-029/DEC-014, sin commitear); el usuario pidió deshacer esos cambios y se borraron con sus runs, así que sus resultados no se citan y los IDs se reutilizan.

### DEC-010: El informe y las slides cuentan la misma historia (2026-10-03)
**Decisión del usuario.** Las slides se presentan guiándose por el informe: los dos documentos usan **las mismas figuras, en el mismo orden**. En el informe, para optimizar el espacio, dos figuras **relacionadas** pueden compartir fila (máximo 2, cada una con su pie y su número); figuras sin relación nunca van juntas. Cada figura se cita en el texto. `check_bundle.py` lo comprueba (CHG-016).
*Actualización (CHG-018, por las ediciones del usuario en el informe):* el análisis de la parada va en el resultado final, no en la fase 1, así que la normalización va sola. Las filas compartidas quedan en resolución + capacidad (fases 2-3). Orden común: class_distribution, normalisation, resolution_sweep, capacity, activation, lr_sweep, progress, stopping, per_class_recall.

### DEC-011: Un solo proyecto de Overleaf para todas las entregas (2026-10-15)
**Decisión del usuario.** No quiere crear un proyecto de Overleaf por entrega, sino tener todo en uno, organizado y con cada entrega separada.
- **Alternativas:**
  - (a) Cada documento principal dentro de la carpeta de su entrega. Overleaf no lo admite: el documento principal tiene que estar en la raíz [R36].
  - (b) Un documento principal en la raíz que cargue el de la subcarpeta con el paquete `import` [R36].
  - (c) **Elegida:** los documentos principales en la raíz (`delivery_NN_report.tex`, `delivery_NN_slides.tex`), y cada uno añade `delivery_NN/` a las rutas de búsqueda de LaTeX: `\input@path` para `\input` e `\IfFileExists`, y `\graphicspath` para las imágenes.
- **Por qué (c):** las secciones no cambian (siguen usando `figures/...` y `generated/...`), `common/` queda en una sola copia y cada documento solo carga las macros `\res{}` de su entrega, así que las claves repetidas entre entregas no chocan. `\graphicspath` hace falta porque en Beamer `\includegraphics` no encontraba las figuras solo con `\input@path`; se vio al compilar.
- **Restricción:** no puede haber carpetas `sections/`, `generated/` ni `figures/` en la raíz del proyecto, porque LaTeX busca primero allí.
- **Subir una entrega nueva:** con el botón Upload del proyecto existente se sube la carpeta `delivery_NN/` y los dos `.tex` principales. Overleaf conserva la estructura de las carpetas subidas [R37].

### DEC-012: La matriz de confusión del modelo final, siempre en su propia diapositiva antes de las conclusiones (2026-10-15)
**Regla del usuario, para todas las entregas.** En las slides, la matriz de confusión del modelo final va sola en el frame que precede a "Conclusiones…". Por DEC-010, la misma figura va también en el informe, al final del resultado final. Se usa la media de las matrices de las semillas normalizadas por filas: es la que cita el texto (`final-conf-*`). `check_bundle.py` da error si falta, y la plantilla ya trae el frame (CHG-022).

### DEC-013: Prueba de dos factores, capacidad × regularización, sobre el modelo de la entrega 2 (2026-10-16)
**Decisión del usuario**, tras revisar el método de un factor cada vez: probar la regularización y el Dropout variando la arquitectura, tomar la decisión más adecuada y seguir experimentando.
- **Motivo:** en la entrega 2, Dropout y L2 solo se juzgaron sobre 4 × 256. Esa red se eligió en la entrega 1 (fase 3) en parte porque las más grandes memorizaban, justo lo que la regularización debe corregir. Dropout está pensado para redes con capacidad de sobra [R5], así que la conclusión «Dropout no ayuda» solo valía para esa red.
- **Por qué dos factores:** lo que se mide es la interacción. Cambiando un solo factor cada vez, una técnica que solo funciona combinada con otra se infravalora; ya pasó con BatchNorm (+1,3 pp solo, −4,8 pp al quitarlo con augmentation: EXP-013, EXP-020). Es una excepción deliberada a la regla de un factor por experimento. Cada celda de la rejilla sigue comparándose con su base de la misma anchura y sin regularización.
- **Diseño (EXP-024):** sobre `EXP-021_final`, anchura de las 4 capas ocultas ∈ {256, 512, 1024} × {sin regularización, Dropout 0,2, Dropout 0,5, L2 1e-4}, con 3 semillas. Se mantiene todo lo demás: BN + rotaciones de 90°, lr 3,6e-3 y paciencias 25/8.
- **Criterio:** se adopta una celda si supera a EXP-021 en más que el ruido entre semillas (~1,5 pp de mean recall) sin perder accuracy. Si no, se mantiene 4 × 256 y la conclusión de la entrega se refuerza: la regularización tampoco ayuda con más capacidad.

### DEC-014: El notebook pasa a llamarse `xview_recognition.ipynb` (2026-10-17)
**Decisión del usuario** al empezar la entrega 3: «no sé si ffNN_example sea ya el mejor nombre… quiero que se vea la continuidad del trabajo y que luego todo sea reproducible».
- **Elegida:** `git mv ffNN_example.ipynb xview_recognition.ipynb`. Un solo notebook que evoluciona entrega a entrega; `git log --follow` conserva su historia, y cada entrega deja su versión exacta en una etiqueta (`delivery-01`, `delivery-02` y, al cerrar, `delivery-03`). Su tabla de progreso cubre todas las entregas.
- **Descartadas:** un notebook nuevo para las CNN, que dejaría `ffNN_example.ipynb` congelado, con la continuidad repartida entre dos archivos; y mantener el nombre, que ya no describe el contenido.
- Se actualizan las referencias que describen el estado actual (CLAUDE.md, la cabecera de esta bitácora, `tools/run_notebook.py` y el criterio de `build_figures.py`). Las entradas antiguas de la bitácora y las notas de las entregas 1 y 2 conservan el nombre antiguo, porque así se llamaba entonces.

### DEC-015: Las arquitecturas conocidas de la entrega 3 salen de `keras.applications`, desde cero (2026-10-17)
- **Elegidas:** VGG16 [R41], ResNet50 [R42] e InceptionV3 [R38], con `weights=None`. MobileNetV2 [R44] entra como referencia ligera.
- **Por qué estas:** son las mismas que en la entrega 4 tendrán pesos de ImageNet, así que «desde cero frente a preentrenada» será una comparación directa, con la misma arquitectura.
- **GoogLeNet:** su versión original, Inception v1 [R43], no existe en Keras. La familia la representa InceptionV3 y se dice así.
- **Cabeza común:** `include_top=False`, `pooling='avg'` → `Dense(13)`. El clasificador original de VGG16 (Flatten → 4096 → 4096, 50 M de parámetros a 112 px) está pensado para las 1 000 clases de ImageNet, y con una cabeza GAP la comparación entre arquitecturas solo cambia el extractor de características [R45].
- **Descartadas:** escribir a mano ResNet18 y GoogLeNet v1, más pequeñas y más cercanas a los artículos, pero sin equivalente preentrenado en Keras para la entrega 4.
- **Plan B:** si VGG16 sin BatchNorm no entrena desde cero, se documenta y se añade una variante con BN.

### DEC-016: Resolución de entrada de las CNN (2026-10-17)
- La entrada de 16×16 se eligió para la ffNN (EXP-005). Una CNN comparte pesos entre posiciones, así que más píxeles no le multiplican los parámetros como a la red densa, y debería aprovechar mejor el detalle.
- **Las CNN propias** barren {16, 32, 64, 112}; a 16 se compara a igual entrada con la ffNN.
- **Las arquitecturas conocidas** se entrenan a 112: InceptionV3 necesita al menos 75 px, la caché de 112 existe (705 MB en RAM) y cabe en la GPU de 6 GB.
- **224 queda fuera** por coste: unas 4 veces más cómputo, y su caché (2,8 GB, leída con memmap) no cabe holgada en los ~4 GB de RAM libres.
- La CNN propia final también se mide a 112, para comparar en igualdad de condiciones.

### DEC-017: Plan de la entrega 3 (2026-10-17)
**Plan aprobado por el usuario**, con un presupuesto de varios días de GPU y 3 semillas en todo lo que decide.
- **Método:** el de las entregas anteriores. Cada fase parte del ganador de la anterior y cambia un solo factor. Las decisiones del orden del ruido se toman con 3 semillas. Las interacciones esperadas se miden con rejillas pequeñas de dos factores (DEC-013).
- **Fases de la CNN propia:**
  - D3-1: la convolución a igual entrada (16×16) frente a la ffNN EXP-021.
  - D3-2: resolución.
  - D3-3: optimización (lr y batch).
  - D3-4: capacidad y reducción espacial (profundidad × anchura; MaxPool, AveragePool o stride 2 [R46]; cabeza GAP [R45] o Flatten).
  - D3-5: desbalance (pesos con raíz e inversos, sobremuestreo, logit adjustment [R51]).
  - D3-6: regularización revisada, con una criba de 1 semilla y después las mejores con 3: rotaciones, D4, desplazamientos y recorte con escala; brillo, contraste, saturación y ganancia por canal; Random Erasing [R47]; Cutout [R48]; MixUp [R49]; CutMix [R50]; Dropout en la cabeza; weight decay.
  - D3-7: CNN propia final.
- **Arquitecturas conocidas** (DEC-015): criba de lr con 1 semilla y después 3 semillas, con la misma receta que la CNN propia. MixUp y CutMix se prueban también sobre ellas.
- **D3-8: comparación final.** Se elige el modelo que entrena `xview_recognition.ipynb`.
- **Reproducibilidad:** se mantiene `enable_op_determinism`. La precisión mixta se adopta solo si acelera al menos 1,5× y conserva el determinismo (prueba de humo, CHG-028).

### DEC-018: La rejilla profundidad × resolución se adelanta a la optimización (2026-10-17)
- **Motivo:** EXP-030 muestra que, con 3 bloques, la resolución alta da subajuste, y el campo receptivo explica por qué: resolución y profundidad interactúan. Elegir la resolución con una sola profundidad fijaría 32 px por una limitación de la red, no de los datos. Además, la comparación en igualdad con las arquitecturas conocidas (a 112, DEC-016) necesita una CNN propia que funcione a 112.
- **Cambio en el plan de DEC-017:**
  - La fase D3-3 pasa a ser la rejilla de profundidad {3, 4, 5} bloques (filtros 32 → … → 512, duplicándose) × resolución {32, 64, 112}, con 3 semillas (EXP-031), al estilo de DEC-013.
  - La optimización (lr y batch) va después, sobre la celda ganadora.
  - Anchura, tipo de reducción espacial y cabeza siguen en la fase de capacidad.
- **Coste:** unas 11 h de GPU (18 runs nuevos, cada uno en su propio proceso).

### DEC-019: La referencia de validación pasa a ser la accuracy, no el mean recall (2026-10-23)
- **Qué se decide:** desde EXP-040, el checkpoint, EarlyStopping y ReduceLROnPlateau vigilan `val_accuracy` (`monitor='val_accuracy'`), y las decisiones entre variantes se toman con la val accuracy media de 3 semillas. El mean recall se sigue registrando como diagnóstico de las clases pequeñas.
- **Por qué:** lo pide el curso, que evalúa con accuracy. La métrica que se optimiza al elegir modelos debe ser la del objetivo [R8, §11.1]. El mean recall equivale a 1 − error balanceado, y desde EXP-003 se eligió por el desbalance.
- **Qué cambia (reanálisis sin reentrenar, CHG-030):** se tomó de nuevo la mejor época de cada run de la entrega 3, esta vez por `val_accuracy`, a partir del historial de `experiments/history/`. **Solo cambia una decisión: el tratamiento del desbalance** (EXP-034). Sin tratamiento, la base `EXP-032_bs128` da 0,778 ± 0,005 de accuracy. El *logit adjustment* da 0,768 ± 0,004 (−1,0 pp), el sobremuestreo 0,5 da 0,776 ± 0,001 (empata) y los pesos de clase dan 0,761-0,770. Era de esperar: el *logit adjustment* se diseñó para minimizar el error balanceado, no el error estándar [R51], así que a cambio del recall de las clases pequeñas sacrifica accuracy en las grandes. Las demás decisiones no cambian:
  - resolución y profundidad (EXP-031: 112 px/5 bloques es lo mejor por ambas métricas; se mantiene 32 px/4 bloques por coste);
  - batch 128 (EXP-032; los ganadores difieren, pero es un empate dentro del ruido);
  - capacidad (EXP-033: `avgpool` empata con la base, 0,778 frente a 0,778);
  - desplazamientos ±2 px (EXP-035, primeros por ambas métricas);
  - lr de las arquitecturas conocidas (EXP-038);
  - InceptionV3 > ResNet50 > VGG16 (EXP-039).
- **Limitación:** el reanálisis es aproximado. EarlyStopping y ReduceLROnPlateau siguieron al recall, así que con `val_accuracy` un run podría parar en otra época o bajar la lr en otro momento. Por eso se reentrena desde la última base sin tratamiento: EXP-040 (solo cambia el monitor) y EXP-041/EXP-042 sobre ella.
- **Alternativas descartadas:** reentrenar todo el plan (~50 h de GPU, cuando el reanálisis dice que casi nada cambia), y usar accuracy solo a partir de ahora (mezclaría criterios en la comparación final).

### DEC-020: El test del challenge no se usa para tomar decisiones (2026-10-27)
- **Qué se decide:** todas las decisiones (modelo, ensemble, TTA, hiperparámetros, combinación final) se toman **solo con la validación**. El test solo se usa para el envío final, y su nota se toma como medida, no como criterio. Se queda fuera:
  - mirar imágenes o predicciones de test para elegir algo;
  - adaptar el modelo al test aunque sea sin etiquetas (por ejemplo, reestimar las proporciones de clase del test con EM, Saerens et al. 2002);
  - enviar varias variantes y quedarse con la que mejor puntúe, que es sobreajustarse al leaderboard (Blum y Hardt, 2015).
- **Por qué:** el usuario lo señaló al proponerse lo anterior. Si la información del test guía decisiones, su nota deja de ser una estimación independiente de la generalización y sale optimista. Es el mismo motivo por el que la validación decide la época y no el train [R8, §5.3].
- **Lo que ya se hizo (2026-10-27), registrado por transparencia:**
  - Para explicar la diferencia entre validación y test, se comparó la distribución de clases predicha en test con la de validación. En test se predicen 2,6 veces más Motorboat y 0,4 veces Shipping container.
  - Se miraron 24 imágenes de test predichas como Motorboat; parecen barcos en su mayoría.
  - El brillo medio del test es más bajo (50 frente a 56).
  - De ahí sale la hipótesis de que **el test tenga otra distribución de clases**, pero **no se usa para ninguna decisión**. La corrección con EM que se propuso a partir de ella queda descartada (IDEA-020).
- **Consecuencia sobre la validación:** también está gastada. Muchas decisiones se han tomado sobre los mismos 1 875 recortes, así que sus cifras son optimistas. Para una estimación limpia haría falta un hold-out nuevo sacado del train o validación cruzada, y eso obliga a reentrenar. Queda para la entrega final. Para limitar el sesgo de selección, cada experimento de ensemble fija **antes de ejecutarse** cuál es su candidato, en lugar de quedarse con la mejor de muchas combinaciones.
- **Alternativas descartadas:** seguir usando el diagnóstico del test, por el sesgo; prescindir de él para siempre, cuando la nota final sí hace falta como medida.

---

### DEC-021: Las entregas 3 y 4 se entregan por separado pero comparten un solo informe y unas solas slides (2026-10-27)
**Decisión del usuario** (requisito del curso): las entregas 3 (CNN desde cero) y 4 (transfer learning) son dos entregas de modelo distintas, pero el informe es uno solo para las dos y se entrega al final, con la de TL. Las slides también son únicas (DEC-010: cuentan la misma historia que el informe).
- **Entrega 3 (modelo):** el notebook sigue entrenando una sola CNN propia con TTA (EXP-046) como modelo representativo y reproducible; el `prediction.zip` entregado es el del ensemble de 12 reentrenado con train + validación (EXP-051, test 81,65 %). El informe explica la diferencia. Se cierra con la etiqueta `delivery-03`.
- **Entrega 4 (modelo):** notebook y `prediction.zip` propios con transfer learning; etiqueta `delivery-04`.
- **Informe y slides:** una sola carpeta de fuentes `reports/delivery_03_04/` (`make bundle D=03_04`), que genera `delivery_03_04_report.tex` / `delivery_03_04_slides.tex` en el proyecto de Overleaf (DEC-011). Los scripts toman el nombre de la carpeta (`project_paths.name`), así que no hace falta cambiarlos. Su base es el modelo final de la entrega 2 y su historia es «desde cero → transfer learning», que es justo la comparación que pide la entrega 4 (DEC-009). No se crean `delivery_03/` ni `delivery_04/`.
- **Consecuencia:** el informe se escribe cuando estén los resultados de TL; hasta entonces no se generan los documentos de la entrega 3 por separado.

### DEC-022: En la entrega 4 se explora con una semilla y se compara con los runs desde cero que ya existen (2026-10-28)
**Decisión del usuario** ("¿es necesario seguir usando las 3 semillas?"), siguiendo la recomendación.
- **Exploración con una semilla (seed 1):** en la entrega 3 el ruido entre semillas fue pequeño (VGG16-BN 0,805 ± 0,003), así que diferencias de 2-3 pp se ven con una sola. Partiendo de los mismos pesos preentrenados, el ruido debería ser aún menor: solo cambian la cabeza y el orden de los datos. Hay que confirmarlo con el primer modelo que se repita.
- **3 semillas solo** cuando dos opciones queden a menos de ~1 pp y la decisión importe (regla 4 de CLAUDE.md), y en el modelo final presentado.
- **Sin repetir nada desde cero:** cada modelo preentrenado se compara con la media ± desviación de su arquitectura en EXP-043/044/045.
- **Enfoque de la entrega (petición del usuario, menos esquemático):** el hilo es un espectro de transferencia, de cero entrenamiento (CLIP, EXP-054) a features congeladas (EXP-052) y fine-tuning (IDEA-023), con ideas que atacan el error dominante (IDEA-025) y unen las dos entregas (IDEA-029).

### DEC-023: Entrega 5 con validación cruzada de 5 folds y regla de decisión pareada (2026-10-29)
**Decisión del usuario** (plan de la entrega 5, fases 0-7, con autorización para avanzar con todas las fases).
- **Por qué:** con una semilla y 1 875 imágenes de validación, el ruido es de ~0,7-0,8 pp y el min recall depende de ~11 Helipad. No se ven mejoras de ~1 pp. Con 5 folds, todas las imágenes tienen una predicción OOF y las comparaciones son pareadas (misma partición, misma semilla por fold) [R77, R9].
- **Protocolo:**
  - partición fija `experiments/folds_5.json` para todos los experimentos desde EXP-066;
  - fold k con semilla k;
  - métrica principal: **accuracy** (la del challenge); mean recall y min recall, secundarias.
- **Regla de decisión:** un cambio se acepta si la accuracy OOF mejora y (el IC bootstrap al 95 % de la diferencia pareada excluye el 0, o mejora en ≥ 4 de los 5 folds). Si no, es «no concluyente» y se queda la versión anterior.
- **Sesgo conocido:** la época se elige con el mismo fold con el que se mide, así que las OOF son algo optimistas. Es igual en todos los experimentos, y la comparación pareada sigue siendo justa.
- **Opciones de la fase 0, tomadas por mí y sin objeción del usuario:**
  - guardar solo los pesos (CHG-045), por la cuota de 1 TB del grupo;
  - en la fase 2, excluir del weight decay también los parámetros 1-D de LayerScale, como hace timm con todos los parámetros 1-D;
  - la fase 4 se salta: los recortes no conservan la caja original (bbox siempre [0, 0, 224, 224], TIF sin georreferencia) y sus ids no coinciden con ninguno de `xview_detection`.
- **El test** solo se carga en la fase 7, para el zip (DEC-020).

## Referencias externas

- **[R1]** LeCun, Bottou, Orr, Müller (1998). *Efficient BackProp*. En *Neural Networks: Tricks of the Trade*, Springer.
- **[R2]** He, Zhang, Ren, Sun (2015). *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*. ICCV.
- **[R3]** Cybenko (1989). *Approximation by superpositions of a sigmoidal function*. MCSS · Hornik (1991). *Approximation capabilities of multilayer feedforward networks*. Neural Networks.
- **[R4]** Kingma, Ba (2015). *Adam: A Method for Stochastic Optimization*. ICLR · Reddi, Kale, Kumar (2018). *On the Convergence of Adam and Beyond* (AMSGrad). ICLR.
- **[R5]** Srivastava et al. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR.
- **[R6]** Ioffe, Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML.
- **[R7]** Lam et al. (2018). *xView: Objects in Context in Overhead Imagery*. arXiv:1802.07856.
- **[R8]** Goodfellow, Bengio, Courville (2016). *Deep Learning*. MIT Press. (§6 MLP, §7 regularización, §8 optimización, §9 CNN)
- **[R9]** Bouthillier et al. (2021). *Accounting for Variance in Machine Learning Benchmarks*. MLSys.
- **[R10]** Buda, Maki, Mazurowski (2018). *A systematic study of the class imbalance problem in convolutional neural networks*. Neural Networks.
- **[R11]** Cui et al. (2019). *Class-Balanced Loss Based on Effective Number of Samples*. CVPR.
- **[R12]** Yosinski et al. (2014). *How transferable are features in deep neural networks?* NeurIPS.
- **[R13]** TensorFlow. *Install TensorFlow with pip* (sección Windows Native: "TensorFlow 2.10 was the last TensorFlow release that supported GPU on native Windows"). https://www.tensorflow.org/install/pip
- **[R14]** Keras. *Getting started with Keras: configuring your backend*. https://keras.io/getting_started/
- **[R15]** PyTorch. *Reproducibility* (notas de la documentación). https://pytorch.org/docs/stable/notes/randomness.html
- **[R16]** Amdahl (1967). *Validity of the single processor approach to achieving large scale computing capabilities*. AFIPS Spring Joint Computer Conference.
- **[R17]** Bishop (2006). *Pattern Recognition and Machine Learning*. Springer. (§4.1.7: el perceptrón no converge si los datos no son linealmente separables)
- **[R18]** Cawley, Talbot (2010). *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*. JMLR 11.
- **[R19]** Gonzalez, Woods (2018). *Digital Image Processing*, 4.ª ed. Pearson. (cap. 4: muestreo, aliasing y filtrado paso bajo antes de submuestrear)
- **[R20]** TensorFlow. *tf.config.experimental.enable_op_determinism* (documentación de la API). https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism
- **[R21]** Maas, Hannun, Ng (2013). *Rectifier Nonlinearities Improve Neural Network Acoustic Models*. ICML Workshop on Deep Learning for Audio, Speech and Language Processing. (LeakyReLU)
- **[R22]** Clevert, Unterthiner, Hochreiter (2016). *Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)*. ICLR.
- **[R23]** Hendrycks, Gimpel (2016). *Gaussian Error Linear Units (GELUs)*. arXiv:1606.08415.
- **[R24]** Klambauer, Unterthiner, Mayr, Hochreiter (2017). *Self-Normalizing Neural Networks*. NeurIPS. (SELU, `lecun_normal`, AlphaDropout)
- **[R25]** Glorot, Bengio (2010). *Understanding the difficulty of training deep feedforward neural networks*. AISTATS.
- **[R26]** Bengio (2012). *Practical Recommendations for Gradient-Based Training of Deep Architectures*. En *Neural Networks: Tricks of the Trade*, 2.ª ed., Springer. (§3.1.1: hiperparámetros de la red; la lr inicial como el hiperparámetro más importante, buscada en escala logarítmica)
- **[R27]** Sutskever, Martens, Dahl, Hinton (2013). *On the importance of initialization and momentum in deep learning*. ICML. (momentum clásico y de Nesterov)
- **[R28]** Goyal et al. (2017). *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*. arXiv:1706.02677. (regla lineal de la lr con el batch y warmup)
- **[R29]** Malladi, Lyu, Panigrahi, Arora (2022). *On the SDEs and Scaling Rules for Adaptive Gradient Algorithms*. NeurIPS. (regla de la raíz cuadrada para Adam/RMSprop)
- **[R30]** Keskar et al. (2017). *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima*. ICLR.
- **[R31]** Loshchilov, Hutter (2017). *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR. (schedule coseno; citada desde EXP-011, añadida a la lista en CHG-018)
- **[R32]** Loshchilov, Hutter (2019). *Decoupled Weight Decay Regularization*. ICLR. (AdamW; citada desde EXP-012, añadida a la lista en CHG-018)
- **[R33]** van Laarhoven (2017). *L2 Regularization versus Batch and Weight Normalization*. arXiv:1706.05350. (delante de BN, L2 no restringe la función y solo cambia la lr efectiva; citada en CHG-020)
- **[R34]** Li, Chen, Hu, Yang (2019). *Understanding the Disharmony between Dropout and Batch Normalization by Variance Shift*. CVPR. (citada en CHG-020)
- **[R35]** Santurkar, Tsipras, Ilyas, Madry (2018). *How Does Batch Normalization Help Optimization?* NeurIPS. (citada en CHG-020)
- **[R36]** Overleaf. *My main file is in a subfolder, but this is not allowed on Overleaf* (documentación de ayuda). https://www.overleaf.com/help/243-my-main-file-is-in-a-subfolder-but-this-is-not-allowed-on-overleaf-but-i-dont-want-to-change-my-folder-structure-and-slash-input-paths
- **[R37]** Overleaf. *Uploading files to a project* (documentación). https://docs.overleaf.com/managing-projects-and-files/adding-files-to-a-project/uploading-files-to-a-project
- **[R38]** Szegedy, Vanhoucke, Ioffe, Shlens, Wojna (2016). *Rethinking the Inception Architecture for Computer Vision*. CVPR. (§7: label smoothing)
- **[R39]** Müller, Kornblith, Hinton (2019). *When Does Label Smoothing Help?* NeurIPS.
- **[R40]** Krizhevsky, Sutskever, Hinton (2012). *ImageNet Classification with Deep Convolutional Neural Networks*. NeurIPS. (§4.1: promedio de la predicción sobre 10 recortes de cada imagen de test)
- **[R41]** Simonyan, Zisserman (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ICLR. (VGG)
- **[R42]** He, Zhang, Ren, Sun (2016). *Deep Residual Learning for Image Recognition*. CVPR. (ResNet)
- **[R43]** Szegedy et al. (2015). *Going Deeper with Convolutions*. CVPR. (GoogLeNet / Inception v1)
- **[R44]** Sandler, Howard, Zhu, Zhmoginov, Chen (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- **[R45]** Lin, Chen, Yan (2014). *Network In Network*. ICLR. (global average pooling como cabeza)
- **[R46]** Springenberg, Dosovitskiy, Brox, Riedmiller (2015). *Striving for Simplicity: The All Convolutional Net*. ICLR (workshop). (convoluciones con stride en lugar de pooling)
- **[R47]** Zhong, Zheng, Kang, Li, Yang (2020). *Random Erasing Data Augmentation*. AAAI.
- **[R48]** DeVries, Taylor (2017). *Improved Regularization of Convolutional Neural Networks with Cutout*. arXiv:1708.04552.
- **[R49]** Zhang, Cisse, Dauphin, Lopez-Paz (2018). *mixup: Beyond Empirical Risk Minimization*. ICLR.
- **[R50]** Yun, Han, Oh, Chun, Choe, Yoo (2019). *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*. ICCV.
- **[R51]** Menon, Jayasumana, Rawat, Jain, Veit, Kumar (2021). *Long-tail learning via logit adjustment*. ICLR.
- **[R52]** Luo, Li, Urtasun, Zemel (2016). *Understanding the Effective Receptive Field in Deep Convolutional Neural Networks*. NeurIPS. (el campo receptivo efectivo es mucho menor que el teórico)
- **[R53]** CeSViMa (UPM). *Guía de usuario de Magerit*: descripción general, ejecución de trabajos, aplicaciones y preguntas frecuentes. https://docs.cesvima.upm.es/magerit/ (consultada el 2026-10-23)
- **[R54]** Breiman (1996). *Bagging Predictors*. Machine Learning, 24(2), 123-140.
- **[R55]** Lakshminarayanan, Pritzel, Blundell (2017). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS. (ensembles de redes con inicializaciones distintas; el bagging no les aporta)
- **[R56]** Hinton, Vinyals, Dean (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531. (§5: modelos especialistas para grupos de clases confusas, con una clase "cajón" para el resto)
- **[R57]** Wolpert (1992). *Stacked Generalization*. Neural Networks, 5(2), 241-259.
- **[R58]** Yan, Zhang, Piramuthu, Jagadeesh, DeCoste, Di, Yu (2015). *HD-CNN: Hierarchical Deep Convolutional Neural Networks for Large Scale Visual Recognition*. ICCV.
- **[R59]** Kornblith, Shlens, Le (2019). *Do Better ImageNet Models Transfer Better?* CVPR. (sondas lineales y fine-tuning como medidas de transferencia)
- **[R60]** Kumar, Raghunathan, Jones, Ma, Liang (2022). *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution*. ICLR. (LP-FT: primero la cabeza, después todo)
- **[R61]** Dosovitskiy et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR.
- **[R62]** Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML. (CLIP)
- **[R63]** Oquab et al. (2024). *DINOv2: Learning Robust Visual Features without Supervision*. TMLR.
- **[R64]** Steiner, Kolesnikov, Zhai, Wightman, Uszkoreit, Beyer (2022). *How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers*. TMLR.
- **[R65]** Cong et al. (2022). *SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery*. NeurIPS.
- **[R66]** Li, Wang, Shi, Liu, Hou (2016). *Revisiting Batch Normalization For Practical Domain Adaptation*. arXiv:1603.04779. (AdaBN)
- **[R67]** Huang, Liu, van der Maaten, Weinberger (2017). *Densely Connected Convolutional Networks*. CVPR.
- **[R68]** Tan, Le (2021). *EfficientNetV2: Smaller Models and Faster Training*. ICML.
- **[R69]** Liu, Mao, Wu, Feichtenhofer, Darrell, Xie (2022). *A ConvNet for the 2020s*. CVPR. (ConvNeXt)
- **[R70]** Chollet. *Transfer learning & fine-tuning*. Guía de Keras, https://keras.io/guides/transfer_learning/ (BatchNorm en modo inferencia al descongelar).
- **[R71]** Christie, Fendley, Wilson, Mukherjee (2018). *Functional Map of the World*. CVPR. (fMoW)
- **[R72]** Lam et al. (2018). *xView: Objects in Context in Overhead Imagery*. arXiv:1802.07856.
- **[R73]** Raghu, Unterthiner, Kornblith, Zhang, Dosovitskiy (2021). *Do Vision Transformers See Like Convolutional Neural Networks?* NeurIPS.
- **[R74]** Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- **[R75]** Siméoni et al. (2025). *DINOv3*. arXiv:2508.10104. (ViT-7B destilado en ViT-L/16; variantes LVD-1689M y SAT-493M)
- **[R76]** Huang, Sun, Liu, Sedra, Weinberger (2016). *Deep Networks with Stochastic Depth*. ECCV. (saltar bloques residuales al azar; tasa lineal con la profundidad)

---
- **[R77]** Kohavi (1995). *A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection*. IJCAI. (validación cruzada estratificada de 10 o 5 folds)
- **[R78]** Efron, Tibshirani (1993). *An Introduction to the Bootstrap*. Chapman & Hall. (intervalos por percentiles)
- **[R79]** Clark, Luong, Le, Manning (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*. ICLR. (layer-wise lr decay)
- **[R80]** Bao, Dong, Piao, Wei (2022). *BEiT: BERT Pre-Training of Image Transformers*. ICLR. (LLRD en el fine-tuning de ViT)
- **[R81]** Polyak, Juditsky (1992). *Acceleration of Stochastic Approximation by Averaging*. SIAM J. Control Optim. (promedio de pesos; la EMA es su versión exponencial, usada en DeiT [R82])
- **[R82]** Touvron et al. (2021). *Training data-efficient image transformers & distillation through attention*. ICML. (DeiT: receta de ViT con MixUp/CutMix, label smoothing y EMA)
- **[R83]** Li, Jamieson, DeSalvo, Rostamizadeh, Talwalkar (2018). *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization*. JMLR 18(185). (eliminatorias sucesivas: evaluar muchas configuraciones con poco presupuesto y dar más solo a las mejores)
- **[R84]** Cawley, Talbot (2010). *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*. JMLR 11. (elegir con los mismos datos con los que se evalúa sesga la estimación al alza)

## Plantillas

<details>
<summary>EXP</summary>

```markdown
### EXP-###: <título>
- **Fecha:** AAAA-MM-DD · **Etapa:** ffNN/CNN/… · **Base:** EXP-### · **Estado:** pendiente / ejecutado / descartado
- **Hipótesis:** qué se espera y por qué.
- **Cambio:** el único factor que cambia respecto a la base.
- **Fundamento:** teoría con cita [C#, p. X] / [R#].
- **Configuración:** solo lo que difiere de la base.
- **Resultados:** run `<run_id>` · val acc · mean recall · min recall · hueco train-val · observaciones de la matriz de confusión y de las curvas.
- **Conclusión:** ¿se confirma la hipótesis? ¿por qué sí o no?
- **Siguiente paso:**
```
</details>

<details>
<summary>CHG / ISS / IDEA / DEC</summary>

```markdown
### CHG-###: <título> (AAAA-MM-DD)
Qué cambió, dónde (celdas) y por qué. Si afecta al modelo, es un EXP.

### ISS-###: <título> · abierta / resuelta (→ CHG/EXP-###)
Síntoma, causa y evidencia. Resolución.

### IDEA-###: <título> · prioridad alta/media/baja
- **Qué:** · **Por qué:** con cita · **Coste/riesgo:** · **Éxito:**

### DEC-###: <título> (AAAA-MM-DD)
Qué se decidió, alternativas descartadas y por qué.
```
</details>
