# Notas de revisión: entregas 3 y 4 (informe y slides conjuntos)

## Lo que necesita tu revisión antes de subirlo

1. **Notebook de la entrega 4 (pendiente).** El informe presenta como modelo de la entrega 4 el de EXP-062/064/065:
   DINOv3-L con stochastic depth, un bagging de 3 reentrenado con todos los datos, test 85,20 %. El notebook
   `xview_recognition.ipynb` sigue entrenando la CNN de la entrega 3, así que hay que prepararlo para que reproduzca
   esta receta antes de entregar. Si el notebook entrena un solo DINOv3-L, el informe ya lo cubre: el modelo único y
   el ensemble empatan en validación (0,857).
2. **Nota de test de la entrega 4:** accuracy 85,20 %, precision 85,61 %, recall 84,74 %. La diste tú
   (2026-11-06) y está en `delivery.yaml` → `constants`, con su fuente. Comprueba que corresponde al zip de EXP-065.
3. **Compilación:** no hay LaTeX en Magerit. Compílalo en Overleaf con pdfLaTeX y revisa sobre todo:
   - que las dos tablas anchas (`scratch_archs`, `transfer_variants`, con `\resizebox`) se lean bien;
   - que los frames con tabla (modelo de la entrega 3) quepan.
4. **Extensión:** el informe sale en unas 9,3 páginas estimadas (pediste 8-10) y las slides tienen 9 frames de
   contenido con 9,8 min de notas.

## Afirmaciones que no salen de `experiments/`

- **«1 700 millones de imágenes»** del preentreno de DINOv3 (LVD-1689M): del artículo [R75], no de un experimento.
- **«37 % menos de imágenes distintas»** en el bagging: es teórico (1 − 1/e ≈ 63,2 % de imágenes únicas en una
  muestra bootstrap), tal como lo razona LOGBOOK EXP-047/064.
- **«Las diferencias que se usan para decidir son de 1-3 pp» en transfer learning:** es una descripción general
  (DEC-022), no una cifra calculada.
- **Hiperparámetros escritos a mano** (lr 1e-3 / 3e-4 / 1e-4 / 3e-5, stochastic depth 0,2, ±2 / ±7 px, batch 32): son
  configuración, comprobada en `experiments.csv` (columna `config`).
- **La explicación de por qué el preentreno de satélite transfiere peor** («la diversidad del preentreno web pesa más
  que la coincidencia de dominio»): es la interpretación de LOGBOOK EXP-060, no algo demostrado.

## Discrepancias y decisiones de presentación

- **El «ruido entre semillas» global no se cita.** Con `run_scope` 29-65 sale 6,9 pp de accuracy, inflado por el
  colapso de VGG16 sin BN (std 0,32). Se citan en su lugar las desviaciones de cada variante (ISS-025).
- **El modelo final tiene dos caras:**
  - para las macros `final-*` (accuracy, mean recall, parámetros): EXP-062, el modelo único;
  - para la figura por clase y la matriz de confusión: el ensemble EXP-064, el que se envió.

  Los dos dan 0,857 de val accuracy, y el texto lo explica.
- **Los pasos 1-2 de la escalera** (CNN a 16 y 32 px) eligieron la época por mean recall, antes de DEC-019. Se avisa
  en el pie de la figura `progress`.
- **La comparación entre familias no es de un solo factor:** ViT a 224 px con lr 3e-5 frente a CNN a 112 px con su
  propia lr. Se dice explícitamente en el informe (sección de mejor preentreno y limitaciones).
- **La entrega 5** (validación cruzada, receta de fine-tuning de ViT, análisis de errores) queda fuera por decisión
  del usuario; solo se menciona como siguiente paso.
