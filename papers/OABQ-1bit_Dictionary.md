# OABQ-1bit Specialized Terms Dictionary
## Diccionario de Términos Especializados

---

### A

**Ablation Study / Estudio de Ablación**
*EN:* A systematic experiment where components are removed from a model to measure their individual contribution to performance.
*ES:* Experimento sistemático donde se eliminan componentes de un modelo para medir su contribución individual al rendimiento.

**Activation / Activación**
*EN:* The output of a neuron or layer after applying an activation function to the weighted sum of inputs.
*ES:* La salida de una neurona o capa después de aplicar una función de activación a la suma ponderada de entradas.

**Activation-Aware Weight Quantization (AWQ) / Cuantización de Pesos Consciente de Activación**
*EN:* A quantization method that protects salient weights by observing activation magnitudes rather than weight magnitudes alone.
*ES:* Método de cuantización que protege pesos salientes observando magnitudes de activación en lugar de solo magnitudes de peso.

**Attention Mechanism / Mecanismo de Atención**
*EN:* A neural network component that allows the model to focus on different parts of the input sequence when producing each element of the output sequence.
*ES:* Componente de red neuronal que permite al modelo enfocarse en diferentes partes de la secuencia de entrada al producir cada elemento de la salida.

**Autoregressive Generation / Generación Autorregresiva**
*EN:* A generation method where each output token is conditioned on all previously generated tokens, used in language models.
*ES:* Método de generación donde cada token de salida se condiciona en todos los tokens previamente generados, usado en modelos de lenguaje.

---

### B

**BF16 (Brain Floating Point 16-bit) / Punto Flotante Brain 16-bit**
*EN:* A 16-bit floating-point format with 8 exponent bits and 7 mantissa bits, optimized for deep learning with reduced precision loss compared to FP16.
*ES:* Formato de punto flotante de 16 bits con 8 bits de exponente y 7 de mantisa, optimizado para aprendizaje profundo con menor pérdida de precisión que FP16.

**Binary Quantization / Cuantización Binaria**
*EN:* Compression of weights to 1-bit values, typically representing each weight as either -1 or +1 (or -alpha, +alpha after scaling).
*ES:* Compresión de pesos a valores de 1 bit, típicamente representando cada peso como -1 o +1 (o -alpha, +alpha después de escalado).

**BitNet b1.58 / BitNet b1.58**
*EN:* Microsoft's 1-bit native training approach using ternary weights {-1, 0, +1} requiring Quantization-Aware Training (QAT) from scratch.
*ES:* Enfoque de entrenamiento nativo de 1 bit de Microsoft usando pesos ternarios {-1, 0, +1} que requiere Entrenamiento Consciente de Cuantización (QAT) desde cero.

**Bits Per Weight (bpw) / Bits por Peso**
*EN:* A metric indicating the average number of bits used to represent each model parameter after quantization.
*ES:* Métrica que indica el número promedio de bits usados para representar cada parámetro del modelo después de la cuantización.

**Block / Bloque**
*EN:* In GGUF format, a structured data unit containing quantized weights and metadata for a specific layer or tensor.
*ES:* En formato GGUF, unidad de datos estructurada que contiene pesos cuantizados y metadatos para una capa o tensor específico.

**Bloom Filter / Filtro Bloom**
*EN:* A space-efficient probabilistic data structure used to test whether an element is a member of a set, with possible false positives but no false negatives.
*ES:* Estructura de datos probabilística eficiente en espacio usada para probar si un elemento pertenece a un conjunto, con posibles falsos positivos pero sin falsos negativos.

---

### C

**Calibration Data / Datos de Calibración**
*EN:* A representative dataset (typically 1,000-5,000 examples) used to determine optimal quantization parameters without retraining the model.
*ES:* Conjunto de datos representativo (típicamente 1,000-5,000 ejemplos) usado para determinar parámetros óptimos de cuantización sin reentrenar el modelo.

**Codebook / Libro de Códigos**
*EN:* In Product Quantization, a lookup table of centroid vectors used to represent subvectors of embeddings with integer codes.
*ES:* En Cuantización de Producto, tabla de búsqueda de vectores centroide usados para representar subvectores de embeddings con códigos enteros.

**Compensation Mode / Modo de Compensación**
*EN:* A strategy in binary quantization that adjusts the scale factor to account for the mass of removed salient weights, reducing reconstruction error.
*ES:* Estrategia en cuantización binaria que ajusta el factor de escala para compensar la masa de pesos salientes eliminados, reduciendo el error de reconstrucción.

**Compression Ratio / Ratio de Compresión**
*EN:* The ratio between the original model size and the quantized model size, expressed as a percentage or factor.
*ES:* Ratio entre el tamaño original del modelo y el tamaño cuantizado, expresado como porcentaje o factor.

**Context Window / Ventana de Contexto**
*EN:* The maximum number of tokens a language model can process in a single forward pass, determining its effective memory.
*ES:* Número máximo de tokens que un modelo de lenguaje puede procesar en un solo pase directo, determinando su memoria efectiva.

**CUDA Kernel / Kernel CUDA**
*EN:* A function executed on NVIDIA GPU cores, optimized for parallel computation. Custom kernels are required for efficient binary weight operations.
*ES:* Función ejecutada en núcleos GPU de NVIDIA, optimizada para computación paralela. Se requieren kernels personalizados para operaciones eficientes con pesos binarios.

---

### D

**DeltaNet / DeltaNet**
*EN:* A Gated DeltaNet architecture using linear recurrent attention instead of standard quadratic attention, replacing KV cache with fixed-size recurrent states.
*ES:* Arquitectura Gated DeltaNet que usa atención recurrente lineal en lugar de atención cuadrática estándar, reemplazando el caché KV con estados recurrentes de tamaño fijo.

**Dequantization / De-cuantización**
*EN:* The process of converting quantized weights back to higher precision for computation during inference.
*ES:* Proceso de conversión de pesos cuantizados de vuelta a mayor precisión para computación durante la inferencia.

**Dense-and-Sparse Quantization / Cuantización Densa-y-Esparsa**
*EN:* A quantization strategy (as in SqueezeLLM) that separates weights into dense (quantized) and sparse (high-precision) components.
*ES:* Estrategia de cuantización (como en SqueezeLLM) que separa pesos en componentes densos (cuantizados) y esparsos (de alta precisión).

---

### E

**Embedding / Embedding**
*EN:* A dense vector representation of tokens (words, subwords, or characters) in a high-dimensional space, typically stored as a lookup table.
*ES:* Representación vectorial densa de tokens (palabras, subpalabras o caracteres) en un espacio de alta dimensionalidad, típicamente almacenada como tabla de búsqueda.

**Error Compensation / Compensación de Error**
*EN:* A technique where binary quantization scales are adjusted to minimize the difference between original and reconstructed weight matrices.
*ES:* Técnica donde los escalados de cuantización binaria se ajustan para minimizar la diferencia entre matrices de peso originales y reconstruidas.

**Expert (MoE) / Experto (MoE)**
*EN:* A specialized sub-network within a Mixture-of-Experts layer, trained to handle specific types of tokens or patterns.
*ES:* Sub-red especializada dentro de una capa Mixture-of-Experts, entrenada para manejar tipos específicos de tokens o patrones.

**Extreme Outlier / Valor Atípico Extremo**
*EN:* A weight with magnitude > 0.5 (in normalized scale), representing less than 1% of parameters but contributing disproportionately to model output.
*ES:* Peso con magnitud > 0.5 (en escala normalizada), representando menos del 1% de parámetros pero contribuyendo desproporcionadamente a la salida del modelo.

---

### F

**FFN (Feed-Forward Network) / Red Feed-Forward**
*EN:* A fully connected neural network layer typically consisting of two linear transformations with a non-linear activation in between, used in transformer blocks.
*ES:* Capa de red neuronal completamente conectada típicamente consistiendo en dos transformaciones lineales con una activación no lineal intermedia, usada en bloques transformer.

**FP8 (8-bit Floating Point) / Punto Flotante 8-bit**
*EN:* An 8-bit floating-point format (E4M3 or E5M2) used for high-precision salient weights in mixed-precision quantization schemes.
*ES:* Formato de punto flotante de 8 bits (E4M3 o E5M2) usado para pesos salientes de alta precisión en esquemas de cuantización de precisión mixta.

**FP16 (Half Precision) / Precisión Media**
*EN:* A 16-bit floating-point format (IEEE 754 half-precision) with 5 exponent bits and 10 mantissa bits, commonly used for model inference.
*ES:* Formato de punto flotante de 16 bits (media precisión IEEE 754) con 5 bits de exponente y 10 de mantisa, comúnmente usado para inferencia de modelos.

---

### G

**Gated Attention / Atención con Compuertas (Gated)**
*EN:* An attention mechanism with gating mechanisms that control information flow, used in Qwen-AgentWorld alongside DeltaNet layers.
*ES:* Mecanismo de atención con mecanismos de compuerta que controlan el flujo de información, usado en Qwen-AgentWorld junto con capas DeltaNet.

**GGUF (GGML Universal File Format) / Formato de Archivo Universal GGML**
*EN:* A file format for storing quantized models, supporting various quantization types and extensible with custom block types like OABQ_BLOCK_BINARY.
*ES:* Formato de archivo para almacenar modelos cuantizados, soportando varios tipos de cuantización y extensible con tipos de bloque personalizados como OABQ_BLOCK_BINARY.

**Gradient Sensitivity / Sensibilidad al Gradiente**
*EN:* A saliency metric calculated as |dL/dw_i| * |w_i|, measuring a weight's impact on the model's output distribution.
*ES:* Métrica de saliencia calculada como |dL/dw_i| * |w_i|, midiendo el impacto de un peso en la distribución de salida del modelo.

**Group Size / Tamaño de Grupo**
*EN:* The number of consecutive weights sharing a single scale factor in grouped quantization, balancing compression and accuracy (e.g., 64, 128, 256).
*ES:* Número de pesos consecutivos que comparten un solo factor de escala en cuantización agrupada, balanceando compresión y precisión (ej. 64, 128, 256).

---

### H

**Hessian-Diagonal Saliency / Saliencia Diagonal Hessiana**
*EN:* A saliency estimation method using the diagonal of the approximate Hessian matrix to identify weights with high second-order impact on loss.
*ES:* Método de estimación de saliencia usando la diagonal de la matriz Hessiana aproximada para identificar pesos con alto impacto de segundo orden en la pérdida.

**Hutchinson Estimator / Estimador de Hutchinson**
*EN:* A stochastic trace estimation technique used to approximate the diagonal of the Hessian matrix without explicit computation.
*ES:* Técnica de estimación estocástica de traza usada para aproximar la diagonal de la matriz Hessiana sin computación explícita.

**Heavy Outlier / Valor Atípico Pesado**
*EN:* A weight with magnitude between 0.01 and 0.1 (in normalized scale), representing 2-3% of parameters but contributing 30-50% of L2 norm.
*ES:* Peso con magnitud entre 0.01 y 0.1 (en escala normalizada), representando 2-3% de parámetros pero contribuyendo 30-50% de la norma L2.

---

### I

**Inference / Inferencia**
*EN:* The process of using a trained model to make predictions or generate outputs from new input data.
*ES:* Proceso de usar un modelo entrenado para hacer predicciones o generar salidas a partir de nuevos datos de entrada.

**IQ1_S / IQ1_S**
*EN:* llama.cpp's most aggressive post-training quantization (~1.56 bits per weight), consistently showing poor performance due to uniform quantization.
*ES:* La cuantización post-entrenamiento más agresiva de llama.cpp (~1.56 bits por peso), mostrando consistentemente pobre rendimiento debido a cuantización uniforme.

---

### J

**Jaccard Similarity / Similitud de Jaccard**
*EN:* A statistic used for comparing the similarity and diversity of sample sets, here applied to compare salience masks from different calibration domains.
*ES:* Estadística usada para comparar la similitud y diversidad de conjuntos de muestras, aquí aplicada para comparar máscaras de saliencia de diferentes dominios de calibración.

---

### K

**Kernel / Kernel**
*EN:* In GPU computing, a function designed to run in parallel across many threads. OABQ-1bit requires three custom CUDA kernels for efficient inference.
*ES:* En computación GPU, función diseñada para ejecutarse en paralelo a través de muchos hilos. OABQ-1bit requiere tres kernels CUDA personalizados para inferencia eficiente.

**KV Cache (Key-Value Cache) / Caché Clave-Valor**
*EN:* A memory structure storing key and value tensors from previous tokens to avoid recomputation in autoregressive attention, the primary memory bottleneck for long contexts.
*ES:* Estructura de memoria que almacena tensores clave y valor de tokens previos para evitar recomputación en atención autorregresiva, el cuello de botella principal de memoria para contextos largos.

---

### L

**Layer-Adaptive Sparsity / Esparcidad Adaptativa por Capa**
*EN:* A strategy where different layers use different sparsity thresholds for salient weights, based on empirical analysis of each layer type's sensitivity.
*ES:* Estrategia donde diferentes capas usan diferentes umbrales de esparsidad para pesos salientes, basada en análisis empírico de la sensibilidad de cada tipo de capa.

**LM Head (Language Model Head) / Cabeza del Modelo de Lenguaje**
*EN:* The final linear layer that maps hidden states to vocabulary logits, generating token predictions. Kept at full precision in OABQ-1bit.
*ES:* Capa lineal final que mapea estados ocultos a logits de vocabulario, generando predicciones de tokens. Mantenida en precisión completa en OABQ-1bit.

**Long-Context / Contexto Largo**
*EN:* The capability to process sequences of hundreds of thousands to millions of tokens, requiring significant memory for KV cache or recurrent states.
*ES:* Capacidad de procesar secuencias de cientos de miles a millones de tokens, requiriendo memoria significativa para caché KV o estados recurrentes.

---

### M

**Mask (Salience Mask) / Máscara (Máscara de Saliencia)**
*EN:* A boolean tensor indicating which weights must be preserved in high precision (True) versus which can be quantized to binary (False).
*ES:* Tensor booleano que indica qué pesos deben preservarse en alta precisión (True) versus cuáles pueden cuantizarse a binario (False).

**Matrix-Vector Multiplication (GEMV) / Multiplicación Matriz-Vector**
*EN:* A fundamental linear algebra operation in neural networks where a weight matrix multiplies an input vector, heavily optimized in inference kernels.
*ES:* Operación fundamental de álgebra lineal en redes neuronales donde una matriz de peso multiplica un vector de entrada, fuertemente optimizada en kernels de inferencia.

**Mixture-of-Experts (MoE) / Mezcla de Expertos**
*EN:* An architecture where multiple specialized sub-networks (experts) are conditionally activated per token via a routing mechanism, enabling massive models with sparse computation.
*ES:* Arquitectura donde múltiples sub-redes especializadas (expertos) se activan condicionalmente por token vía un mecanismo de enrutamiento, permitiendo modelos masivos con computación esparsa.

**Moderate Outlier / Valor Atípico Moderado**
*EN:* A weight with magnitude between 0.01 and 0.1 (normalized), representing ~5% of parameters in transformer layers.
*ES:* Peso con magnitud entre 0.01 y 0.1 (normalizado), representando ~5% de parámetros en capas transformer.

**MTP (Multi-Token Prediction) / Predicción Multi-Token**
*EN:* A training and inference technique where the model predicts multiple future tokens simultaneously using auxiliary prediction heads, improving training efficiency and generation speed.
*ES:* Técnica de entrenamiento e inferencia donde el modelo predice múltiples tokens futuros simultáneamente usando cabezas de predicción auxiliares, mejorando la eficiencia de entrenamiento y velocidad de generación.

---

### N

**Non-Salient Weights / Pesos No Salientes**
*EN:* Weights identified as having low impact on model output, suitable for aggressive quantization to 1-bit binary representation.
*ES:* Pesos identificados como de bajo impacto en la salida del modelo, adecuados para cuantización agresiva a representación binaria de 1 bit.

---

### O

**OABQ-1bit (Outlier-Aware Binary Quantization) / Cuantización Binaria Consciente de Valores Atípicos**
*EN:* A hybrid post-training quantization method combining 1-bit binary weights for most parameters with FP8 salient weights, designed for ultra-long context inference.
*ES:* Método híbrido de cuantización post-entrenamiento que combina pesos binarios de 1 bit para la mayoría de parámetros con pesos salientes FP8, diseñado para inferencia de contexto ultra-largo.

**OABQ-GGUF / OABQ-GGUF**
*EN:* An extension of the GGUF file format with three new block types for OABQ-1bit: OABQ_BLOCK_BINARY, OABQ_BLOCK_FP8, and OABQ_BLOCK_PQ.
*ES:* Extensión del formato de archivo GGUF con tres nuevos tipos de bloque para OABQ-1bit: OABQ_BLOCK_BINARY, OABQ_BLOCK_FP8 y OABQ_BLOCK_PQ.

**OOM (Out Of Memory) / Sin Memoria**
*EN:* An error condition where GPU memory is exhausted, the primary constraint that OABQ-1bit addresses for long-context inference.
*ES:* Condición de error donde la memoria GPU se agota, la restricción principal que OABQ-1bit aborda para inferencia de contexto largo.

**Outlier / Valor Atípico (Outlier)**
*EN:* A weight with magnitude significantly larger than the distribution median, carrying disproportionate signal and requiring high-precision preservation.
*ES:* Peso con magnitud significativamente mayor que la mediana de la distribución, llevando señal desproporcionada y requiriendo preservación de alta precisión.

**Outlier Hypothesis / Hipótesis del Valor Atípico**
*EN:* The theoretical foundation of OABQ-1bit stating that a small fraction of weights (outliers) contribute disproportionately to model quality and must be protected from quantization.
*ES:* Fundamento teórico de OABQ-1bit que establece que una pequeña fracción de pesos (valores atípicos) contribuye desproporcionadamente a la calidad del modelo y debe protegerse de la cuantización.

**Overhead / Sobrecarga**
*EN:* Additional memory or computation required beyond the raw model weights, including metadata, temporary buffers, and framework-specific allocations (typically ~15% in llama.cpp).
*ES:* Memoria o computación adicional requerida más allá de los pesos brutos del modelo, incluyendo metadatos, buffers temporales y asignaciones específicas del framework (típicamente ~15% en llama.cpp).

---

### P

**Perplexity / Perplejidad**
*EN:* A metric measuring how well a probability model predicts a sample, calculated as the exponential of the average negative log-likelihood. Lower is better.
*ES:* Métrica que mide qué tan bien un modelo de probabilidad predice una muestra, calculada como la exponencial de la log-verosimilitud negativa promedio. Menor es mejor.

**Post-Training Quantization (PTQ) / Cuantización Post-Entrenamiento**
*EN:* Quantization applied to an already-trained model without retraining, as opposed to Quantization-Aware Training (QAT) which modifies the training process.
*ES:* Cuantización aplicada a un modelo ya entrenado sin reentrenamiento, en oposición al Entrenamiento Consciente de Cuantización (QAT) que modifica el proceso de entrenamiento.

**Product Quantization (PQ) / Cuantización de Producto**
*EN:* A vector compression technique splitting high-dimensional vectors into subvectors and quantizing each subvector separately using a codebook of centroids.
*ES:* Técnica de compresión vectorial que divide vectores de alta dimensionalidad en subvectores y cuantiza cada subvector separadamente usando un libro de códigos de centroides.

---

### Q

**Q2_K_XL / Q2_K_XL**
*EN:* A llama.cpp quantization format using 2-bit weights with extra-large blocks, representing ~12 GB for Qwen-AgentWorld-35B-A3B but insufficient for 1M context on 24GB VRAM.
*ES:* Formato de cuantización de llama.cpp usando pesos de 2 bits con bloques extra-grandes, representando ~12 GB para Qwen-AgentWorld-35B-A3B pero insuficiente para contexto de 1M en VRAM de 24GB.

**Q4_K_M / Q4_K_M**
*EN:* A llama.cpp 4-bit quantization format with medium blocks, offering a balance between size (~22 GB for this model) and quality but still insufficient for 1M context.
*ES:* Formato de cuantización de 4 bits de llama.cpp con bloques medianos, ofreciendo balance entre tamaño (~22 GB para este modelo) y calidad pero aún insuficiente para contexto de 1M.

**Q8_0 / Q8_0**
*EN:* An 8-bit integer quantization format used for KV cache compression, enabling 1M token context to fit within 24GB VRAM when combined with OABQ-1bit.
*ES:* Formato de cuantización entera de 8 bits usado para compresión de caché KV, permitiendo contexto de 1M tokens caber dentro de 24GB VRAM cuando se combina con OABQ-1bit.

**QAT (Quantization-Aware Training) / Entrenamiento Consciente de Cuantización**
*EN:* Training a model with quantization constraints from the beginning, as in BitNet, producing models natively compatible with low-bit inference.
*ES:* Entrenar un modelo con restricciones de cuantización desde el principio, como en BitNet, produciendo modelos nativamente compatibles con inferencia de bajos bits.

**QLoRA / QLoRA**
*EN:* A parameter-efficient fine-tuning method that quantizes the base model to 4-bit while adding trainable Low-Rank Adaptation (LoRA) adapters.
*ES:* Método de ajuste fino eficiente en parámetros que cuantiza el modelo base a 4 bits mientras añade adaptadores de Adaptación de Bajo Rango (LoRA) entrenables.

**Quantization / Cuantización**
*EN:* The process of reducing the precision of model weights and/or activations from high-precision formats (FP32/FP16) to lower bit-widths (INT8, INT4, 1-bit) to reduce memory and computation.
*ES:* Proceso de reducción de la precisión de pesos y/o activaciones del modelo desde formatos de alta precisión (FP32/FP16) a anchos de bit más bajos (INT8, INT4, 1 bit) para reducir memoria y computación.

---

### R

**Reconstruction Error / Error de Reconstrucción**
*EN:* The difference between original weight values and their quantized-and-dequantized approximations, minimized through error-compensated scaling.
*ES:* Diferencia entre valores de peso originales y sus aproximaciones cuantizadas-y-de-cuantizadas, minimizada a través de escalado compensado de error.

**Recurrent State / Estado Recurrente**
*EN:* In DeltaNet, a fixed-size memory vector updated at each timestep, replacing the growing KV cache of traditional attention.
*ES:* En DeltaNet, vector de memoria de tamaño fijo actualizado en cada paso de tiempo, reemplazando el caché KV creciente de la atención tradicional.

**Router (MoE Router) / Enrutador (Enrutador MoE)**
*EN:* A gating network that determines which experts process each token in a Mixture-of-Experts layer, kept at FP16 precision due to its sensitivity to quantization error.
*ES:* Red de compuerta que determina qué expertos procesan cada token en una capa Mixture-of-Experts, mantenida en precisión FP16 debido a su sensibilidad al error de cuantización.

**Routed Expert / Experto Enrutado**
*EN:* One of 256 specialized sub-networks in Qwen-AgentWorld's MoE architecture, of which only 8 are activated per token via the router.
*ES:* Uno de 256 sub-redes especializadas en la arquitectura MoE de Qwen-AgentWorld, de las cuales solo 8 se activan por token vía el enrutador.

---

### S

**Saliency / Saliencia**
*EN:* A measure of a weight's importance to model output quality, calculated via gradient sensitivity or Hessian-aware metrics to identify which weights must be preserved.
*ES:* Medida de la importancia de un peso para la calidad de salida del modelo, calculada vía sensibilidad al gradiente o métricas conscientes de Hessiana para identificar qué pesos deben preservarse.

**Saliency Mask / Máscara de Saliencia**
*EN:* A boolean tensor marking which weights are salient (preserved in high precision) versus non-salient (quantized to binary), generated during calibration.
*ES:* Tensor booleano que marca qué pesos son salientes (preservados en alta precisión) versus no salientes (cuantizados a binario), generado durante la calibración.

**Salient Weights / Pesos Salientes**
*EN:* Weights identified as critical to model performance, preserved in FP8 or higher precision while the majority of weights are quantized to 1-bit.
*ES:* Pesos identificados como críticos para el rendimiento del modelo, preservados en FP8 o mayor precisión mientras la mayoría de pesos se cuantizan a 1 bit.

**Scale Factor / Factor de Escala**
*EN:* A per-group floating-point value (typically FP16) that scales binary {-1, +1} weights back to their approximate original magnitudes during dequantization.
*ES:* Valor de punto flotante por grupo (típicamente FP16) que escala pesos binarios {-1, +1} de vuelta a sus magnitudes originales aproximadas durante la de-cuantización.

**Shared Expert / Experto Compartido**
*EN:* An expert in MoE architecture that is always activated (in addition to routed experts), providing common knowledge across all tokens. Kept at high precision in OABQ-1bit.
*ES:* Experto en arquitectura MoE que siempre se activa (además de expertos enrutados), proporcionando conocimiento común a través de todos los tokens. Mantenido en alta precisión en OABQ-1bit.

**Sign Function / Función Signo**
*EN:* A mathematical function returning -1 for negative inputs, +1 for positive inputs, and typically 0 for zero, used to binarize weights.
*ES:* Función matemática que retorna -1 para entradas negativas, +1 para entradas positivas, y típicamente 0 para cero, usada para binarizar pesos.

**Sparse Activation / Activación Esparsa**
*EN:* In MoE models, the property where only a small fraction of parameters (e.g., 9 of 256 experts) are active for any given token, reducing computation but not memory.
*ES:* En modelos MoE, la propiedad donde solo una pequeña fracción de parámetros (ej. 9 de 256 expertos) están activos para cualquier token dado, reduciendo computación pero no memoria.

**Sparsity / Esparcidad**
*EN:* The fraction of weights that are zero or can be treated as negligible. In OABQ-1bit, "sparsity" refers to the fraction of weights treated as non-salient (quantized to binary).
*ES:* Fracción de pesos que son cero o pueden tratarse como insignificantes. En OABQ-1bit, "esparcididad" se refiere a la fracción de pesos tratados como no salientes (cuantizados a binario).

**Speculative Decoding / Decodificación Especulativa**
*EN:* An inference acceleration technique using a small draft model to predict multiple tokens ahead, verified by the main model in parallel.
*ES:* Técnica de aceleración de inferencia usando un modelo borrador pequeño para predecir múltiples tokens adelante, verificados por el modelo principal en paralelo.

**State Transition Matrix / Matriz de Transición de Estado**
*EN:* In DeltaNet, the weight matrix governing how recurrent states evolve between tokens, a critical component kept at higher precision due to error accumulation risks.
*ES:* En DeltaNet, la matriz de peso que gobierna cómo evolucionan los estados recurrentes entre tokens, un componente crítico mantenido en mayor precisión debido a riesgos de acumulación de error.

**Subvector / Subvector**
*EN:* A segment of a high-dimensional vector used in Product Quantization, typically 8-16 dimensions, quantized independently with its own codebook.
*ES:* Segmento de un vector de alta dimensionalidad usado en Cuantización de Producto, típicamente 8-16 dimensiones, cuantizado independientemente con su propio libro de códigos.

---

### T

**Ternary Quantization / Cuantización Ternaria**
*EN:* A quantization scheme using three values {-1, 0, +1} instead of binary {-1, +1}, exploiting natural sparsity at the cost of 1.58 bits per weight.
*ES:* Esquema de cuantización usando tres valores {-1, 0, +1} en lugar de binario {-1, +1}, explotando esparsidad natural al costo de 1.58 bits por peso.

**Threshold / Umbral**
*EN:* A cutoff value in saliency calibration determining which weights are classified as salient versus non-salient, typically set per-layer-type.
*ES:* Valor de corte en calibración de saliencia que determina qué pesos se clasifican como salientes versus no salientes, típicamente establecido por tipo de capa.

---

### U

**Uniform Quantization / Cuantización Uniforme**
*EN:* A quantization approach treating all weights equally with the same precision, criticized in OABQ-1bit for destroying critical outliers along with redundant weights.
*ES:* Enfoque de cuantización que trata todos los pesos igualmente con la misma precisión, criticado en OABQ-1bit por destruir valores atípicos críticos junto con pesos redundantes.

---

### V

**VRAM (Video RAM) / VRAM (Memoria de Video)**
*EN:* GPU memory used for storing model weights, activations, and KV cache during inference. The 24GB limit of consumer GPUs like RTX 4090 is the primary constraint addressed by OABQ-1bit.
*ES:* Memoria GPU usada para almacenar pesos del modelo, activaciones y caché KV durante la inferencia. El límite de 24GB de GPUs de consumo como RTX 4090 es la restricción principal abordada por OABQ-1bit.

---

### W

**Weight Matrix / Matriz de Pesos**
*EN:* A 2D tensor of parameters in a linear layer, the primary target of quantization. OABQ-1bit processes these matrices by separating salient and non-salient elements.
*ES:* Tensor 2D de parámetros en una capa lineal, el objetivo principal de la cuantización. OABQ-1bit procesa estas matrices separando elementos salientes y no salientes.

**Whitepaper / Libro Blanco**
*EN:* An authoritative report or guide informing readers concisely about a complex issue and presenting the issuing body's philosophy on the matter.
*ES:* Informe o guía autoritativa que informa a los lectores concisamente sobre un tema complejo y presenta la filosofía del organismo emisor sobre el asunto.

---

### Appendix: Model-Specific Terms

**Qwen-AgentWorld-35B-A3B**
*EN:* A state-of-the-art agentic model with 35B total parameters (3B active), featuring Gated DeltaNet architecture, 256-expert MoE, MTP, and 1,010,000 token context window.
*ES:* Modelo agentico de última generación con 35B parámetros totales (3B activos), con arquitectura Gated DeltaNet, MoE de 256 expertos, MTP y ventana de contexto de 1,010,000 tokens.

**Gated DeltaNet / DeltaNet con Compuertas**
*EN:* A hybrid architecture combining linear recurrent attention (DeltaNet) with gated mechanisms, using fixed-size recurrent states instead of KV cache for 30 of 40 layers.
*ES:* Arquitectura híbrida que combina atención recurrente lineal (DeltaNet) con mecanismos de compuerta, usando estados recurrentes de tamaño fijo en lugar de caché KV para 30 de 40 capas.

**1Sat Ordinals / 1Sat Ordinals**
*EN:* A Bitcoin SV protocol for inscribing data on-chain using spendable outputs with specific script patterns, as referenced in user context (not directly in whitepaper but in user's domain).
*ES:* Protocolo de Bitcoin SV para inscribir datos en cadena usando salidas gastables con patrones de script específicos, referenciado en contexto de usuario (no directamente en el whitepaper pero en el dominio del usuario).

---

*Dictionary compiled from OABQ-1bit: Outlier-Aware Binary Quantization for Ultra-Large Context Inference*
*Version: 1.0 | Date: 2026-06-25*
*Author: Tomás Díaz <tomas@bsv.direct>*
