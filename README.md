# Anomalia: LAVAD con Llama-2-13b-chat cuantizado a 4 bits

Reproducción de [LAVAD](https://github.com/lucazanella/lavad) (*Harnessing Large Language Models for Training-free Video Anomaly Detection*, CVPR 2024) en el dataset **UCF-Crime**. El paso de puntaje se ejecuta con **Llama-2-13b-chat de Hugging Face cuantizado a 4 bits** (bitsandbytes), lo que permite correrlo en una sola GPU de 24 GB.

> El código de la carpeta `lavad/` proviene del repositorio original de Luca Zanella et al. Aquí se incluye con las modificaciones descritas abajo. Si usas este trabajo, cita el paper original (ver [Cita](#cita)).

## Resultados (UCF-Crime, 290 videos de test)

| Configuración | ROC AUC | PR AUC |
|---|---|---|
| Puntajes publicados por los autores | 0.8028 | 0.2708 |
| Llama-2-13b-chat 4 bits, corrida 1 | 0.7870 | 0.2347 |
| Llama-2-13b-chat 4 bits, corrida 2 | 0.7925 | 0.2475 |
| Llama-2-13b-chat 4 bits, corrida 3 | 0.7888 | 0.2344 |
| **Media de las 3 corridas** | **0.7895 ± 0.0028** | |

Parámetros: `--frame_interval 16 --num_neighbors 10`. El índice de captions usado es `opt-6.7b-coco+opt-6.7b+flan-t5-xxl+flan-t5-xl+flan-t5-xl-coco`. Hardware: NVIDIA RTX A5000 (24 GB). Cada corrida de puntaje tarda unas 3 horas (ver `tiempos.log`).

## Cambios respecto a LAVAD original

- **`lavad/src/models/hf_llama.py`** (nuevo): envoltorio con la misma interfaz que `libs/llama` (`Llama.build` y `chat_completion`), pero que carga el modelo con `transformers` y `BitsAndBytesConfig(load_in_4bit=True)`. Usa el formato de chat de Llama-2 (`[INST] <<SYS>> ... [/INST]`).
- **`lavad/src/models/llm_anomaly_scorer.py`**: importa `Llama` desde `src.models.hf_llama` en lugar de `libs.llama.llama`.
- **`lavad/src/eval.py`**: la importación de `visualize_video` se movió dentro de `if visualize:`. Así la evaluación no necesita las dependencias de visualización.

## Archivos en la raíz

| Archivo | Para qué sirve |
|---|---|
| `repeticiones.sh` | Corre las repeticiones completas: puntaje con el LLM, reconstrucción y evaluación. |
| `reconstruir_refinados.py` | Arma los puntajes por vecino que espera `src.eval` a partir de los puntajes crudos y de los `filenames` del índice de resúmenes. |
| `ctx.txt`, `fmt.txt` | *Context prompt* y *format prompt* usados con el LLM. |
| `test_llama.py` | Prueba rápida: carga el modelo en 4 bits, genera una frase e informa la VRAM usada. |
| `*.log` | Logs de las corridas: puntaje, tiempos y uso de GPU. |

## Lo que NO está en el repositorio

Por tamaño y por licencia, faltan:

1. **Pesos del modelo** → `llama/Llama-2-13b-chat-hf/`. Descárgalos de [meta-llama/Llama-2-13b-chat-hf](https://huggingface.co/meta-llama/Llama-2-13b-chat-hf) en Hugging Face. Para eso tienes que aceptar la licencia de Meta.
2. **Dataset UCF-Crime** → `datasets/ucf_crime/`. Debe contener `frames/`, `annotations/`, `captions/`, `index/`, `similarity/`, `filenames/` y `scores/`. Para obtener los datos y generar los pasos previos (extraer frames, captions e índices), sigue las instrucciones del [README de LAVAD](https://github.com/lucazanella/lavad) y los scripts de `lavad/scripts/` (`00_` a `05_`).

## Cómo ejecutar

Se usan dos entornos de conda: `lavad-llm` para el puntaje con el LLM y `lavad-eval` para la evaluación.

```bash
# 1. Probar que el modelo carga en 4 bits
python test_llama.py

# 2. Correr las repeticiones (puntaje + reconstrucción + evaluación)
bash repeticiones.sh
```

`repeticiones.sh` usa rutas absolutas bajo `~/Anomalia`. Ajústalas si el proyecto está en otra ubicación. Los resultados quedan en `datasets/ucf_crime/eval_4bit_run<N>/` (`roc_auc_nn_10.txt` y `pr_auc_nn_10.txt`).

## Cita

```bibtex
@inproceedings{zanella2024harnessing,
  title={Harnessing Large Language Models for Training-free Video Anomaly Detection},
  author={Zanella, Luca and Menapace, Willi and Mancini, Massimiliano and Wang, Yiming and Ricci, Elisa},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={18527--18536},
  year={2024}
}
```
