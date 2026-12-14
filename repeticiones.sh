#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
DS=~/Anomalia/datasets/ucf_crime
IDX="opt-6.7b-coco+opt-6.7b+flan-t5-xxl+flan-t5-xl+flan-t5-xl-coco"
cd ~/Anomalia/lavad
for R in 2 3; do
  echo "run $R inicio $(date +%F_%T)" >> ~/Anomalia/tiempos.log
  conda activate lavad-llm
  python -m src.models.llm_anomaly_scorer --root_path $DS/frames --annotationfile_path $DS/annotations/test.txt --batch_size 8 --frame_interval 16 --score_summary --resume --context_prompt "$(cat ~/Anomalia/ctx.txt)" --format_prompt "$(cat ~/Anomalia/fmt.txt)" --output_summary_dir $DS/captions/summary/llama-2-13b-chat/$IDX/ --output_scores_dir $DS/scores/raw/llama-2-13b-chat-4bit/$IDX/completo_run$R/ --ckpt_dir ~/Anomalia/llama/Llama-2-13b-chat-hf --tokenizer_path ~/Anomalia/llama/Llama-2-13b-chat-hf/tokenizer.model > ~/Anomalia/score_completo_run$R.log 2>&1
  echo "run $R puntaje fin $(date +%F_%T)" >> ~/Anomalia/tiempos.log
  conda activate lavad-eval
  python ~/Anomalia/reconstruir_refinados.py $DS/scores/raw/llama-2-13b-chat-4bit/$IDX/completo_run$R/ $DS/filenames/clean_summary/llama-2-13b-chat/$IDX/ $DS/recon_4bit_run$R/
  python -m src.eval --root_path $DS/frames --annotationfile_path $DS/annotations/test.txt --temporal_annotation_file $DS/annotations/Temporal_Anomaly_Annotation_for_Testing_Videos.txt --scores_dir $DS/recon_4bit_run$R/ --similarity_dir $DS/similarity/clean_summary/llama-2-13b-chat/$IDX/ --captions_dir $DS/captions/clean_summary/llama-2-13b-chat/$IDX/ --output_dir $DS/eval_4bit_run$R/ --frame_interval 16 --num_neighbors 10 --normal_label 7
done
echo "todo terminado $(date +%F_%T)" >> ~/Anomalia/tiempos.log
