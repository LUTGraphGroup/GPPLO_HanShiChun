dataset=mimic4_icd9
name=mimic4_icd9_gpplo
output_dir=models/$dataset/$name
mkdir -p $output_dir
cat $0 > $output_dir/train.sh
export CUDA_VISIBLE_DEVICES=0
accelerate launch \
    src/main.py \
    --dataset $dataset \
    --name $name \
    --train_file data/$dataset/train.pkl \
    --validation_file data/$dataset/dev.pkl \
    --test_file data/$dataset/test.pkl \
    --code_description_file data/$dataset/codes.csv \
    --code_distribution_file data/$dataset/code_distribution.csv \
    --code_synonyms_file data/$dataset/code_synonym.json \
    --extra_code_description_file data/$dataset/extra_code_description.csv \
    --code_group_file data/$dataset/group_description.csv \
    --code_relation_file data/$dataset/code_hierarchy.csv \
    --model_name_or_path ../../autodl-tmp/RoBERTa-base-PM-M3-Voc-hf \
    --max_length 8192 \
    --chunk_size 128 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --per_device_eval_batch_size 2 \
    --num_train_epochs 8 \
    --num_warmup_steps 2000 \
    --use_cross_attention \
    --embed_code_query \
    --use_shuffle \
    --seed 42 \
    --use_rdrop \
    --rdrop_alpha 5.0 \
    --use_gender \
    --use_positive_loss \
    --positive_loss_alpha 0.002 \
    --find_best_threshold \
    --output_dir $output_dir
    
# shutdown -h now