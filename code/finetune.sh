for drug in 36
do
    for fold in 0 1 2 3 4
    do
        CUDA_VISIBLE_DEVICES=0 python main.py \
            --log-id 1030-skin-fasted-${drug}-layer1/${drug}-${fold} \
            --train-path data/data_kfold/${drug}/${drug}_train_data_fasted_${fold}.csv \
            --valid-path data/data_kfold/${drug}/${drug}_valid_data_fasted_${fold}_simul.csv &    
        wait
    done
done