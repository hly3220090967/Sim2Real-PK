#!/bin/bash
source activate base

# path='data_skeleton/skeleton_single/skeleton_single.csv'
data_dir='data_skeleton/skeleton_single/'
data='skeleton_single.csv'
path=${data_dir}${data}
# path='data/valid_1016/valid_1016.csv'
period=145
n_partitions=8
echo $path
n_device=1
n_rest=$((${n_partitions} % ${n_device})) # 
n_times=$(((${n_partitions} - ${n_rest}) / ${n_device})) # n_files for each device 

# python src/0_partition.py --partition_path $path --period $period --n_partitions $n_partitions
# echo partition finished.

# for ((j=0; j<${n_times}; j=j+1))
# do
#     for ((i=0; i<${n_device}; i=i+1))
#     do
#         CUDA_VISIBLE_DEVICES=$i python src/1_fill.py --fill_path ${path/.csv/_$((${j}*${n_device}+$i)).csv} --period $period --log_name $((${j}*${n_device}+${i})) &
#     done
#     wait
# done
# for ((i=0; i<${n_rest}; i=i+1))
# do
#     CUDA_VISIBLE_DEVICES=$i python src/1_fill.py --fill_path ${path/.csv/_$((${n_times}*${n_device}+$i)).csv} --period $period --log_name $((${n_times}*${n_device}+${i})) &
# done
# wait

# # python src/1_fill.py --fill_path $path  --period $period
# # echo fill finished.
# # wait

# python src/2_merge.py --partition_path $path --period $period --n_partitions $n_partitions
# echo merge finished.

# python src/3_split.py --split_path ${path/.csv/_result.csv}
# echo split finished.
# wait

# # delete trash
# for ((i=0; i<${n_partitions}; i=i+1))
# do
#     python src/delete_trash.py --path logs/ddpm/${i}                # delete log
#     python src/delete_trash.py --path ${path/.csv/_${i}.csv}        # delete intermidiate files
#     python src/delete_trash.py --path ${path/.csv/_${i}-DDPM-fill.csv}
#     # python src/delete_trash.py --path ${path/.csv/-DDPM-fill.csv} 
# done

python src/data_utils.py --data_dir $data_dir --source_file ${data/.csv/_result_valid.csv} --target_file ${data/.csv/_valid.h5}
python src/data_utils.py --data_dir $data_dir --source_file ${data/.csv/_result_train.csv} --target_file ${data/.csv/_train.h5}
echo transferh5 finished
wait