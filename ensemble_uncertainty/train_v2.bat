@echo off
set PYTHONWARNINGS=ignore::FutureWarning
call :run nuc_ins Unet resnet34 8
call :run nuc_ins Unet densenet121 8
call :run nuc_ins UnetPlusPlus resnet34 8
call :run nuc_ins UnetPlusPlus densenet121 8
call :run cyto_ins Unet resnet34 1
call :run cyto_ins Unet densenet121 1
call :run cyto_ins UnetPlusPlus resnet34 1
call :run cyto_ins UnetPlusPlus densenet121 1
echo ALL DONE
goto :eof

:run
set D=runs\imagenet\run0\%1\%2_%3
if exist %D%\*epoch17.pth (
  echo SKIP %D% - already finished
  goto :eof
)
if exist %D% rmdir /s /q %D%
echo START %D%
python cervical_cell_sem_seg\my_train.py --task_type %1 --model_type %2 --encoder_name %3 --encoder_weights imagenet --pos_weight %4 --epochs_num 18 --batch_size 8 --gpu_devices 0 --num_workers 4 --save_model_dir runs/imagenet/run0
goto :eof