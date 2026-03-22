EXP_NAME="model_test"  

EPOCH=80
START_EPOCH=1        
LEARNING_RATE=1e-3
BATCH_SIZE=8
TRAIN_SIZE=448
TEST_SIZE=448
GPU_ID="1"          

# Dataset
DATASET_ROOT="/home/users/datasets"
TRAIN_ROOT="/home/users/datasets/train/cod10k_depth_train/"
VAL_ROOT="/home/users/datasets/test/"
SAVE_PATH="./snapshot/$EXP_NAME/"

# RESUME_PATH="/home/users/lbt/DQNet/snapshot/ReDAC1117/Net_epoch_70.pth"  
# RESUME_PATH="./snapshot/ReDAC1119/Net_epoch_best.pth" 

# Model and result path
PTH_NAME="Net_epoch_best.pth"
RESULT_PATH="./result/$EXP_NAME"
PTH_PATH="./snapshot/$EXP_NAME/$PTH_NAME"

# # train
# # --resume $RESUME_PATH \
python train.py \
  --epoch $EPOCH \
  --start_epoch $START_EPOCH \
  --lr $LEARNING_RATE \
  --batchsize $BATCH_SIZE \
  --trainsize $TRAIN_SIZE \
  --gpu_id $GPU_ID \
  --train_root "$TRAIN_ROOT" \
  --val_root "$VAL_ROOT" \
  --save_path "$SAVE_PATH" \
  --exp_name "$EXP_NAME"

# infer
python test.py \
  --testsize $TEST_SIZE \
  --result_path "$RESULT_PATH" \
  --pth_path "$PTH_PATH" \
  --exp_name "$EXP_NAME"

# eval
python eval.py \
  --result_path "$RESULT_PATH" \
  --exp_name "$EXP_NAME"