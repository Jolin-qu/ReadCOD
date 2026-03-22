import os
import cv2
from tqdm import tqdm
import os, argparse
from py_sod_metrics import MAE, Emeasure, Fmeasure, Smeasure, WeightedFmeasure
from utils import config
from collections import OrderedDict

parser = argparse.ArgumentParser()
parser.add_argument('--result_path', type=str, default='/home/users/qhl/codebase/research/DQNet/result')
parser.add_argument('--exp_name', type=str, default='ReDAC1105', help='the experiment name')
opt = parser.parse_args()

print("Start to evaluation...")
print("Experiment name: {}".format(opt.exp_name))

test_dataset = OrderedDict([
                            ('CAMO', config.camo_path),
                            ('COD10K', config.cod10k_path),
                            ('NC4K', config.NC4K_path)
                            ])

eval_result_path = os.path.join(opt.result_path)
eval_result_file=open("{}/eval_results.txt".format(eval_result_path), "a")

for name, path in test_dataset.items():
    print("Eval dataset: {}".format(name))
    gt_root = os.path.join(path, "GT")
    pred_root = '{}/{}'.format(opt.result_path, name)
    mask_name_list = sorted(os.listdir(pred_root))
    FM = Fmeasure()
    WFM = WeightedFmeasure()
    SM = Smeasure()
    EM = Emeasure()
    M = MAE()
    for mask_name in tqdm(mask_name_list, total=len(mask_name_list)):
        mask_path = os.path.join(gt_root, mask_name)
        pred_path = os.path.join(pred_root, mask_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        FM.step(pred=pred, gt=mask)
        WFM.step(pred=pred, gt=mask)
        SM.step(pred=pred, gt=mask)
        EM.step(pred=pred, gt=mask)
        M.step(pred=pred, gt=mask)

    fm = FM.get_results()["fm"]
    wfm = WFM.get_results()["wfm"]
    sm = SM.get_results()["sm"]
    em = EM.get_results()["em"]
    mae = M.get_results()["mae"]

    results = {
        "Smeasure": sm,
        "wFmeasure": wfm,
        "MAE": mae,
        "adpEm": em["adp"],
        "meanEm": em["curve"].mean(),
        "maxEm": em["curve"].max(),
        "adpFm": fm["adp"],
        "meanFm": fm["curve"].mean(),
        "maxFm": fm["curve"].max(),
    }

    print(results)
    eval_result_file.write(name + ' ' + str(results) + '\n')

print("Eval finished")