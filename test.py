import torch
import torch.nn.functional as F
import numpy as np
import os, argparse
import cv2
# model
from model.FeatRef_revise import DecaFormer

from dataset.depth_dataloader import get_test_loader
from collections import OrderedDict
from utils.config import camo_path, cod10k_path, NC4K_path
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=448, help='testing size') # 
parser.add_argument('--result_path', type=str, default='/home/users/qhl/codebase/research/DQNet/result')
parser.add_argument('--pth_path', type=str, default='/home/users/qhl/codebase/research/DQNet/snapshot/default/Net_epoch_best.pth')
parser.add_argument('--exp_name', type=str, default='default_exp', help='the experiment name')
opt = parser.parse_args()

device_ids = [0]

test_datasets = OrderedDict([
                            ('CAMO', camo_path),
                            ('COD10K', cod10k_path),
                            ('NC4K', NC4K_path)
                            ])

print("Start to test...")
print("Experiment name: {}".format(opt.exp_name))

def test():
    for name, root in test_datasets.items():
        save_path = '{}/{}/{}/'.format(opt.result_path, opt.pth_path.split('/')[-2], name)
        print("Result will be saved into {}".format(save_path))
        test_loader = get_test_loader(root, opt.testsize)
        os.makedirs(save_path, exist_ok=True)

        model = DecaFormer(opt.testsize)
        model.load_state_dict({k.replace('module.',''):v for k,v in torch.load(opt.pth_path, weights_only=True).items()})
        model.cuda(device=device_ids[0])
        model.eval()

        for data in tqdm(test_loader):
            image, gt, depth, w, h, image_name = data
            base_name, ext = os.path.splitext(image_name[0])
            image_name = base_name + ".png"

            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            image = image.cuda(device=device_ids[0])
            depth = depth.cuda(device=device_ids[0])
            # inputs = torch.cat((image, depth), dim=0) # change

            results = model([image, depth])
            final_out = F.interpolate(results[4], size=(h, w), mode='bilinear', align_corners=False)
            final_out = final_out.data.cpu().numpy().squeeze()
            final_out = (final_out - final_out.min()) / (final_out.max() - final_out.min() + 1e-8)

            cv2.imwrite(save_path+image_name, final_out*255)

test()
print("Test finished")
