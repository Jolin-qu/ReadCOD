import os
import torch
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from torchvision.utils import make_grid

from model.FeatRef_revise import DecaFormer

from dataset.depth_dataloader import get_train_loader, get_test_loader, get_train_loader_root
from utils.utils import clip_gradient, adjust_lr, get_coef, cal_ual
from torchvision import transforms
from tensorboardX import SummaryWriter
import logging
import torch.backends.cudnn as cudnn
from torch import optim
from collections import OrderedDict
from utils.config import *
import sys
from py_sod_metrics import MAE, Emeasure, Fmeasure, Smeasure, WeightedFmeasure
from tqdm import tqdm
from torch.autograd import Variable
from thop import profile
import torch.nn as nn

sys.path.append(os.path.join(os.path.dirname(__file__), 'lib'))

test_datasets = OrderedDict([
                            ('CAMO', camo_path),
                            ('COD10K', cod10k_path),
                            ('NC4K', NC4K_path)
                            ])

def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()

def dice_loss(predict, target):
    smooth = 1
    p = 2
    valid_mask = torch.ones_like(target)
    predict = predict.contiguous().view(predict.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)
    valid_mask = valid_mask.contiguous().view(valid_mask.shape[0], -1)
    num = torch.sum(torch.mul(predict, target) * valid_mask, dim=1) * 2 + smooth
    den = torch.sum((predict.pow(p) + target.pow(p)) * valid_mask, dim=1) + smooth
    loss = 1 - num / den
    return loss.mean()

def train(train_loader, model, optimizer, epoch, save_path, writer):
    global step
    model.train()
    loss_all = 0
    epoch_step = 0
    try:
        for i, (images, gts, depths) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            images = images.cuda(device=device_ids)
            gts = gts.cuda(device=device_ids)
            depths = depths.cuda(device=device_ids)

            preds = model([images, depths])

            loss_mid = structure_loss(preds[0], gts) + structure_loss(preds[1], gts) + structure_loss(preds[2], gts) + \
                        structure_loss(preds[3], gts)
            loss_final = structure_loss(preds[4], gts)

            loss = loss_mid + 2 * loss_final

            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            step += 1
            epoch_step += 1
            loss_all += loss.data
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} Loss_mid: {:.4f} Loss_final:{:0.4f}'.
                format(datetime.now(), epoch, opt.epoch, i, total_step, loss.data, loss_mid.data, loss_final.data))
        
            if i % 20 == 0 or i == total_step or i == 1:
                print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} Loss_mid: {:.4f} Loss_final:{:0.4f}'.
                      format(datetime.now(), epoch, opt.epoch, i, total_step, loss.data, loss_mid.data, loss_final.data))
                logging.info(
                    '[Train Info]: Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} Loss_mid: {:.4f} Loss_final:{:0.4f}'.
                        format(epoch, opt.epoch, i, total_step, loss.data, loss_mid.data, loss_final.data))
                writer.add_scalars('Loss_Statistics',
                                   {'Loss_init': loss_mid.data, 'Loss_final': loss_final.data, 'Loss_total': loss.data},
                                   global_step=step)
                grid_image = make_grid(images[0].clone().cpu().data, 1, normalize=True)
                writer.add_image('RGB', grid_image, step)
                grid_image = make_grid(gts[0].clone().cpu().data, 1, normalize=True)
                writer.add_image('GT', grid_image, step)
                grid_image = make_grid(depths[0].clone().cpu().data, 1, normalize=True)
                writer.add_image('DEPTH', grid_image, step)

                res = preds[0][0].clone()
                res = res.sigmoid().data.cpu().numpy().squeeze()
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                writer.add_image('Pred_mid_0', torch.tensor(res), step, dataformats='HW')

                res = preds[1][0].clone()
                res = res.sigmoid().data.cpu().numpy().squeeze()
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                writer.add_image('Pred_mid_1', torch.tensor(res), step, dataformats='HW')

                res = preds[2][0].clone()
                res = res.sigmoid().data.cpu().numpy().squeeze()
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                writer.add_image('Pred_mid_2', torch.tensor(res), step, dataformats='HW')

                res = preds[3][0].clone()
                res = res.sigmoid().data.cpu().numpy().squeeze()
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                writer.add_image('Pred_mid_3', torch.tensor(res), step, dataformats='HW')

                res = preds[4][0].clone()
                res = res.sigmoid().data.cpu().numpy().squeeze()
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                writer.add_image('Pred_final', torch.tensor(res), step, dataformats='HW')

        loss_all /= epoch_step
        logging.info('[Train Info]: Epoch [{:03d}/{:03d}], Loss_AVG: {:.4f}'.format(epoch, opt.epoch, loss_all))
        writer.add_scalar('Loss-epoch', loss_all, global_step=epoch)
        if epoch % 10 == 0 and epoch >= 20:
            model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(model_state, save_path + 'Net_epoch_{}.pth'.format(epoch))
    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save(model_state, save_path + 'Net_epoch_{}.pth'.format(epoch + 1))
        print('Save checkpoints successfully!')
        raise

def val(test_loader, model, epoch, save_path, writer):
    global best_mae, best_epoch
    model.eval()
    with torch.no_grad():
        mae_sum = 0
        mae_sum_edge = 0
        for data in tqdm(test_loader):
            image, gt, depth, w, h, _ = data
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            image = image.cuda(device=device_ids)
            depth = depth.cuda(device=device_ids)

            results = model([image, depth])
            res = results[4]

            res = res.data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (opt.trainsize * opt.trainsize)

        mae = mae_sum / len(test_loader)
        writer.add_scalar('MAE', mae, global_step=epoch)
        print('Epoch: {}, MAE: {}, bestMAE: {}, bestEpoch: {}.'.format(epoch, mae, best_mae, best_epoch))
        if epoch == 1:
            best_mae = mae
            best_epoch = 1
        else:
            if mae < best_mae:
                best_mae = mae
                best_epoch = epoch
                model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                torch.save(model_state, save_path + 'Net_epoch_best.pth')
                print('Save state_dict successfully! Best epoch:{}.'.format(epoch))
        logging.info(
            '[Val Info]:Epoch:{} MAE:{} bestEpoch:{} bestMAE:{}'.format(epoch, mae, best_epoch, best_mae))

def eval(test_loader, model, epoch):
    model.eval()
    to_pil = transforms.ToPILImage()
    FM = Fmeasure()
    WFM = WeightedFmeasure()
    SM = Smeasure()
    EM = Emeasure()
    M = MAE()
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, labels, dp, w, h, _ = data

            image = Variable(img).cuda(device=device_ids)
            depth = Variable(dp).cuda(device=device_ids)
            labels = Variable(labels).cuda(device=device_ids)
            preds = model([image, depth])

            prediction = np.array(transforms.Resize((h, w))(to_pil(preds[4].data.squeeze(0).cpu())))
            labels = np.array(transforms.Resize((h, w))(to_pil(labels.data.squeeze(0).cpu())))

            FM.step(pred=prediction, gt=labels)
            WFM.step(pred=prediction, gt=labels)
            SM.step(pred=prediction, gt=labels)
            EM.step(pred=prediction, gt=labels)
            M.step(pred=prediction, gt=labels)
        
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
    
    for key, value in results.items():
        print("{}: {:0.4f}".format(key, value))
    
    logging.info(
            '[Eval Info]: Epoch: {} S-measure:{:0.4f} wFmeasure:{:0.4f} MAE:{:0.4f} adpEm:{:0.4f} meanEm:{:0.4f} maxEm:{:0.4f} adpFm:{:0.4f} meanFm:{:0.4f} maxFm:{:0.4f} '.format(
                epoch,
                results["Smeasure"],
                results["wFmeasure"],
                results["MAE"],
                results["adpFm"],
                results["meanEm"],
                results["maxEm"],
                results["adpFm"],
                results["meanFm"],
                results["maxFm"]))
    return

def filter_state_dict(state_dict, model):
    model_state_dict = model.state_dict()
    filtered_dict = {}
    for k, v in state_dict.items():
        if k in model_state_dict and v.shape == model_state_dict[k].shape:
            filtered_dict[k] = v
        else:
            print(f"Skip mismatched key: {k} (model has {'yes' if k in model_state_dict else 'no'}, shape mismatch: {v.shape} vs {model_state_dict[k].shape if k in model_state_dict else 'N/A'})")
    return filtered_dict

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=160, help='epoch number')
    parser.add_argument('--start_epoch', type=int, default=1, help='start epoch number for resume training')
    parser.add_argument('--lr', type=float, default=1e-2, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=16, help='training batch size')
    parser.add_argument('--optimizer', type=str, default='SGD', help='choosing optimizer')
    parser.add_argument('--trainsize', type=int, default=384, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float, default=0.9, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int, default=5, help='every n epochs decay learning rate')
    parser.add_argument('--load', type=str, default=None, help='load pretrained weights (only model state_dict)')
    parser.add_argument('--resume', type=str, default=None, help='resume training from checkpoint (contains model+optimizer state)')
    parser.add_argument('--gpu_id', type=str, default='1', help='train use gpu')
    parser.add_argument('--train_root', type=str, default='/home/users/qhl/datasets/train/cod10k_depth_train/',
                        help='the training rgb images root')
    parser.add_argument('--val_root', type=str, default='/home/users/qhl/dataset/COD/datasets/test/',
                        help='the test rgb images root')
    parser.add_argument('--exp_name', type=str, default='default_exp', help='the experiment name')
    parser.add_argument('--save_path', type=str, default='./snapshot/default/', help='the path to save model and log')
    opt = parser.parse_args()

    cudnn.benchmark = True

    # GPU configuration
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    physical_device_ids = [int(id) for id in opt.gpu_id.split(',')]
    device_ids = 0
    print(f'Using Physical GPU: {physical_device_ids}, Logical GPU: {device_ids}')

    # Build model
    model = DecaFormer(opt.trainsize)
    model = model.cuda(device=device_ids)
    if len(physical_device_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(len(physical_device_ids))))
    print('Model built successfully: DecaFormer')

    # Initialize global variables
    best_mae = 1.0
    best_epoch = 0
    step = 0

    # Load pretrained weights (model only)
    if opt.load is not None:
        try:
            state_dict = torch.load(opt.load, map_location=f'cuda:{device_ids}', weights_only=True)
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            filtered_dict = filter_state_dict(state_dict, model)
            model.load_state_dict(filtered_dict, strict=False)
            print(f'Successfully loaded pretrained weights from {opt.load}')
        except Exception as e:
            print(f'Warning: Failed to load pretrained weights {opt.load}: {str(e)}')

    # Resume training (full checkpoint: model + optimizer + training state)
    resume_epoch = opt.start_epoch
    if opt.resume is not None:
        try:
            checkpoint = torch.load(opt.resume, map_location=f'cuda:{device_ids}', weights_only=False)
            model_state_dict = checkpoint.get('state_dict', checkpoint)
            filtered_dict = filter_state_dict(model_state_dict, model)
            model.load_state_dict(filtered_dict, strict=False)
            print(f'Successfully resumed model from {opt.resume}')

            if 'optimizer' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer'])
                print('Successfully resumed optimizer state')

            if 'best_mae' in checkpoint:
                best_mae = checkpoint['best_mae']
            if 'best_epoch' in checkpoint:
                best_epoch = checkpoint['best_epoch']
            if 'epoch' in checkpoint:
                resume_epoch = checkpoint['epoch'] + 1
                print(f'Resume training from epoch {resume_epoch} (last trained epoch: {checkpoint["epoch"]})')
        except Exception as e:
            print(f'Error: Failed to resume from {opt.resume}: {str(e)}')
            raise

    # Optimizer configuration
    if opt.optimizer == 'AdamW':
        print('Using AdamW optimizer')
        optimizer = torch.optim.AdamW(model.parameters(), opt.lr, weight_decay=1e-4)
    elif opt.optimizer == 'SGD':
        print('Using SGD optimizer')
        optimizer = torch.optim.SGD(model.parameters(), opt.lr, momentum=0.9)
    else:
        print('Using Adam optimizer')
        optimizer = torch.optim.Adam(model.parameters(), opt.lr)

    # Create save directory
    save_path = opt.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Load data
    print('Loading data...')
    train_loader = get_train_loader(image_root=opt.train_root + 'Imgs/',
                              gt_root=opt.train_root + 'GT/',
                              depth_root=opt.train_root + 'DepthV3/',
                              edge_root=None,
                              batchsize=opt.batchsize,
                              trainsize=opt.trainsize,
                              num_workers=16)

    test_loaders = []
    for name, root in test_datasets.items():
        dataset = get_test_loader(data_root=root, trainsize=opt.trainsize)
        test_loaders.append(dataset)
        print(f"Test set {name}: {len(dataset)} samples")

    total_step = len(train_loader)
    print('Data loaded successfully')

    # Log configuration
    logging.basicConfig(filename=save_path + 'log.log',
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')
    logging.info("Experiment: {}".format(opt.exp_name))
    logging.info('Config: epoch: {}; start_epoch: {}; lr: {}; batchsize: {}; trainsize: {}; clip: {}; decay_rate: {}; load: {}; resume: {}; save_path: {}; decay_epoch: {}'.format(
        opt.epoch, resume_epoch, opt.lr, opt.batchsize, opt.trainsize, opt.clip, opt.decay_rate, opt.load, opt.resume, save_path, opt.decay_epoch))

    # TensorBoard
    writer = SummaryWriter(save_path + 'summary')
    
    # Learning rate scheduler
    cosine_schedule = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=20, eta_min=1e-5)
    print("Start training...")

    # Training loop
    for epoch in range(resume_epoch, opt.epoch + 1):
        # Adjust learning rate
        cur_lr = adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        writer.add_scalar('learning_rate', cur_lr, global_step=epoch)
        
        # Training phase
        train(train_loader, model, optimizer, epoch, save_path, writer)

        # Update learning rate scheduler
        cosine_schedule.step()
        writer.add_scalar('learning_rate/cosine', cosine_schedule.get_last_lr()[0], global_step=epoch)
        logging.info('>>> Current LR: {}'.format(cosine_schedule.get_last_lr()[0]))

        # Validation phase
        for loader in test_loaders:
            val(loader, model, epoch, save_path, writer)
        
        # Evaluation phase (every 10 epochs)
        if epoch % 10 == 0:
            for loader in test_loaders:
                eval(loader, model, epoch)

    writer.close()
    print("Training completed!")