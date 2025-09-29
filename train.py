import torch
import torchvision
import math
import os
import sys
import numpy as np
import time
from pathlib import Path
from tqdm import tqdm
from argparse import ArgumentParser
from tensorboardX import SummaryWriter
import torch.nn as nn


from models.tracknet import TrackNet
from utils.dataloaders import create_dataloader
from utils.general import check_dataset, outcome, evaluation, tensorboard_log


# from yolov5 detect.py
FILE = Path(__file__).resolve()
ABS_ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ABS_ROOT) not in sys.path:
    sys.path.append(str(ABS_ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ABS_ROOT, Path.cwd()))  # relative


def wbce_loss(y_true, y_pred):
    return -1*(
        ((1-y_pred)**2) * y_true * torch.log(torch.clamp(y_pred, min=1e-07, max=1))  +
        (y_pred**2) * (1-y_true) * torch.log(torch.clamp(1-y_pred, min=1e-07, max=1))
    ).sum()


def validation_loop(device, model, val_loader, log_writer, epoch):
    model.eval()

    loss_sum = 0
    TP = TN = FP1 = FP2 = FN = 0

    with torch.inference_mode():
        pbar = tqdm(val_loader, ncols=180)
        for batch_index, (X, y) in enumerate(pbar):
            X, y = X.to(device), y.to(device)
            y_pred = model(X)

            loss_sum += wbce_loss(y, y_pred).item()

            y_ = y.detach().cpu().numpy()
            y_pred_ = y_pred.detach().cpu().numpy()

            y_pred_ = (y_pred_ > 0.5).astype('float32')
            (tp, tn, fp1, fp2, fn) = outcome(y_pred_, y_)
            TP += tp
            TN += tn
            FP1 += fp1
            FP2 += fp2
            FN += fn

            (accuracy, precision, recall) = evaluation(TP, TN, FP1, FP2, FN)

            pbar.set_description('Val   loss: {:.6f}  |  TP: {}, TN: {}, FP1: {}, FP2: {}, FN: {}  |  Accuracy: {:.4f}, Precision: {:.4f}, Recall: {:.4f}'.format( \
                loss_sum / ((batch_index+1)*X.shape[0]), TP, TN, FP1, FP2, FN, accuracy, precision, recall))

        tensorboard_log(log_writer, "Val", loss_sum / ((batch_index+1)*X.shape[0]), TP, TN, FP1, FP2, FN, epoch)

    return loss_sum/len(val_loader)


def training_loop(device, model, optimizer, lr_scheduler, train_loader, val_loader, start_epoch, epochs, save_dir):
    best_val_loss = float('inf')

    checkpoint_period = 3
    log_period = 100
    
    log_dir = '{}/logs'.format(save_dir)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_writer = SummaryWriter(log_dir)

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        print("\n==================================================================================================")
        tqdm.write("Epoch: {} / {}\n".format(epoch, epochs))
        running_loss = 0.0
        TP = TN = FP1 = FP2 = FN = 0

        model.train()
        pbar = tqdm(train_loader, ncols=180)
        for batch_index, (X, y) in enumerate(pbar):
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()

            y_pred = model(X)

            loss = wbce_loss(y, y_pred)
            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            y_ = y.detach().cpu().numpy()
            y_pred_ = y_pred.detach().cpu().numpy()

            y_pred_ = (y_pred_ > 0.5).astype('float32')
            (tp, tn, fp1, fp2, fn) = outcome(y_pred_, y_)
            TP += tp
            TN += tn
            FP1 += fp1
            FP2 += fp2
            FN += fn

            (accuracy, precision, recall) = evaluation(TP, TN, FP1, FP2, FN)

            pbar.set_description('Train loss: {:.6f}  |  TP: {}, TN: {}, FP1: {}, FP2: {}, FN: {}  |  Accuracy: {:.4f}, Precision: {:.4f}, Recall: {:.4f}'.format( \
                running_loss / ((batch_index+1)*X.shape[0]), TP, TN, FP1, FP2, FN, accuracy, precision, recall))

            if batch_index % log_period == 0:
                with torch.inference_mode():
                    images = [
                        torch.unsqueeze(y[0,0,:,:], 0).repeat(3,1,1).cpu(),
                        torch.unsqueeze(y_pred[0,0,:,:], 0).repeat(3,1,1).cpu(),
                    ]

                    images.append(X[0,(0,1,2),:,:].cpu())
                    res = X[0, (0,1,2),:,:] * y[0,0,:,:]

                    images.append(res.cpu())
                    grid = torchvision.utils.make_grid(images, nrow=1)

                    torchvision.utils.save_image(grid, '{}/epoch_{}_batch{}.png'.format(log_dir, epoch, batch_index))

        if val_loader is not None:
            best = False
            val_loss = validation_loop(device, model, val_loader, log_writer, epoch)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best = True

            if epoch % checkpoint_period == checkpoint_period - 1:
                tqdm.write('\n--- Saving weights to: {}/last.pt ---'.format(save_dir))
                # torch.save(model.state_dict(), '{}/last.pt'.format(save_dir))
                torch.save(model.module.state_dict(), '{}/last.pt'.format(save_dir))


                if best:
                    tqdm.write('--- Saving weights to: {}/best.pt ---'.format(save_dir))
                    # torch.save(model.state_dict(), '{}/best.pt'.format(save_dir))
                    torch.save(model.module.state_dict(), '{}/best.pt'.format(save_dir))

        tensorboard_log(log_writer, "Train", running_loss / ((batch_index+1)*X.shape[0]), TP, TN, FP1, FP2, FN, epoch)

        print('lr: {}'.format(lr_scheduler.get_last_lr()))
        lr_scheduler.step()

        if epoch%10 == 0:
            ckpt_dir = '{}/checkpoint'.format(save_dir)
            if not os.path.exists(ckpt_dir):
                os.makedirs(ckpt_dir)

            cur_ckpt = '{}/{}/ckpt_{}.pt'.format(ABS_ROOT, ckpt_dir, epoch)
            latest_ckpt = '{}/{}/ckpt_latest.pt'.format(ABS_ROOT, ckpt_dir)

            checkpoint = {
                "net": model.state_dict(),
                'optimizer': optimizer.state_dict(),
                "epoch": epoch+1,
                'lr_scheduler': lr_scheduler.state_dict()
            }

            torch.save(checkpoint, cur_ckpt)
            os.system('ln -sf {} {}'.format(cur_ckpt, latest_ckpt))
            print("save checkpoint {}".format(cur_ckpt))
        epoch_end = time.time()
        epoch_time = epoch_end - epoch_start
        print(f"Epoch {epoch} finished in {epoch_time:.2f} seconds")


def parse_opt():
    parser = ArgumentParser()

    parser.add_argument('--data', type=str, default=ROOT / 'data/match/test.yaml', help='Path to dataset.')
    parser.add_argument('--weights', type=str, default=ROOT / 'best.pt', help='Path to trained model weights.')
    parser.add_argument('--epochs', type=int, default=100, help='total training epochs')
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[288, 512], help='image size h,w')
    parser.add_argument('--batch-size', type=int, default=8, help='total batch size for all GPUs, -1 for autobatch')
    parser.add_argument('--project', default=ROOT / 'runs/train', help='save results to project/name')
    parser.add_argument('--resume', action='store_true', help='whether load checkpoint for resume')

    opt = parser.parse_args()
    return opt


def main(opt):
    
    d_save_dir = str(opt.project)
    f_weights = str(opt.weights)
    epochs = opt.epochs
    batch_size = opt.batch_size
    f_data = str(opt.data)
    imgsz = opt.imgsz
    warmup = 3
    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))

    start_epoch = 0

    data_dict = check_dataset(f_data)
    train_path, val_path = data_dict['train'], data_dict['val']

    if not os.path.exists(d_save_dir):
        os.makedirs(d_save_dir)


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # model = TrackNet().to(device)
    # using multigpu 
    model = TrackNet()


    # from torchsummary import summary

    # print("========== Debug: Model Summary ==========")
    # model_cpu = TrackNet().to("cpu")
    # summary(model_cpu, (9, imgsz[0], imgsz[1]), device="cpu")

    # dummy = torch.randn(1, 9, imgsz[0], imgsz[1]).to(device)
    # out = model(dummy)
    # print(f"Input shape: {dummy.shape}")
    # print(f"Output shape: {out.shape}")

    # optimizer = torch.optim.Adadelta(model.parameters(), lr=0.99)

    # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=epochs)
    # lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.9)


    if opt.resume:
        default_ckpt = "{}/checkpoint/ckpt_latest.pt".format(d_save_dir)
        checkpoint = torch.load(default_ckpt)

        model.load_state_dict(checkpoint['net'])
        # 這裡 optimizer / scheduler 要先初始化，才能 load_state_dict
        params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

        print("load checkpoint {}".format(default_ckpt))
    else:
        # PG1 only load backbone weights, and freeze them
        if os.path.exists(f_weights):
            print("load pretrain weights {}".format(f_weights))
            state = torch.load(f_weights, map_location=device)

            # ALLOW head different weights
            missing, unexpected = model.load_state_dict(state, strict=False)
            print("missing:", missing, "unexpected:", unexpected)

            # REBUILD head（假設是單通道 heatmap輸出）
            model.conv2d_18 = nn.Conv2d(model.conv2d_18.in_channels, 1, kernel_size=1)

            # FREEZE backbone
            for n, p in model.named_parameters():
                p.requires_grad = n.startswith("conv2d_18")
                
        else:
            print("train from scratch")

        params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)

        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model = nn.DataParallel(model) 
    model = model.to(device)

        # ====================== original
        # if os.path.exists(f_weights):
        #     print("load pretrain weights {}".format(f_weights))
        #     model.load_state_dict(torch.load(f_weights))
        # else:
        #     print("train from scratch")
        # ======================

    train_loader = create_dataloader(train_path, imgsz, batch_size=batch_size, augment=True, shuffle=True) # augment in training
    val_loader = create_dataloader(val_path, imgsz, batch_size=batch_size)


    training_loop(device, model, optimizer, lr_scheduler, train_loader, val_loader, start_epoch, epochs, d_save_dir)


if __name__ == '__main__':
    opt = parse_opt()
    main(opt)