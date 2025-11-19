import argparse
import json
import numpy as np
import open_clip
import os
import random
import shutil
import time
import torch
import warnings

import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
from PIL import Image
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, precision_score, recall_score, accuracy_score, f1_score

parser = argparse.ArgumentParser(description='')
parser.add_argument('--train', default='./data/glio_train.json')
parser.add_argument('--val', default='./data/glio_test.json')
parser.add_argument('--result', default='./results')
parser.add_argument('-j', '--workers', default=8, type=int)
parser.add_argument('--epochs', default=10, type=int)
parser.add_argument('--start-epoch', default=0, type=int)
parser.add_argument('-b', '--batch-size', default=2, type=int)
parser.add_argument('--lr', '--learning-rate', default=2e-4, type=float, dest='lr')
parser.add_argument('-p', '--print-freq', default=100, type=int)
parser.add_argument('--resume', default='', type=str)
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true')
parser.add_argument('--seed', default=2, type=int)
parser.add_argument('--num_classes', default=2, type=int)
parser.add_argument('--lp', action='store_true')
parser.add_argument('--threshold', default=-1, type=float)
parser.add_argument('--sample_slices', default=32, type=int)

best_acc1 = 0


class MRIDataset(torch.utils.data.Dataset):
    def __init__(self, json_data, transform, args, sample_slices=0):
        self.transform = transform
        self.sample_slices = sample_slices
        self.args = args

        with open(json_data, 'r', encoding='utf-8') as f:
            self.samples = json.loads(f.read())

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        image, meta = sample.get('image', ''), sample.get('meta', '')
        meta_dict = dict(m.split('=') for m in meta.split(';'))

        if self.sample_slices == 0:
            indices = list(range(1, int(meta_dict['num']) + 1))
        else:
            indices = sorted(np.random.randint(1, int(meta_dict['num']) + 1, size=self.sample_slices))

        filename_list = [meta_dict['example'].replace('_0001', f'_{str(i).zfill(4)}') for i in indices]

        image_dir = meta_dict['dir']
        image_path_list = [os.path.join(image_dir, image, subdir, f) for subdir in meta_dict['subdir'].split(',') for f in filename_list]

        img_list = [Image.open(p).convert('RGB') for p in image_path_list]
        img_list = [self.transform(img) for img in img_list]
        img_list = torch.stack(img_list, dim=0)

        label = int(meta_dict['label'])

        return img_list, label, image


def main():
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print('No CUDA, exit')
        exit()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        warnings.warn('You have chosen to seed training.')
    else:
        cudnn.benchmark = True

    args.device = torch.device('cuda:0')
    args.dtype = torch.bfloat16

    # Call main_worker function
    main_worker(args)


def main_worker(args):
    global best_acc1

    # create model
    biomedclip, _, val_transform = open_clip.create_model_and_transforms('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    model = nn.ModuleList([biomedclip.visual,
                           nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, args.num_classes))])

    if args.lp:
        for n, p in model.named_parameters():
            p.requires_grad_(n[0] == '1')
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = model.parameters()

    print('params:', [n for n, p in model.named_parameters() if p.requires_grad])

    # create result directory
    os.makedirs(args.result, exist_ok=True)

    # resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume, map_location='cuda:0')  # Map model to be loaded to specified single gpu
            try:
                state_dict = checkpoint['state_dict']
                epoch = checkpoint.get('epoch', -1)
                best_acc1 = checkpoint.get('best_acc1', 0)
                args.threshold = checkpoint.get('threshold', args.threshold)
                logs = model.load_state_dict(state_dict, strict=False)
                print('=> missing_keys:', [k for k in logs.missing_keys])
                print('=> unexpected_keys:', [k for k in logs.unexpected_keys])
                print("=> loaded checkpoint '{}' (epoch {}, threshold {})".format(args.resume, epoch, args.threshold))
            except:
                model[0].load_state_dict(checkpoint['visual'], strict=True)
                print('load medcap parameters')
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    # set device
    model = model.to(device=args.device, dtype=args.dtype)

    # load val dataset
    val_dataset = MRIDataset(args.val, val_transform, args)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, num_workers=args.workers, pin_memory=True)

    # define loss function
    criterion = nn.CrossEntropyLoss()

    if args.evaluate:
        val_acc1, val_metrics = validate(val_loader, model, criterion, args)
        with open(os.path.join(args.result, f'{os.path.splitext(os.path.basename(args.val))[0]}_ep{epoch}.csv'), 'wt') as wf:
            wf.write('auc,ci_lower,ci_upper,sensitivity,specificity,ppv,npv,acc,f1,threshold\n')
            wf.write(','.join(['{:.4f}'.format(m) for m in val_metrics]) + '\n')
        exit()

    # load training dataset
    train_dataset = MRIDataset(args.train, val_transform, args, sample_slices=args.sample_slices)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)

    # define optimizer
    optimizer = torch.optim.AdamW(params, args.lr)

    for epoch in range(args.start_epoch, args.epochs):
        # train for one epoch
        train(train_loader, model, criterion, optimizer, epoch, args)

        # evaluate on validation set
        val_acc1, val_metrics = validate(val_loader, model, criterion, args)  # val_acc1 is auc

        # write log
        if epoch == 0:
            with open(os.path.join(args.result, 'val.csv'), 'wt') as wf:
                wf.write('auc,ci_lower,ci_upper,sensitivity,specificity,ppv,npv,acc,f1,threshold\n')
        with open(os.path.join(args.result, 'val.csv'), 'at') as wf:
            wf.write(','.join(['{:.4f}'.format(m) for m in val_metrics]) + '\n')

        # remember best acc@1 and save checkpoint
        is_best = val_acc1 > best_acc1
        best_acc1 = max(val_acc1, best_acc1)
        save_checkpoint({'epoch': epoch + 1, 'state_dict': model.state_dict(), 'best_acc1': best_acc1, 'threshold': val_metrics[-1], }, is_best, save_dir=args.result)


def train(train_loader, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    progress = ProgressMeter(len(train_loader), [batch_time, data_time, losses, top1], prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    end = time.time()
    for i, (images, target, _) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        images = images.to(device=args.device, dtype=args.dtype)
        target = target.to(device=args.device)

        # compute output
        bsz, slices, ch, height, width = images.shape
        output = images.reshape(-1, ch, height, width)

        output = model[0](output)
        output = output.reshape(bsz, slices, -1).mean(dim=1)
        output = model[-1](output)

        loss = criterion(output, target)

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure accuracy and record loss
        acc1, = accuracy(output, target)
        top1.update(acc1[0], images.size(0))
        losses.update(loss.item(), images.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)


def validate(val_loader, model, criterion, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    progress = ProgressMeter(len(val_loader), [batch_time, losses, top1], prefix='Val: ')

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        y_true, y_prob = [], []

        end = time.time()
        for i, (images, target, _) in enumerate(val_loader):
            images = images.to(device=args.device, dtype=args.dtype)
            target = target.to(device=args.device)

            # compute output
            bsz, slices, ch, height, width = images.shape
            output = images.reshape(-1, ch, height, width)

            output = model[0](output)
            output = output.reshape(bsz, slices, -1).mean(dim=1)
            output = model[-1](output)

            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, = accuracy(output, target)
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0], images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)

            # for metrics
            y_true.extend(target.cpu().numpy())
            y_prob.extend(F.softmax(output, dim=1)[:, 1].cpu().to(dtype=torch.float32).numpy())

        # calc metrics
        y_true, y_prob = np.array(y_true), np.array(y_prob)
        threshold = args.threshold
        if threshold < 0:
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
            optimal_idx = np.argmax(tpr - fpr)
            threshold = thresholds[optimal_idx]
        y_pred = (y_prob >= threshold).astype(int)
        auc = roc_auc_score(y_true, y_prob)
        ci_lower, ci_upper = compute_confidence_interval(y_true, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sensitivity = recall_score(y_true, y_pred)
        specificity = tn / (tn + fp)
        ppv = precision_score(y_true, y_pred)
        npv = tn / (tn + fn)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro')

        print(' * auc {auc:.4f} Acc@1 {top1.avg:.3f}'.format(auc=auc, top1=top1))

    return auc, (auc, ci_lower, ci_upper, sensitivity, specificity, ppv, npv, acc, f1, threshold)


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar', save_dir=''):
    save_path = os.path.join(save_dir, filename)
    torch.save(state, save_path)
    if is_best:
        shutil.copyfile(save_path, os.path.join(save_dir, 'model_best.pth.tar'))


class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def compute_confidence_interval(y_true, y_scores, n_bootstraps=1000, alpha=0.95, rng=np.random.RandomState(0)):
    y_true, y_scores = np.array(y_true, np.float64), np.array(y_scores, np.float64)
    bootstrapped_scores = []
    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_scores), len(y_scores))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = roc_auc_score(y_true[indices], y_scores[indices])
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()

    lower_bound = np.percentile(sorted_scores, ((1.0 - alpha) / 2.0) * 100)
    upper_bound = np.percentile(sorted_scores, (alpha + ((1.0 - alpha) / 2.0)) * 100)

    return lower_bound, upper_bound


if __name__ == '__main__':
    main()
