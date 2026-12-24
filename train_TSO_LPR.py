import os, time, argparse, random, json
from tqdm import tqdm
from PIL import Image

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils.utils import *
from model.tso_lpr import TSO_LPR
from accel.trainer import FastTrainer, autocast, prepare

### Input views of each image: LR and down-sampled HR, or only LR with --lr_only
def cat_views(lr_view, hr_view, args):
    return lr_view if args.lr_only else torch.cat([lr_view, hr_view], dim=0)

def build_optimizer(model, lr, args):
    # capturable: the step counter lives on the GPU, as CUDA graphs require
    extra = dict(fused=True, capturable=True) if args.fast else {}
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay, **extra)

### TRAIN ###
def Main_Train(student_model,teacher_model,train_loader,test_loader,optimizer, score_file, args, ):
    max_acc = -10000
    max_epoch = 0
    
    ### Train Start
    trainer = FastTrainer(student_model, teacher_model, train_loader, optimizer, args) if args.fast else None
    score_file.write(f"====== Main Train Start ====== \n")
    for epoch in range(args.num_epochs):
        start = time.time()
        if args.fast:
            train_acc = trainer.run_epoch()
        else:
            train_acc = Train_Epoch(student_model,teacher_model, train_loader, optimizer, epoch, args, )
        test_acc  = Test(student_model, test_loader, args, )
        end = time.time()
        score_file.write(f"[EPOCH: {epoch+1}] train_acc={train_acc : .4f} | test_acc={test_acc : .4f} | time : {(end-start)/60:.2f}(min) \n")
        score_file.flush()

        if test_acc > max_acc:
            max_acc   = test_acc
            max_epoch = epoch+1
            torch.save({'model': student_model.state_dict()}, f'{model_save_path}/best_acc_model_Main.pt')
            score_file.write("### model saved ###\n")
            score_file.flush()
    
    ### Train Finish
    if args.fast:
        trainer.close()
    score_file.write('====== Main Train Finish ======\n')
    score_file.write(f'Best ACC = {max_acc} (epoch:{max_epoch})\n\n\n')
    score_file.flush()

### TRAIN for one epoch ###
def Train_Epoch(student, teacher, train_loader, optimizer, epoch, args, ):
    ocr_criterion = F.cross_entropy
    sr_criterion  = torch.nn.functional.l1_loss
    fd_criterion  = torch.nn.functional.mse_loss
    od_criterion  = F.kl_div

    train_correct = torch.zeros((), device=args.device, dtype=torch.float32)
    num_total = 0.0

    student.train()
    teacher.eval()
    for lr_img, degrade_hr_img, down_hr_img, hr_img, label in tqdm(train_loader, total=len(train_loader), desc='Train'):        
        total_lr_img = cat_views(lr_img, degrade_hr_img, args).to(args.device)
        total_hr_img = cat_views(hr_img, hr_img, args).to(args.device)
        total_label  = cat_views(label, label, args).to(args.device)

        sr_img, preds, lr_ocr_feature = student(total_lr_img)

        ### Calculate Feature-Level/Output-Level Distillation Loss
        fd_loss = 0
        od_loss = 0
        if args.fd != 0 or args.od != 0:
            # EMA update (Teacher)
            for student_param, teacher_param in zip(student.parameters(), teacher.parameters()):
                teacher_param.mul_(0.99).add_(student_param.detach(), alpha=1.0 - 0.99)
                
            # Get Teacher Guidance
            total_down_hr_img = cat_views(down_hr_img, down_hr_img, args).to(args.device)
            with torch.no_grad():
                _, hr_logits, hr_ocr_feature = teacher(total_down_hr_img)
            
            # Feature-Level Distillation Loss
            if args.fd != 0:
                fd_loss = fd_criterion(hr_ocr_feature.detach(), lr_ocr_feature)

            # Output-Level Distillation Loss
            if args.od != 0:
                log_s   = F.log_softmax(preds / args.kl_T, dim=2)
                p_t     = F.softmax(hr_logits.detach() / args.kl_T, dim=2)
                od_loss = od_criterion(log_s, p_t, reduction="none").sum(dim=2).mean()*(args.kl_T**2)

        ### Calculate OCR Loss
        ocr_loss = ocr_criterion(preds.transpose(1,2), total_label, reduction="mean") * args.K

        ### Calculate SR Loss
        sr_loss = sr_criterion(sr_img, total_hr_img)

        ### Total Loss
        loss =  args.sr*sr_loss + args.ocr*ocr_loss + args.fd*fd_loss + args.od*od_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # calcalate ocr accuracy (train)
        pred_ids = preds.argmax(dim=2)
        train_correct += (pred_ids == total_label).all(dim=1).sum().float()

        num_total += total_lr_img.size(0)
    
    return (train_correct / num_total).item()

### Recognition-Targeted Fine-Tuning(RT-FT) ###
def RT_FT(model,train_loader,test_loader,optimizer, score_file, args, ):
    max_acc = -10000
    max_epoch = 0
    
    ### Train Start
    trainer = FastTrainer(model, None, train_loader, optimizer, args) if args.fast else None
    score_file.write(f"====== RT-FT Start ====== \n")
    for epoch in range(args.num_epochs_rtft):
        start = time.time()
        if args.fast:
            train_acc = trainer.run_epoch()
        else:
            train_acc = RT_FT_Epoch(model, train_loader, optimizer, epoch, args, )
        test_acc  = Test(model, test_loader, args, )
        end = time.time()
        score_file.write(f"[EPOCH: {epoch+1}] train_acc={train_acc : .4f} | test_acc={test_acc : .4f} | time : {(end-start)/60:.2f}(min) \n")
        score_file.flush()

        if test_acc > max_acc:
            max_acc   = test_acc
            max_epoch = epoch+1
            torch.save({'model': model.state_dict()}, f'{model_save_path}/best_acc_model_RT_FT.pt')
            score_file.write("### model saved ###\n")
            score_file.flush()
    
    ### Train Finish
    if args.fast:
        trainer.close()
    score_file.write('====== RT-FT Finish ======\n')
    score_file.write(f'Best ACC = {max_acc} (epoch:{max_epoch})')
    score_file.flush()

### Recognition-Targeted Fine-Tuning(RT-FT) for one epoch ###
def RT_FT_Epoch(model, train_loader, optimizer, epoch, args, ):
    ocr_criterion = F.cross_entropy

    train_correct = torch.zeros((), device=args.device, dtype=torch.float32)
    num_total = 0.0

    model.train()
    for lr_img, degrade_hr_img, down_hr_img, hr_img, label in tqdm(train_loader, total=len(train_loader), desc='Train'):        
        total_lr_img = cat_views(lr_img, degrade_hr_img, args).to(args.device)
        total_label  = cat_views(label, label, args).to(args.device)

        _, preds, _ = model(total_lr_img)

        ### Calculate OCR Loss
        ocr_loss = ocr_criterion(preds.transpose(1,2), total_label, reduction="mean") * args.K

        ### Total Loss
        loss = args.ocr*ocr_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # calcalate ocr accuracy (train)
        pred_ids = preds.argmax(dim=2)
        train_correct += (pred_ids == total_label).all(dim=1).sum().float()

        num_total += total_lr_img.size(0)
    
    return (train_correct / num_total).item()

### TEST ###
def Test(model, test_loader, args, ):
    test_correct = torch.zeros((), device=args.device, dtype=torch.float32)
    num_total = 0.0

    model.eval()
    with torch.no_grad():
        for img, label in tqdm(test_loader, total=len(test_loader), desc='Test'):
            batch_size, num_views, c, h, w = img.shape
            num_total += batch_size
            
            img   = img.view(batch_size * num_views, c, h, w).to(args.device)
            label = label.to(args.device)
    
            with autocast(args):
                _, preds, _ = model(img)
            preds = preds.float()

            # logit sum within track (5 views)
            preds = preds.view(batch_size, num_views, args.K, -1).sum(dim=1) # [B, K, C]
            pred_ids = preds.argmax(dim=2)
            test_correct += (pred_ids == label).all(dim=1).sum().float()

    return (test_correct / num_total).item()





if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TSO-LPR')

    ### Basic Hyperparameters
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--num_workers', type=int, default=4)

    parser.add_argument('--num_epochs', type=int, default=16)
    parser.add_argument('--num_epochs_rtft', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--lr_rtft', type=float, default=0.00001)
    parser.add_argument('--lr_decay', type=float, default=0.7)
    parser.add_argument('--weight_decay', type=float, default=0.0001)

    ### Loss control weight
    parser.add_argument('--sr', type=float, default=1)
    parser.add_argument('--ocr', type=float, default=25)
    parser.add_argument('--fd', type=float, default=0.1)
    parser.add_argument('--fd_layer', type=int, default=5)
    parser.add_argument('--od', type=float, default=0.1)
    parser.add_argument('--kl_T', type=float, default=2)
    
    ### Character-Constrained Masking Augmentation
    parser.add_argument('--cma', type=str, default=True)
    parser.add_argument('--pw', type=float, default=0.25)
    parser.add_argument('--ph', type=float, default=0.25)

    ### Fixed value for OCR model
    parser.add_argument('--K', type=int, default=7)
    parser.add_argument('--alphabet', type=str, default="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    ### Speed
    parser.add_argument('--fast', action='store_true', help='bf16, torch.compile, data on the GPU and CUDA graphs')
    parser.add_argument('--cuda_kernels', action='store_true', help='with --fast: custom CUDA kernels for the SR module (make -C accel/kernels)')
    parser.add_argument('--lr_only', action='store_true', help='the student only sees the LR images, not the down-sampled HR ones')

    ### Train Data
    parser.add_argument('--data', type=str, default='LRLPR-26') #LRLPR-26, UFPR-SR-Plates, RodoSol-ALPR, 
    parser.add_argument('--data_path', type=str, default=None)
    
    ### TRAIN MODE
    parser.add_argument('--train_mode', type=str, default='Main_only') # Main_only, RT_FT_only, ALL
    
    ### local environment path
    parser.add_argument('--root_path', type=str, default=None)
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--SR_pretrained_path', type=str, default=None)

    args = parser.parse_args()
    if args.cuda_kernels and not args.fast:
        parser.error('--cuda_kernels needs --fast')

    ### Make experiment reproducible
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    ### Result saving folder & path
    result_folder   = f'{args.root_path}/exp/{args.data}/TSO_LPR_sr_{args.sr}_ocr_{args.ocr}_fd_{args.fd}_od_{args.od}_cma_{args.cma}'
    model_save_path = f'{result_folder}/model'
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)

    ### Data Loader
    if args.data == 'LRLPR-26':
        if not os.path.exists(f'{args.data_path}/train_list.txt'):
            make_data_list_LRLPR_26(args, 'train')
        if not os.path.exists(f'{args.data_path}/test_list.txt'):
            make_data_list_LRLPR_26(args, 'test')
        train_path  = f'{args.data_path}/train_list.txt'
        test_path   = f'{args.data_path}/test_list.txt'
        train_set  = Train_LRLPR_26(path=train_path, args=args)
        test_set   = Test_LRLPR_26(path=test_path,  args=args)
    
    elif args.data == 'UFPR-SR-Plates':
        split_path = f'{args.data_path}/split.txt'
        train_set  = Train_UFPR_SR_Plates(path=split_path, args=args)
        test_set   = Test_UFPR_SR_Plates(path=split_path,  args=args)
    
    elif args.data == 'RodoSol-ALPR':
        split_path = f'{args.data_path}/split.txt'
        train_set  = Train_RodoSol_ALPR(path=split_path, args=args)
        test_set   = Test_RodoSol_ALPR(path=split_path,  args=args)
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True, drop_last=True, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=10, num_workers=args.num_workers, shuffle=False)





    ###################
    ### TRAIN START ###
    ###################
    score_file = open(f'{result_folder}/log.txt', "a+")

    if args.train_mode == 'Main_only':
        ###########################
        ### Main Training Stage ###
        ###########################

        ### Student model
        student_model = TSO_LPR(args).to(args.device)
        checkpoint = torch.load(args.SR_pretrained_path, map_location=torch.device(args.device))
        student_model.SR_module.load_state_dict(checkpoint["params"])
        optimizer     = build_optimizer(student_model, args.lr, args)
        ### Teacher model
        teacher_model = TSO_LPR(args).to(args.device)
        for p in teacher_model.parameters():
            p.requires_grad = False
        if args.fast:
            prepare(student_model, args)
            prepare(teacher_model, args)

        ### save experiment information
        score_file.write(f"### Model Information ### \n")
        score_file.write(f"Model                 : TSO-LPR \n")
        score_file.write(f"num_params(learnable) : {sum([param.view(-1).size()[0] for param in student_model.parameters()])} ({sum(p.numel() for p in student_model.parameters() if p.requires_grad)}) \n\n")
        
        score_file.write(f"### Data Information ### \n")
        score_file.write(f"Data            : {args.data} \n")
        score_file.write(f"Training data   : {len(train_set.track_IDs)} \n")
        score_file.write(f"Test data       : {len(test_set.track_IDs)} \n\n")

        score_file.write(f"### Train Information ### \n")
        score_file.write(f"learing rate : {args.lr} \n")
        score_file.write(f"augmentation : {args.cma} \n")
        score_file.write(f"Loss weight (sr, ocr, perc, kl) = ({args.sr}, {args.ocr}, {args.fd}, {args.od}) \n\n")
        score_file.flush()

        ### Train
        Main_Train(student_model,teacher_model,train_loader,test_loader, optimizer, score_file, args, )



    elif args.train_mode == 'RT_FT_only':
        ###################
        ### RT-FT Stage ###
        ###################

        model      = TSO_LPR(args).to(args.device)
        checkpoint = torch.load(args.model_path)
        model.load_state_dict(checkpoint["model"])
        if args.fast:
            prepare(model, args)
        optimizer  = build_optimizer(model, args.lr_rtft, args)

        ### save experiment information
        score_file.write(f"### Model Information ### \n")
        score_file.write(f"Model                 : TSO-LPR \n")
        score_file.write(f"num_params(learnable) : {sum([param.view(-1).size()[0] for param in model.parameters()])} ({sum(p.numel() for p in model.parameters() if p.requires_grad)}) \n\n")
        
        score_file.write(f"### Data Information ### \n")
        score_file.write(f"Data            : {args.data} \n")
        score_file.write(f"Training data   : {len(train_set.track_IDs)} \n")
        score_file.write(f"Test data       : {len(test_set.track_IDs)} \n\n")

        score_file.write(f"### Train Information ### \n")
        score_file.write(f"learing rate : {args.lr_rtft} \n")
        score_file.write(f"augmentation : {args.cma} \n")
        score_file.write(f"Loss weight (sr, ocr, perc, kl) = ({0}, {args.ocr}, {0}, {0}) \n\n")
        score_file.flush()

        ### Train
        RT_FT(model,train_loader,test_loader, optimizer, score_file, args, )


    
    elif args.train_mode == 'ALL':
        ###########################
        ### Main Training Stage ###
        ###########################

        ### Student model
        student_model = TSO_LPR(args).to(args.device)
        checkpoint = torch.load(args.SR_pretrained_path, map_location=torch.device(args.device))
        student_model.SR_module.load_state_dict(checkpoint["params"])
        optimizer     = build_optimizer(student_model, args.lr, args)
        ### Teacher model
        teacher_model = TSO_LPR(args).to(args.device)
        for p in teacher_model.parameters():
            p.requires_grad = False
        if args.fast:
            prepare(student_model, args)
            prepare(teacher_model, args)

        ### save experiment information
        score_file.write(f"### Model Information ### \n")
        score_file.write(f"Model                 : TSO-LPR \n")
        score_file.write(f"num_params(learnable) : {sum([param.view(-1).size()[0] for param in student_model.parameters()])} ({sum(p.numel() for p in student_model.parameters() if p.requires_grad)}) \n\n")
        
        score_file.write(f"### Data Information ### \n")
        score_file.write(f"Data            : {args.data} \n")
        score_file.write(f"Training data   : {len(train_set.track_IDs)} \n")
        score_file.write(f"Test data       : {len(test_set.track_IDs)} \n\n")

        score_file.write(f"### Train Information ### \n")
        score_file.write(f"learing rate : {args.lr} \n")
        score_file.write(f"augmentation : {args.cma} \n")
        score_file.write(f"Loss weight (sr, ocr, perc, kl) = ({args.sr}, {args.ocr}, {args.fd}, {args.od}) \n\n")
        score_file.flush()

        ### Train
        Main_Train(student_model,teacher_model,train_loader,test_loader, optimizer, score_file, args, )

        ##################
        ### RT-FT Stage ###
        ###################

        checkpoint = torch.load(f'{model_save_path}/best_acc_model_Main.pt')
        student_model.load_state_dict(checkpoint["model"])
        optimizer  = build_optimizer(student_model, args.lr_rtft, args)
        
        score_file.write(f"### Train Information ### \n")
        score_file.write(f"learing rate : {args.lr_rtft} \n")
        score_file.write(f"augmentation : {args.cma} \n")
        score_file.write(f"Loss weight (sr, ocr, perc, kl) = ({0}, {args.ocr}, {0}, {0}) \n\n")
        score_file.flush()

        # Train
        RT_FT(student_model,train_loader,test_loader, optimizer, score_file, args, )