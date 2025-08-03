import torch
import logging
import datetime
import numpy as np
from tqdm import trange
from acc_ass import SegmentationMetric, Evalue
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="timm.models.layers")
import argparse
logging.basicConfig(level=logging.DEBUG,
                    filename='./my.log',
                    filemode='a',
                    format='%(asctime)s %(filename)s[line:%(lineno)d ] %(levelname)s %(message)s',
                    # 时间 文件名 line:行号  levelname logn内容
                    datefmt='%d %b %Y,%a %H:%M:%S',  # 日 月 年 ，星期 时 分 秒
                    )

def train_model(model, args, train_dataloader, test_dataloader,
                criterion, optimizer, device):
    all_train_iter_loss = ["train_loss"]  # 训练数据集损失值
    all_test_iter_loss = ["test_loss"]  # 测试数据集损失值
    all_test_iter_accu = ["test_accu"]  # 测试数据集准确度

    for epo in trange(args.num_epochs):
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning, module="timm.models.layers")

        prev_time = datetime.datetime.now()

        train_loss = 0.0
        model.train()
        model = model.to(device)

        for index, sample in enumerate(train_dataloader):
            image, label = sample['image'], sample['label']
            image = image.to(torch.float32)
            # label = sample["label"]
            label = label.to(torch.float32)

            image = image.to(device)
            label = label.to(device)

            output, out_feature = model(image)  # 训练时启用辅助分支
            # print(F"otput的类型：{type(output)}")
            loss_main = criterion(output.squeeze(1), label.squeeze(1).long())

            loss = loss_main

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_loss = loss.item()
            train_loss += iter_loss

            if np.mod(index + 1, 500) == 0:
                print('epoch {}, {}/{},train loss is {}'.format(epo, index, len(train_dataloader), iter_loss))
        '''
        Validation model
        '''
        test_loss = 0
        test_accu = 0
        model.eval()

        allhist = np.zeros((9, 9))


        with torch.no_grad():
            for index, sample in enumerate(test_dataloader):
                image, label = sample['image'], sample['label']
                image = image.to(torch.float32)  # torch.float32
                label = label.to(torch.float32)

                image = image.to(device)
                label = label.to(device)

                output, out_feature = model(image)  # 评估时不需要辅助分支

                loss_main = criterion(output.squeeze(1), label.squeeze(1).long())
                loss = loss_main

                iter_loss = loss.item()
                test_loss += iter_loss

                # Convert output to class indices
                output_classes = torch.argmax(output, dim=1)  # 获取每个像素的预测类别
                label_classes = label.squeeze(1).long()  # 去除单一通道维度并转换为长整型

                # Flatten the tensors
                output_classes = output_classes.flatten().cpu().numpy()
                label_classes = label_classes.flatten().cpu().numpy()

                # 过滤掉背景像素
                mask = label_classes != 8
                output_classes = output_classes[mask]
                label_classes = label_classes[mask]

                # Ensure the shapes are identical
                if output_classes.shape != label_classes.shape:
                    raise ValueError("Output and label shapes do not match!")

                # Update confusion matrix
                metric = SegmentationMetric(9)
                hist = metric.addBatch(output_classes, label_classes)
                allhist += hist
            value = Evalue(9, allhist)
            np.set_printoptions(precision=4)
            cpa = value.classAccuracy()  # 各个类别的精度
            cr = value.classRecall()  # 各个类别的召回率
            cf1s = value.classF1Scores()  # 各个类别的F1_scores
            IoU = value.classIoU()  # 交并比
            oa = value.OverallAccuracy()  # 像素准确性PA（pixel accuracy），也叫做总精度OA（overall accuracy）
            print('各类别精度cPA         : ', cpa)  # 准确性（precision）
            print('各类别召回率cR        : ', cr)  # 召回率
            print('各类别F1_scores       : ', cf1s)  # 各个类别的F1_scores
            print('各类别交并比IoU       : ', IoU)
            print('总精度OA              :  %.3f' % oa)  # 像素准确性PA（pixel accuracy），也叫做总精度OA（overall accuracy）

        cur_time = datetime.datetime.now()
        h, remainder = divmod((cur_time - prev_time).seconds, 3600)
        m, s = divmod(remainder, 60)
        time_str = "Time %02d:%02d:%02d" % (h, m, s)
        prev_time = cur_time

        print('epoch=%d train loss = %4f val loss =  %4f, %s' % (epo, train_loss / len(train_dataloader), test_loss / len(test_dataloader) , time_str))
        all_train_iter_loss.append(train_loss / len(train_dataloader))
        all_test_iter_loss.append(test_loss / len(test_dataloader))
        all_test_iter_accu.append(test_accu / len(test_dataloader))

        if np.mod(epo, 1) == 0:
            torch.save(model, 'model/seg' + str(epo) + 'train_loss=' + str(
                train_loss / len(train_dataloader)) + 'test_loss=' + str(
                test_loss / len(test_dataloader)) + 'cpa=' + str(
                cpa[1]) + "_" + str(cr[1]) + "_" + str(
                cf1s[1]) + "_" + str(IoU[1]) + '.pkl'.format(epo))
            print('saveing model/seg{}.pkl'.format(epo))



    def write_txt(filename, all_train_iter_loss, all_test_iter_loss, all_test_iter_accu):

        with open(filename, "w") as file:  # w会覆盖原有的内容，a不会，只在后面增加
            file.write(str(all_train_iter_loss[0:len(all_train_iter_loss)]))
            file.write("\r\n")
            file.write(str(all_test_iter_loss[0:len(all_test_iter_loss)]))
            file.write("\r\n")
            file.write(str(all_test_iter_accu[0:len(all_test_iter_accu)]))
