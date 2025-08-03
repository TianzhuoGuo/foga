# 计算精度
# https://blog.csdn.net/qq_32939413/article/details/112117734


"""
refer to https://github.com/jfzhang95/pytorch-deeplab-xception/blob/master/utils/metrics.py
"""
import numpy as np


# __all__ = ['SegmentationMetric']

"""
混淆矩阵说明：
预测/实际              P0          N1
P1                          TP11     FP10
N0                          FN01    TN00
True Positive(真正，TP)：将正类预测为正类数(Positive is True)
True Negative(真负，TN)：将负类预测为负类数(Negative is True)
False Positive(假正，FP)：将负类预测为正类数=误报 (Type I error)(Positive is False)
False Negative(假负，FN)：将正类预测为负类数=漏报 (Type II error)(Negative is False)


但是，本代码的混淆矩阵为
实际/预测              N0          P1
F0                          TN00     FP01
T1                          FN10    TP11
"""
class SegmentationMetric(object):
    def __init__(self, numClass):
        self.numClass = numClass
        self.numClass_real = self.numClass * 1
        self.confusionMatrix = np.zeros((self.numClass,) * 2)  # 混淆矩阵（空）

    def genConfusionMatrix(self, imgPredict, imgLabel):  #
        """
        同FCN中score.py的fast_hist()函数,计算混淆矩阵
        :param imgPredict:
        :param imgLabel:
        :return: 混淆矩阵
        """
        # remove classes from unlabeled pixels in gt image and predict
        # mask = (imgLabel >= 0) & (imgLabel <= self.numClass-1)
        # # label = self.numClass * imgLabel[mask] + imgPredict[mask]
        # assert mask.all()
        label = self.numClass * imgLabel + imgPredict
        count = np.bincount(label.astype(np.int8), minlength=self.numClass ** 2)

        confusionMatrix = count.reshape(self.numClass, self.numClass)
        # print(confusionMatrix)
        T = confusionMatrix.sum(axis=1)  # .sum(axis=1)表示按照行来计算 #T表示ture值 =tp+fn
        if (T == 0).any():
            for i, Ti in enumerate(T):
                if Ti == 0:
                    self.numClass_real = self.numClass_real - 1
                    # T = np.delete(T, i, 0)#最后的０表示行
                    # T = np.delete(T, i, 1)#最后的１表示列

        return confusionMatrix
    # def Frequency_Weighted_Intersection_over_Union(self):
    #     """
    #     FWIoU，频权交并比:为MIoU的一种提升，这种方法根据每个类出现的频率为其设置权重。
    #     FWIOU =     [(TP+FN)/(TP+FP+TN+FN)] *[TP / (TP + FP + FN)]
    #     """
    #     freq = np.sum(self.confusionMatrix, axis=1) / np.sum(self.confusionMatrix)
    #     iu = np.diag(self.confusionMatrix) / (
    #             np.sum(self.confusionMatrix, axis=1) + np.sum(self.confusionMatrix, axis=0) -
    #             np.diag(self.confusionMatrix))
    #     FWIoU = (freq[freq > 0] * iu[freq > 0]).sum()
    #     return FWIoU
    def addBatch(self, imgPredict, imgLabel):
        assert imgPredict.shape == imgLabel.shape
        # 得到混淆矩阵
        # self.confusionMatrix += self.genConfusionMatrix(imgPredict, imgLabel)
        self.confusionMatrix = self.genConfusionMatrix(imgPredict, imgLabel)
        return self.confusionMatrix

class Evalue(object):
    """docstring for Evalue"""

    def __init__(self, numClass,confusionMatrix):
        super(Evalue, self).__init__()
        self.confusionMatrix = confusionMatrix
        self.numClass=numClass
    def OverallAccuracy(self):          #像素准确性PA（pixel accuracy），也叫做总精度OA（overall accuracy）
        #  PA = acc = (TP + TN) / (TP + TN + FP + TN)
        acc = np.diag(self.confusionMatrix).sum() / self.confusionMatrix.sum()
        return acc

    def classF1Scores(self):  # 每个类别的F1_scores
        # F1_scores = 2 * precision * recall / (precision + recall)
        precision = self.classAccuracy()
        recall = self.classRecall()
        F1_scores = 2 * precision * recall / (precision + recall + 1e-08)  # 防止分母为0
        return F1_scores  # 返回的是一个列表值

    def meanF1Scores(self):  # F1_scores的平均值
        # print("self.numClass", self.numClass)
        # print("self.numClass_real", self.numClass_real)
        F1_scores = self.classF1Scores()
        # meanF1 = np.nanmean(F1_scores)
        meanF1 = F1_scores.sum() / self.numClass
        return meanF1

    def classRecall(self):  # 每个类别的像素敏感度（也叫recall召回率）
        # acc = TP /( TP + FN)
        classAcc = np.diag(self.confusionMatrix) / \
                   (self.confusionMatrix.sum(axis=1) + 1e-08)  # 防止分母为0 #.sum(axis=1)表示按照行来计算
        return classAcc  # 返回的是一个列表值，如：[0.90, 0.80, 0.96]，表示类别1 2 3各类别的预测准确率

    def classAccuracy(self):  # 返回每个类别的像素精度（称为精度的更精确方法），也叫作准确性（precision）
        # acc = TP /( TP + FP)
        classAcc = np.diag(self.confusionMatrix) / \
                   (self.confusionMatrix.sum(axis=0) + 1e-08)  # 防止分母为0 #.sum(axis=1)表示按照行来计算
        return classAcc  # 返回的是一个列表值，如：[0.90, 0.80, 0.96]，表示类别1 2 3各类别的预测准确率









    
    # def classFNaccuracy(self):  # 各个类别的漏检率
    #     # FN_accuracy = (FN) / TP + FN
    #     classAcc =(self.confusionMatrix.sum(axis=1) - np.diag(self.confusionMatrix)) / \
    #         (self.confusionMatrix.sum(axis=1)+1e-08)  #防止分母为0
    #     return classAcc  # 返回的是一个列表值

    # def classFPaccuracy(self):  # 各个类别的误报率
    #     # FP_accuracy = FP /( TP + FP)
    #     classAcc =(self.confusionMatrix.sum(axis=0) - np.diag(self.confusionMatrix)) / \
    #         (self.confusionMatrix.sum(axis=0)+1e-08)  #防止分母为0
    #     return classAcc  # 返回的是一个列表值

    # def classFnScores(self, beta):  #每个类别的Fn_scores（当ｎ＝１为F1_scores）
    #     # Fn_scores = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
    #     precision = self.classAccuracy()
    #     recall = self.classRecall()
    #     Fn_scores = (1 + beta**2) * precision * recall / (beta**2 * precision + recall +1e-08)  #防止分母为0
    #     return Fn_scores  # 返回的是一个列表值
    
    # def meanFnScores(self): #Fn_scores的平均值
    #     Fn_scores=self.classFnScores()
    #     meanFn = Fn_scores.sum()/self.numClass_real
    #     return meanFn
    


    # def meanAccuracy(self):
    #     """
    #     Mean  Accuracy(MPA，均像素精度)：是PA的一种简单提升，计算每个类内被正确分类像素数的比例，之后求所有类的平均。
    #     """
    #     classAcc = self.classAccuracy()
    #     # meanAcc = np.nanmean(classAcc)  # np.nanmean 求平均值，nan表示遇到Nan类型，其值取为0
    #     meanAcc = classAcc.sum()/self.numClass_real
    #     # 返回单个值，如：np.nanmean([0.90, 0.80, 0.96, nan, nan]) = (0.90 + 0.80 + 0.96） / 3 =  0.89
    #     return meanAcc

    def classIoU(self): #IntersectionOverUnion交并比
        # Intersection = TP Union = TP + FP + FN
        # IoU = TP / (TP + FP + FN)
        intersection = np.diag(self.confusionMatrix)  # 取对角元素的值，返回列表
        union = np.sum(self.confusionMatrix, axis=1) + np.sum(self.confusionMatrix, axis=0) - np.diag(
            self.confusionMatrix)  # axis = 1表示混淆矩阵行的值，返回列表； axis = 0表示取混淆矩阵列的值，返回列表
        IoU = intersection / (union+1e-08)  # 返回列表，其值为各个类别的IoU
        return IoU

    # def meanIoU(self): # 求各类别IoU的平均
    #     # mIoU = np.nanmean(self.classIoU()) 
    #     IoU = self.classIoU()
    #     mIoU = IoU.sum()/self.numClass_real
    #     return mIoU


    # def reset(self):
    #     self.confusionMatrix = np.zeros((self.numClass, self.numClass))


# 测试内容
if __name__ == '__main__':
    # from cv2 import cv2
    # imgPredict = cv2.imread(
    #     '/media/xzl/DATA/my program/VS code/my text/3_kuangqubianhuajiance/ccc/ccc/2.png')
    # imgLabel = cv2.imread(
    #     '/media/xzl/DATA/my program/VS code/my text/3_kuangqubianhuajiance/ccc/ccc/1.png')
    # # 将值改为[0,class_n-1]
    # imgPredict = np.array(cv2.cvtColor(
    #     imgPredict, cv2.COLOR_BGR2GRAY) / 255., dtype=np.uint8)
    # imgLabel = np.array(cv2.cvtColor(
    #     imgLabel, cv2.COLOR_BGR2GRAY) / 255., dtype=np.uint8)

    
    # imgLabel = np.int32([[0, 0, 1], [1, 2, 0], [2, 3, 3]])   # 可直接换成标注图片
    # imgPredict = np.int32([[0, 0, 1], [2, 2, 2], [2, 3, 3]])  # 可直接换成预测图片
    imgLabel =    np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])   # 可直接换成标注图片
    imgPredict = np.array([[0, 1, 0], [0, 0, 0], [0, 1, 1]])  # 可直接换成预测图片

    imgPredict = imgPredict.flatten()
    imgLabel = imgLabel.flatten()


    metric = SegmentationMetric(2)  # 目标3类＋背景　　# 2表示有2个分类，有几个分类就填几

    hist = metric.addBatch(imgPredict, imgLabel)

    value=Evalue(2,hist)


    cpa = value.classAccuracy()   #各个类别的精度
    cr = value.classRecall() #各个类别的召回率
    cf1s = value.classF1Scores()   # 各个类别的F1_scores
    # cfpa = metric.classFPaccuracy()  # 各个类别的误报率
    # cfna = metric.classFNaccuracy()  # 各个类别的漏检率
    IoU = value.classIoU()
    oa = value.OverallAccuracy()    #像素准确性PA（pixel accuracy），也叫做总精度OA（overall accuracy）#不适用于评价以小目标为主的图像分割效果。
    # mpa = metric.meanAccuracy()
    # mf1s = value.meanF1Scores()
    # mIoU = metric.meanIoU()
    # fwIoU = metric.Frequency_Weighted_Intersection_over_Union()

   
    np.set_printoptions(precision=3)
    print('混淆矩阵hist  : \n', hist)
    print('各类别精度cPA         : ', cpa) #准确性（precision）
    print('各类别召回率cR        : ', cr)  # 召回率
    print('各类别F1_scores       : ', cf1s)  # 各个类别的F1_scores
    # print('各类别误报率cFPA      : ', cfpa)  # 误报率
    # print('各类别漏检率cFNA      : ', cfna)  # 漏检率
    # print('各类别交并比IoU       : ', IoU)
    print('总精度OA              :  %.3f'%  oa) #像素准确性PA（pixel accuracy），也叫做总精度OA（overall accuracy）
    # print('各类别平均精度mPA     :  %.3f'%   mpa)
    print('各类别平均F1_scores   :  %.3f  '%  mf1s)
    # print('各类别平均交并比mIoU  :  %.3f  '%  mIoU)
    


# 0, 0, 1], [1, 2, 0], [2, 3, 3
# 0, 0, 1], [2, 2, 2], [2, 3, 3
#        0, 1, 2, 3
# 0    2, 0, 1, 0,
# 1    0, 1, 1, 0,
# 2    0, 0, 2, 0,
# 3    0, 0, 0, 2
