from work import Work,Covid19_Model
from common import download_data,download_data_kaggle
from tools import DATA_DIR

def MINIST():
    # 下载数据集
    download_data()

    work = Work()

    # 训练模型获取模型参数
    work.train()

    #加载已训练参数
    work.load_model()

    # 预测未知数据
    work.predict()

def COVID19(path):
    # 下载数据集
    # download_data_kaggle()

    covid19 = Covid19_Model('ResNetCovid19')

    # 训练模型获取模型参数
    covid19.train_model()

    # 加载已训练参数
    covid19.load_model()

    # 预测未知数据
    class_name, confidence = covid19.predict_image(image_path=path)
    print(f"预测类别: {class_name}, 置信度: {confidence:.4f}")

    # 绘制混淆矩阵
    covid19.evaluate_confusion_matrix()

if __name__ == '__main__':
    COVID19(f'{DATA_DIR}/covid19-image-dataset/Covid19-dataset/test/Covid/094.png')