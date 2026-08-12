from work import Work
from common import download_data

if __name__ == '__main__':
    # download_data()
    work = Work()

    # 训练模型获取模型参数
    # work.train()

    #加载已训练参数
    work.load_model()

    # 预测未知数据
    work.predict()