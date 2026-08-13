import mindspore
from mindspore import nn
from mindspore.dataset import MnistDataset
from tools import DATA_DIR,BASE_DIR
from pre_process import datapipe
from network import Network
from training import train_minist,test

class Work:
    def __init__(self):
        self.train_dataset , self.test_dataset = self.setup_data()
        self.model = Network()

        # Instantiate loss function and optimizer
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = nn.SGD(self.model.trainable_params(), 1e-2)

    def setup_data(self):
        train_dataset = MnistDataset(f"{DATA_DIR}/MNIST_Data/train")
        test_dataset = MnistDataset(f"{DATA_DIR}/MNIST_Data/test")

        # Map vision transforms and batch dataset
        train_dataset = datapipe(train_dataset, 64)
        test_dataset = datapipe(test_dataset, 64)

        return train_dataset, test_dataset

    def train(self,epochs = 3):

        for t in range(epochs):
            print(f"Epoch {t + 1}\n-------------------------------")
            train_minist(self.model, self.train_dataset, self.loss_fn, self.optimizer)
            test(self.model, self.test_dataset, self.loss_fn)
        print(" Training Done!")

        self.save_model()

    def save_model(self):
        # Save checkpoint
        mindspore.save_checkpoint(self.model,  f"{BASE_DIR}/model_prama/model.ckpt")
        print("Saved Model to model.ckpt")

    def load_model(self):
        # Instantiate a random initialized model
        self.model = Network()
        # Load checkpoint and load parameter to model
        param_dict = mindspore.load_checkpoint(f"{BASE_DIR}/model_prama/model.ckpt")
        param_not_load, _ = mindspore.load_param_into_net(self.model, param_dict)
        print(f"未加载参数列表：{param_not_load}")

    def predict(self):
        self.model.set_train(False)
        for data, label in self.test_dataset:
            pred = self.model(data)
            predicted = pred.argmax(1)
            print(f'Predicted: "{predicted[:10]}", Actual: "{label[:10]}"')
            # break
