# Download data from open datasets
from download import download
from tools import DATA_DIR
import kagglehub

def download_data():
    url = "https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/" \
          "notebook/datasets/MNIST_Data.zip"
    download(url, DATA_DIR, kind="zip", replace=True)

def download_data_kaggle():
    # Download latest version
    path = kagglehub.dataset_download("pranavraikokte/covid19-image-dataset",
                                      output_dir=f"{DATA_DIR}/covid19-image-dataset")

    # print("Path to dataset files:", path)