# Download data from open datasets
from download import download
from tools import DATA_DIR

def download_data():
    url = "https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/" \
          "notebook/datasets/MNIST_Data.zip"
    download(url, DATA_DIR, kind="zip", replace=True)