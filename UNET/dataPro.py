# 解压数据集，只需执行一次
import os
from unetDiscriminator import Discriminator
import paddle.nn as nn
from unetGenerator import Generator
if not os.path.isdir("./train_data/d"):
     os.mkdir("./train_data/d")
#! unzip -qo train_data/archive.zip -d ./train_data/d
from VGG_Model import VGG19
import paddle
VGG = VGG19()
x = paddle.randn([4,3,256,256])
b = VGG(x)
for i in b:
    print(i.shape)




