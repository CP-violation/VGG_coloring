import cv2
from PIL import Image
import numpy as np
import paddle
import os
from paddle.vision.transforms import CenterCrop,Resize
from paddle.vision.transforms import RandomRotation

from Tps import TPS_SpatialTransformerNetwork
transform0 = RandomRotation(90)
# transform1 = CenterCrop((256,256))

'''
放缩到[0,1]和放缩到[-1,1]都行，自己看实际效果

'''
img = paddle.randn([1,3,256,256])
img_A = cv2.imread("data/test.jpg")#内容图
img_A = transform0(img_A)
cv2.imwrite("data/change.jpg",img_A)
img_A = cv2.cvtColor(img_A,cv2.COLOR_BGR2RGB)

g_input = img_A.astype('float32')/255         # 归一化
g_input = g_input[np.newaxis, ...].transpose(0, 3, 1, 2)  # NHWC -> NCHW
g_input = paddle.to_tensor(g_input)                       # numpy -> tensor
x = (TPS_SpatialTransformerNetwork()(g_input)*255).clip(0,255)[0].transpose([1,2,0]).numpy()
# print(x)
cv2.imwrite("data/TPS.jpg",cv2.cvtColor(x,cv2.COLOR_RGB2BGR))
os.remove("data/change.jpg")