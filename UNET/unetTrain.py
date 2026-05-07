from importlib.machinery import OPTIMIZED_BYTECODE_SUFFIXES
import math

import numpy as np
import sys
sys.path.append('.')
from Tps import TPS_SpatialTransformerNetwork
from unetGenerator import Generator
from dataPro import VGG
from unetDiscriminator import Discriminator
import paddle
import paddle.nn as nn
from tqdm import tqdm
from paddle.vision.transforms import CenterCrop,Resize
#飞浆可视化工具
from visualdl import LogWriter
log_writer = LogWriter("./log/gnet")
transform = Resize((256,256))
#构造dataset
IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]
import paddle
import cv2
import os
def data_maker(dir):
    images = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir

    for root, _, fnames in sorted(os.walk(dir)):
        for fname in fnames:
            if is_image_file(fname) and ("outfit" not in fname):
                path = os.path.join(root, fname)
                images.append(path)

    return sorted(images)

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


class AnimeDataset(paddle.io.Dataset):
    """
    """
    def __init__(self):
        super(AnimeDataset,self).__init__()
        self.anime_image_dirs =data_maker("./train_data/d/archive/data/train")
        self.size = len(self.anime_image_dirs)
    # cv2.imread直接读取为GBR,把通道换成RGB
    @staticmethod
    def loader(path):
        return cv2.cvtColor(cv2.imread(path, flags=cv2.IMREAD_COLOR),
                            cv2.COLOR_BGR2RGB)
    def __getitem__(self, index):
        img = AnimeDataset.loader(self.anime_image_dirs[index])
        img_a = img[:,:512,:]
        img_a =transform(img_a)
        img_b = img[:,512:,:]
        img_b = transform(img_b)
        
        return img_a,img_b

    def __len__(self):
        return self.size


for a,b in AnimeDataset():
    print(a.shape,b.shape)
    break

batch_size = 16
datas = AnimeDataset()
data_loader =  paddle.io.DataLoader(datas,batch_size=batch_size,shuffle =True,drop_last=True)
for input_img,masks in data_loader:
    print(input_img.shape,masks.shape)
    break

generator = Generator()
discriminator = Discriminator(16,4)
tps_transformation = TPS_SpatialTransformerNetwork(F=10, I_size=(256, 256), 
                                                               I_r_size=(256, 256), 
                                                               I_channel_num=3)

scheduler_G = paddle.optimizer.lr.StepDecay(learning_rate=1e-4, step_size=3, gamma=0.9, verbose=True)
scheduler_D = paddle.optimizer.lr.StepDecay(learning_rate=2e-4, step_size=3, gamma=0.9, verbose=True)

optimizer_G = paddle.optimizer.Adam(learning_rate=scheduler_G,parameters=generator.parameters(),beta1=0.5, beta2 =0.999)
optimizer_D = paddle.optimizer.Adam(learning_rate=scheduler_D,parameters=discriminator.parameters(),beta1=0.5, beta2 =0.999)

EPOCHEES = 30
i = 0

save_dir_model = "model_params"
save_dir_Discriminator = "discriminator_params"
def gram(x):
    b, c, h, w = x.shape
    x_tmp = x.reshape((b, c, (h * w)))
    gram = paddle.matmul(x_tmp, x_tmp, transpose_y=True)
    return gram / (c * h * w)

def style_loss(fake, style):

    gram_loss = nn.L1Loss()(gram(fake), gram(style))
    return gram_loss

def scaled_dot_product(query, key, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.shape[-1]
    scores = paddle.matmul(query, key.transpose([0,2, 1])) \
                / math.sqrt(d_k)
    return scores

triplet_margin = 12
def similarity_based_triple_loss(anchor, positive, negative):
    distance = scaled_dot_product(anchor, positive) - scaled_dot_product(anchor, negative) + triplet_margin
    loss = paddle.mean( paddle.maximum(distance, paddle.zeros_like(distance)))
    return loss
# 训练代码
adversarial_loss = paddle.nn.MSELoss()
l1_loss = nn.L1Loss()
step =0
for epoch in range(EPOCHEES):
    # if(step >1000):
        # break
    for appearance_img, sketch_img in tqdm(data_loader):
        # try:
            # if(step >1000):
            #     break
            # print(input_img.shape,mask.shape)
            appearance_img =paddle.transpose(x=appearance_img.astype("float32")/127.5-1,perm=[0,3,1,2])
            # color_noise = paddle.tanh(paddle.randn(shape = appearance_img.shape))
            # appearance_img += color_noise
            # appearance_img = paddle.tanh(appearance_img)

            sketch_img = paddle.max( paddle.transpose(x=sketch_img.astype("float32")/255,perm=[0,3,1,2]),axis=1,keepdim=True)

            reference_img = tps_transformation(appearance_img).detach()

            # ---------------------
            #  Train Generator
            # ---------------------
            fake_I_gt, quary, key, value = generator(sketch_img,reference_img)
            fake_output = Discriminator(paddle.concat((fake_I_gt,sketch_img),axis=1))
            g_adversarial_loss = adversarial_loss(fake_output,paddle.ones_like(fake_output))
            g_l1_loss = l1_loss(fake_I_gt, appearance_img)*20
            g_triplet_loss = similarity_based_triple_loss(quary, key, value)
            g_vggloss = paddle.to_tensor(0.)
            g_style_loss= paddle.to_tensor(0.)
            rates = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]
            # _, fake_features = VGG( paddle.multiply (img_fake,loss_mask))
            # _, real_features = VGG(paddle.multiply (input_img,loss_mask))

            fake_features = VGG(fake_I_gt)
            real_features = VGG(appearance_img)

            for i in range(len(fake_features)):
                a,b = fake_features[i], real_features[i]
                # if i ==len(fake_features)-1:
                #     a = paddle.multiply( a,F.interpolate(loss_mask,a.shape[-2:]))
                #     b = paddle.multiply( b,F.interpolate(loss_mask,b.shape[-2:]))
                g_vggloss += rates[i] * l1_loss(a,b)
                g_style_loss += rates[i] *  style_loss(a,b)
                

            g_vggloss /=30

            g_style_loss/=10
            # print(step,"g_adversarial_loss",g_adversarial_loss.numpy()[0],"g_triplet_loss",g_triplet_loss.numpy()[0],"g_vggloss",g_vggloss.numpy()[0],"g_styleloss", \
                # g_style_loss.numpy()[0],"g_l1_loss",g_l1_loss.numpy()[0],"g_loss",g_loss.numpy()[0])
            g_loss = g_l1_loss + g_triplet_loss + g_adversarial_loss + g_style_loss + g_vggloss
            
            g_loss.backward()
            OPTIMIZED_BYTECODE_SUFFIXES.step()
            optimizer_G.clear_grad()
            
            # ---------------------
            #  Train Discriminator
            # ---------------------
            fake_output = discriminator(paddle.concat((fake_I_gt.detach(),sketch_img), axis=1))
            real_output = discriminator(paddle.concat((appearance_img,sketch_img), axis=1))
            d_real_loss = adversarial_loss(real_output, paddle.ones_like(real_output))
            d_fake_loss = adversarial_loss(fake_output, paddle.zeros_like(fake_output))
            d_loss = d_real_loss+d_fake_loss
            
            d_loss.backward()
            optimizer_D.step()
            optimizer_D.clear_grad()


            if step%2==0:
                log_writer.add_scalar(tag='train/d_real_loss', step=step, value=d_real_loss.numpy()[0])
                log_writer.add_scalar(tag='train/d_fake_loss', step=step, value=d_fake_loss.numpy()[0])
                
                log_writer.add_scalar(tag='train/d_all_loss', step=step, value=d_loss.numpy()[0])

                
                # log_writer.add_scalar(tag='train/col_loss', step=step, value=col_loss.numpy()[0])

                log_writer.add_scalar(tag='train/g_adversarial_loss', step=step, value=g_adversarial_loss.numpy()[0])
                log_writer.add_scalar(tag='train/g_triplet_loss', step=step, value=g_triplet_loss.numpy()[0])
                log_writer.add_scalar(tag='train/g_vggloss', step=step, value=g_vggloss.numpy()[0])
                log_writer.add_scalar(tag='train/g_style_loss', step=step, value=g_style_loss.numpy()[0])
                log_writer.add_scalar(tag='train/g_l1_loss', step=step, value=g_l1_loss.numpy()[0])
                log_writer.add_scalar(tag='train/g_loss', step=step, value=g_loss.numpy()[0])


            step+=1
            # print(i)
            if step%100 == 3:
                print(step,"g_adversarial_loss",g_adversarial_loss.numpy()[0],"g_triplet_loss",g_triplet_loss.numpy()[0],"g_vggloss",g_vggloss.numpy()[0],"g_styleloss", \
                g_style_loss.numpy()[0],"g_l1_loss",g_l1_loss.numpy()[0],"g_loss",g_loss.numpy()[0])
                print(step,"dreal_loss",d_real_loss.numpy()[0],"dfake_loss",d_fake_loss.numpy()[0],"d_all_loss",d_loss.numpy()[0])

                # img_fake = paddle.multiply (img_fake,loss_mask)
                appearance_img = (appearance_img+1)*127.5
                reference_img = (reference_img+1)*127.5
                fake_I_gt = (fake_I_gt+1)*127.5


                g_output = paddle.concat([appearance_img,reference_img,fake_I_gt],axis = 3).detach().numpy()                      # tensor -> numpy
                g_output = g_output.transpose(0, 2, 3, 1)[0]             # NCHW -> NHWC
                g_output = g_output.astype(np.uint8)
                cv2.imwrite(os.path.join("./result", 'epoch'+str(step).zfill(3)+'.png'),cv2.cvtColor(g_output,cv2.COLOR_RGB2BGR))
                # generator.train()
        
            if step%100 == 3:
                # save_param_path_g = os.path.join(save_dir_generator, 'Gmodel_state'+str(step)+'.pdparams')
                # paddle.save(model.generator.state_dict(), save_param_path_g)
                save_param_path_d = os.path.join(save_dir_Discriminator, 'Dmodel_state'+str(3)+'.pdparams')
                paddle.save(discriminator.state_dict(), save_param_path_d)
                # save_param_path_e = os.path.join(save_dir_encoder, 'Emodel_state'+str(1)+'.pdparams')
                # paddle.save(model.encoder.state_dict(), save_param_path_e)
                save_param_path_m = os.path.join(save_dir_model, 'Mmodel_state'+str(3)+'.pdparams')
                paddle.save(generator.state_dict(), save_param_path_m)
            # break
        # except:
        #     pass
        # break
    scheduler_G.step()
    scheduler_D.step()