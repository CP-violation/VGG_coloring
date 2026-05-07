import paddle
import paddle.nn as nn

from UNET.Math import SCFT
from UNET.Encoder import Encoder
from UNET.unetEncoder import ResBlock, UNetDecoder
class Generator(nn.Layer):
    
    def __init__(self, sketch_channels=1, reference_channels=3, LR_negative_slope=0.2):
        super(Generator, self).__init__()
        
        self.encoder_sketch = Encoder(sketch_channels)
        self.encoder_reference = Encoder(reference_channels)
        self.scft = SCFT(sketch_channels, reference_channels)
        self.resblock = ResBlock(992, 992)
        self.unet_decoder = UNetDecoder()
    
    def forward(self, sketch_img, reference_img):
        
        # encoder 
        Vs, F,shape = self.encoder_sketch(sketch_img)
        Vr, _ ,_= self.encoder_reference(reference_img)
        
        # scft
        c, quary, key, value = self.scft(Vs,Vr,shape)
        
        # resblock
        c_out = self.resblock(c)
        
        # unet decoder
        I_gt = self.unet_decoder(paddle.concat((c,c_out),axis=1), F)

        return I_gt, quary, key, value
# if __name__ == "__main__":
#     s = paddle.randn([4,1,512,512])
#     r = paddle.randn([4,3,512,512])
#     out,q,k,v = Generator()(s,r)
#     print(out.shape)