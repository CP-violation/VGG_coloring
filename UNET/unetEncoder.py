import paddle
import paddle.nn as nn
#can'cha(bianma)
class ResBlock(nn.Layer):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock, self).__init__()
        
        def block(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
            layers = []
            layers += [nn.Conv2D(in_channels=in_channels, out_channels=out_channels,
                                 kernel_size=kernel_size, stride=stride, padding=padding,
                                 bias_attr =bias)]
            layers += [nn.BatchNorm2D(num_features=out_channels)]
            
            layers += [nn.ReLU()]
            layers += [nn.Conv2D(in_channels=out_channels, out_channels=out_channels,
                                 kernel_size=kernel_size, stride=stride, padding=padding,
                                 bias_attr =bias)]
            layers += [nn.BatchNorm2D(num_features=out_channels)]

            cbr = nn.Sequential(*layers)

            return cbr
        
        self.block_1 = block(in_channels,out_channels)
        self.block_2 = block(out_channels,out_channels)
        self.block_3 = block(out_channels,out_channels)
        self.block_4 = block(out_channels,out_channels)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        
        # block 1
        residual = x
        out = self.block_1(x)
        out = self.relu(out)
        
        # block 2
        residual = out
        out = self.block_2(out)
        out += residual
        out = self.relu(out)
        
        # block 3
        residual = out
        out = self.block_3(out)
        out += residual
        out = self.relu(out)
        
        # block 4
        residual = out
        out = self.block_4(out)
        out += residual
        out = self.relu(out)
        
        return out

x = paddle.randn([4,3,256,256])
ResBlock(3,7)(x).shape

#(yima)
class UNetDecoder(nn.Layer):
    def __init__(self):
        super(UNetDecoder, self).__init__()

        def CBR2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True):
            layers = []
            layers += [nn.Conv2D(in_channels=in_channels, out_channels=out_channels,
                                 kernel_size=kernel_size, stride=stride, padding=padding,
                                 bias_attr=bias)]
            # layers += [nn.BatchNorm2D(num_features=out_channels)]
            layers += [nn.InstanceNorm2D(num_features=out_channels)]
            layers += [nn.ReLU()]

            cbr = nn.Sequential(*layers)

            return cbr
        

        self.dec5_1 = CBR2d(in_channels=992+992, out_channels=256)
        self.unpool4 = nn.Conv2DTranspose(in_channels=512, out_channels=512,
                                          kernel_size=2, stride=2, padding=0, bias_attr=True)

        self.dec4_2 = CBR2d(in_channels=512+128, out_channels=128)
        self.dec4_1 = CBR2d(in_channels=128+128, out_channels=128)
        self.unpool3 = nn.Conv2DTranspose(in_channels=128, out_channels=128,
                                          kernel_size=2, stride=2, padding=0, bias_attr=True)

        self.dec3_2 = CBR2d(in_channels=128+64, out_channels=64)
        self.dec3_1 = CBR2d(in_channels=64+64, out_channels=64)
        self.unpool2 = nn.Conv2DTranspose(in_channels=64, out_channels=64,
                                          kernel_size=2, stride=2, padding=0, bias_attr=True)

        self.dec2_2 = CBR2d(in_channels=64+32, out_channels=32)
        self.dec2_1 = CBR2d(in_channels=32+32, out_channels=32)
        self.unpool1 = nn.Conv2DTranspose(in_channels=32, out_channels=32,
                                          kernel_size=2, stride=2, padding=0, bias_attr=True)

        self.dec1_2 = CBR2d(in_channels=32+16, out_channels=16)
        self.dec1_1 = CBR2d(in_channels=16+16, out_channels=16)

        self.fc = nn.Conv2D(in_channels=16, out_channels=3, kernel_size=1, stride=1, padding=0, bias_attr=True)

    def forward(self, x, F):
        
        dec5_1 = self.dec5_1(x)
        unpool4 = self.unpool4(paddle.concat((dec5_1,F[0]),axis=1))

        dec4_2 = self.dec4_2(paddle.concat((unpool4,F[1]),axis=1))
        dec4_1 = self.dec4_1(paddle.concat((dec4_2,F[2]),axis=1))
        unpool3 = self.unpool3(dec4_1)

        dec3_2 = self.dec3_2(paddle.concat((unpool3,F[3]),axis=1))
        dec3_1 = self.dec3_1(paddle.concat((dec3_2,F[4]),axis=1))
        unpool2 = self.unpool2(dec3_1)

        dec2_2 = self.dec2_2(paddle.concat((unpool2,F[5]),axis=1))
        dec2_1 = self.dec2_1(paddle.concat((dec2_2,F[6]),axis=1))
        unpool1 = self.unpool1(dec2_1)
        
        dec1_2 = self.dec1_2(paddle.concat((unpool1,F[7]),axis=1))
        dec1_1 = self.dec1_1(paddle.concat((dec1_2, F[8]),axis=1))

        x = self.fc(dec1_1)
        x = nn.Tanh()(x)
        
        return x