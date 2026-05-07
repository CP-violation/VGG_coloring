import math
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
class SCFT(nn.Layer):
    
    def __init__(self, sketch_channels, reference_channels, dv=992):
        super(SCFT, self).__init__()
        
        self.dv = paddle.to_tensor(dv).astype("float32")
        
        self.w_q = nn.Linear(dv,dv)
        self.w_k = nn.Linear(dv,dv)
        self.w_v = nn.Linear(dv,dv)
        
    def forward(self, Vs, Vr,shape):
        h,w = shape
        quary = self.w_q(Vs)
        key = self.w_k(Vr)
        value = self.w_v(Vr)

        c = paddle.add(self.scaled_dot_product(quary,key,value), Vs)
        
        c = paddle.transpose(c,[0,2,1])
        c = paddle.reshape(c,(c.shape[0],c.shape[1],h,w))
        
        return c, quary, key, value

    def masked_fill(self,x, mask, value):
        y = paddle.full(x.shape, value, x.dtype)
        return paddle.where(mask, y, x)


    # https://www.quantumdl.com/entry/11%EC%A3%BC%EC%B0%A82-Attention-is-All-You-Need-Transformer
    def scaled_dot_product(self, query, key, value, mask=None, dropout=None):
        "Compute 'Scaled Dot Product Attention'"
        d_k = query.shape[-1]
        # print(key.shape)
        scores = paddle.matmul(query, key.transpose([0,2, 1])) \
                / math.sqrt(d_k)
        if mask is not None:
            scores = self.masked_fill(scores,mask == 0, -1e9)
        p_attn = F.softmax(scores, axis = -1)

        if dropout is not None:
            p_attn = nn.Dropout(0.2)(p_attn)
        return paddle.matmul(p_attn, value)