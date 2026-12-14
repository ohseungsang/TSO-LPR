# ---------------------------------------------------------
# Third-party source: GP-LPR (Liu et al., MMM 2024).
# Paper: Irregular License Plate Recognition via Global Information Integration.
# Official repository: https://github.com/MMM2024/GP_LPR
#
# Adapted for use as the OCR backbone of TSO-LPR.
# Original authors and contributors retain their respective rights.
# ---------------------------------------------------------

import torch.nn as nn
import torch
import torch.nn.functional as F

from model.gp_lpr.attention   import Deformable_Attention
from model.gp_lpr.Trans_atten import Transformer_Encoder

# Encoder
class CNNEncoder_baseline_light3(nn.Module):
    # less layers, 6 layers in total
    def __init__(self, nc=1, isLastPooling=False, feature_layer=None):
        super(CNNEncoder_baseline_light3, self).__init__()

        nm = [16, 16, 32, 32, 64, 64]
        self.conv1 = self.conv_bn_relu(nc, nm[0])
        self.conv2 = self.conv_bn_relu(nm[0], nm[1])
        self.conv3 = self.conv_bn_relu(nm[1], nm[2])
        self.conv4 = self.conv_bn_relu(nm[2], nm[3])
        self.conv5 = self.conv_bn_relu(nm[3], nm[4])
        self.conv6 = self.conv_bn_relu(nm[4], nm[5])

        self.pooling = nn.MaxPool2d(2, 2)
        self.isLastPooling = isLastPooling
        self.feature_layer = feature_layer

    def conv_bn_relu(self,c_in,c_out,kernel=3,stride=1,pad=1):
        layers = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel, stride, pad),
            nn.BatchNorm2d(c_out),
            nn.ReLU(True))
        return nn.Sequential(*layers)

    def forward(self, input):
        out1 = self.conv1(input)
        out2 = self.conv2(out1)

        out3 = self.conv3(self.pooling(out2))
        out4 = self.conv4(out3)

        out5 = self.conv5(self.pooling(out4))
        out6 = self.conv6(out5)

        if self.isLastPooling:
            conv_out = self.pooling(out6)
        else:
            conv_out = out6

        if self.feature_layer==0:
            return conv_out, None
        if self.feature_layer==1:
            return conv_out, out1
        elif self.feature_layer==2:
            return conv_out, out2
        elif self.feature_layer==3:
            return conv_out, out3
        elif self.feature_layer==4:
            return conv_out, out4
        elif self.feature_layer==5:
            return conv_out, out5
        elif self.feature_layer==6:
            return conv_out, out6
            
# Decoder
class FCDecoder(nn.Module):
	def __init__(self, nclass, input_dim=512, K =8):
		super(FCDecoder, self).__init__()
		self.input_dim = input_dim
		self.nclass    = nclass
		self.fc = nn.Linear(self.input_dim, self.nclass)

	def forward(self, input):
		preds = self.fc(input)
		return preds

# GP_LPR
class LPR_SA_model(nn.Module):
    '''
    SA is the self atttention, add two self attention layers between the encoder and decoder.
    head and inner are parameters of SA, the head number and dim of FFN inner features
    '''
    def __init__(self, args, head=2, inner=256, isl2Norm=False):
        super(LPR_SA_model, self).__init__()
        self.model_dim  = 64
        self.imgC = 3
        if hasattr(args, "resolution"): 
            if args.resolution == 'LR':
                self.imgH = 16
                self.imgW = 48
            else:
                self.imgH = 32
                self.imgW = 96
        else:
            self.imgH = 32
            self.imgW = 96

        if hasattr(args, "fd_layer"):
            self.encoder = CNNEncoder_baseline_light3(self.imgC, feature_layer=args.fd_layer)
        else:
            self.encoder = CNNEncoder_baseline_light3(self.imgC, feature_layer=0)
        # insert two self attention layers between the encoder and decoder
        self.SequenceModeling = Transformer_Encoder(d_word_vec=self.model_dim, n_layers=2, n_head=head, d_k=int(self.model_dim/head), d_v=int(self.model_dim/head),
                                                    d_model=self.model_dim, d_inner=inner, dropout=0.1, n_position=192)
        self.attention = Deformable_Attention(self.imgW, self.imgH, nc=64, K=args.K, downsample=4)
        self.decoder   = FCDecoder(len(args.alphabet), input_dim=64)

        self.isl2Norm = isl2Norm

    def forward(self, input):
        conv_out, perceptual = self.encoder(input)
        b, c, h, w = conv_out.shape                     # (b,64,8,24)
        conv_out = conv_out.permute(0, 1, 3, 2)         # (b,64,24,8)
        conv_out = conv_out.contiguous().view(b, c, -1) # (b,64,192)
        conv_out = conv_out.permute(0, 2, 1)            # (b,192,64)

        enc_slf_attn, seq_out = self.SequenceModeling(conv_out, src_mask=None)
        seq_out = seq_out.permute(0, 2, 1).reshape(b, c, w, h).permute(0, 1, 3, 2) 

        atten_list, atten_out = self.attention(seq_out)
                  
        #l2 norm to attentioned features
        if self.isl2Norm:
            atten_out = F.normalize(atten_out, 2, dim=2)

        text_preds = self.decoder(atten_out)

        return atten_list, text_preds, enc_slf_attn, perceptual
