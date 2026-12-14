# ---------------------------------------------------------
# Third-party source: GP-LPR (Liu et al., MMM 2024).
# Paper: Irregular License Plate Recognition via Global Information Integration.
# Official repository: https://github.com/MMM2024/GP_LPR
#
# Adapted for use as the OCR backbone of TSO-LPR.
# Original authors and contributors retain their respective rights.
# ---------------------------------------------------------

import math
import torch
import torch.nn as nn
import torchvision.ops
import torch.nn.functional as F

from model.gp_lpr.Trans_atten import *

class DeformableConv2d(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1):

        super(DeformableConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride if type(stride) == tuple else (stride, stride)
        self.padding = padding
        
        # init weight and bias
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.Tensor(out_channels))

        # offset conv
        self.conv_offset_mask = nn.Conv2d(in_channels, 
                                          3 * kernel_size * kernel_size,
                                          kernel_size=kernel_size, 
                                          stride=stride,
                                          padding=self.padding, 
                                          bias=True)
        
        # init        
        self.reset_parameters()
        self._init_weight()


    def reset_parameters(self):
        n = self.in_channels * (self.kernel_size**2)
        stdv = 1. / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.zero_()


    def _init_weight(self):
        # init offset_mask conv
        nn.init.constant_(self.conv_offset_mask.weight, 0.)
        nn.init.constant_(self.conv_offset_mask.bias, 0.)


    def forward(self, x):
        out = self.conv_offset_mask(x)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)

        x = torchvision.ops.deform_conv2d(input=x, 
                                          offset=offset, 
                                          weight=self.weight, 
                                          bias=self.bias, 
                                          padding=self.padding,
                                          mask=mask,
                                          stride=self.stride)
        return x
        
class Deformable_Attention(nn.Module):

    def __init__(self,imgW, imgH, nc, K=8, downsample=4):
        # Attention_module(nc=128, K=8)
        super(Deformable_Attention, self).__init__()
        self.K = K

        nm = [512,256,128]

        if imgW == 48 and imgH == 16:
            self.fc_k = nn.Linear(48, 48, bias=False)
            self.fc_v = nn.Linear(48, 48, bias=False)

        else:
            self.fc_k = nn.Linear(192, 192, bias=False)
            self.fc_v = nn.Linear(192, 192, bias=False)

        atten_0_0 = nn.Sequential()
        atten_0_0.add_module('conv_a_0',nn.Conv2d(nc, nm[1], 3, 1, 1))
        atten_0_0.add_module('bn_a_0', nn.BatchNorm2d(nm[1]))
        atten_0_0.add_module('relu_a_0', nn.ReLU(True))
        atten_0_1 = nn.Sequential()
        atten_0_1.add_module('conv_a_1',nn.Conv2d(nm[1], nm[1], 3, 1, 1))
        atten_0_1.add_module('bn_a_1', nn.BatchNorm2d(nm[1]))
        atten_0_1.add_module('relu_a_1', nn.ReLU(True))
        atten_0_2 = nn.Sequential()
        atten_0_2.add_module('conv_a_2',nn.Conv2d(nm[1], nm[1], 3, 1, 1))
        atten_0_2.add_module('bn_a_2', nn.BatchNorm2d(nm[1]))
        atten_0_2.add_module('relu_a_2', nn.ReLU(True))
        atten_0_2.add_module('pooling_a_2',nn.MaxPool2d((2, 2)))
        atten_0_3 = nn.Sequential()
        atten_0_3.add_module('conv_a_3',nn.Conv2d(nm[1], nm[2], 3, 1, 1))
        atten_0_3.add_module('bn_a_3', nn.BatchNorm2d(nm[2]))
        atten_0_3.add_module('relu_a_3', nn.ReLU(True))
        atten_0_4 = nn.Sequential()
        atten_0_4.add_module('conv_a_4',nn.Conv2d(nm[2], nm[2], 3, 1, 1))
        atten_0_4.add_module('bn_a_4', nn.BatchNorm2d(nm[2]))
        atten_0_4.add_module('relu_a_4', nn.ReLU(True))
        atten_0_5 = nn.Sequential()
        atten_0_5.add_module('conv_a_5',nn.Conv2d(nm[2], nm[2], 3, 1, 1))
        atten_0_5.add_module('bn_a_5', nn.BatchNorm2d(nm[2]))
        atten_0_5.add_module('relu_a_5', nn.ReLU(True))
        atten_0_5.add_module('pooling_a_5',nn.MaxPool2d((2, 2)))

        atten_0 = nn.Sequential()
        atten_0.add_module('conv_a_6',DeformableConv2d(nm[2], nm[2], 3, 1, 1))
        atten_0.add_module('bn_a_6', nn.BatchNorm2d(nm[2]))
        atten_0.add_module('relu_a_6', nn.ReLU(True))

        atten_1 = nn.Sequential()
        atten_1.add_module('conv_a_7',DeformableConv2d(nm[2], nm[2], 3, 1, 1))
        atten_1.add_module('bn_a_7', nn.BatchNorm2d(nm[2]))
        atten_1.add_module('relu_a_7', nn.ReLU(True))

        self.atten_0_0 = atten_0_0
        self.atten_0_1 = atten_0_1
        self.atten_0_2 = atten_0_2
        self.atten_0_3 = atten_0_3
        self.atten_0_4 = atten_0_4
        self.atten_0_5 = atten_0_5
        self.atten_0 = atten_0
        self.atten_1 = atten_1

        if imgW == 48 and imgH == 16:
            Fc_dimension = int(48*16/downsample/downsample/16)

        else:
            Fc_dimension = int(96*32/downsample/downsample/16)

        self.atten_fc1 = nn.Linear(Fc_dimension, Fc_dimension)
        self.atten_fc2 = nn.Linear(Fc_dimension, Fc_dimension)

        self.cnn_1_1 = DeformableConv2d(nm[1],64,1,1,0)

        self.relu    = nn.ReLU(inplace=True)
        self.sigmoid    = nn.Sigmoid()

        self.deconv1 = nn.ConvTranspose2d(nm[2], 64, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1)
        self.bn1     = nn.BatchNorm2d(64)
        self.deconv2 = nn.ConvTranspose2d(64, self.K, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1)
        self.bn2     = nn.BatchNorm2d(self.K)

    def forward(self, input):
        # conv features
        batch_size = input.size(0)
        conv_out = input

        fc_1 = conv_out.reshape(batch_size, input.size(1), -1)
        conv_k = self.fc_k(fc_1)
        conv_v = self.fc_v(fc_1)
        conv_k = conv_k.reshape(batch_size, input.size(1), input.size(2), input.size(3))
        conv_v = conv_v.reshape(batch_size, input.size(1), input.size(2), input.size(3))

        x00 = self.atten_0_0(conv_k)
        x01 = self.atten_0_1(x00)
        x02 = self.atten_0_2(x01)
        x03 = self.atten_0_3(x02)
        x04 = self.atten_0_4(x03)
        x05 = self.atten_0_5(x04)
        x0 = self.atten_0(x05)
        x1 = self.atten_1(x0)

        channel = x1.size(1)
        height = x1.size(2)
        width = x1.size(3)
        fc_x = x1.view(batch_size, channel, -1)

        fc_atten = self.atten_fc2(self.atten_fc1(fc_x))
        fc_atten = fc_atten.reshape(batch_size, channel, height, width)

        score = self.relu(self.deconv1(fc_atten))
        score = self.bn1(score+self.cnn_1_1(x02))
        atten = self.sigmoid(self.deconv2(score))

        atten_list = torch.chunk(atten, atten.shape[0], 0)
        atten = atten.reshape(batch_size, self.K, -1)
        conv_v = conv_v.reshape(conv_v.size(0), conv_v.size(1), -1)

        conv_v = conv_v.permute(0,2,1)

        atten_out = torch.bmm(atten, conv_v)
        atten_out = atten_out.view(batch_size, self.K, -1)
        
        return atten_list, atten_out
