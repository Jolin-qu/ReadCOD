import numpy as np
import torch
import torch.nn as nn
import math
import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import numbers
from einops import rearrange
from torch.utils import model_zoo
from backbone.pvt import pvt_v2_b2, pvt_v2_b4
from timm.models import create_model
import collections
import cv2
from .modules import Positioning, ChannelSplit, CE, DepthQueryAtten, Focus, PAM

def weight_init_backbone(module):
    for n, m in module.named_children():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
            nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear): 
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Sequential):
            weight_init(m)
        elif isinstance(m, (nn.ReLU, nn.Sigmoid, nn.PReLU, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool1d, nn.Sigmoid, nn.Identity)):
            pass
        else:
            m.initialize()

def weight_init(module):
    for n, m in module.named_children():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear): 
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Sequential):
            weight_init(m)
        elif isinstance(m, (nn.ReLU, nn.Sigmoid, nn.Softmax, nn.PReLU, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d, nn.AdaptiveAvgPool1d, nn.Sigmoid, nn.Identity)):
            pass
        else:
            m.initialize()


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

    def initialize(self):
        weight_init(self)


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
    
    def initialize(self):
        weight_init(self)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim*ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

    def initialize(self):
        weight_init(self)


"""
    Reference Attention Module：RAM
"""
class RAM(nn.Module):
    def __init__(self, dim, num_heads=8, ffn_expansion_factor=4, bias=False, norm_type='WithBias'):
        super(RAM, self).__init__()
        self.ref_norm = LayerNorm(dim, norm_type)
        self.rgb_norm = LayerNorm(dim, norm_type)
        self.ffn_norm = LayerNorm(dim, norm_type)

        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.refq_proj = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=bias), nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias))
        self.refk_proj = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=bias), nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias))
        self.refv_proj = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=bias), nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias))

        self.rgb_proj = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=bias), nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias))
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
    
    def forward(self, ref, rgb=None):
        ref = self.ref_norm(ref)  
        rgb_n = self.rgb_norm(rgb)  
        b,c,h,w = ref.shape  
        
        q = self.refq_proj(ref)
        k = self.refk_proj(ref)
        v = self.refv_proj(ref)

        
        if rgb is not None:
            rgb_feat = self.rgb_proj(rgb_n) 
            q = q * rgb_feat 
            k = k * rgb_feat  

        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)  
        k = torch.nn.functional.normalize(k, dim=-1) 
        ref_score = (q @ k.transpose(-2, -1)) * self.temperature  
        ref_score = ref_score.softmax(dim=-1)  
        out = (ref_score @ v) 
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)  

        out = rgb + out  
        out = out + self.ffn(self.ffn_norm(out))  
        return out

    def initialize(self):
        weight_init(self)


class RCMB(nn.Module):
    def __init__(self, input_channels):
        super(RCMB, self).__init__()
        reduction_channels = int(input_channels / 2)

        self.rgb_reduction = nn.Sequential(
            nn.Conv2d(input_channels, reduction_channels, kernel_size=1),
            nn.BatchNorm2d(reduction_channels), nn.ReLU())
        
        self.ref_reduction = nn.Sequential(
            nn.Conv2d(input_channels, reduction_channels, kernel_size=1),
            nn.BatchNorm2d(reduction_channels), nn.ReLU())
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, reduction_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(reduction_channels))
        self.conv2 = nn.Sequential(
            nn.Conv2d(reduction_channels, reduction_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(reduction_channels))
        self.conv3 = nn.Sequential(
            nn.Conv2d(reduction_channels, reduction_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(reduction_channels))

        
        self.upConv1 = nn.Sequential(
                    nn.Conv2d(reduction_channels, reduction_channels*2, kernel_size=5, stride=1, padding=2, bias=False),
                    nn.BatchNorm2d(reduction_channels*2))
        self.downConv1 = nn.Sequential(
                    nn.Conv2d(reduction_channels*2, reduction_channels, kernel_size=5, stride=1, padding=2, bias=False),
                    nn.BatchNorm2d(reduction_channels))

        self.upConv2 = nn.Sequential(
                    nn.Conv2d(reduction_channels, reduction_channels*2, kernel_size=5, stride=1, padding=2, bias=False),
                    nn.BatchNorm2d(reduction_channels*2))
        self.downConv2 = nn.Sequential(
                    nn.Conv2d(reduction_channels*2, reduction_channels, kernel_size=5, stride=1, padding=2, bias=False),
                    nn.BatchNorm2d(reduction_channels))

        self.upConv3 = nn.Sequential(
                    nn.Conv2d(reduction_channels, reduction_channels*2, kernel_size=5, stride=1, padding=2, bias=False),
                    nn.BatchNorm2d(reduction_channels*2))
        self.downConv3 = nn.Sequential(
                    nn.Conv2d(reduction_channels*2, reduction_channels, kernel_size=5, stride=1, padding=2, bias=False),
                    nn.BatchNorm2d(reduction_channels))
        
        
        self.fusion = nn.Sequential(
            nn.Conv2d(reduction_channels*3, input_channels, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(input_channels),
            nn.ReLU())

    def forward(self, rgb, ref):
        rd_rgb = self.rgb_reduction(rgb)  
        rd_ref = self.ref_reduction(ref)  
        fuse = torch.cat([rd_rgb, rd_ref], dim=1)  
        
        fuse = self.conv1(fuse)  
        rgb_feat = self.conv2(rd_rgb) 
        ref_feat = self.conv3(rd_ref)  

        fuse = self.downConv1(self.upConv1(fuse))  
        rgb_feat = self.downConv2(self.upConv2(rgb_feat))  
        ref_feat = self.downConv3(self.upConv3(ref_feat))  

        final = torch.cat([rgb_feat, fuse, ref_feat], dim=1)  
        final = self.fusion(final)  

        return final


    def initialize(self):
        pass


"""
    Decoding Block
"""
class DecodingBlock(nn.Module):
    def __init__(self, channels):
        super(DecodingBlock, self).__init__()
        self.conv = nn.Conv2d(channels*2, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.foreground_ce = RCMB(channels) 
        self.background_ce = RCMB(channels) 

        self.feat_head = nn.Sequential(nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.pred_head = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.alpha = nn.Parameter(torch.ones(1)) 
        self.beta = nn.Parameter(torch.ones(1)) 

        self.initialize()

    def forward(self, x, x_ref, mask=None, upscale=None):  
        if x.size()[1] != x_ref.size()[1]:
            x = self.bn(self.conv(x))

        # ref_feat = torch.cat([x, x_ref], dim=1)
        f_ref = self.foreground_cd(x, x_ref)  
        b_ref = self.background_cd(x, x_ref)  

        mask = mask.detach()  
        mask = torch.sigmoid(mask)  

        mask_f_ref = mask * f_ref  
        mask_b_ref = (1 - mask) * b_ref  

        refine = self.alpha * mask_f_ref + self.beta * mask_b_ref 
        refine = self.feat_head(refine)  

        if upscale is not None:  
            refine = F.interpolate(refine, size=upscale, mode='bilinear')
        
        pred = self.pred_head(refine) 

        return refine, pred 


    def initialize(self):
        weight_init(self)

'''
    Global Context Module 
'''
class GCM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCM, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels*2, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels*2)

        self.conv3 = nn.Conv2d(out_channels*2, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, input1, input2, input3):
        fuse = torch.cat((input1, input2, input3), 1)  
        fuse = self.bn1(self.conv1(fuse))  
        fuse = self.bn2(self.conv2(fuse))  
        fuse = self.bn3(self.conv3(fuse)) 
        return fuse

    def initialize(self):
        weight_init(self)


class Decoder(nn.Module):
    def __init__(self, trainsize):
        super(Decoder, self).__init__()

        self.trainsize = trainsize
        
        # feature alignment
        self.FA_4 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.FA_3 = nn.Conv2d(320, 256, kernel_size=3, stride=1, padding=1)
        self.FA_2 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.FA_1 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        
        self.FA_4_D = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.FA_3_D = nn.Conv2d(320, 256, kernel_size=3, stride=1, padding=1)
        self.FA_2_D = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.FA_1_D = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        self.gcm = GCM(512 + 256 + 128, 512) 

        self.ram1 = RAM(dim=64)
        self.ram2 = RAM(dim=128)
        self.ram3 = RAM(dim=256)
        self.ram4 = RAM(dim=512)

        self.decode4 = DecodingBlock(channels=512)
        self.decode3 = DecodingBlock(channels=256)
        self.decode2 = DecodingBlock(channels=128)
        self.decode1 = DecodingBlock(channels=64)

        self.pred_head_5 = nn.Conv2d(512, 1, kernel_size=3, padding=1) 

        self.initialize()


    def forward(self, rgb_feats, depth_feats):
        
        R1, R2, R3, R4 = rgb_feats
        D1, D2, D3, D4 = depth_feats  
        
        R1, R2, R3, R4 = self.FA_1(R1), self.FA_2(R2), self.FA_3(R3), self.FA_4(R4)
        
        D1, D2, D3, D4 = self.FA_1_D(D1), self.FA_2_D(D2), self.FA_3_D(D3), self.FA_4_D(D4)
        
        
        if R4.size()[2:] != R3.size()[2:]:
            R3_f = F.interpolate(R3, size=R4.size()[2:], mode='bilinear')  
        if R2.size()[2:] != R3.size()[2:]:
            R2_f = F.interpolate(R2, size=R4.size()[2:], mode='bilinear')  

        R5 = self.gcm(R4, R3_f, R2_f)  

        P5 = self.pred_head_5(R5)  

       
        Ref1 = self.ram1(R1, D1)
        Ref2 = self.ram2(R2, D2)
        Ref3 = self.ram3(R3, D3)
        Ref4 = self.ram4(R4, D4)

       
        F4, P4 = self.decode4(R5, Ref4, mask=P5, upscale=R3.size()[2:])  
        F3, P3 = self.decode3(F4, Ref3, mask=P4, upscale=R2.size()[2:])  
        F2, P2 = self.decode2(F3, Ref2, mask=P3, upscale=R1.size()[2:])  
        F1, P1 = self.decode1(F2, Ref1, mask=P2)  

    
        P1 = F.interpolate(P1, size=(self.trainsize, self.trainsize), mode='bilinear')
        P2 = F.interpolate(P2, size=(self.trainsize, self.trainsize), mode='bilinear')
        P3 = F.interpolate(P3, size=(self.trainsize, self.trainsize), mode='bilinear')
        P4 = F.interpolate(P4, size=(self.trainsize, self.trainsize), mode='bilinear')
        P5 = F.interpolate(P5, size=(self.trainsize, self.trainsize), mode='bilinear')
        
        if self.training:  
            return P5, P4, P3, P2, P1
        
        return torch.sigmoid(P5), torch.sigmoid(P4), torch.sigmoid(P3), torch.sigmoid(P2), torch.sigmoid(P1) 

    def initialize(self):
        weight_init(self)


class DecaFormer(torch.nn.Module):
    def __init__(self, trainsize):
        super(DecaFormer, self).__init__()
        
        self.trainsize = trainsize

        self.encoder = pvt_v2_b4()
        pretrained_dict = torch.load('./backbone/pvt_v2_b4.pth')  
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in self.encoder.state_dict()}
        self.encoder.load_state_dict(pretrained_dict)
        print('Pretrained encoder loaded.')

        self.reference_encoder = pvt_v2_b4()
        reference_dict = torch.load('./backbone/pvt_v2_b4.pth')  
        reference_dict = {k: v for k, v in reference_dict.items() if k in self.reference_encoder.state_dict()}
        self.reference_encoder.load_state_dict(reference_dict)
        print('Pretrained reference encoder loaded.')

        self.aggregate = nn.Conv2d(6, 3, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(3)

        self.decoder = Decoder(self.trainsize)
        self.initialize()

    def _make_pred_layer(self, block, dilation_series, padding_series, NoLabels, input_channel):
        return block(dilation_series, padding_series, NoLabels, input_channel)

    def forward(self, x):
        if isinstance(x, list): 
            rgb, depth = x[0], x[1] 
        else:
            channels = x.shape[1]
            rgb, depth = torch.split(x, [3, channels - 3], dim=1)
        
        features = self.encoder(rgb) 

        cat_feat = torch.cat([rgb, depth], dim=1)  
        cat_feat = self.bn(self.aggregate(cat_feat))  
        ref_features = self.reference_encoder(cat_feat)  

        P5, P4, P3, P2, P1= self.decoder([features[3], features[2], features[1], features[0]], [ref_features[3], ref_features[2], ref_features[1], ref_features[0]])
        return P5, P4, P3, P2, P1

    def initialize(self):
        weight_init(self)
