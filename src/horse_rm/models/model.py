"""Full HORSE-RM system: STN -> edge imaginator -> SVTRv2 -> fusion -> PARSeq head.

Pipeline (multi-frame): LR [B, F, 3, H, W] -> STN -> imagined edge -> [4ch] ->
SVTRv2 encoder -> attention fusion over frames -> LayerNorm(flatten) ->
memory [B, HW, d_model] -> FullPARSeqHead.

The structural-prior (edge) channel can be disabled (``use_edge=False``) for the
edge-off regime-map ablation; the encoder then takes a 3-channel RGB input.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import constants as C
from .stn import STNBlock
from .fusion import AttentionFusion
from .edge_imaginator import StructureImaginator
from .encoder import SVTRv2LNConvTwo33
from .decoder_parseq import FullPARSeqHead


class SVTRv2EdgePARSeq(nn.Module):
    def __init__(self, max_len=None, img_size=(C.IMG_HEIGHT, C.IMG_WIDTH),
                 num_frames=C.NUM_FRAMES, use_stn=True, use_edge=True,
                 num_chars=36, use_pos_embed=None, refine_iters=None):
        super().__init__()
        max_len = max_len if max_len is not None else C.MAX_PLATE_LEN
        if use_pos_embed is None:
            use_pos_embed = C.SVTR_USE_POS_EMBED
        if refine_iters is None:
            refine_iters = C.PARSEQ_REFINE_ITERS
        self.img_size = tuple(img_size)
        self.num_frames = num_frames
        self.use_stn = use_stn
        self.use_edge = use_edge
        in_channels = 4 if use_edge else 3
        if self.use_stn:
            self.stn = STNBlock(in_channels=3)
        if self.use_edge:
            self.imaginator = StructureImaginator(in_channels=3, hidden_channels=64)
        self.encoder = SVTRv2LNConvTwo33(
            max_sz=[self.img_size[0], self.img_size[1]], in_channels=in_channels,
            dims=C.SVTR_DIMS, depths=C.SVTR_DEPTHS, num_heads=C.SVTR_NUM_HEADS,
            mixer=C.SVTR_MIXER, sub_k=C.SVTR_SUB_K, use_pos_embed=use_pos_embed,
            drop_path_rate=C.SVTR_DROP_PATH, mlp_ratio=C.SVTR_MLP_RATIO, feat2d=True,
            num_convs=[[2] * 6, [2] * 2 + [3] * 4, [3] * 6],
            kernel_sizes=[[3] * 6, [3] * 6, [3] * 6])
        self.fusion = AttentionFusion(channels=C.SVTR_DIMS[-1], num_frames=num_frames)
        self.norm_memory = nn.LayerNorm(C.SVTR_DIMS[-1])
        self.decoder = FullPARSeqHead(
            d_model=C.SVTR_DIMS[-1], nhead=C.PARSEQ_NHEADS, mlp_ratio=4.0,
            num_layers=C.PARSEQ_NUM_LAYERS, max_label_len=max_len, dropout=0.1,
            perm_num=C.PARSEQ_MAX_GEN_PERMS, refine_iters=refine_iters, num_chars=num_chars)

    def _apply_stn(self, x_flat):
        theta = self.stn(x_flat)
        grid = F.affine_grid(theta, x_flat.size(), align_corners=False)
        return F.grid_sample(x_flat, grid, align_corners=False)

    def _student_memory(self, x, hr_images):
        b, f, c, h, w = x.size()
        x_flat = x.view(b * f, c, h, w)
        if self.use_stn:
            x_flat = self._apply_stn(x_flat)
        pred_edge = gt_edge = None
        if self.use_edge:
            pred_edge = self.imaginator(x_flat)
            if hr_images is not None:
                hr_flat = hr_images.view(b * f, 3, hr_images.size(3), hr_images.size(4))
                if hr_flat.shape[2:] != x_flat.shape[2:]:
                    hr_flat = F.interpolate(hr_flat, x_flat.shape[2:], mode='bilinear', align_corners=False)
                # The single-frame recipe rectifies HR through the STN before the Canny edge GT,
                # so the target lives in the same frame as the prediction (imaginator on rectified
                # LR); the multi-frame recipe takes the GT from un-rectified HR. Match each exactly.
                if self.use_stn and self.num_frames == 1:
                    hr_flat = self._apply_stn(hr_flat)
                gt_edge = self.imaginator.get_gt_edge(hr_flat)
            enc_in = torch.cat([x_flat, pred_edge], dim=1)
        else:
            enc_in = x_flat
        features = self.encoder(enc_in)                              # [B*F, C, H', W']
        fused = self.fusion(features)                               # [B, C, H', W']
        memory = self.norm_memory(fused.flatten(2).transpose(1, 2))  # [B, HW, C]
        return memory, pred_edge, gt_edge

    def forward(self, x, hr_images=None, tgt=None, mode='ar', return_all=False):
        memory, pred_edge, gt_edge = self._student_memory(x, hr_images)
        if self.training:
            ce_loss = self.decoder.forward_train(memory, tgt)
            if return_all:
                logits_metric = self.decoder.forward_infer(memory, mode='nar')  # no_grad, acc only
                return ce_loss, pred_edge, gt_edge, logits_metric
            return ce_loss
        logits = self.decoder.forward_infer(memory, mode=mode)
        return (logits, pred_edge, gt_edge) if return_all else logits


def model_from_config(cfg):
    """Construct SVTRv2EdgePARSeq from a loaded config dict."""
    m, d = cfg['model'], cfg['data']
    return SVTRv2EdgePARSeq(
        max_len=m.get('max_len'),
        img_size=(d['img_height'], d['img_width']),
        num_frames=d['num_frames'],
        use_stn=m['use_stn'],
        use_edge=m['use_edge'],
        num_chars=m.get('num_chars', 36),
        use_pos_embed=m.get('use_pos_embed'),
        refine_iters=m.get('refine_iters'),
    )
