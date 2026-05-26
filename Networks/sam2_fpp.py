
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import os
# # import sys
# # import math

# # # --------------------------------------------------
# # # PATH FIX
# # # --------------------------------------------------
# # base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# # sys.path.append(os.path.join(base_dir, "sam2_repo"))

# # from sam2.build_sam import build_sam2

# # # --------------------------------------------------
# # # HYDRA FIX
# # # --------------------------------------------------
# # from hydra import initialize_config_dir
# # from hydra.core.global_hydra import GlobalHydra


# # class SAM2FPP(nn.Module):
# #     """
# #     Updated to match your YAML trainer style.

# #     Supports:
# #         in_channels
# #         img_size
# #         deep_supervision

# #     Output:
# #         k_logits, phi_abs
# #     """

# #     def __init__(
# #         self,
# #         in_channels=3,
# #         img_size=512,
# #         deep_supervision=False,
# #         num_k_classes=1,
# #         **kwargs
# #     ):
# #         super().__init__()

# #         self.in_channels = in_channels
# #         self.img_size = img_size
# #         self.deep_supervision = deep_supervision
# #         self.out_channels = num_k_classes

# #         # -----------------------------------------
# #         # Hydra Init
# #         # -----------------------------------------
# #         if GlobalHydra.instance().is_initialized():
# #             GlobalHydra.instance().clear()

# #         initialize_config_dir(
# #             config_dir=os.path.join(base_dir, "sam2_repo/sam2"),
# #             version_base=None
# #         )

# #         # -----------------------------------------
# #         # Load SAM2
# #         # -----------------------------------------
# #         ckpt_path = os.path.join(
# #             base_dir,
# #             "sam2_repo/checkpoints/sam2_hiera_large.pt"
# #         )

# #         self.sam = build_sam2(
# #             config_file="configs/sam2/sam2_hiera_l.yaml",
# #             ckpt_path=ckpt_path
# #         )

# #         self.image_encoder = self.sam.image_encoder
# #         self.prompt_encoder = self.sam.sam_prompt_encoder
# #         self.mask_decoder = self.sam.sam_mask_decoder

# #         # -----------------------------------------
# #         # Input adapter
# #         # Your YAML uses in_channels:3
# #         # If already 3ch -> identity
# #         # If 1ch -> convert 1→3
# #         # -----------------------------------------
# #         if in_channels == 3:
# #             self.input_adapter = nn.Identity()
# #         else:
# #             self.input_adapter = nn.Conv2d(
# #                 in_channels,
# #                 3,
# #                 kernel_size=1
# #             )

# #         # -----------------------------------------
# #         # Freeze encoder
# #         # -----------------------------------------
# #         for p in self.image_encoder.parameters():
# #             p.requires_grad = False

# #         # -----------------------------------------
# #         # K prediction head
# #         # -----------------------------------------
# #         self.refine = nn.Sequential(
# #             nn.Conv2d(1, 32, 3, padding=1),
# #             nn.BatchNorm2d(32),
# #             nn.ReLU(inplace=True),

# #             nn.Conv2d(32, 16, 3, padding=1),
# #             nn.BatchNorm2d(16),
# #             nn.ReLU(inplace=True),

# #             nn.Conv2d(16, num_k_classes, 1)
# #         )

# #     # --------------------------------------------------
# #     # BOX PROMPT FROM INPUT
# #     # --------------------------------------------------
# #     def get_boxes_from_phase(self, phi):

# #         B, _, H, W = phi.shape
# #         boxes = []

# #         for b in range(B):

# #             d = phi[b, 0]

# #             dmin = d.min()
# #             dmax = d.max()

# #             if (dmax - dmin) > 1e-6:
# #                 dn = (d - dmin) / (dmax - dmin)
# #             else:
# #                 dn = d

# #             fg = dn > 0.4

# #             coords = fg.nonzero(as_tuple=False)

# #             if coords.shape[0] == 0:

# #                 box = torch.tensor(
# #                     [0, 0, W - 1, H - 1],
# #                     device=phi.device
# #                 )

# #             else:

# #                 y1 = coords[:, 0].min()
# #                 y2 = coords[:, 0].max()
# #                 x1 = coords[:, 1].min()
# #                 x2 = coords[:, 1].max()

# #                 pad = 5

# #                 x1 = max(0, x1.item() - pad)
# #                 y1 = max(0, y1.item() - pad)
# #                 x2 = min(W - 1, x2.item() + pad)
# #                 y2 = min(H - 1, y2.item() + pad)

# #                 box = torch.tensor(
# #                     [x1, y1, x2, y2],
# #                     device=phi.device
# #                 )

# #             boxes.append(box)

# #         boxes = torch.stack(boxes, dim=0).float()
# #         boxes = boxes.unsqueeze(1)

# #         return boxes

# #     # --------------------------------------------------
# #     # FORWARD
# #     # --------------------------------------------------
# #     def forward(self, x):

# #         B, C, H, W = x.shape

# #         # save wrapped phase first channel
# #         phi_wrapped = x[:, 0:1].clone()

# #         # adapt channels
# #         x = self.input_adapter(x)

# #         # -----------------------------------------
# #         # Encoder
# #         # -----------------------------------------
# #         image_embeddings = self.image_encoder(x)

# #         if isinstance(image_embeddings, dict):
# #             image_embeddings = image_embeddings.get(
# #                 "vision_features",
# #                 list(image_embeddings.values())[0]
# #             )

# #         elif isinstance(image_embeddings, (list, tuple)):
# #             image_embeddings = image_embeddings[-1]

# #         # -----------------------------------------
# #         # Prompt
# #         # -----------------------------------------
# #         boxes = self.get_boxes_from_phase(phi_wrapped)

# #         sparse_embeddings, dense_embeddings = self.prompt_encoder(
# #             points=None,
# #             boxes=boxes,
# #             masks=None
# #         )

# #         # -----------------------------------------
# #         # Decoder
# #         # -----------------------------------------
# #         low_res_masks, _, _ = self.mask_decoder(
# #             image_embeddings=image_embeddings,
# #             image_pe=self.prompt_encoder.get_dense_pe(),
# #             sparse_prompt_embeddings=sparse_embeddings,
# #             dense_prompt_embeddings=dense_embeddings,
# #             multimask_output=False,
# #             repeat_image=False
# #         )

# #         # -----------------------------------------
# #         # Upsample
# #         # -----------------------------------------
# #         masks = F.interpolate(
# #             low_res_masks,
# #             size=(H, W),
# #             mode="bilinear",
# #             align_corners=False
# #         )

# #         # -----------------------------------------
# #         # Predict K logits
# #         # -----------------------------------------
# #         k_logits = self.refine(masks)

# #         # -----------------------------------------
# #         # Integer K
# #         # -----------------------------------------
# #         k_pred = torch.argmax(
# #             k_logits,
# #             dim=1,
# #             keepdim=True
# #         ).float()

# #         k_pred = k_pred - (self.num_k_classes // 2)

# #         # -----------------------------------------
# #         # Reconstruct phi_abs
# #         # -----------------------------------------
# #         phi_abs = phi_wrapped + (
# #             2.0 * math.pi * k_pred
# #         )

# #         # -----------------------------------------
# #         # Deep supervision compatibility
# #         # -----------------------------------------
# #         if self.deep_supervision:
# #             return [k_logits], phi_abs

# #         return k_logits, phi_abs
# import os
# import sys
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# # --------------------------------------------------
# # PATH FIX
# # --------------------------------------------------
# base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sam2_path = os.path.join(base_dir, "sam2_repo")
# sys.path.append(sam2_path)

# from sam2.build_sam import build_sam2


# # --------------------------------------------------
# # SAM2 FPP MODEL
# # --------------------------------------------------
# class SAM2FPP(nn.Module):
#     """
#     Input Channels:
#         ch0 = wrapped phase
#         ch1 = mask
#         ch2 = gradient

#     Output:
#         k_logits
#         pred_phase
#     """

#     def __init__(
#         self,
#         in_channels=3,
#         out_channels=8,
#         img_size=512,
#         deep_supervision=False,
#         **kwargs
#     ):
#         super().__init__()

#         self.in_channels = in_channels
#         self.num_classes = out_channels
#         self.img_size = img_size
#         self.deep_supervision = deep_supervision

#         # --------------------------------------------------
#         # LOAD PRETRAINED SAM2
#         # --------------------------------------------------
#         config_file = "configs/sam2/sam2_hiera_l.yaml"

#         ckpt_file = os.path.join(
#             sam2_path,
#             "checkpoints/sam2_hiera_large.pt"
#         )

#         self.sam = build_sam2(
#             config_file=config_file,
#             ckpt_path=ckpt_file,
#             device="cuda" if torch.cuda.is_available() else "cpu"
#         )

#         self.image_encoder = self.sam.image_encoder
#         self.prompt_encoder = self.sam.sam_prompt_encoder
#         self.mask_decoder = self.sam.sam_mask_decoder

#         # --------------------------------------------------
#         # FREEZE EARLY ENCODER
#         # FINE-TUNE LATE BLOCKS
#         # --------------------------------------------------
#         for name, p in self.image_encoder.named_parameters():
#             p.requires_grad = False

#         for name, p in self.mask_decoder.named_parameters():
#             p.requires_grad = True

#         for name, p in self.prompt_encoder.named_parameters():
#             p.requires_grad = True

#         # --------------------------------------------------
#         # FEATURE REFINEMENT
#         # --------------------------------------------------
#         self.refine = nn.Sequential(

#             nn.Conv2d(1, 32, 3, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),

#             nn.Conv2d(32, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),

#             nn.Conv2d(64, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True)
#         )

#         # --------------------------------------------------
#         # HEADS
#         # --------------------------------------------------
#         self.k_head = nn.Conv2d(64, self.num_classes, 1)
#         self.phase_head = nn.Conv2d(64, 1, 1)

#     # --------------------------------------------------
#     # AUTO BOX FROM MASK CHANNEL
#     # --------------------------------------------------
#     def get_boxes(self, x):

#         B, C, H, W = x.shape
#         boxes = []

#         mask = x[:, 1]

#         for b in range(B):

#             m = mask[b]
#             coords = (m > 0.2).nonzero(as_tuple=False)

#             if coords.shape[0] == 0:

#                 cx = W // 2
#                 cy = H // 2

#                 box = torch.tensor(
#                     [
#                         cx - W // 4,
#                         cy - H // 4,
#                         cx + W // 4,
#                         cy + H // 4
#                     ],
#                     device=x.device,
#                     dtype=torch.float32
#                 )

#             else:

#                 y1 = coords[:, 0].min().item()
#                 y2 = coords[:, 0].max().item()
#                 x1 = coords[:, 1].min().item()
#                 x2 = coords[:, 1].max().item()

#                 pad = 10

#                 x1 = max(0, x1 - pad)
#                 y1 = max(0, y1 - pad)
#                 x2 = min(W - 1, x2 + pad)
#                 y2 = min(H - 1, y2 + pad)

#                 box = torch.tensor(
#                     [x1, y1, x2, y2],
#                     device=x.device,
#                     dtype=torch.float32
#                 )

#             boxes.append(box)

#         boxes = torch.stack(boxes, dim=0)
#         boxes = boxes.unsqueeze(1)

#         return boxes

#     # --------------------------------------------------
#     # FORWARD
#     # --------------------------------------------------
#     def forward(self, x):

#         B, C, H, W = x.shape

#         wrapped = x[:, 0:1]

#         # -----------------------------------------
#         # Normalize input
#         # -----------------------------------------
#         x_in = x.clone()

#         if x_in.max() > 1 or x_in.min() < 0:
#             x_in = (x_in - x_in.min()) / (
#                 x_in.max() - x_in.min() + 1e-6
#             )

#         # -----------------------------------------
#         # IMAGE ENCODER
#         # -----------------------------------------
#         enc_out = self.image_encoder(x_in)

#         high_res_features = None

#         if isinstance(enc_out, dict):

#             image_embeddings = enc_out["vision_features"]

#             if "backbone_fpn" in enc_out:
#                 feats = enc_out["backbone_fpn"]

#                 feat0 = feats[0][:, :32]
#                 feat1 = feats[1][:, :64]

#                 high_res_features = [feat0, feat1]

#         elif isinstance(enc_out, (list, tuple)):

#             image_embeddings = enc_out[0]

#             if len(enc_out) >= 3:
#                 high_res_features = enc_out[1:3]

#         else:
#             image_embeddings = enc_out

#         if image_embeddings.dim() == 3:
#             image_embeddings = image_embeddings.unsqueeze(0)

#         # -----------------------------------------
#         # PROMPT ENCODER
#         # -----------------------------------------
#         boxes = self.get_boxes(x)

#         sparse_embeddings, dense_embeddings = self.prompt_encoder(
#             points=None,
#             boxes=boxes,
#             masks=None
#         )

#         image_pe = self.prompt_encoder.get_dense_pe()

#         target_h, target_w = image_embeddings.shape[-2:]

#         if image_pe.shape[-2:] != (target_h, target_w):
#             image_pe = F.interpolate(
#                 image_pe,
#                 size=(target_h, target_w),
#                 mode="bilinear",
#                 align_corners=False
#             )

#         if dense_embeddings.shape[-2:] != (target_h, target_w):
#             dense_embeddings = F.interpolate(
#                 dense_embeddings,
#                 size=(target_h, target_w),
#                 mode="bilinear",
#                 align_corners=False
#             )

#         # -----------------------------------------
#         # MASK DECODER
#         # -----------------------------------------
#         decoder_out = self.mask_decoder(
#             image_embeddings=image_embeddings,
#             image_pe=image_pe,
#             sparse_prompt_embeddings=sparse_embeddings,
#             dense_prompt_embeddings=dense_embeddings,
#             multimask_output=False,
#             repeat_image=False,
#             high_res_features=high_res_features
#         )

#         low_res_masks = decoder_out[0]

#         masks = F.interpolate(
#             low_res_masks,
#             size=(H, W),
#             mode="bilinear",
#             align_corners=False
#         )

#         if masks.shape[1] > 1:
#             masks = masks[:, 0:1]

#         # -----------------------------------------
#         # REFINE
#         # -----------------------------------------
#         feat = self.refine(masks)

#         # -----------------------------------------
#         # HEADS
#         # -----------------------------------------
#         k_logits = self.k_head(feat)

#         k_pred = torch.argmax(
#             k_logits,
#             dim=1,
#             keepdim=True
#         ).float()

#         phase_residual = self.phase_head(feat)

#         pred_phase = wrapped + (2.0 * math.pi * k_pred) + phase_residual

#         return k_logits, pred_phase

#     # --------------------------------------------------
#     # INFERENCE
#     # --------------------------------------------------
#     @torch.no_grad()
#     def predict(self, x):

#         self.eval()

#         k_logits, pred_phase = self.forward(x)

#         k_pred = torch.argmax(k_logits, dim=1, keepdim=True)

#         return k_pred, pred_phase

import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# PATH SETUP
# --------------------------------------------------
base_dir = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sam2_path = os.path.join(
    base_dir,
    "sam2_repo"
)

sys.path.append(sam2_path)

from sam2.build_sam import build_sam2


# --------------------------------------------------
# SAM2FPP
# SAME TRAINER COMPATIBLE MODEL
# --------------------------------------------------
class SAM2FPP(nn.Module):

    def __init__(
        self,
        in_channels=3,
        out_channels=8,
        img_size=512,
        deep_supervision=False,
        **kwargs
    ):
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = out_channels
        self.img_size = img_size
        self.deep_supervision = deep_supervision

        # ------------------------------------------
        # PRETRAINED SAM2
        # ------------------------------------------
        config_file = "configs/sam2/sam2_hiera_l.yaml"

        ckpt_file = os.path.join(
            sam2_path,
            "checkpoints/sam2_hiera_large.pt"
        )

        self.sam = build_sam2(
            config_file=config_file,
            ckpt_path=ckpt_file,
            device="cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.image_encoder = self.sam.image_encoder
        self.prompt_encoder = self.sam.sam_prompt_encoder
        self.mask_decoder = self.sam.sam_mask_decoder

        # ------------------------------------------
        # FREEZE IMAGE ENCODER
        # ------------------------------------------
        for p in self.image_encoder.parameters():
            p.requires_grad = False

        # train decoder + prompt
        for p in self.mask_decoder.parameters():
            p.requires_grad = True

        for p in self.prompt_encoder.parameters():
            p.requires_grad = True

        # ------------------------------------------
        # REFINE HEAD
        # ------------------------------------------
        self.refine = nn.Sequential(

            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # ------------------------------------------
        # OUTPUT HEADS
        # ------------------------------------------
        self.k_head = nn.Conv2d(
            64,
            self.num_classes,
            1
        )

        self.phase_head = nn.Conv2d(
            64,
            1,
            1
        )

    # --------------------------------------------------
    # AUTO BOX PROMPT FROM MASK CHANNEL
    # --------------------------------------------------
    def get_boxes(self, x):

        B, C, H, W = x.shape

        boxes = []

        mask = x[:, 2]   # channel 2 = mask

        for b in range(B):

            coords = (
                mask[b] > 0.2
            ).nonzero(as_tuple=False)

            if coords.shape[0] == 0:

                cx = W // 2
                cy = H // 2

                box = torch.tensor(
                    [
                        cx - W // 4,
                        cy - H // 4,
                        cx + W // 4,
                        cy + H // 4
                    ],
                    device=x.device,
                    dtype=torch.float32
                )

            else:

                y1 = coords[:, 0].min().item()
                y2 = coords[:, 0].max().item()

                x1 = coords[:, 1].min().item()
                x2 = coords[:, 1].max().item()

                pad = 10

                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(W - 1, x2 + pad)
                y2 = min(H - 1, y2 + pad)

                box = torch.tensor(
                    [x1, y1, x2, y2],
                    device=x.device,
                    dtype=torch.float32
                )

            boxes.append(box)

        boxes = torch.stack(boxes, dim=0)
        boxes = boxes.unsqueeze(1)

        return boxes

    # --------------------------------------------------
    # FORWARD
    # --------------------------------------------------
    def forward(self, x):

        B, C, H, W = x.shape

        wrapped = x[:, 0:1]

        # ------------------------------------------
        # normalize input to [0,1]
        # ------------------------------------------
        x_in = x.clone()

        if x_in.max() > 1 or x_in.min() < 0:

            x_in = (
                x_in - x_in.min()
            ) / (
                x_in.max()
                - x_in.min()
                + 1e-6
            )

        # ------------------------------------------
        # IMAGE ENCODER
        # ------------------------------------------
        enc_out = self.image_encoder(
            x_in
        )

        high_res_features = None

        if isinstance(enc_out, dict):

            image_embeddings = enc_out[
                "vision_features"
            ]

            if "backbone_fpn" in enc_out:

                feats = enc_out[
                    "backbone_fpn"
                ]

                feat0 = feats[0][:, :32]
                feat1 = feats[1][:, :64]

                high_res_features = [
                    feat0,
                    feat1
                ]

        elif isinstance(
            enc_out,
            (list, tuple)
        ):

            image_embeddings = enc_out[0]

            if len(enc_out) >= 3:
                high_res_features = enc_out[1:3]

        else:

            image_embeddings = enc_out

        if image_embeddings.dim() == 3:
            image_embeddings = image_embeddings.unsqueeze(0)

        # ------------------------------------------
        # PROMPT ENCODER
        # ------------------------------------------
        boxes = self.get_boxes(x)

        sparse_embeddings, dense_embeddings = \
            self.prompt_encoder(
                points=None,
                boxes=boxes,
                masks=None
            )

        image_pe = self.prompt_encoder.get_dense_pe()

        target_h = image_embeddings.shape[-2]
        target_w = image_embeddings.shape[-1]

        if image_pe.shape[-2:] != (target_h, target_w):

            image_pe = F.interpolate(
                image_pe,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False
            )

        if dense_embeddings.shape[-2:] != (target_h, target_w):

            dense_embeddings = F.interpolate(
                dense_embeddings,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False
            )

        # ------------------------------------------
        # MASK DECODER
        # ------------------------------------------
        decoder_out = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
            repeat_image=False,
            high_res_features=high_res_features
        )

        low_res_masks = decoder_out[0]

        masks = F.interpolate(
            low_res_masks,
            size=(H, W),
            mode="bilinear",
            align_corners=False
        )

        if masks.shape[1] > 1:
            masks = masks[:, 0:1]

        # ------------------------------------------
        # REFINE BLOCK
        # ------------------------------------------
        feat = self.refine(
            masks
        )

        # ------------------------------------------
        # K CLASSIFICATION
        # ------------------------------------------
        k_logits = self.k_head(
            feat
        )

        # ------------------------------------------
        # HARD K FOR PHASE
        # ------------------------------------------
        k_pred = torch.argmax(
            k_logits,
            dim=1,
            keepdim=True
        ).float()

        # ------------------------------------------
        # PHASE RESIDUAL
        # ------------------------------------------
        phase_residual = self.phase_head(
            feat
        )

        pred_phase = (
            wrapped
            + 2.0 * math.pi * k_pred
            + phase_residual
        )

        # ------------------------------------------
        # SAME TRAINER FORMAT
        # out[0] = logits
        # out[1] = pred_phase
        # ------------------------------------------
        return [
            k_logits,
            pred_phase
        ]

    # --------------------------------------------------
    # INFERENCE
    # --------------------------------------------------
    @torch.no_grad()
    def predict(self, x):

        self.eval()

        out = self.forward(x)

        k_logits = out[0]
        pred_phase = out[1]

        k_pred = torch.argmax(
            k_logits,
            dim=1,
            keepdim=True
        )

        return k_pred, pred_phase