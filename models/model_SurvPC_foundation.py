import torch
from torch import nn

from models.layers.cross_attention import FeedForward, MMAttentionLayer


def exists(val):
    return val is not None


class GatedAttentionPool(nn.Module):
    def __init__(self, dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.attn_v = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        gated = self.attn_v(x) * self.attn_u(x)
        gated = self.dropout(gated)
        scores = self.attn_w(gated).squeeze(-1)

        if mask is not None:
            mask = mask.bool()
            if mask.shape != scores.shape:
                raise ValueError(
                    "Pooling mask shape {} does not match token scores shape {}.".format(
                        tuple(mask.shape), tuple(scores.shape)
                    )
                )
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

            all_masked = mask.all(dim=1)
            if all_masked.any():
                scores = scores.clone()
                scores[all_masked] = 0.0

        attn = torch.softmax(scores, dim=1)
        if mask is not None:
            attn = attn.masked_fill(mask, 0.0)
            denom = attn.sum(dim=1, keepdim=True).clamp_min(1e-8)
            attn = attn / denom

        pooled = torch.sum(x * attn.unsqueeze(-1), dim=1)
        return pooled, attn


class SurvPC_F(nn.Module):
    def __init__(
            self,
            wsi_embedding_dim=1024,
            clinic_embedding_dim=512,
            dropout=0.1,
            num_classes=4,
            wsi_projection_dim=256,
            clinic_projection_dim=256,
            fusionlite_pooling=False,
            fusionlite_pool_hidden=128,
            fusionlite_pool_dropout=None,
    ):
        super(SurvPC_F, self).__init__()

        # ---> general props
        self.num_clinic = 6
        self.dropout = dropout
        self.fusionlite_pooling = fusionlite_pooling

        # ---> wsi props
        self.wsi_embedding_dim = wsi_embedding_dim
        self.wsi_projection_dim = wsi_projection_dim

        self.wsi_projection_net = nn.Sequential(
            nn.Linear(self.wsi_embedding_dim, self.wsi_projection_dim),
        )

        # ---> clinic props
        self.clinic_embedding_dim = clinic_embedding_dim
        self.clinic_projection_dim = clinic_projection_dim

        self.clinic_projection_net = nn.Sequential(
            nn.Linear(self.clinic_embedding_dim, self.clinic_projection_dim),
        )

        # ---> cross attention props
        self.identity = nn.Identity()  # use this layer to calculate ig
        self.cross_attender = MMAttentionLayer(
            dim=self.wsi_projection_dim,
            dim_head=self.wsi_projection_dim // 2,
            heads=1,
            residual=False,
            dropout=0.1,
            num_pathways=self.num_clinic
        )

        # ---> logits props
        self.num_classes = num_classes
        self.feed_forward = FeedForward(self.wsi_projection_dim // 2, dropout=dropout)
        self.layer_norm = nn.LayerNorm(self.wsi_projection_dim // 2)
        self.pool_dim = self.wsi_projection_dim // 2

        pool_dropout = dropout if fusionlite_pool_dropout is None else fusionlite_pool_dropout
        self.clinic_pool = GatedAttentionPool(
            dim=self.pool_dim,
            hidden_dim=fusionlite_pool_hidden,
            dropout=pool_dropout,
        )
        self.wsi_pool = GatedAttentionPool(
            dim=self.pool_dim,
            hidden_dim=fusionlite_pool_hidden,
            dropout=pool_dropout,
        )

        # when both top and bottom blocks
        self.to_logits = nn.Sequential(
            nn.Linear(self.wsi_projection_dim, int(self.wsi_projection_dim / 4)),
            nn.ReLU(),
            nn.Linear(int(self.wsi_projection_dim / 4), self.num_classes)
        )
        self.to_logits_wsi = nn.Sequential(
            nn.Linear(self.pool_dim, int(self.wsi_projection_dim / 4)),
            nn.ReLU(),
            nn.Linear(int(self.wsi_projection_dim / 4), self.num_classes)
        )
        self.to_logits_clinic = nn.Sequential(
            nn.Linear(self.pool_dim, int(self.wsi_projection_dim / 4)),
            nn.ReLU(),
            nn.Linear(int(self.wsi_projection_dim / 4), self.num_classes)
        )

    def forward(self, **kwargs):

        wsi = kwargs['x_path']
        x_clinic = kwargs['x_clinic']
        wsi_padding_mask = kwargs.get("mask", None)
        return_attn = kwargs.get("return_attn", False)
        return_aux = kwargs.get("return_aux", False)
        use_fusionlite_pooling = kwargs.get("fusionlite_pooling", self.fusionlite_pooling)
        if not use_fusionlite_pooling:
            wsi_padding_mask = None

        # ---> project wsi to smaller dimension (same as pathway dimension)
        wsi_embed = self.wsi_projection_net(wsi)
        if wsi_padding_mask is not None and wsi_padding_mask.shape[-1] == wsi_embed.shape[1]:
            wsi_embed = wsi_embed.masked_fill(wsi_padding_mask.bool().unsqueeze(-1), 0.0)
        else:
            wsi_padding_mask = None

        # ---> project clinic to smaller dimension (same as pathway dimension)
        clinic_embed = self.clinic_projection_net(x_clinic)

        tokens = torch.cat([clinic_embed, wsi_embed], dim=1)
        # tokens = tokens.unsqueeze(0)

        if return_attn:
            mm_embed, attn_clinic, cross_attn_clihisto, cross_attn_histocli = self.cross_attender(x=tokens,
                                                                                                        mask=None,
                                                                                                        return_attention=True)
        else:
            mm_embed = self.cross_attender(x=tokens, mask=None, return_attention=False)

            # ---> feedforward and layer norm
        mm_embed = self.feed_forward(mm_embed)
        mm_embed = self.layer_norm(mm_embed)

        # ---> aggregate
        # modality specific pooling
        paths_postSA_embed = mm_embed[:, :self.num_clinic, :]
        wsi_postSA_embed = mm_embed[:, self.num_clinic:, :]
        clinic_pool_attn = None
        wsi_pool_attn = None

        if use_fusionlite_pooling:
            paths_postSA_embed, clinic_pool_attn = self.clinic_pool(paths_postSA_embed)
            wsi_postSA_embed, wsi_pool_attn = self.wsi_pool(wsi_postSA_embed, mask=wsi_padding_mask)
        else:
            paths_postSA_embed = torch.mean(paths_postSA_embed, dim=1)
            if wsi_padding_mask is not None:
                valid_mask = (~wsi_padding_mask.bool()).unsqueeze(-1)
                denom = valid_mask.sum(dim=1).clamp_min(1)
                wsi_postSA_embed = (wsi_postSA_embed * valid_mask).sum(dim=1) / denom
            else:
                wsi_postSA_embed = torch.mean(wsi_postSA_embed, dim=1)

        # when both top and bottom block
        embedding = torch.cat([paths_postSA_embed, wsi_postSA_embed], dim=1)  # ---> both branches
        # embedding = paths_postSA_embed #---> top bloc only
        # embedding = wsi_postSA_embed #---> bottom bloc only
        embedding = self.identity(embedding)

        # embedding = torch.mean(mm_embed, dim=1)
        # ---> get logits
        logits_fusion = self.to_logits(embedding)

        if return_aux:
            return {
                "logits": logits_fusion,
                "logits_wsi": self.to_logits_wsi(wsi_postSA_embed),
                "logits_clinic": self.to_logits_clinic(paths_postSA_embed),
                "embedding_wsi": wsi_postSA_embed,
                "embedding_clinic": paths_postSA_embed,
                "attn_wsi_pool": wsi_pool_attn,
                "attn_clinic_pool": clinic_pool_attn,
            }

        return logits_fusion


    def captum(self, wsi, clinic):

        # ---> unpack inputs
        mask = None
        return_attn = False

        # ---> project wsi to smaller dimension (same as pathway dimension)
        wsi_embed = self.wsi_projection_net(wsi)

        clinic_embed = self.clinic_projection_net(clinic)

        tokens = torch.cat([clinic_embed, wsi_embed], dim=1)
        tokens = self.identity(tokens)

        if return_attn:
            mm_embed, attn_clinic, cross_attn_clihisto, cross_attn_histocli = self.cross_attender(x=tokens,
                                                                                                        mask=mask if mask is not None else None,
                                                                                                        return_attention=True)
        else:
            mm_embed = self.cross_attender(x=tokens, mask=mask if mask is not None else None, return_attention=False)

        # ---> feedforward and layer norm
        mm_embed = self.feed_forward(mm_embed)
        mm_embed = self.layer_norm(mm_embed)

        # ---> aggregate
        # modality specific mean
        paths_postSA_embed = mm_embed[:, :self.num_clinic, :]
        paths_postSA_embed = torch.mean(paths_postSA_embed, dim=1)

        wsi_postSA_embed = mm_embed[:, self.num_clinic:, :]
        wsi_postSA_embed = torch.mean(wsi_postSA_embed, dim=1)

        embedding = torch.cat([paths_postSA_embed, wsi_postSA_embed], dim=1)
        embedding = self.identity(embedding)

        # ---> get logits
        logits = self.to_logits(embedding)

        hazards = torch.sigmoid(logits)
        survival = torch.cumprod(1 - hazards, dim=1)
        risk = -torch.sum(survival, dim=1)

        if return_attn:
            return risk, attn_clinic, cross_attn_clihisto, cross_attn_histocli
        else:
            return risk
