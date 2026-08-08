import torch
import torch.nn as nn
import math

from models.layers.cross_attention import FeedForward, MMAttentionLayer
from models.model_SurvPC_foundation import GatedAttentionPool


class TriFusionLite(nn.Module):
    def __init__(
        self,
        wsi_embedding_dim=2560,
        clinic_embedding_dim=512,
        gene_embedding_dim=768,
        dropout=0.1,
        num_classes=4,
        wsi_projection_dim=256,
        clinic_projection_dim=256,
        gene_projection_dim=256,
        fusionlite_pooling=False,
        fusionlite_pool_hidden=128,
        fusionlite_pool_dropout=None,
        modality_dropout=0.0,
        gene_conditioned_gate=True,
        gene_residual_fusion=False,
        gene_residual_init=0.1,
        gene_residual_max=0.5,
        dual_path_fusion=False,
        dual_path_init=0.1,
        dual_path_max=0.5,
        zero_gene=False,
        zero_clinic=False,
        zero_wsi=False,
        num_clinic_tokens=6,
    ):
        super(TriFusionLite, self).__init__()

        self.num_gene = 4
        self.num_clinic = num_clinic_tokens
        self.dropout = dropout
        self.fusionlite_pooling = fusionlite_pooling
        self.modality_dropout = modality_dropout
        self.gene_conditioned_gate = gene_conditioned_gate
        self.gene_residual_fusion = gene_residual_fusion
        self.gene_residual_max = gene_residual_max
        self.dual_path_fusion = dual_path_fusion
        self.dual_path_max = dual_path_max
        self.zero_gene = zero_gene
        self.zero_clinic = zero_clinic
        self.zero_wsi = zero_wsi

        self.wsi_embedding_dim = wsi_embedding_dim
        self.wsi_projection_dim = wsi_projection_dim
        self.clinic_embedding_dim = clinic_embedding_dim
        self.clinic_projection_dim = clinic_projection_dim
        self.gene_embedding_dim = gene_embedding_dim
        self.gene_projection_dim = gene_projection_dim

        self.wsi_projection_net = nn.Sequential(
            nn.Linear(self.wsi_embedding_dim, self.wsi_projection_dim),
        )
        self.clinic_projection_net = nn.Sequential(
            nn.Linear(self.clinic_embedding_dim, self.clinic_projection_dim),
        )
        self.gene_projection_net = nn.Sequential(
            nn.Linear(self.gene_embedding_dim, self.gene_projection_dim),
        )

        self.identity = nn.Identity()
        self.gene_wsi_attender = MMAttentionLayer(
            dim=self.wsi_projection_dim,
            dim_head=self.wsi_projection_dim // 2,
            heads=1,
            residual=False,
            dropout=dropout,
            num_pathways=self.num_gene,
        )
        self.clinic_wsi_attender = MMAttentionLayer(
            dim=self.wsi_projection_dim,
            dim_head=self.wsi_projection_dim // 2,
            heads=1,
            residual=False,
            dropout=dropout,
            num_pathways=self.num_clinic,
        )

        self.num_classes = num_classes
        self.pool_dim = self.wsi_projection_dim // 2
        self.feed_forward = FeedForward(self.pool_dim, dropout=dropout)
        self.layer_norm = nn.LayerNorm(self.pool_dim)

        pool_dropout = dropout if fusionlite_pool_dropout is None else fusionlite_pool_dropout
        self.gene_pool = GatedAttentionPool(self.pool_dim, hidden_dim=fusionlite_pool_hidden, dropout=pool_dropout)
        self.clinic_pool = GatedAttentionPool(self.pool_dim, hidden_dim=fusionlite_pool_hidden, dropout=pool_dropout)
        self.wsi_gene_pool = GatedAttentionPool(self.pool_dim, hidden_dim=fusionlite_pool_hidden, dropout=pool_dropout)
        self.wsi_clinic_pool = GatedAttentionPool(self.pool_dim, hidden_dim=fusionlite_pool_hidden, dropout=pool_dropout)

        hidden_dim = int(self.wsi_projection_dim / 4)
        self.modality_gate = nn.Sequential(
            nn.LayerNorm(self.pool_dim * 3),
            nn.Linear(self.pool_dim * 3, self.pool_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.pool_dim, 3),
        )
        nn.init.zeros_(self.modality_gate[-1].weight)
        nn.init.zeros_(self.modality_gate[-1].bias)

        self.to_logits = nn.Sequential(
            nn.Linear(self.pool_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_classes),
        )
        if self.gene_residual_fusion:
            self.to_logits_pc_anchor = nn.Sequential(
                nn.Linear(self.pool_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, self.num_classes),
            )
            self.to_logits_gene_delta = nn.Sequential(
                nn.Linear(self.pool_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, self.num_classes),
            )
            self.gene_residual_gate = nn.Sequential(
                nn.LayerNorm(self.pool_dim * 3),
                nn.Linear(self.pool_dim * 3, self.pool_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.pool_dim, 1),
            )
            nn.init.zeros_(self.gene_residual_gate[-1].weight)
            nn.init.zeros_(self.gene_residual_gate[-1].bias)
            residual_ratio = min(max(gene_residual_init / max(gene_residual_max, 1e-6), 1e-4), 1.0 - 1e-4)
            residual_logit = math.log(residual_ratio / (1.0 - residual_ratio))
            self.gene_residual_logit = nn.Parameter(torch.tensor(residual_logit, dtype=torch.float32))

        if self.dual_path_fusion:
            dual_ratio = min(max(dual_path_init / max(dual_path_max, 1e-6), 1e-4), 1.0 - 1e-4)
            dual_logit = math.log(dual_ratio / (1.0 - dual_ratio))
            self.dual_path_logit = nn.Parameter(torch.tensor(dual_logit, dtype=torch.float32))
            self.dual_path_gate = nn.Sequential(
                nn.LayerNorm(self.pool_dim * 3),
                nn.Linear(self.pool_dim * 3, self.pool_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.pool_dim, 1),
            )
            nn.init.zeros_(self.dual_path_gate[-1].weight)
            nn.init.zeros_(self.dual_path_gate[-1].bias)

        self.to_logits_wsi = nn.Sequential(
            nn.Linear(self.pool_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_classes),
        )
        self.to_logits_clinic = nn.Sequential(
            nn.Linear(self.pool_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_classes),
        )
        self.to_logits_gene = nn.Sequential(
            nn.Linear(self.pool_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_classes),
        )

    def _masked_mean(self, x, mask=None):
        if mask is None:
            return torch.mean(x, dim=1)

        mask = mask.bool()
        valid_mask = (~mask).unsqueeze(-1)
        denom = valid_mask.sum(dim=1).clamp_min(1)
        return (x * valid_mask).sum(dim=1) / denom

    def _drop_for_fusion(self, x, keep):
        if keep is None:
            return x
        keep_prob = max(1.0 - self.modality_dropout, 1e-6)
        return x * keep / keep_prob

    def _make_modality_keep(self, x):
        if not self.training or self.modality_dropout <= 0:
            return None
        keep_prob = 1.0 - self.modality_dropout
        return torch.bernoulli(torch.full((x.shape[0], 1), keep_prob, device=x.device, dtype=x.dtype))

    def _compute_modality_gate(self, wsi_embed, clinic_embed, gene_embed):
        if not self.gene_conditioned_gate:
            return torch.ones(wsi_embed.shape[0], 3, device=wsi_embed.device, dtype=wsi_embed.dtype)

        gate_input = torch.cat([wsi_embed, clinic_embed, gene_embed], dim=1)
        # Scale softmax weights by the number of modalities so the initial
        # zero-initialized gate is equivalent to no reweighting.
        return torch.softmax(self.modality_gate(gate_input), dim=1) * 3.0

    def _compute_gene_residual_weight(self, wsi_embed, clinic_embed, gene_embed):
        gate_input = torch.cat([wsi_embed, clinic_embed, gene_embed], dim=1)
        patient_reliability = torch.sigmoid(self.gene_residual_gate(gate_input))
        global_strength = torch.sigmoid(self.gene_residual_logit) * self.gene_residual_max
        return patient_reliability * global_strength

    def _compute_dual_path_weight(self, wsi_embed, clinic_embed, gene_embed):
        gate_input = torch.cat([wsi_embed, clinic_embed, gene_embed], dim=1)
        patient_reliability = torch.sigmoid(self.dual_path_gate(gate_input))
        global_strength = torch.sigmoid(self.dual_path_logit) * self.dual_path_max
        return patient_reliability * global_strength

    def forward(self, **kwargs):
        wsi = kwargs["x_path"]
        x_omic = kwargs["x_omic"]
        x_clinic = kwargs["x_clinic"]
        wsi_padding_mask = kwargs.get("mask", None)
        return_attn = kwargs.get("return_attn", False)
        return_aux = kwargs.get("return_aux", False)
        use_fusionlite_pooling = kwargs.get("fusionlite_pooling", self.fusionlite_pooling)

        if not use_fusionlite_pooling:
            wsi_padding_mask = None

        wsi_embed = self.wsi_projection_net(wsi)
        if wsi_padding_mask is not None and wsi_padding_mask.shape[-1] == wsi_embed.shape[1]:
            wsi_padding_mask = wsi_padding_mask.bool()
            wsi_embed = wsi_embed.masked_fill(wsi_padding_mask.unsqueeze(-1), 0.0)
        else:
            wsi_padding_mask = None

        gene_embed = self.gene_projection_net(x_omic)
        if x_clinic.dim() == 2:
            x_clinic = x_clinic.unsqueeze(1)
        clinic_embed = self.clinic_projection_net(x_clinic)

        if self.zero_wsi:
            wsi_embed = torch.zeros_like(wsi_embed)
        if self.zero_gene:
            gene_embed = torch.zeros_like(gene_embed)
        if self.zero_clinic:
            clinic_embed = torch.zeros_like(clinic_embed)

        gene_wsi_tokens = self.identity(torch.cat([gene_embed, wsi_embed], dim=1))
        clinic_wsi_tokens = self.identity(torch.cat([clinic_embed, wsi_embed], dim=1))

        if return_attn:
            gene_wsi_mm, gene_self_attn, gene_to_wsi_attn, wsi_to_gene_attn = self.gene_wsi_attender(
                x=gene_wsi_tokens,
                mask=None,
                return_attention=True,
            )
            clinic_wsi_mm, clinic_self_attn, clinic_to_wsi_attn, wsi_to_clinic_attn = self.clinic_wsi_attender(
                x=clinic_wsi_tokens,
                mask=None,
                return_attention=True,
            )
        else:
            gene_wsi_mm = self.gene_wsi_attender(x=gene_wsi_tokens, mask=None, return_attention=False)
            clinic_wsi_mm = self.clinic_wsi_attender(x=clinic_wsi_tokens, mask=None, return_attention=False)

        gene_wsi_mm = self.layer_norm(self.feed_forward(gene_wsi_mm))
        clinic_wsi_mm = self.layer_norm(self.feed_forward(clinic_wsi_mm))

        gene_tokens = gene_wsi_mm[:, :self.num_gene, :]
        wsi_gene_tokens = gene_wsi_mm[:, self.num_gene:, :]
        clinic_tokens = clinic_wsi_mm[:, :self.num_clinic, :]
        wsi_clinic_tokens = clinic_wsi_mm[:, self.num_clinic:, :]

        gene_attn = None
        clinic_attn = None
        wsi_gene_attn = None
        wsi_clinic_attn = None

        if use_fusionlite_pooling:
            gene_embed, gene_attn = self.gene_pool(gene_tokens)
            clinic_embed, clinic_attn = self.clinic_pool(clinic_tokens)
            wsi_gene_embed, wsi_gene_attn = self.wsi_gene_pool(wsi_gene_tokens, mask=wsi_padding_mask)
            wsi_clinic_embed, wsi_clinic_attn = self.wsi_clinic_pool(wsi_clinic_tokens, mask=wsi_padding_mask)
        else:
            gene_embed = torch.mean(gene_tokens, dim=1)
            clinic_embed = torch.mean(clinic_tokens, dim=1)
            wsi_gene_embed = self._masked_mean(wsi_gene_tokens, mask=wsi_padding_mask)
            wsi_clinic_embed = self._masked_mean(wsi_clinic_tokens, mask=wsi_padding_mask)

        wsi_aux_embed = 0.5 * (wsi_gene_embed + wsi_clinic_embed)

        keep_gene = self._make_modality_keep(gene_embed)
        keep_clinic = self._make_modality_keep(clinic_embed)
        keep_wsi = self._make_modality_keep(wsi_aux_embed)

        modality_gate = self._compute_modality_gate(wsi_aux_embed, clinic_embed, gene_embed)
        wsi_gate = modality_gate[:, 0:1]
        clinic_gate = modality_gate[:, 1:2]
        gene_gate = modality_gate[:, 2:3]

        gene_for_fusion = self._drop_for_fusion(gene_embed, keep_gene) * gene_gate
        clinic_for_fusion = self._drop_for_fusion(clinic_embed, keep_clinic) * clinic_gate
        wsi_gene_for_fusion = self._drop_for_fusion(wsi_gene_embed, keep_wsi) * wsi_gate
        wsi_clinic_for_fusion = self._drop_for_fusion(wsi_clinic_embed, keep_wsi) * wsi_gate

        embedding = torch.cat(
            [gene_for_fusion, wsi_gene_for_fusion, clinic_for_fusion, wsi_clinic_for_fusion],
            dim=1,
        )
        embedding = self.identity(embedding)
        gene_residual_weight = None
        if self.gene_residual_fusion:
            pc_anchor_embedding = torch.cat(
                [
                    self._drop_for_fusion(clinic_embed, keep_clinic),
                    self._drop_for_fusion(wsi_clinic_embed, keep_wsi),
                ],
                dim=1,
            )
            gene_delta_embedding = torch.cat([gene_for_fusion, wsi_gene_for_fusion], dim=1)
            logits_pc_anchor = self.to_logits_pc_anchor(pc_anchor_embedding)
            logits_gene_delta = self.to_logits_gene_delta(gene_delta_embedding)
            gene_residual_weight = self._compute_gene_residual_weight(wsi_aux_embed, clinic_embed, gene_embed)
            logits_residual = logits_pc_anchor + gene_residual_weight * logits_gene_delta

            if self.dual_path_fusion:
                logits_direct = self.to_logits(embedding)
                dual_path_weight = self._compute_dual_path_weight(wsi_aux_embed, clinic_embed, gene_embed)
                logits_fusion = (1.0 - dual_path_weight) * logits_direct + dual_path_weight * logits_residual
            else:
                logits_fusion = logits_residual
        else:
            logits_pc_anchor = None
            logits_gene_delta = None
            logits_fusion = self.to_logits(embedding)

        if return_aux:
            out = {
                "logits": logits_fusion,
                "logits_pc_anchor": logits_pc_anchor,
                "logits_gene_delta": logits_gene_delta,
                "logits_wsi": self.to_logits_wsi(wsi_aux_embed),
                "logits_clinic": self.to_logits_clinic(clinic_embed),
                "logits_gene": self.to_logits_gene(gene_embed),
                "embedding_wsi": wsi_aux_embed,
                "embedding_clinic": clinic_embed,
                "embedding_gene": gene_embed,
                "modality_gate": modality_gate,
                "gene_residual_weight": gene_residual_weight,
                "attn_gene_pool": gene_attn,
                "attn_clinic_pool": clinic_attn,
                "attn_wsi_gene_pool": wsi_gene_attn,
                "attn_wsi_clinic_pool": wsi_clinic_attn,
            }
            if return_attn:
                out.update(
                    {
                        "attn_gene_self": gene_self_attn,
                        "attn_gene_to_wsi": gene_to_wsi_attn,
                        "attn_wsi_to_gene": wsi_to_gene_attn,
                        "attn_clinic_self": clinic_self_attn,
                        "attn_clinic_to_wsi": clinic_to_wsi_attn,
                        "attn_wsi_to_clinic": wsi_to_clinic_attn,
                    }
                )
            return out

        return logits_fusion
