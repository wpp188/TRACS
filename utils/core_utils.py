import numpy as np
import pdb
import os
import tempfile
import pandas as pd
from utils.file_utils import _save_csv, _save_pkl, _windows_long_path
from custom_optims.lamb import Lamb
from custom_optims.radam import RAdam
from models.model_ABMIL import ABMIL
from models.model_MLPOmics import MLPOmics
from models.model_MLPWSI import MLPWSI
from models.model_SNNOmics import SNNOmics
try:
    from models.model_MCATPathways import MCATPathways
except ImportError:
    MCATPathways = None
from models.model_PORPOISE import PorpoiseMMF
from models.model_SurvPath import SurvPath
from models.model_SurvPGC_foundation import SurvPGC_F
from models.model_TriFusionLite import TriFusionLite
from models.model_SurvPC import SurvPC
from models.model_SurvPC_foundation import SurvPC_F
from models.model_MLPSingle import MLPSingle
from models.model_TransMIL import TransMIL
from models.model_SNNSingle import SNNSingle
from models.model_SurvGC_foundation import SurvGC_F
from models.model_MLPPC_concat import MLPPC_concat
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, brier_score, integrated_brier_score, cumulative_dynamic_auc
from sksurv.util import Surv

from transformers import (
    get_constant_schedule_with_warmup, 
    get_linear_schedule_with_warmup, 
    get_cosine_schedule_with_warmup
)


#----> pytorch imports
import torch
from torch.nn.utils.rnn import pad_sequence

from utils.general_utils import _get_split_loader, _print_network, _save_splits
from utils.loss_func import NLLSurvLoss, NLLDiffSurvLoss, NLLAuxSurvLoss, NLLTriAuxSurvLoss

import torch.optim as optim


def _use_fusionlite_pooling(args):
    if getattr(args, "fusionlite_aux_mean_pooling", False):
        return False
    return args.fusionlite_pooling or args.bag_loss in ["nll_aux_surv", "nll_tri_aux_surv"]


def _save_checkpoint_safe(model, checkpoint_path):
    checkpoint_path = _windows_long_path(checkpoint_path)
    parent = os.path.dirname(checkpoint_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Keep the temporary filename short because Windows can still hit the
    # legacy 260-character path limit inside deeply nested experiment folders.
    fd, tmp_path = tempfile.mkstemp(prefix="t_", suffix=".pt", dir=parent or None)
    os.close(fd)
    try:
        # Save only the weights to avoid fragile full-object pickling on Windows.
        torch.save(model.state_dict(), tmp_path, _use_new_zipfile_serialization=False)
        os.replace(tmp_path, checkpoint_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass



def _get_splits(datasets, cur, args):
    r"""
    Summarize the train and val splits and return them individually
    
    Args:
        - datasets : tuple
        - cur : Int 
        - args: argspace.Namespace
    
    Return:
        - train_split : SurvivalDataset
        - val_split : SurvivalDataset
        - test_split :SurvivalDataset
    
    """

    print('\nTraining Fold {}!'.format(cur))
    print('\nInit train/val/test splits...', end=' ')
    train_split, val_split, test_split = datasets
    _save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))
    print("Testing on {} samples".format(len(test_split)))

    return train_split, val_split, test_split


def _init_loss_function(args):
    r"""
    Init the survival loss function
    
    Args:
        - args : argspace.Namespace 
    
    Returns:
        - loss_fn : NLLSurvLoss or NLLRankSurvLoss
    
    """
    print('\nInit loss function...', end=' ')
    if args.bag_loss == 'nll_aux_surv' and args.modality != 'survpc_f':
        raise ValueError("nll_aux_surv is only implemented for modality 'survpc_f'.")
    if args.bag_loss == 'nll_tri_aux_surv' and args.modality != 'trifusionlite':
        raise ValueError("nll_tri_aux_surv is only implemented for modality 'trifusionlite'.")
    if args.bag_loss == 'nll_surv':
        loss_fn = NLLSurvLoss(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_diff_surv':
        loss_fn = NLLDiffSurvLoss(beta=args.beta_surv)
    elif args.bag_loss == 'nll_aux_surv':
        loss_fn = NLLAuxSurvLoss(
            alpha=args.alpha_surv,
            lambda_wsi=args.lambda_wsi,
            lambda_clinic=args.lambda_clinic,
        )
    elif args.bag_loss == 'nll_tri_aux_surv':
        loss_fn = NLLTriAuxSurvLoss(
            alpha=args.alpha_surv,
            lambda_wsi=args.lambda_wsi,
            lambda_clinic=args.lambda_clinic,
            lambda_gene=args.lambda_gene,
        )
    else:
        raise NotImplementedError
    print('Done!')
    return loss_fn

def _init_optim(args, model):
    r"""
    Init the optimizer 
    
    Args: 
        - args : argspace.Namespace 
        - model : torch model 
    
    Returns:
        - optimizer : torch optim 
    """
    print('\nInit optimizer ...', end=' ')

    if args.opt == "adam":
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    elif args.opt == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.reg)
    elif args.opt == "adamW":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.reg)
    elif args.opt == "radam":
        optimizer = RAdam(model.parameters(), lr=args.lr, weight_decay=args.reg)
    elif args.opt == "lamb":
        optimizer = Lamb(model.parameters(), lr=args.lr, weight_decay=args.reg)
    else:
        raise NotImplementedError

    return optimizer

def _init_model(args):
    
    print('\nInit Model...', end=' ')
    if args.type_of_path == "xena":
        omics_input_dim = 1577
    elif args.type_of_path == "hallmarks":
        omics_input_dim = 4241
    elif args.type_of_path == "combine":
        omics_input_dim = 4999
    elif args.type_of_path == "multi":
        if args.study == "tcga_brca":
            omics_input_dim = 9947
        else:
            omics_input_dim = 14933
    else:
        omics_input_dim = 0

    if args.modality == "omics":
        model_dict = {"input_dim": omics_input_dim, "projection_dim": 64, "dropout": args.encoder_dropout}
        model = MLPOmics(**model_dict)

    elif args.modality == "snn":
        model_dict = {"omic_input_dim": omics_input_dim}
        model = SNNOmics(**model_dict)

    elif args.modality in ["abmil_wsi"]:
        model_dict = {
            "device" : args.device, "df_comp": args.composition_df, "omic_input_dim" : omics_input_dim,
            "dim_per_path_1" : args.encoding_layer_1_dim, "dim_per_path_2" : args.encoding_layer_2_dim,
            "fusion":args.fusion, "path_input_dim": args.wsi_feature_dim
        }
        model = ABMIL(**model_dict)

    # unimodal and multimodal baselines
    elif args.modality == "mlp_wsi":
        model_dict = {"wsi_embedding_dim":args.wsi_feature_dim, "dropout":args.encoder_dropout, "device": args.device}
        model = MLPWSI(**model_dict)

    elif args.modality in ["transmil", "transmil_wsi"]:
        model_dict = {"input_dim": args.wsi_feature_dim, 'n_classes': args.n_classes}
        model = TransMIL(**model_dict)

    elif args.modality == "coattn":
        if MCATPathways is None:
            raise ImportError(
                "models/model_MCATPathways.py is missing, so modality 'coattn' cannot be used. "
                "Use another modality such as 'survpc_f', or add the missing MCATPathways model file."
            )
        model_dict = {'fusion': args.fusion, 'omic_sizes': args.omic_sizes, 'n_classes': args.n_classes}
        model = MCATPathways(**model_dict)

    elif args.modality == "porpoise":
        model_dict = {
            'fusion': args.fusion,
            'omic_input_dim': omics_input_dim,
            'path_input_dim': args.wsi_feature_dim,
            'n_classes': args.n_classes,
        }
        model = PorpoiseMMF(**model_dict)

    # survpath 
    elif args.modality == "survpath":
        model_dict = {
            'omic_sizes': args.omic_sizes,
            'wsi_embedding_dim': args.wsi_feature_dim,
            'wsi_projection_dim': args.wsi_projection_dim,
            'num_classes': args.n_classes,
        }

        model = SurvPath(**model_dict)

    elif args.modality == 'survpgc_f':
        model_dict = {
            'num_classes': args.n_classes,
            'wsi_embedding_dim': args.wsi_feature_dim,
            'clinic_embedding_dim': args.clinic_feature_dim,
            'gene_embedding_dim': args.gene_feature_dim,
            'wsi_projection_dim': args.wsi_projection_dim,
        }
        model = SurvPGC_F(**model_dict)

    elif args.modality == 'trifusionlite':
        model_dict = {
            'num_classes': args.n_classes,
            'wsi_embedding_dim': args.wsi_feature_dim,
            'clinic_embedding_dim': args.clinic_feature_dim,
            'gene_embedding_dim': args.gene_feature_dim,
            'wsi_projection_dim': args.wsi_projection_dim,
            'fusionlite_pooling': _use_fusionlite_pooling(args),
            'fusionlite_pool_hidden': args.fusionlite_pool_hidden,
            'modality_dropout': args.trimodal_modality_dropout,
            'gene_conditioned_gate': not args.trimodal_disable_gene_gate,
            'gene_residual_fusion': args.trimodal_gene_residual_fusion,
            'gene_residual_init': args.trimodal_gene_residual_init,
            'gene_residual_max': args.trimodal_gene_residual_max,
            'dual_path_fusion': args.trimodal_dual_path_fusion,
            'dual_path_init': args.trimodal_dual_path_init,
            'dual_path_max': args.trimodal_dual_path_max,
            'zero_gene': args.trimodal_zero_gene,
            'zero_clinic': args.trimodal_zero_clinic,
            'zero_wsi': args.trimodal_zero_wsi,
            'num_clinic_tokens': 1 if getattr(args, "trimodal_clinic_onehot", False) else 6,
        }
        model = TriFusionLite(**model_dict)

    elif args.modality == 'survpc':
        model_dict = {
            'num_classes': args.n_classes,
            'wsi_embedding_dim': args.wsi_feature_dim,
            'wsi_projection_dim': args.wsi_projection_dim,
            'dropout': args.encoder_dropout,
        }
        model = SurvPC(**model_dict)

    elif args.modality == "survpc_f":
        model_dict = {
            'num_classes': args.n_classes,
            'wsi_embedding_dim': args.wsi_feature_dim,
            'clinic_embedding_dim': args.clinic_feature_dim,
            'wsi_projection_dim': args.wsi_projection_dim,
            'fusionlite_pooling': _use_fusionlite_pooling(args),
            'fusionlite_pool_hidden': args.fusionlite_pool_hidden,
        }
        model = SurvPC_F(**model_dict)

    elif args.modality == "mlppc_concat":
        model_dict = {
            'num_classes': args.n_classes,
            'wsi_embedding_dim': args.wsi_feature_dim,
            'wsi_projection_dim': args.wsi_projection_dim,
            'dropout': args.encoder_dropout,
            "clinic_dim": 24,
            "device": args.device,
        }
        model = MLPPC_concat(**model_dict)

    elif args.modality == "survgc_f":
        model_dict = {'num_classes': args.n_classes}
        model = SurvGC_F(**model_dict)

    elif args.modality == 'clinic_mlp':
        model_dict = {'input_dim': 512, 'n_classes': args.n_classes}
        model = MLPSingle(**model_dict)

    elif args.modality == 'clinic_snn':
        model_dict = {"input_dim": 512, 'n_classes': args.n_classes}
        model = SNNSingle(**model_dict)

    else:
        raise NotImplementedError

    if torch.cuda.is_available():
        model = model.to(torch.device('cuda'))

    print('Done!')
    _print_network(args.results_dir, model)

    return model

def _init_loaders(args, train_split, val_split, test_split):
    r"""
    Init dataloaders for the train and val datasets 

    Args:
        - args : argspace.Namespace 
        - train_split : SurvivalDataset 
        - val_split : SurvivalDataset 
    
    Returns:
        - train_loader : Pytorch Dataloader 
        - val_loader : Pytorch Dataloader

    """

    print('\nInit Loaders...', end=' ')
    if train_split:
        train_loader = _get_split_loader(args, train_split, training=True, testing=False, weighted=args.weighted_sample, batch_size=args.batch_size)
    else:
        train_loader = None

    if val_split:
        val_loader = _get_split_loader(args, val_split,  testing=False, batch_size=1)
    else:
        val_loader = None

    if test_split:
        test_loader = _get_split_loader(args, test_split, testing=False, batch_size=1)
    else:
        test_loader = None
    print('Done!')

    return train_loader, val_loader, test_loader

def _extract_survival_metadata(train_loader, val_loader, test_loader):
    r"""
    Extract censorship and survival times from the train and val loader and combine to get numbers for the fold
    We need to do this for train and val combined because when evaulating survival metrics, the function needs to know the 
    distirbution of censorhsip and survival times for the trainig data
    
    Args:
        - train_loader : Pytorch Dataloader
        - val_loader : Pytorch Dataloader
        - test_loader : Pytorch Dataloader
    
    Returns:
        - all_survival : np.array
    
    """

    all_censorships = np.concatenate(
        [train_loader.dataset.metadata[train_loader.dataset.censorship_var].to_numpy(),
        val_loader.dataset.metadata[val_loader.dataset.censorship_var].to_numpy(),
        test_loader.dataset.metadata[test_loader.dataset.censorship_var].to_numpy()],
        axis=0)

    all_event_times = np.concatenate(
        [train_loader.dataset.metadata[train_loader.dataset.label_col].to_numpy(),
        val_loader.dataset.metadata[val_loader.dataset.label_col].to_numpy(),
        test_loader.dataset.metadata[test_loader.dataset.label_col].to_numpy()],
        axis=0)

    all_survival = Surv.from_arrays(event=(1-all_censorships).astype(bool), time=all_event_times)
    return all_survival

def _unpack_data(modality, device, data):
    r"""
    Depending on the model type, unpack the data and put it on the correct device
    
    Args:
        - modality : String 
        - device : torch.device 
        - data : tuple 
    
    Returns:
        - data_WSI : torch.Tensor
        - mask : torch.Tensor
        - y_disc : torch.Tensor
        - event_time : torch.Tensor
        - censor : torch.Tensor
        - data_omics : torch.Tensor
        - data_clinic : torch.Tensor
        - clinical_data_list : list
    
    """
    
    if modality in ["omics", "snn"]:
        data_WSI = data[0]
        mask = None
        data_omics = data[1].to(device)
        data_clinic = None
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]

    elif modality in ['clinic_mlp', 'clinic_snn']:
        data_WSI = data[0]
        mask = None
        data_clinic = data[1].to(device)
        data_omics = None
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]
    
    elif modality in ["abmil_wsi", "mlp_wsi", "transmil", "transmil_wsi"]:
        data_WSI = data[0].to(device)
        data_omics = data[1].to(device)
        data_clinic = None
        
        if data[6][0,0] == 1:
            mask = None
        else:
            mask = data[6].to(device)

        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]

    elif modality in ["coattn"]:
        data_WSI = data[0].to(device)
        data_omic1 = data[1].type(torch.FloatTensor).to(device)
        data_omic2 = data[2].type(torch.FloatTensor).to(device)
        data_omic3 = data[3].type(torch.FloatTensor).to(device)
        data_omic4 = data[4].type(torch.FloatTensor).to(device)
        data_omic5 = data[5].type(torch.FloatTensor).to(device)
        data_omic6 = data[6].type(torch.FloatTensor).to(device)
        data_omics = [data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6]
        data_clinic = None

        y_disc, event_time, censor, clinical_data_list, mask = data[7], data[8], data[9], data[10], data[11]
        mask = mask.to(device)

    elif modality in ["porpoise"]:
        data_WSI = data[0].to(device)
        data_omics = data[1].to(device)
        data_clinic = None
        if data[6][0,0] == 1:
            mask = None
        else:
            mask = data[6].to(device)
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]


    elif modality in ["survpath"]:
        data_WSI = data[0].to(device)
        data_omics = []
        for item in data[1][0]:
            data_omics.append(item.to(device))
        if data[6][0,0] == 1:
            mask = None
        else:
            mask = data[6].to(device)

        data_clinic = None
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]

    elif modality in ["survpgc_f", "trifusionlite"]:
        data_WSI = data[0].to(device)
        data_omics = data[1].to(device)
        data_clinic = data[2].to(device)
        if data[7][0, 0] == 1:
            mask = None
        else:
            mask = data[7].to(device)

        y_disc, event_time, censor, clinical_data_list = data[3], data[4], data[5], data[6]

    elif modality in ["survpc", "survpc_f", "mlppc_concat"]:
        data_WSI = data[0].to(device)
        data_clinic = data[1].to(device)
        data_omics = None
        if data[6][0, 0] == 1:
            mask = None
        else:
            mask = data[6].to(device)

        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]


    elif modality in ["survgc_f"]:
        data_WSI = data[0].to(device)
        data_clinic = data[1].to(device)
        data_omics = data[2].to(device)
        mask = None

        y_disc, event_time, censor, clinical_data_list = data[3], data[4], data[5], data[6]

    else:
        raise ValueError('Unsupported modality:', modality)
    
    y_disc, event_time, censor = y_disc.to(device), event_time.to(device), censor.to(device)

    return data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic

def _process_data_and_forward(args, model, modality, device, data):
    r"""
    Depeding on the modality, process the input data and do a forward pass on the model 
    
    Args:
        - model : Pytorch model
        - modality : String
        - device : torch.device
        - data : tuple
    
    Returns:
        - out : torch.Tensor
        - y_disc : torch.Tensor
        - event_time : torch.Tensor
        - censor : torch.Tensor
        - clinical_data_list : List
    
    """
    data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic = _unpack_data(modality, device, data)

    if modality in ["coattn"]:
        out = model(
            x_path=data_WSI, 
            x_omic1=data_omics[0], 
            x_omic2=data_omics[1], 
            x_omic3=data_omics[2], 
            x_omic4=data_omics[3], 
            x_omic5=data_omics[4], 
            x_omic6=data_omics[5]
            )

    elif modality in ["porpoise"]:
        input_args = {"x_path": data_WSI.to(device)}
        input_args["x_omic"] = data_omics.to(device)
        input_args["return_attn"] = False
        out = model(**input_args)

    elif modality == 'survpath':
        input_args = {"x_path": data_WSI.to(device)}
        for i in range(len(data_omics)):
            input_args['x_omic%s' % str(i+1)] = data_omics[i].type(torch.FloatTensor).to(device)
        input_args["return_attn"] = False
        out = model(**input_args)

    elif modality == 'survpgc_f' and args.bag_loss == 'nll_surv':
        input_args = {"x_path": data_WSI.to(device)}
        input_args["x_omic"] = data_omics.to(device)
        input_args["x_clinic"] = data_clinic.to(device)
        input_args["return_attn"] = False
        input_args["bag_loss"] = args.bag_loss
        out = model(**input_args)

    elif modality == 'survpgc_f' and args.bag_loss == 'nll_diff_surv':
        input_args = {"x_path": data_WSI.to(device)}
        input_args["x_omic"] = data_omics.to(device)
        input_args["x_clinic"] = data_clinic.to(device)
        input_args["return_attn"] = False
        input_args["bag_loss"] = args.bag_loss
        tensor1, tensor2, out = model(**input_args)

    elif modality == 'trifusionlite':
        input_args = {"x_path": data_WSI.to(device)}
        input_args["x_omic"] = data_omics.to(device)
        input_args["x_clinic"] = data_clinic.to(device)
        input_args["return_attn"] = False
        input_args["bag_loss"] = args.bag_loss
        use_fusionlite_pooling = _use_fusionlite_pooling(args)
        input_args["mask"] = mask.to(device) if (use_fusionlite_pooling and mask is not None) else None
        input_args["fusionlite_pooling"] = use_fusionlite_pooling
        input_args["return_aux"] = args.bag_loss == "nll_tri_aux_surv"
        out = model(**input_args)

    elif modality in  ["survpc", "survpc_f", "mlppc_concat"]:
        input_args = {"x_path": data_WSI.to(device)}
        input_args["x_clinic"] = data_clinic.to(device)
        input_args["return_attn"] = False
        use_fusionlite_pooling = _use_fusionlite_pooling(args)
        input_args["mask"] = mask.to(device) if (use_fusionlite_pooling and mask is not None) else None
        input_args["fusionlite_pooling"] = use_fusionlite_pooling
        input_args["return_aux"] = modality == "survpc_f" and args.bag_loss == "nll_aux_surv"
        out = model(**input_args)

    elif modality in ["survgc_f"]:
        input_args = {"x_path": data_WSI.to(device)}
        input_args["x_clinic"] = data_clinic.to(device)
        input_args["x_omic"] = data_omics.to(device)
        input_args["return_attn"] = False
        out = model(**input_args)

    elif modality in ['clinic_mlp', 'clinic_snn']:
        input_args = {"x_path": data_WSI.to(device)}
        input_args["x_clinic"] = data_clinic.to(device)
        input_args["return_attn"] = False
        out = model(**input_args)

    else:
        out = model(
            data_omics = data_omics, 
            data_WSI = data_WSI, 
            mask = mask
            )
        
    if isinstance(out, dict):
        if len(out["logits"].shape) == 1:
            out["logits"] = out["logits"].unsqueeze(0)
        for key in ["logits_wsi", "logits_clinic", "logits_gene"]:
            if key in out and len(out[key].shape) == 1:
                out[key] = out[key].unsqueeze(0)
    elif len(out.shape) == 1:
            out = out.unsqueeze(0)

    if modality == 'survpgc_f' and args.bag_loss == 'nll_diff_surv':
        return tensor1, tensor2, out, y_disc, event_time, censor, clinical_data_list

    else:
        return out, y_disc, event_time, censor, clinical_data_list


def _get_fusion_logits(out):
    if isinstance(out, dict):
        return out["logits"]
    return out


def _extract_aux_attention(out, topk=20):
    if not isinstance(out, dict):
        return {}

    attention = {}
    clinic_attn = out.get("attn_clinic_pool")
    if clinic_attn is not None:
        attention["clinic_pool_attn"] = clinic_attn.detach().cpu().numpy()

    gene_attn = out.get("attn_gene_pool")
    if gene_attn is not None:
        attention["gene_pool_attn"] = gene_attn.detach().cpu().numpy()

    modality_gate = out.get("modality_gate")
    if modality_gate is not None:
        attention["modality_gate_wsi_clinic_gene"] = modality_gate.detach().cpu().numpy()

    gene_residual_weight = out.get("gene_residual_weight")
    if gene_residual_weight is not None:
        attention["gene_residual_weight"] = gene_residual_weight.detach().cpu().numpy()

    wsi_attn = out.get("attn_wsi_pool")
    if wsi_attn is not None:
        topk = min(topk, wsi_attn.shape[1])
        values, indices = torch.topk(wsi_attn, k=topk, dim=1)
        attention["wsi_pool_attn_topk_idx"] = indices.detach().cpu().numpy()
        attention["wsi_pool_attn_topk_val"] = values.detach().cpu().numpy()

    for key in ["attn_wsi_gene_pool", "attn_wsi_clinic_pool"]:
        wsi_branch_attn = out.get(key)
        if wsi_branch_attn is not None:
            branch_topk = min(topk, wsi_branch_attn.shape[1])
            values, indices = torch.topk(wsi_branch_attn, k=branch_topk, dim=1)
            attention["{}_topk_idx".format(key)] = indices.detach().cpu().numpy()
            attention["{}_topk_val".format(key)] = values.detach().cpu().numpy()

    return attention


def _calculate_risk(h):
    r"""
    Take the logits of the model and calculate the risk for the patient 
    
    Args: 
        - h : torch.Tensor 
    
    Returns:
        - risk : torch.Tensor 
    
    """
    hazards = torch.sigmoid(h)
    survival = torch.cumprod(1 - hazards, dim=1)
    risk = -torch.sum(survival, dim=1).detach().cpu().numpy()
    return risk, survival.detach().cpu().numpy()

def _update_arrays(all_risk_scores, all_censorships, all_event_times, all_clinical_data, event_time, censor, risk, clinical_data_list):
    r"""
    Update the arrays with new values 
    
    Args:
        - all_risk_scores : List
        - all_censorships : List
        - all_event_times : List
        - all_clinical_data : List
        - event_time : torch.Tensor
        - censor : torch.Tensor
        - risk : torch.Tensor
        - clinical_data_list : List
    
    Returns:
        - all_risk_scores : List
        - all_censorships : List
        - all_event_times : List
        - all_clinical_data : List
    
    """
    all_risk_scores.append(risk)
    all_censorships.append(censor.detach().cpu().numpy())
    all_event_times.append(event_time.detach().cpu().numpy())
    all_clinical_data.append(clinical_data_list)
    return all_risk_scores, all_censorships, all_event_times, all_clinical_data

def _train_loop_survival(args, epoch, model, modality, loader, optimizer, scheduler, loss_fn):
    r"""
    Perform one epoch of training 

    Args:
        - epoch : Int
        - model : Pytorch model
        - modality : String 
        - loader : Pytorch dataloader
        - optimizer : torch.optim
        - loss_fn : custom loss function class 
    
    Returns:
        - c_index : Float
        - total_loss : Float 
    
    """
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()

    total_loss = 0.
    
    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    all_clinical_data = []

    # one epoch
    for batch_idx, data in enumerate(loader):
        
        optimizer.zero_grad()

        if args.bag_loss == 'nll_surv':
            out, y_disc, event_time, censor, clinical_data_list = _process_data_and_forward(args, model, modality, device, data)
            h = _get_fusion_logits(out)
            loss = loss_fn(h=h, y=y_disc, t=event_time, c=censor)
        elif args.bag_loss == 'nll_diff_surv':
            tensor1, tensor2, h, y_disc, event_time, censor, clinical_data_list = _process_data_and_forward(args, model, modality, device, data)
            loss = loss_fn(tensor1, tensor2, h=h, y=y_disc, t=event_time, c=censor)
        elif args.bag_loss == 'nll_aux_surv':
            out, y_disc, event_time, censor, clinical_data_list = _process_data_and_forward(args, model, modality, device, data)
            h = _get_fusion_logits(out)
            loss = loss_fn(
                h=h,
                h_wsi=out["logits_wsi"],
                h_clinic=out["logits_clinic"],
                y=y_disc,
                t=event_time,
                c=censor,
            )
        elif args.bag_loss == 'nll_tri_aux_surv':
            out, y_disc, event_time, censor, clinical_data_list = _process_data_and_forward(args, model, modality, device, data)
            h = _get_fusion_logits(out)
            loss = loss_fn(
                h=h,
                h_wsi=out["logits_wsi"],
                h_clinic=out["logits_clinic"],
                h_gene=out["logits_gene"],
                y=y_disc,
                t=event_time,
                c=censor,
            )
        else:
            raise ValueError('Unsupported loss function:', args.bag_loss)

        loss_value = loss.item()
        loss = loss / y_disc.shape[0]
        
        risk, _ = _calculate_risk(h)

        all_risk_scores, all_censorships, all_event_times, all_clinical_data = _update_arrays(all_risk_scores, all_censorships, all_event_times,all_clinical_data, event_time, censor, risk, clinical_data_list)

        total_loss += loss_value 

        loss.backward()
        optimizer.step()
        scheduler.step()

        if (batch_idx % 20) == 0:
            print("batch: {}, loss: {:.3f}".format(batch_idx, loss.item()))
    
    total_loss /= len(loader.dataset)
    all_risk_scores = np.concatenate(all_risk_scores, axis=0)
    all_censorships = np.concatenate(all_censorships, axis=0)
    all_event_times = np.concatenate(all_event_times, axis=0)
    try:
        c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    except Exception:
        print("Problem computing train c-index; setting it to NaN.")
        c_index = np.nan

    print('Epoch: {}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(epoch, total_loss, c_index))

    return c_index, total_loss

def _calculate_metrics(args, loader, dataset_factory, survival_train, all_risk_scores, all_censorships, all_event_times, all_risk_by_bin_scores):
    r"""
    Calculate various survival metrics 
    
    Args:
        - loader : Pytorch dataloader
        - dataset_factory : SurvivalDatasetFactory
        - survival_train : np.array
        - all_risk_scores : np.array
        - all_censorships : np.array
        - all_event_times : np.array
        - all_risk_by_bin_scores : np.array
        
    Returns:
        - c_index : Float
        - c_index_ipcw : Float
        - BS : np.array
        - IBS : Float
        - iauc : Float
    
    """

    data = loader.dataset.metadata[args.label_col]
    # data = loader.dataset.metadata["survival_months"]
    bins_original = dataset_factory.bins
    # which_times_to_eval_at = np.array([data.min() + 0.0001, bins_original[1], bins_original[2], data.max() - 0.0001])
    which_times_to_eval_at = np.array([data.min() + 0.0001, 12, 36, 60])

    #---> delete the nans and corresponding elements from other arrays 
    original_risk_scores = all_risk_scores
    all_risk_scores = np.delete(all_risk_scores, np.argwhere(np.isnan(original_risk_scores)))
    all_censorships = np.delete(all_censorships, np.argwhere(np.isnan(original_risk_scores)))
    all_event_times = np.delete(all_event_times, np.argwhere(np.isnan(original_risk_scores)))
    #<---

    try:
        c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    except Exception:
        print("Problem computing c-index; setting it to NaN.")
        c_index = np.nan
    c_index_ipcw, BS, IBS, iauc, iauc_list = 0., 0., 0., 0., 0.

    # change the datatype of survival test to calculate metrics 
    try:
        survival_test = Surv.from_arrays(event=(1-all_censorships).astype(bool), time=all_event_times)
    except:
        print("Problem converting survival test datatype, so all metrics 0.")
        return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list
   
    # cindex2 (cindex_ipcw)
    try:
        c_index_ipcw = concordance_index_ipcw(survival_train, survival_test, estimate=all_risk_scores)[0]
    except:
        print('An error occured while computing c-index ipcw')
        c_index_ipcw = 0.

    # brier score
    try:
        _, BS = brier_score(survival_train, survival_test, estimate=all_risk_by_bin_scores, times=which_times_to_eval_at)
    except:
        print('An error occured while computing BS')
        BS = 0.

    # IBS
    try:
        IBS = integrated_brier_score(survival_train, survival_test, estimate=all_risk_by_bin_scores, times=which_times_to_eval_at)
    except:
        print('An error occured while computing IBS')
        IBS = 0.

    # iauc
    try:
        iauc_list, iauc = cumulative_dynamic_auc(survival_train, survival_test, estimate=1-all_risk_by_bin_scores[:, 1:], times=which_times_to_eval_at[1:])
        iauc_list = np.append(iauc_list, 0)
    except:
        print('An error occured while computing iauc')
        iauc = 0.
        iauc_list = 0.
    
    return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

def _summary(args, dataset_factory, model, modality, loader, loss_fn, survival_train=None):
    r"""
    Run a validation loop on the trained model 
    
    Args: 
        - dataset_factory : SurvivalDatasetFactory
        - model : Pytorch model
        - modality : String
        - loader : Pytorch loader
        - loss_fn : custom loss function clas
        - survival_train : np.array
    
    Returns:
        - patient_results : dictionary
        - c_index : Float
        - c_index_ipcw : Float
        - BS : List
        - IBS : Float
        - iauc : Float
        - total_loss : Float

    """
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    total_loss = 0.

    all_risk_scores = []
    all_risk_by_bin_scores = []
    all_censorships = []
    all_event_times = []
    all_clinical_data = []
    all_logits = []
    all_slide_ids = []
    all_attention = []

    slide_ids = loader.dataset.metadata['slide_id']
    count = 0
    with torch.no_grad():
        for data in loader:
            out = None

            data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic = _unpack_data(modality, device, data)

            if modality in ["coattn"]:
                h = model(
                    x_path=data_WSI, 
                    x_omic1=data_omics[0], 
                    x_omic2=data_omics[1], 
                    x_omic3=data_omics[2], 
                    x_omic4=data_omics[3], 
                    x_omic5=data_omics[4], 
                    x_omic6=data_omics[5]
                )

            elif modality in ["porpoise"]:
                input_args = {"x_path": data_WSI.to(device)}
                input_args["x_omic"] = data_omics.to(device)
                input_args["return_attn"] = False
                h = model(**input_args)

            elif modality == "survpath":
                input_args = {"x_path": data_WSI.to(device)}
                for i in range(len(data_omics)):
                    input_args['x_omic%s' % str(i+1)] = data_omics[i].type(torch.FloatTensor).to(device)
                input_args["return_attn"] = False
                h = model(**input_args)

            elif modality == "survpgc_f" and args.bag_loss == 'nll_surv':
                input_args = {"x_path": data_WSI.to(device)}
                input_args["x_omic"] = data_omics.to(device)
                input_args["x_clinic"] = data_clinic.to(device)
                input_args["return_attn"] = args.return_attn
                input_args["bag_loss"] = args.bag_loss
                h = model(**input_args)

            elif modality == "survpgc_f" and args.bag_loss == 'nll_diff_surv':
                input_args = {"x_path": data_WSI.to(device)}
                input_args["x_omic"] = data_omics.to(device)
                input_args["x_clinic"] = data_clinic.to(device)
                input_args["return_attn"] = args.return_attn
                input_args["bag_loss"] = args.bag_loss
                tensor1, tensor2, h = model(**input_args)

            elif modality == "trifusionlite":
                input_args = {"x_path": data_WSI.to(device)}
                input_args["x_omic"] = data_omics.to(device)
                input_args["x_clinic"] = data_clinic.to(device)
                input_args["return_attn"] = args.return_attn
                input_args["bag_loss"] = args.bag_loss
                use_fusionlite_pooling = _use_fusionlite_pooling(args)
                input_args["mask"] = mask.to(device) if (use_fusionlite_pooling and mask is not None) else None
                input_args["fusionlite_pooling"] = use_fusionlite_pooling
                input_args["return_aux"] = args.bag_loss == "nll_tri_aux_surv"
                out = model(**input_args)
                h = _get_fusion_logits(out)

            elif modality in ["survpc", "survpc_f", "mlppc_concat"]:
                input_args = {"x_path": data_WSI.to(device)}
                input_args["x_clinic"] = data_clinic.to(device)
                input_args["return_attn"] = args.return_attn
                use_fusionlite_pooling = _use_fusionlite_pooling(args)
                input_args["mask"] = mask.to(device) if (use_fusionlite_pooling and mask is not None) else None
                input_args["fusionlite_pooling"] = use_fusionlite_pooling
                input_args["return_aux"] = modality == "survpc_f" and args.bag_loss == "nll_aux_surv"
                out = model(**input_args)
                h = _get_fusion_logits(out)

            elif modality in ["survgc_f"]:
                input_args = {"x_path": data_WSI.to(device)}
                input_args["x_clinic"] = data_clinic.to(device)
                input_args["x_omic"] = data_omics.to(device)
                input_args["return_attn"] = args.return_attn
                h = model(**input_args)

            elif modality in ['clinic_mlp', 'clinic_snn']:
                input_args = {"x_path": data_WSI.to(device)}
                input_args['x_clinic'] = data_clinic.to(device)
                input_args["return_attn"] = args.return_attn
                h = model(**input_args)

            else:
                h = model(
                    data_omics = data_omics, 
                    data_WSI = data_WSI, 
                    mask = mask
                    )

            if len(h.shape) == 1:
                h = h.unsqueeze(0)

            if args.bag_loss == 'nll_surv':
                loss = loss_fn(h=h, y=y_disc, t=event_time, c=censor)
            elif args.bag_loss == 'nll_diff_surv':
                loss = loss_fn(input1=tensor1, input2=tensor2, h=h, y=y_disc, t=event_time, c=censor)
            elif args.bag_loss == 'nll_aux_surv':
                loss = loss_fn(
                    h=h,
                    h_wsi=out["logits_wsi"],
                    h_clinic=out["logits_clinic"],
                    y=y_disc,
                    t=event_time,
                    c=censor,
                )
            elif args.bag_loss == 'nll_tri_aux_surv':
                loss = loss_fn(
                    h=h,
                    h_wsi=out["logits_wsi"],
                    h_clinic=out["logits_clinic"],
                    h_gene=out["logits_gene"],
                    y=y_disc,
                    t=event_time,
                    c=censor,
                )
            loss_value = loss.item()
            loss = loss / y_disc.shape[0]


            risk, risk_by_bin = _calculate_risk(h)
            all_risk_by_bin_scores.append(risk_by_bin)
            attention_summary = _extract_aux_attention(out, topk=args.fusionlite_topk_attn)
            all_risk_scores, all_censorships, all_event_times, all_clinical_data = _update_arrays(all_risk_scores, all_censorships, all_event_times,all_clinical_data, event_time, censor, risk, clinical_data_list)
            all_logits.append(h.detach().cpu().numpy())
            all_attention.append(attention_summary)
            total_loss += loss_value
            all_slide_ids.append(slide_ids.values[count])
            count += 1

    total_loss /= len(loader.dataset)
    all_risk_scores = np.concatenate(all_risk_scores, axis=0)
    all_risk_by_bin_scores = np.concatenate(all_risk_by_bin_scores, axis=0)
    all_censorships = np.concatenate(all_censorships, axis=0)
    all_event_times = np.concatenate(all_event_times, axis=0)
    all_logits = np.concatenate(all_logits, axis=0)
    
    patient_results = {}
    for i in range(len(all_slide_ids)):
        slide_id = slide_ids.values[i]
        case_id = slide_id[:12]
        patient_results[case_id] = {}
        patient_results[case_id]["time"] = all_event_times[i]
        patient_results[case_id]["risk"] = all_risk_scores[i]
        patient_results[case_id]["censorship"] = all_censorships[i]
        patient_results[case_id]["clinical"] = all_clinical_data[i]
        patient_results[case_id]["logits"] = all_logits[i]
        if i < len(all_attention) and all_attention[i]:
            patient_results[case_id]["fusionlite_attention"] = all_attention[i]
    
    c_index, c_index2, BS, IBS, iauc, iauc_list = _calculate_metrics(args, loader, dataset_factory, survival_train, all_risk_scores, all_censorships, all_event_times, all_risk_by_bin_scores)

    if args.return_attn == True:
        attn_matrix = [App, Agp, Apg, Acc, Acp, Apc]
        return patient_results, c_index, c_index2, BS, IBS, iauc, iauc_list, total_loss, attn_matrix
    else:
        attn_matrix = []
        return patient_results, c_index, c_index2, BS, IBS, iauc, iauc_list, total_loss, attn_matrix


def _get_lr_scheduler(args, optimizer, dataloader):
    scheduler_name = args.lr_scheduler
    warmup_epochs = args.warmup_epochs
    epochs = args.max_epochs if hasattr(args, 'max_epochs') else args.epochs

    if warmup_epochs > 0:
        warmup_steps = warmup_epochs * len(dataloader)
    else:
        warmup_steps = 0
    if scheduler_name=='constant':
        lr_scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps
        )
    elif scheduler_name=='cosine':
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=len(dataloader) * epochs,
        )
    elif scheduler_name=='linear':
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=len(dataloader) * epochs,
        )
    return lr_scheduler


def _step(cur, args, loss_fn, model, optimizer, scheduler, train_loader, val_loader, test_loader):
    r"""
    Trains the model for the set number of epochs and validates it.
    
    Args:
        - cur
        - args
        - loss_fn
        - model
        - optimizer
        - lr scheduler 
        - train_loader
        - val_loader
        
    Returns:
        - results_dict : dictionary
        - val_cindex : Float
        - val_cindex_ipcw  : Float
        - val_BS : List
        - val_IBS : Float
        - val_iauc : Float
        - total_loss : Float
    """

    all_survival = _extract_survival_metadata(train_loader, val_loader, test_loader)
    val_cindex_max = -np.inf
    checkpoint_path = os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))
    checkpoint_saved = False
    val_cindex_ipcw = np.nan
    val_BS = []
    val_IBS = np.nan
    val_iauc = np.nan
    val_iauc_list = []
    total_loss = np.nan

    for epoch in range(args.max_epochs):
        _train_loop_survival(args, epoch, model, args.modality, train_loader, optimizer, scheduler, loss_fn)
        results_dict_val, val_cindex, val_cindex_ipcw, val_BS, val_IBS, val_iauc, val_iauc_list, total_loss, attn_matrix = _summary(args, args.dataset_factory, model, args.modality, val_loader, loss_fn, all_survival)
        print('Val loss:', total_loss, ', val_c_index:', val_cindex)
        # save the best trained model
        has_valid_cindex = not pd.isna(val_cindex)
        should_save = (not checkpoint_saved) or (has_valid_cindex and val_cindex >= val_cindex_max)
        if should_save:
            if has_valid_cindex:
                val_cindex_max = val_cindex
            _save_checkpoint_safe(model, checkpoint_path)
            filename = os.path.join(args.results_dir, 'split_{}_results_val.pkl'.format(cur))
            _save_pkl(filename, results_dict_val)
            checkpoint_saved = True
            print('Epoch: {} checkpoint saved.'.format(epoch))
    if not checkpoint_saved:
        _save_checkpoint_safe(model, checkpoint_path)
        print('No validation checkpoint was saved during training; saved final epoch checkpoint.')
    val_cindex_to_save = val_cindex_max if np.isfinite(val_cindex_max) else np.nan
    final_df = pd.DataFrame({
        'val_cindex': val_cindex_to_save,
        'val_cindex_ipcw': val_cindex_ipcw,
        'val_IBS': val_IBS,
        'val_iauc': val_iauc,
        'val_iauc_list': val_iauc_list,
        "val_loss": total_loss,
        'val_BS': val_BS})
    _save_csv(final_df, os.path.join(args.results_dir, 'val_result_fold{}.csv'.format(cur)))

    print('Start testing')
    checkpoint_state = torch.load(_windows_long_path(checkpoint_path), map_location='cpu')
    model.load_state_dict(checkpoint_state)
    if torch.cuda.is_available():
        model = model.to(torch.device('cuda'))
    results_dict, test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss, attn_matrix = _summary(args, args.dataset_factory, model, args.modality, test_loader, loss_fn, all_survival)
    
    print('Final test c-index: {:.4f}'.format(test_cindex))

    return results_dict, (test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss), attn_matrix

def _train_val_test(datasets, cur, args):
    """   
    Performs train val test for the fold over number of epochs

    Args:
        - datasets : tuple
        - cur : Int 
        - args : argspace.Namespace 
    
    Returns:
        - results_dict : dict
        - test_cindex : Float
        - test_cindex2 : Float
        - test_BS : Float
        - test_IBS : Float
        - test_iauc : Float
        - total_loss : Float
    """

    #----> gets splits and summarize
    train_split, val_split, test_split = _get_splits(datasets, cur, args)
    
    #----> init loss function
    loss_fn = _init_loss_function(args)

    #----> init model
    model = _init_model(args)
    
    #---> init optimizer
    optimizer = _init_optim(args, model)

    #---> init loaders
    train_loader, val_loader, test_loader = _init_loaders(args, train_split, val_split, test_split)

    # lr scheduler 
    lr_scheduler = _get_lr_scheduler(args, optimizer, train_loader)

    results_dict, (test_cindex, test_cindex2, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss), attn_matrix = _step(cur, args, loss_fn, model, optimizer, lr_scheduler, train_loader, val_loader, test_loader)

    return results_dict, (test_cindex, test_cindex2, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss), attn_matrix
