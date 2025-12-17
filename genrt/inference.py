"""
Inference code for GenRT model
"""

import torch
import torch.nn.functional as F
import numpy as np
from .model import GenRT


def rerank_and_truncate(model, query_emb, doc_embs, device='cpu', max_steps=None):
    """
    Perform reranking and truncation inference
    
    Args:
        model: GenRT model
        query_emb: [d_model] - query embedding
        doc_embs: [list_len, d_model] - document embeddings
        device: device to run on
        max_steps: maximum decoding steps
    
    Returns:
        reranked_indices: [list_len] - reranked document indices
        truncation_point: scalar - truncation point
        reranked_docs: [truncation_point, d_model] - reranked documents up to truncation
    """
    model.eval()
    
    # Add batch dimension
    query_emb = query_emb.unsqueeze(0).to(device)  # [1, d_model]
    doc_embs = doc_embs.unsqueeze(0).to(device)  # [1, list_len, d_model]
    
    list_len = doc_embs.size(1)
    if max_steps is None:
        max_steps = list_len
    
    with torch.no_grad():
        # Forward pass
        ranking_logits, truncation_logits, _ = model(query_emb, doc_embs, max_steps)
        
        # Get reranked order
        reranked_indices = []
        selected_mask = torch.zeros(list_len, dtype=torch.bool, device=device)
        
        # Decode step by step
        for step in range(min(max_steps, list_len)):
            # Get ranking prediction at this step
            step_logits = ranking_logits[step, 0, :list_len]  # [list_len]
            
            # Mask already selected documents
            step_logits[selected_mask] = float('-inf')
            
            # Select document with highest score
            selected_idx = torch.argmax(step_logits).item()
            reranked_indices.append(selected_idx)
            selected_mask[selected_idx] = True
        
        # Add remaining documents if any
        remaining_indices = torch.where(~selected_mask)[0].tolist()
        reranked_indices.extend(remaining_indices)
        
        # Get truncation point
        stop_probs = F.softmax(truncation_logits, dim=-1)[:, 0, 1]  # [max_steps]
        truncation_point = torch.argmax(stop_probs).item()
        truncation_point = min(truncation_point, list_len - 1)
        
        # Get reranked documents up to truncation point
        reranked_docs = doc_embs[0, reranked_indices[:truncation_point+1], :]
    
    return reranked_indices, truncation_point, reranked_docs


def batch_rerank_and_truncate(model, query_embs, doc_embs_list, device='cpu', max_steps=None):
    """
    Batch inference for multiple queries
    
    Args:
        model: GenRT model
        query_embs: [batch_size, d_model] - query embeddings
        doc_embs_list: list of [list_len_i, d_model] - document embeddings for each query
        device: device to run on
        max_steps: maximum decoding steps
    
    Returns:
        reranked_indices_list: list of [list_len_i] - reranked indices for each query
        truncation_points: [batch_size] - truncation points
    """
    model.eval()
    
    batch_size = query_embs.size(0)
    reranked_indices_list = []
    truncation_points = []
    
    for i in range(batch_size):
        query_emb = query_embs[i]
        doc_embs = doc_embs_list[i]
        
        reranked_indices, trunc_point, _ = rerank_and_truncate(
            model, query_emb, doc_embs, device, max_steps
        )
        
        reranked_indices_list.append(reranked_indices)
        truncation_points.append(trunc_point)
    
    return reranked_indices_list, torch.tensor(truncation_points)


def compute_metrics(model, query_embs, doc_embs, relevance_scores, truncation_points, 
                    device='cpu', k=10):
    """
    Compute evaluation metrics
    
    Args:
        model: GenRT model
        query_embs: [batch_size, d_model]
        doc_embs: [batch_size, list_len, d_model]
        relevance_scores: [batch_size, list_len]
        truncation_points: [batch_size] - true truncation points
        device: device to run on
        k: k for NDCG@k
    
    Returns:
        metrics: dict with NDCG@k, TDCG, etc.
    """
    from losses import compute_ndcg, compute_dcg
    
    model.eval()
    
    batch_size = query_embs.size(0)
    list_len = doc_embs.size(1)
    
    query_embs = query_embs.to(device)
    doc_embs = doc_embs.to(device)
    relevance_scores = relevance_scores.to(device)
    
    with torch.no_grad():
        ranking_logits, truncation_logits, _ = model(query_embs, doc_embs)
        
        # Get predicted rankings
        pred_scores = ranking_logits[0, :, :list_len]  # [batch_size, list_len]
        
        # Compute NDCG@k
        ndcg = compute_ndcg(relevance_scores, pred_scores, k=k)
        
        # Get predicted truncation points
        stop_probs = F.softmax(truncation_logits, dim=-1)[:, :, 1]  # [max_steps, batch_size]
        pred_trunc_points = torch.argmax(stop_probs, dim=0)  # [batch_size]
        pred_trunc_points = torch.clamp(pred_trunc_points, max=list_len-1)
        
        # Compute TDCG
        tdcg_scores = []
        for i in range(batch_size):
            true_trunc = truncation_points[i].item()
            pred_trunc = pred_trunc_points[i].item()
            
            # Get reranked relevance scores (simplified - use predicted scores)
            _, reranked_indices, _ = rerank_and_truncate(
                model, query_embs[i], doc_embs[i], device
            )
            
            reranked_relevance = relevance_scores[i, reranked_indices]
            
            # DCG at truncation point
            true_dcg = compute_dcg(reranked_relevance[:true_trunc+1])
            pred_dcg = compute_dcg(reranked_relevance[:pred_trunc+1])
            
            tdcg_scores.append(pred_dcg)
        
        tdcg = np.mean(tdcg_scores)
        
        # Truncation accuracy (within tolerance)
        trunc_acc = (torch.abs(pred_trunc_points - truncation_points.to(device)) <= 2).float().mean()
    
    return {
        'ndcg@k': ndcg.item(),
        'tdcg': tdcg,
        'truncation_accuracy': trunc_acc.item()
    }


def load_model(checkpoint_path, device='cpu', **model_kwargs):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path: path to checkpoint file
        device: device to load on
        **model_kwargs: model initialization arguments
    
    Returns:
        model: loaded GenRT model
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model = GenRT(**model_kwargs)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    return model

