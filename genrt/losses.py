"""
Loss functions for GenRT model
Based on the paper's loss formulations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def compute_ndcg(y_true, y_pred, k=10):
    """
    Compute NDCG@k
    
    Args:
        y_true: [batch_size, list_len] - true relevance scores
        y_pred: [batch_size, list_len] - predicted scores
    
    Returns:
        ndcg: scalar - average NDCG@k
    """
    batch_size = y_true.size(0)
    ndcg_scores = []
    
    for i in range(batch_size):
        # Get top-k indices
        _, top_k_indices = torch.topk(y_pred[i], min(k, y_pred[i].size(0)))
        
        # Get relevance scores at top-k positions
        rel_scores = y_true[i][top_k_indices]
        
        # Compute DCG
        dcg = 0.0
        for j, rel in enumerate(rel_scores):
            dcg += rel / np.log2(j + 2)  # j+2 because position starts from 1
        
        # Compute IDCG (ideal DCG)
        sorted_rel = torch.sort(y_true[i], descending=True)[0]
        idcg = 0.0
        for j in range(min(k, len(sorted_rel))):
            idcg += sorted_rel[j] / np.log2(j + 2)
        
        # NDCG
        if idcg > 0:
            ndcg_scores.append(dcg / idcg)
        else:
            ndcg_scores.append(0.0)
    
    return torch.tensor(ndcg_scores).mean()


def compute_dcg(y_true, k=None):
    """
    Compute DCG for a relevance vector
    
    Args:
        y_true: [list_len] - relevance scores
        k: top-k to consider (None for all)
    
    Returns:
        dcg: scalar
    """
    if k is None:
        k = len(y_true)
    
    dcg = 0.0
    for i in range(min(k, len(y_true))):
        dcg += y_true[i] / np.log2(i + 2)
    
    return dcg


class SelfAttentionLoss(nn.Module):
    """
    Self-attention loss (L_sa-att) for reranking
    Captures list-level contextual features
    """
    
    def __init__(self, temperature=1.0):
        super(SelfAttentionLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, encoded, relevance_scores):
        """
        Args:
            encoded: [list_len+1, batch_size, d_model] - encoded sequence (query + docs)
            relevance_scores: [batch_size, list_len] - true relevance scores
        
        Returns:
            loss: scalar
        """
        # Extract document encodings (exclude query at position 0)
        doc_encoded = encoded[1:, :, :]  # [list_len, batch_size, d_model]
        list_len, batch_size, d_model = doc_encoded.shape
        
        # Reshape for attention computation
        doc_encoded = doc_encoded.transpose(0, 1)  # [batch_size, list_len, d_model]
        
        # Compute self-attention scores
        # Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        Q = doc_encoded  # [batch_size, list_len, d_model]
        K = doc_encoded
        V = doc_encoded
        
        # Compute attention scores
        attention_scores = torch.bmm(Q, K.transpose(1, 2)) / np.sqrt(d_model)  # [batch_size, list_len, list_len]
        attention_weights = F.softmax(attention_scores / self.temperature, dim=-1)
        
        # Weighted sum
        attended = torch.bmm(attention_weights, V)  # [batch_size, list_len, d_model]
        
        # Compute similarity between attended representation and original
        # Use relevance scores as weights
        relevance_expanded = relevance_scores.unsqueeze(-1)  # [batch_size, list_len, 1]
        
        # Compute loss: encourage attended representation to align with relevance-weighted original
        loss = F.mse_loss(
            attended * relevance_expanded,
            doc_encoded * relevance_expanded
        )
        
        return loss


class StepByStepLambdaLoss(nn.Module):
    """
    Step-by-step lambda loss (L_sbs) for reranking
    Based on lambda loss but applied step-by-step during generation
    """
    
    def __init__(self, k=10):
        super(StepByStepLambdaLoss, self).__init__()
        self.k = k
    
    def forward(self, ranking_logits, relevance_scores, epsilon=None):
        """
        Args:
            ranking_logits: [max_steps, batch_size, max_list_len] - ranking predictions at each step
            relevance_scores: [batch_size, list_len] - true relevance scores
            epsilon: number of steps to consider (default: list_len)
        
        Returns:
            loss: scalar
        """
        max_steps, batch_size, max_list_len = ranking_logits.shape
        list_len = relevance_scores.size(1)
        
        if epsilon is None:
            epsilon = min(max_steps, list_len)
        
        total_loss = 0.0
        
        for t_f in range(epsilon):
            # Get predicted scores at step t_f
            scores_t_f = ranking_logits[t_f]  # [batch_size, max_list_len]
            
            # For each document position
            for t_b in range(t_f + 1, epsilon):
                # Check if document at t_b is more relevant than at t_f
                # In practice, we need to know which documents are selected
                # For now, we use a simplified version
                
                # Get relevance for positions (simplified - in practice need to track selected docs)
                rel_t_f = relevance_scores[:, t_f] if t_f < list_len else torch.zeros(batch_size)
                rel_t_b = relevance_scores[:, t_b] if t_b < list_len else torch.zeros(batch_size)
                
                # Only consider pairs where t_b is more relevant
                mask = (rel_t_b > rel_t_f).float()  # [batch_size]
                
                if mask.sum() > 0:
                    # Compute NDCG swap
                    # Simplified: compute potential NDCG improvement
                    delta_ndcg = self._compute_delta_ndcg(
                        relevance_scores, t_f, t_b, self.k
                    )
                    
                    # Pairwise loss
                    scores_t_f_selected = scores_t_f[:, t_f] if t_f < max_list_len else scores_t_f[:, 0]
                    scores_t_b_selected = scores_t_f[:, t_b] if t_b < max_list_len else scores_t_f[:, 0]
                    
                    pair_loss = F.logsigmoid(scores_t_b_selected - scores_t_f_selected)
                    
                    # Weighted loss
                    step_loss = (delta_ndcg * pair_loss * mask.unsqueeze(-1)).sum()
                    total_loss += step_loss
        
        return -total_loss / (epsilon * (epsilon - 1) / 2) if epsilon > 1 else torch.tensor(0.0)
    
    def _compute_delta_ndcg(self, relevance_scores, pos1, pos2, k):
        """
        Compute NDCG change if we swap positions pos1 and pos2
        Simplified version
        """
        batch_size = relevance_scores.size(0)
        delta = torch.zeros(batch_size)
        
        for i in range(batch_size):
            rel1 = relevance_scores[i, pos1] if pos1 < relevance_scores.size(1) else 0.0
            rel2 = relevance_scores[i, pos2] if pos2 < relevance_scores.size(1) else 0.0
            
            # DCG contribution difference
            if pos1 < k and pos2 < k:
                dcg1 = rel1 / np.log2(pos1 + 2) + rel2 / np.log2(pos2 + 2)
                dcg2 = rel2 / np.log2(pos1 + 2) + rel1 / np.log2(pos2 + 2)
                delta[i] = dcg2 - dcg1
        
        return delta


class TruncationLoss(nn.Module):
    """
    Truncation loss based on TDCG (Truncated DCG)
    """
    
    def __init__(self):
        super(TruncationLoss, self).__init__()
    
    def forward(self, truncation_logits, truncation_labels, relevance_scores):
        """
        Args:
            truncation_logits: [max_steps, batch_size, 2] - stop/continue predictions
            truncation_labels: [batch_size] - true truncation point (index)
            relevance_scores: [batch_size, list_len] - true relevance scores
        
        Returns:
            loss: scalar - combination of classification loss and TDCG loss
        """
        max_steps, batch_size, _ = truncation_logits.shape
        
        # Classification loss: predict truncation point
        # Create labels: 0 for continue, 1 for stop
        labels = torch.zeros(max_steps, batch_size, dtype=torch.long, device=truncation_logits.device)
        
        for i in range(batch_size):
            trunc_point = truncation_labels[i].item()
            if trunc_point < max_steps:
                labels[trunc_point, i] = 1  # Stop at this point
        
        # Reshape for cross entropy
        logits_flat = truncation_logits.view(-1, 2)  # [max_steps * batch_size, 2]
        labels_flat = labels.view(-1)  # [max_steps * batch_size]
        
        # Classification loss
        cls_loss = F.cross_entropy(logits_flat, labels_flat)
        
        # TDCG loss: encourage higher DCG at truncation point
        tdcg_loss = self._compute_tdcg_loss(truncation_logits, truncation_labels, relevance_scores)
        
        return cls_loss + tdcg_loss
    
    def _compute_tdcg_loss(self, truncation_logits, truncation_labels, relevance_scores):
        """
        Compute TDCG-based loss
        """
        max_steps, batch_size, _ = truncation_logits.shape
        
        # Get predicted truncation points (position with highest stop probability)
        stop_probs = F.softmax(truncation_logits, dim=-1)[:, :, 1]  # [max_steps, batch_size]
        pred_trunc_points = torch.argmax(stop_probs, dim=0)  # [batch_size]
        
        tdcg_loss = 0.0
        
        for i in range(batch_size):
            true_trunc = truncation_labels[i].item()
            pred_trunc = pred_trunc_points[i].item()
            
            # Compute DCG up to true truncation point
            true_dcg = compute_dcg(relevance_scores[i, :true_trunc+1])
            
            # Compute DCG up to predicted truncation point
            pred_dcg = compute_dcg(relevance_scores[i, :pred_trunc+1])
            
            # Loss: encourage predicted DCG to be close to true DCG
            tdcg_loss += (pred_dcg - true_dcg) ** 2
        
        return tdcg_loss / batch_size


class GenRTLoss(nn.Module):
    """
    Combined loss for GenRT model
    """
    
    def __init__(self, lambda_sa_att=1.0, lambda_sbs=1.0, lambda_trunc=1.0, k=10):
        super(GenRTLoss, self).__init__()
        self.lambda_sa_att = lambda_sa_att
        self.lambda_sbs = lambda_sbs
        self.lambda_trunc = lambda_trunc
        
        self.sa_att_loss = SelfAttentionLoss()
        self.sbs_loss = StepByStepLambdaLoss(k=k)
        self.trunc_loss = TruncationLoss()
    
    def forward(self, ranking_logits, truncation_logits, encoded, 
                relevance_scores, truncation_labels):
        """
        Args:
            ranking_logits: [max_steps, batch_size, max_list_len]
            truncation_logits: [max_steps, batch_size, 2]
            encoded: [list_len+1, batch_size, d_model]
            relevance_scores: [batch_size, list_len]
            truncation_labels: [batch_size] - true truncation points
        """
        # Self-attention loss
        loss_sa_att = self.sa_att_loss(encoded, relevance_scores)
        
        # Step-by-step lambda loss
        loss_sbs = self.sbs_loss(ranking_logits, relevance_scores)
        
        # Truncation loss
        loss_trunc = self.trunc_loss(truncation_logits, truncation_labels, relevance_scores)
        
        # Combined loss
        total_loss = (self.lambda_sa_att * loss_sa_att + 
                     self.lambda_sbs * loss_sbs + 
                     self.lambda_trunc * loss_trunc)
        
        return {
            'total_loss': total_loss,
            'sa_att_loss': loss_sa_att,
            'sbs_loss': loss_sbs,
            'trunc_loss': loss_trunc
        }

