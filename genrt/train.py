"""
Training script for GenRT model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm
import json

from model import GenRT
from losses import GenRTLoss, compute_ndcg
from dataset import LearningToRankDataset, SyntheticDataset, collate_fn


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    total_sa_att_loss = 0.0
    total_sbs_loss = 0.0
    total_trunc_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        query_emb = batch['query_emb'].to(device)
        doc_embs = batch['doc_embs'].to(device)
        relevance_scores = batch['relevance_scores'].to(device)
        truncation_points = batch['truncation_points'].to(device)
        
        # Forward pass
        ranking_logits, truncation_logits, encoded = model(query_emb, doc_embs)
        
        # Compute loss
        loss_dict = criterion(
            ranking_logits, truncation_logits, encoded,
            relevance_scores, truncation_points
        )
        
        loss = loss_dict['total_loss']
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Accumulate losses
        total_loss += loss.item()
        total_sa_att_loss += loss_dict['sa_att_loss'].item()
        total_sbs_loss += loss_dict['sbs_loss'].item()
        total_trunc_loss += loss_dict['trunc_loss'].item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'sa_att': f'{loss_dict["sa_att_loss"].item():.4f}',
            'sbs': f'{loss_dict["sbs_loss"].item():.4f}',
            'trunc': f'{loss_dict["trunc_loss"].item():.4f}'
        })
    
    num_batches = len(dataloader)
    return {
        'total_loss': total_loss / num_batches,
        'sa_att_loss': total_sa_att_loss / num_batches,
        'sbs_loss': total_sbs_loss / num_batches,
        'trunc_loss': total_trunc_loss / num_batches
    }


def evaluate(model, dataloader, criterion, device, k=10):
    """Evaluate model"""
    model.eval()
    total_loss = 0.0
    total_ndcg = 0.0
    total_tdcg = 0.0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            query_emb = batch['query_emb'].to(device)
            doc_embs = batch['doc_embs'].to(device)
            relevance_scores = batch['relevance_scores'].to(device)
            truncation_points = batch['truncation_points'].to(device)
            
            # Forward pass
            ranking_logits, truncation_logits, encoded = model(query_emb, doc_embs)
            
            # Compute loss
            loss_dict = criterion(
                ranking_logits, truncation_logits, encoded,
                relevance_scores, truncation_points
            )
            
            total_loss += loss_dict['total_loss'].item()
            
            # Compute metrics
            # For NDCG: use predicted ranking
            # Get predicted ranking from logits
            pred_scores = ranking_logits[0]  # Use first step prediction
            pred_scores = pred_scores[:, :relevance_scores.size(1)]  # Trim to actual list length
            
            # Compute NDCG@k
            ndcg = compute_ndcg(relevance_scores, pred_scores, k=k)
            total_ndcg += ndcg.item()
            
            # Compute TDCG (simplified)
            # Get predicted truncation point
            stop_probs = torch.softmax(truncation_logits, dim=-1)[:, :, 1]
            pred_trunc = torch.argmax(stop_probs, dim=0)
            
            # Compute DCG up to truncation point
            for i in range(relevance_scores.size(0)):
                true_trunc = truncation_points[i].item()
                pred_trunc_i = pred_trunc[i].item()
                
                # DCG at truncation point
                from losses import compute_dcg
                true_dcg = compute_dcg(relevance_scores[i, :true_trunc+1])
                pred_dcg = compute_dcg(relevance_scores[i, :pred_trunc_i+1])
                
                total_tdcg += pred_dcg
    
    num_batches = len(dataloader)
    return {
        'loss': total_loss / num_batches,
        'ndcg@10': total_ndcg / num_batches,
        'tdcg': total_tdcg / num_batches
    }


def main():
    parser = argparse.ArgumentParser(description='Train GenRT model')
    parser.add_argument('--train_file', type=str, default=None, help='Training data file')
    parser.add_argument('--val_file', type=str, default=None, help='Validation data file')
    parser.add_argument('--use_synthetic', action='store_true', help='Use synthetic dataset')
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of synthetic samples')
    parser.add_argument('--list_len', type=int, default=50, help='List length')
    parser.add_argument('--feature_dim', type=int, default=512, help='Feature dimension')
    parser.add_argument('--d_model', type=int, default=512, help='Model dimension')
    parser.add_argument('--nhead', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_encoder_layers', type=int, default=6, help='Number of encoder layers')
    parser.add_argument('--num_decoder_layers', type=int, default=6, help='Number of decoder layers')
    parser.add_argument('--dim_feedforward', type=int, default=2048, help='Feedforward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--max_list_len', type=int, default=100, help='Maximum list length')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--lambda_sa_att', type=float, default=1.0, help='Weight for self-attention loss')
    parser.add_argument('--lambda_sbs', type=float, default=1.0, help='Weight for step-by-step loss')
    parser.add_argument('--lambda_trunc', type=float, default=1.0, help='Weight for truncation loss')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Device
    device = torch.device(args.device)
    print(f'Using device: {device}')
    
    # Load dataset
    if args.use_synthetic:
        print('Using synthetic dataset')
        train_dataset = SyntheticDataset(
            num_samples=args.num_samples,
            list_len=args.list_len,
            feature_dim=args.feature_dim
        )
        val_dataset = SyntheticDataset(
            num_samples=args.num_samples // 5,
            list_len=args.list_len,
            feature_dim=args.feature_dim
        )
    else:
        if args.train_file is None:
            raise ValueError('train_file must be provided when not using synthetic dataset')
        
        print(f'Loading training data from {args.train_file}')
        train_dataset = LearningToRankDataset(
            args.train_file,
            max_list_len=args.max_list_len,
            feature_dim=args.feature_dim
        )
        
        if args.val_file:
            print(f'Loading validation data from {args.val_file}')
            val_dataset = LearningToRankDataset(
                args.val_file,
                max_list_len=args.max_list_len,
                feature_dim=args.feature_dim
            )
        else:
            val_dataset = None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn
        )
    else:
        val_loader = None
    
    # Create model
    model = GenRT(
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_list_len=args.max_list_len
    ).to(device)
    
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Loss function
    criterion = GenRTLoss(
        lambda_sa_att=args.lambda_sa_att,
        lambda_sbs=args.lambda_sbs,
        lambda_trunc=args.lambda_trunc,
        k=10
    )
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    best_val_ndcg = 0.0
    
    for epoch in range(1, args.epochs + 1):
        print(f'\nEpoch {epoch}/{args.epochs}')
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        print(f'Train - Loss: {train_metrics["total_loss"]:.4f}, '
              f'SA-Att: {train_metrics["sa_att_loss"]:.4f}, '
              f'SBS: {train_metrics["sbs_loss"]:.4f}, '
              f'Trunc: {train_metrics["trunc_loss"]:.4f}')
        
        # Validate
        if val_loader:
            val_metrics = evaluate(model, val_loader, criterion, device)
            print(f'Val - Loss: {val_metrics["loss"]:.4f}, '
                  f'NDCG@10: {val_metrics["ndcg@10"]:.4f}, '
                  f'TDCG: {val_metrics["tdcg"]:.4f}')
            
            # Save best model
            if val_metrics['ndcg@10'] > best_val_ndcg:
                best_val_ndcg = val_metrics['ndcg@10']
                checkpoint_path = os.path.join(args.save_dir, 'best_model.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_ndcg': val_metrics['ndcg@10'],
                }, checkpoint_path)
                print(f'Saved best model with NDCG@10: {best_val_ndcg:.4f}')
        
        # Save checkpoint
        checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, checkpoint_path)
    
    print('\nTraining completed!')


if __name__ == '__main__':
    main()

