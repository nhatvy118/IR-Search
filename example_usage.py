"""
Example usage of GenRT model
"""

import torch
from genrt import GenRT, GenRTLoss, SyntheticDataset, collate_fn, rerank_and_truncate
from torch.utils.data import DataLoader


def example_training():
    """Example of training GenRT model"""
    print("=" * 50)
    print("Example: Training GenRT Model")
    print("=" * 50)
    
    # Create synthetic dataset
    train_dataset = SyntheticDataset(num_samples=100, list_len=20, feature_dim=512)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GenRT(
        d_model=512,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dim_feedforward=2048,
        dropout=0.1,
        max_list_len=100
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function
    criterion = GenRTLoss(lambda_sa_att=1.0, lambda_sbs=1.0, lambda_trunc=1.0, k=10)
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Train for a few steps
    model.train()
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= 2:  # Just show 2 batches
            break
        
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
        
        # Backward pass
        optimizer.zero_grad()
        loss_dict['total_loss'].backward()
        optimizer.step()
        
        print(f"Batch {batch_idx + 1}:")
        print(f"  Total Loss: {loss_dict['total_loss'].item():.4f}")
        print(f"  SA-Att Loss: {loss_dict['sa_att_loss'].item():.4f}")
        print(f"  SBS Loss: {loss_dict['sbs_loss'].item():.4f}")
        print(f"  Trunc Loss: {loss_dict['trunc_loss'].item():.4f}")
    
    print("\nTraining example completed!")


def example_inference():
    """Example of inference with GenRT model"""
    print("\n" + "=" * 50)
    print("Example: Inference with GenRT Model")
    print("=" * 50)
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GenRT(
        d_model=512,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dim_feedforward=2048,
        dropout=0.1,
        max_list_len=100
    ).to(device)
    
    # Create sample data
    list_len = 10
    query_emb = torch.randn(512)
    doc_embs = torch.randn(list_len, 512)
    
    print(f"Query embedding shape: {query_emb.shape}")
    print(f"Document embeddings shape: {doc_embs.shape}")
    
    # Perform reranking and truncation
    reranked_indices, truncation_point, reranked_docs = rerank_and_truncate(
        model, query_emb, doc_embs, device=device
    )
    
    print(f"\nReranked indices: {reranked_indices}")
    print(f"Truncation point: {truncation_point}")
    print(f"Reranked documents shape: {reranked_docs.shape}")
    print(f"Number of documents after truncation: {truncation_point + 1}")


def example_with_real_data_format():
    """Example showing how to use with real learning-to-rank data"""
    print("\n" + "=" * 50)
    print("Example: Using with Real Data Format")
    print("=" * 50)
    
    print("""
    To use with real learning-to-rank datasets (MSLR30K, Yahoo!, Istella):
    
    1. Prepare your data in the standard format:
       <relevance> qid:<qid> <feature1>:<value1> <feature2>:<value2> ...
    
    2. Load the dataset:
       from genrt import LearningToRankDataset
       
       train_dataset = LearningToRankDataset(
           data_file='path/to/train.txt',
           max_list_len=100,
           feature_dim=136  # or 700 for Yahoo!, 201 for Istella
       )
    
    3. Train the model:
       python genrt/train.py --train_file path/to/train.txt --val_file path/to/val.txt
    
    4. Use for inference:
       from genrt.inference import load_model, rerank_and_truncate
       
       model = load_model('checkpoints/best_model.pt', device='cuda')
       reranked_indices, trunc_point, docs = rerank_and_truncate(
           model, query_emb, doc_embs
       )
    """)


if __name__ == '__main__':
    # Run examples
    example_training()
    example_inference()
    example_with_real_data_format()

