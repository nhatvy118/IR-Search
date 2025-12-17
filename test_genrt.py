"""
Test script for GenRT implementation
"""

import torch
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from genrt import GenRT, GenRTLoss, SyntheticDataset, collate_fn, rerank_and_truncate
from torch.utils.data import DataLoader


def test_model_forward():
    """Test model forward pass"""
    print("Testing model forward pass...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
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
    batch_size = 4
    list_len = 20
    query_emb = torch.randn(batch_size, 512).to(device)
    doc_embs = torch.randn(batch_size, list_len, 512).to(device)
    
    # Forward pass
    ranking_logits, truncation_logits, encoded = model(query_emb, doc_embs)
    
    print(f"✓ Model forward pass successful")
    print(f"  Ranking logits shape: {ranking_logits.shape}")
    print(f"  Truncation logits shape: {truncation_logits.shape}")
    print(f"  Encoded shape: {encoded.shape}")
    
    assert ranking_logits.shape[0] == list_len, "Ranking logits step dimension mismatch"
    assert ranking_logits.shape[1] == batch_size, "Ranking logits batch dimension mismatch"
    assert truncation_logits.shape[0] == list_len, "Truncation logits step dimension mismatch"
    assert encoded.shape[0] == list_len + 1, "Encoded sequence length mismatch"
    
    return True


def test_loss_computation():
    """Test loss computation"""
    print("\nTesting loss computation...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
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
    batch_size = 4
    list_len = 20
    query_emb = torch.randn(batch_size, 512).to(device)
    doc_embs = torch.randn(batch_size, list_len, 512).to(device)
    relevance_scores = torch.randint(0, 5, (batch_size, list_len)).float().to(device)
    truncation_points = torch.randint(5, list_len-1, (batch_size,)).to(device)
    
    # Forward pass
    ranking_logits, truncation_logits, encoded = model(query_emb, doc_embs)
    
    # Compute loss
    criterion = GenRTLoss(lambda_sa_att=1.0, lambda_sbs=1.0, lambda_trunc=1.0, k=10)
    loss_dict = criterion(
        ranking_logits, truncation_logits, encoded,
        relevance_scores, truncation_points
    )
    
    print(f"✓ Loss computation successful")
    print(f"  Total loss: {loss_dict['total_loss'].item():.4f}")
    print(f"  SA-Att loss: {loss_dict['sa_att_loss'].item():.4f}")
    print(f"  SBS loss: {loss_dict['sbs_loss'].item():.4f}")
    print(f"  Trunc loss: {loss_dict['trunc_loss'].item():.4f}")
    
    assert not torch.isnan(loss_dict['total_loss']), "Loss contains NaN"
    assert loss_dict['total_loss'].item() > 0, "Loss should be positive"
    
    return True


def test_training_step():
    """Test training step"""
    print("\nTesting training step...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dataset
    dataset = SyntheticDataset(num_samples=10, list_len=15, feature_dim=512)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_fn)
    
    # Create model
    model = GenRT(
        d_model=512,
        nhead=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=2048,
        dropout=0.1,
        max_list_len=100
    ).to(device)
    
    # Loss and optimizer
    criterion = GenRTLoss(lambda_sa_att=1.0, lambda_sbs=1.0, lambda_trunc=1.0, k=10)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Training step
    model.train()
    for batch in dataloader:
        query_emb = batch['query_emb'].to(device)
        doc_embs = batch['doc_embs'].to(device)
        relevance_scores = batch['relevance_scores'].to(device)
        truncation_points = batch['truncation_points'].to(device)
        
        # Forward
        ranking_logits, truncation_logits, encoded = model(query_emb, doc_embs)
        
        # Loss
        loss_dict = criterion(
            ranking_logits, truncation_logits, encoded,
            relevance_scores, truncation_points
        )
        
        # Backward
        optimizer.zero_grad()
        loss_dict['total_loss'].backward()
        optimizer.step()
        
        print(f"✓ Training step successful")
        print(f"  Loss: {loss_dict['total_loss'].item():.4f}")
        break
    
    return True


def test_inference():
    """Test inference"""
    print("\nTesting inference...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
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
    list_len = 15
    query_emb = torch.randn(512)
    doc_embs = torch.randn(list_len, 512)
    
    # Inference
    reranked_indices, truncation_point, reranked_docs = rerank_and_truncate(
        model, query_emb, doc_embs, device=device
    )
    
    print(f"✓ Inference successful")
    print(f"  Reranked indices: {reranked_indices[:5]}... (showing first 5)")
    print(f"  Truncation point: {truncation_point}")
    print(f"  Reranked docs shape: {reranked_docs.shape}")
    
    assert len(reranked_indices) == list_len, "Reranked indices length mismatch"
    assert 0 <= truncation_point < list_len, "Truncation point out of range"
    assert reranked_docs.shape[0] == truncation_point + 1, "Reranked docs length mismatch"
    
    return True


def test_dataset():
    """Test dataset loading"""
    print("\nTesting dataset...")
    
    # Create synthetic dataset
    dataset = SyntheticDataset(num_samples=10, list_len=20, feature_dim=512)
    
    print(f"✓ Dataset created successfully")
    print(f"  Dataset size: {len(dataset)}")
    
    # Get a sample
    sample = dataset[0]
    print(f"  Query emb shape: {sample['query_emb'].shape}")
    print(f"  Doc embs shape: {sample['doc_embs'].shape}")
    print(f"  Relevance scores shape: {sample['relevance_scores'].shape}")
    print(f"  Truncation point: {sample['truncation_point'].item()}")
    
    # Test dataloader
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(dataloader))
    
    print(f"✓ DataLoader working")
    print(f"  Batch query emb shape: {batch['query_emb'].shape}")
    print(f"  Batch doc embs shape: {batch['doc_embs'].shape}")
    
    return True


def main():
    """Run all tests"""
    print("=" * 60)
    print("GenRT Implementation Tests")
    print("=" * 60)
    
    tests = [
        test_model_forward,
        test_loss_computation,
        test_training_step,
        test_inference,
        test_dataset
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"\n✗ {test_func.__name__} FAILED")
            print(f"  Error: {str(e)}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Tests completed: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed == 0:
        print("\n✓ All tests passed!")
    else:
        print(f"\n✗ {failed} test(s) failed")
    
    return failed == 0


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

