# GenRT Implementation Summary

## Tổng quan Implementation

Đây là implementation của paper **"List-aware Reranking-Truncation Joint Model for Search and Retrieval-augmented Generation"** (WWW '24).

## Cấu trúc Code

```
genrt/
├── __init__.py          # Package initialization
├── model.py             # GenRT model architecture (Encoder-Decoder)
├── losses.py            # Loss functions (L_sa-att, L_sbs, Truncation loss)
├── dataset.py           # Dataset utilities (LearningToRankDataset, SyntheticDataset)
├── train.py             # Training script
└── inference.py         # Inference utilities
```

## Các Thành Phần Chính

### 1. Model Architecture (`model.py`)

#### DocumentEncoder
- **Chức năng**: Encode query và danh sách documents
- **Kiến trúc**: Transformer Encoder với positional encoding
- **Input**: 
  - `query_emb`: [batch_size, d_model]
  - `doc_embs`: [batch_size, list_len, d_model]
- **Output**: `encoded`: [list_len+1, batch_size, d_model] (query + docs)

#### GenRTDecoder
- **Chức năng**: Generate reranked order và truncation point
- **Kiến trúc**: Transformer Decoder với cross-attention
- **Output**:
  - `ranking_logits`: [max_steps, batch_size, max_list_len] - logits cho document selection
  - `truncation_logits`: [max_steps, batch_size, 2] - logits cho stop/continue

#### GenRT (Main Model)
- Kết hợp Encoder và Decoder
- Thực hiện reranking và truncation đồng thời

### 2. Loss Functions (`losses.py`)

#### SelfAttentionLoss (L_sa-att)
- **Mục đích**: Capture list-level contextual features
- **Cách hoạt động**: 
  - Tính self-attention trên document encodings
  - Khuyến khích attended representation align với relevance-weighted original
- **Công thức**: MSE loss giữa attended và original representations (weighted by relevance)

#### StepByStepLambdaLoss (L_sbs)
- **Mục đích**: Optimize ranking quality step-by-step
- **Cách hoạt động**:
  - Xét từng cặp documents tại các steps khác nhau
  - Tính ΔNDCG nếu swap positions
  - Weighted pairwise loss với lambda weights
- **Công thức**: Σ(ΔNDCG × log(1 + exp(s_t_f - s_t_b)))

#### TruncationLoss
- **Mục đích**: Optimize truncation point
- **Cách hoạt động**:
  - Classification loss: predict stop/continue tại mỗi step
  - TDCG loss: khuyến khích DCG tại predicted truncation point gần với true DCG
- **Công thức**: CrossEntropy + MSE(TDCG_pred, TDCG_true)

#### GenRTLoss (Combined)
- Kết hợp 3 losses với weights:
  - `lambda_sa_att * L_sa-att`
  - `lambda_sbs * L_sbs`
  - `lambda_trunc * L_trunc`

### 3. Dataset (`dataset.py`)

#### LearningToRankDataset
- Load data từ file format chuẩn learning-to-rank
- Format: `<relevance> qid:<qid> <feature1>:<value1> ...`
- Hỗ trợ: MSLR30K, Yahoo!, Istella

#### SyntheticDataset
- Tạo synthetic data cho testing
- Generate query và documents với correlation
- Relevance scores dựa trên cosine similarity

### 4. Training (`train.py`)

- Training loop với joint optimization
- Evaluation metrics: NDCG@k, TDCG
- Checkpoint saving
- Support cả synthetic và real data

### 5. Inference (`inference.py`)

#### rerank_and_truncate()
- Thực hiện reranking và truncation cho single query
- Returns: reranked indices, truncation point, reranked documents

#### batch_rerank_and_truncate()
- Batch inference cho multiple queries

#### compute_metrics()
- Tính NDCG@k, TDCG, truncation accuracy

## Cách Sử Dụng

### Training

```bash
# Synthetic data (testing)
python genrt/train.py --use_synthetic --num_samples 1000 --list_len 50

# Real data
python genrt/train.py \
    --train_file data/train.txt \
    --val_file data/val.txt \
    --feature_dim 136 \
    --max_list_len 100 \
    --batch_size 32 \
    --epochs 10
```

### Inference

```python
from genrt import GenRT, rerank_and_truncate
import torch

# Load model
model = GenRT(d_model=512, nhead=8, max_list_len=100)
model.load_state_dict(torch.load('checkpoints/best_model.pt'))

# Rerank and truncate
query_emb = torch.randn(512)
doc_embs = torch.randn(50, 512)
reranked_indices, trunc_point, docs = rerank_and_truncate(
    model, query_emb, doc_embs
)
```

## Điểm Khác Biệt với Paper

1. **Decoder Architecture**: Paper không mô tả chi tiết decoder, implementation dùng Transformer decoder chuẩn
2. **Step-by-step Lambda Loss**: Simplified version, paper có thể có implementation phức tạp hơn
3. **Truncation Prediction**: Dùng softmax trên stop/continue logits, có thể cải thiện với attention mechanism

## Cải Thiện Có Thể Thực Hiện

1. **Better Decoding Strategy**: 
   - Implement proper autoregressive decoding
   - Use beam search cho ranking generation

2. **Improved Loss Functions**:
   - Fine-tune self-attention loss computation
   - Implement full lambda loss với proper NDCG computation

3. **Efficiency**:
   - Optimize batch processing
   - Add caching mechanisms

4. **Evaluation**:
   - Add more metrics (MRR, MAP, etc.)
   - Better TDCG computation

## Testing

Chạy test script:

```bash
python3 test_genrt.py
```

Tất cả tests đã pass:
- ✓ Model forward pass
- ✓ Loss computation
- ✓ Training step
- ✓ Inference
- ✓ Dataset loading

## Dependencies

- torch >= 1.9.0
- numpy >= 1.21.0
- tqdm >= 4.62.0

## Notes

- Implementation này là reference implementation dựa trên paper
- Một số chi tiết có thể khác với implementation chính xác trong paper
- Cần tune hyperparameters cho dataset cụ thể
- Model hỗ trợ cả feature-based và embedding-based inputs

