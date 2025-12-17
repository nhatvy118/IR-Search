# GenRT: List-aware Reranking-Truncation Joint Model

Implementation of the paper: **"List-aware Reranking-Truncation Joint Model for Search and Retrieval-augmented Generation"** (WWW '24)

## Overview

GenRT is a joint model that performs reranking and truncation concurrently for information retrieval tasks. Unlike previous methods that treat these as separate tasks, GenRT uses a generative encoder-decoder architecture to jointly optimize both tasks.

### Key Features

- **Joint Modeling**: Performs reranking and truncation simultaneously
- **Encoder-Decoder Architecture**: Uses Transformer-based encoder-decoder for generation
- **List-aware**: Captures list-level contextual features through self-attention
- **End-to-end Training**: Optimizes both tasks together with combined loss functions

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Training

```bash
# Using synthetic data (for testing)
python genrt/train.py --use_synthetic --num_samples 1000 --list_len 50

# Using real learning-to-rank data
python genrt/train.py \
    --train_file data/train.txt \
    --val_file data/val.txt \
    --feature_dim 136 \
    --max_list_len 100 \
    --batch_size 32 \
    --epochs 10 \
    --lr 1e-4
```

### Inference

```python
from genrt import GenRT, rerank_and_truncate
import torch

# Load model
model = GenRT(d_model=512, nhead=8, max_list_len=100)
model.load_state_dict(torch.load('checkpoints/best_model.pt'))

# Prepare data
query_emb = torch.randn(512)  # Query embedding
doc_embs = torch.randn(50, 512)  # Document embeddings

# Perform reranking and truncation
reranked_indices, truncation_point, reranked_docs = rerank_and_truncate(
    model, query_emb, doc_embs
)

print(f"Reranked order: {reranked_indices}")
print(f"Truncation point: {truncation_point}")
```

## Model Architecture

### Encoder
- Encodes query and document list using Transformer encoder
- Captures list-level contextual features through self-attention

### Decoder
- Generates reranked order step-by-step
- Simultaneously predicts truncation point at each step
- Uses Transformer decoder with cross-attention to encoder

### Loss Functions

1. **Self-Attention Loss (L_sa-att)**: Captures list-level contextual features
2. **Step-by-Step Lambda Loss (L_sbs)**: Optimizes ranking quality step-by-step
3. **Truncation Loss**: Optimizes truncation point based on TDCG

## Dataset Format

The model supports standard learning-to-rank format:

```
<relevance> qid:<qid> <feature1>:<value1> <feature2>:<value2> ...
```

Example:
```
4 qid:1 1:0.5 2:0.3 3:0.1 ...
2 qid:1 1:0.4 2:0.2 3:0.2 ...
0 qid:1 1:0.1 2:0.1 3:0.1 ...
```

## Supported Datasets

- MSLR30K (feature_dim=136)
- Yahoo! Learning to Rank (feature_dim=700)
- Istella (feature_dim=201)
- Custom datasets in the same format

## Example Usage

See `example_usage.py` for detailed examples:

```bash
python example_usage.py
```

## Training Parameters

Key parameters for training:

- `--d_model`: Model dimension (default: 512)
- `--nhead`: Number of attention heads (default: 8)
- `--num_encoder_layers`: Number of encoder layers (default: 6)
- `--num_decoder_layers`: Number of decoder layers (default: 6)
- `--lambda_sa_att`: Weight for self-attention loss (default: 1.0)
- `--lambda_sbs`: Weight for step-by-step loss (default: 1.0)
- `--lambda_trunc`: Weight for truncation loss (default: 1.0)

## Evaluation Metrics

- **NDCG@k**: Normalized Discounted Cumulative Gain for reranking
- **TDCG**: Truncated DCG for truncation quality
- **Truncation Accuracy**: Accuracy of predicted truncation points

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@inproceedings{xu2024list,
  title={List-aware Reranking-Truncation Joint Model for Search and Retrieval-augmented Generation},
  author={Xu, Shicheng and Pang, Liang and Xu, Jun and Shen, Huawei and Cheng, Xueqi},
  booktitle={Proceedings of the ACM Web Conference 2024},
  year={2024}
}
```

## License

This implementation is for research purposes. Please refer to the original paper for details.

## Notes

- This is a reference implementation based on the paper
- Some details may differ from the exact implementation in the paper
- For best results, tune hyperparameters on your specific dataset
- The model supports both feature-based and embedding-based inputs

