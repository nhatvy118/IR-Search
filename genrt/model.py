"""
GenRT: List-aware Reranking-Truncation Joint Model
Implementation based on the paper:
"List-aware Reranking-Truncation Joint Model for Search and Retrieval-augmented Generation"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer, TransformerDecoder, TransformerDecoderLayer
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class DocumentEncoder(nn.Module):
    """Encoder for encoding query and document list"""
    
    def __init__(self, d_model=512, nhead=8, num_layers=6, dim_feedforward=2048, dropout=0.1):
        super(DocumentEncoder, self).__init__()
        self.d_model = d_model
        
        # Input projection for query and documents
        self.query_proj = nn.Linear(d_model, d_model)
        self.doc_proj = nn.Linear(d_model, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder layers
        encoder_layers = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query_emb, doc_embs):
        """
        Args:
            query_emb: [batch_size, d_model] - query embedding
            doc_embs: [batch_size, list_len, d_model] - document embeddings
        
        Returns:
            encoded: [list_len+1, batch_size, d_model] - encoded sequence (query + docs)
        """
        batch_size = query_emb.size(0)
        list_len = doc_embs.size(1)
        
        # Project query and documents
        query_proj = self.query_proj(query_emb).unsqueeze(0)  # [1, batch_size, d_model]
        doc_proj = self.doc_proj(doc_embs).transpose(0, 1)  # [list_len, batch_size, d_model]
        
        # Concatenate query and documents: [query, doc1, doc2, ...]
        sequence = torch.cat([query_proj, doc_proj], dim=0)  # [list_len+1, batch_size, d_model]
        
        # Add positional encoding
        sequence = self.pos_encoder(sequence)
        sequence = self.dropout(sequence)
        
        # Encode with transformer
        encoded = self.transformer_encoder(sequence)  # [list_len+1, batch_size, d_model]
        
        return encoded


class GenRTDecoder(nn.Module):
    """Decoder for generating reranked order and truncation point"""
    
    def __init__(self, d_model=512, nhead=8, num_layers=6, dim_feedforward=2048, dropout=0.1, max_list_len=100):
        super(GenRTDecoder, self).__init__()
        self.d_model = d_model
        self.max_list_len = max_list_len
        
        # Learnable start token
        self.start_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer decoder layers
        decoder_layers = TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_decoder = TransformerDecoder(decoder_layers, num_layers=num_layers)
        
        # Output projections
        # For reranking: predict which document to select at each step
        self.ranking_head = nn.Linear(d_model, max_list_len)  # Predict document index
        
        # For truncation: predict whether to stop at current position
        self.truncation_head = nn.Linear(d_model, 2)  # [continue, stop]
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, memory, max_steps=None):
        """
        Args:
            memory: [list_len+1, batch_size, d_model] - encoder output
            max_steps: maximum decoding steps (default: list_len)
        
        Returns:
            ranking_logits: [max_steps, batch_size, max_list_len] - logits for document selection
            truncation_logits: [max_steps, batch_size, 2] - logits for stop/continue
        """
        list_len = memory.size(0) - 1  # Exclude query
        batch_size = memory.size(1)
        
        if max_steps is None:
            max_steps = list_len
        
        # Initialize decoder input with start token
        tgt = self.start_token.expand(max_steps, batch_size, -1)  # [max_steps, batch_size, d_model]
        tgt = self.pos_encoder(tgt)
        tgt = self.dropout(tgt)
        
        # Decode
        decoder_output = self.transformer_decoder(tgt, memory)  # [max_steps, batch_size, d_model]
        
        # Predict ranking (which document to select at each step)
        ranking_logits = self.ranking_head(decoder_output)  # [max_steps, batch_size, max_list_len]
        
        # Predict truncation (stop or continue)
        truncation_logits = self.truncation_head(decoder_output)  # [max_steps, batch_size, 2]
        
        return ranking_logits, truncation_logits


class GenRT(nn.Module):
    """GenRT: Reranking-Truncation Joint Model"""
    
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6,
                 dim_feedforward=2048, dropout=0.1, max_list_len=100):
        super(GenRT, self).__init__()
        self.d_model = d_model
        self.max_list_len = max_list_len
        
        # Encoder
        self.encoder = DocumentEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        
        # Decoder
        self.decoder = GenRTDecoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_list_len=max_list_len
        )
    
    def forward(self, query_emb, doc_embs, max_steps=None):
        """
        Args:
            query_emb: [batch_size, d_model] - query embedding
            doc_embs: [batch_size, list_len, d_model] - document embeddings
            max_steps: maximum decoding steps
        
        Returns:
            ranking_logits: [max_steps, batch_size, max_list_len]
            truncation_logits: [max_steps, batch_size, 2]
            encoded: [list_len+1, batch_size, d_model] - for self-attention loss
        """
        # Encode
        encoded = self.encoder(query_emb, doc_embs)
        
        # Decode
        ranking_logits, truncation_logits = self.decoder(encoded, max_steps)
        
        return ranking_logits, truncation_logits, encoded
    
    def encode(self, query_emb, doc_embs):
        """Encode query and documents"""
        return self.encoder(query_emb, doc_embs)
    
    def decode(self, memory, max_steps=None):
        """Decode to get ranking and truncation predictions"""
        return self.decoder(memory, max_steps)

