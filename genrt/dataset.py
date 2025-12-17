"""
Dataset utilities for learning-to-rank datasets
Supports MSLR30K, Yahoo!, Istella formats
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os


class LearningToRankDataset(Dataset):
    """Dataset for learning-to-rank tasks"""
    
    def __init__(self, data_file, max_list_len=100, feature_dim=136):
        """
        Args:
            data_file: path to dataset file
            max_list_len: maximum list length
            feature_dim: dimension of feature vectors
        """
        self.max_list_len = max_list_len
        self.feature_dim = feature_dim
        
        # Load data
        self.queries = []
        self.documents = []
        self.relevance_scores = []
        self.truncation_points = []
        
        self._load_data(data_file)
    
    def _load_data(self, data_file):
        """Load data from file"""
        current_query = None
        current_docs = []
        current_relevances = []
        
        with open(data_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 2:
                    continue
                
                # Parse relevance score (first value)
                relevance = int(parts[0])
                
                # Parse qid (query id)
                qid = None
                for part in parts[1:]:
                    if part.startswith('qid:'):
                        qid = int(part.split(':')[1])
                        break
                
                # Parse features
                features = []
                for part in parts[1:]:
                    if ':' in part and not part.startswith('qid:'):
                        idx, val = part.split(':')
                        features.append(float(val))
                
                # Pad or truncate features
                if len(features) < self.feature_dim:
                    features.extend([0.0] * (self.feature_dim - len(features)))
                else:
                    features = features[:self.feature_dim]
                
                if current_query is None:
                    current_query = qid
                
                if qid == current_query:
                    # Same query, add document
                    current_docs.append(features)
                    current_relevances.append(relevance)
                else:
                    # New query, save previous
                    if current_docs:
                        self._add_query(current_query, current_docs, current_relevances)
                    
                    # Start new query
                    current_query = qid
                    current_docs = [features]
                    current_relevances = [relevance]
            
            # Save last query
            if current_docs:
                self._add_query(current_query, current_docs, current_relevances)
    
    def _add_query(self, qid, docs, relevances):
        """Add a query with its documents"""
        # Truncate or pad to max_list_len
        if len(docs) > self.max_list_len:
            docs = docs[:self.max_list_len]
            relevances = relevances[:self.max_list_len]
        
        # Pad if necessary
        while len(docs) < self.max_list_len:
            docs.append([0.0] * self.feature_dim)
            relevances.append(0)
        
        # Compute truncation point (first position with relevance 0 or lower)
        trunc_point = len([r for r in relevances if r > 0])
        if trunc_point == 0:
            trunc_point = len(relevances) - 1
        
        self.queries.append(qid)
        self.documents.append(docs)
        self.relevance_scores.append(relevances)
        self.truncation_points.append(trunc_point)
    
    def __len__(self):
        return len(self.queries)
    
    def __getitem__(self, idx):
        """
        Returns:
            query_emb: [feature_dim] - query embedding (using average of docs or first doc)
            doc_embs: [list_len, feature_dim] - document embeddings
            relevance_scores: [list_len] - relevance scores
            truncation_point: scalar - truncation point
        """
        docs = np.array(self.documents[idx], dtype=np.float32)
        relevances = np.array(self.relevance_scores[idx], dtype=np.float32)
        
        # For query embedding, use average of top documents or first document
        # In practice, query embedding might come from a separate encoder
        query_emb = np.mean(docs[:min(5, len(docs))], axis=0)
        
        return {
            'query_emb': torch.FloatTensor(query_emb),
            'doc_embs': torch.FloatTensor(docs),
            'relevance_scores': torch.FloatTensor(relevances),
            'truncation_point': torch.LongTensor([self.truncation_points[idx]])[0]
        }


def collate_fn(batch):
    """Collate function for DataLoader"""
    query_embs = torch.stack([item['query_emb'] for item in batch])
    doc_embs = torch.stack([item['doc_embs'] for item in batch])
    relevance_scores = torch.stack([item['relevance_scores'] for item in batch])
    truncation_points = torch.stack([item['truncation_point'] for item in batch])
    
    return {
        'query_emb': query_embs,
        'doc_embs': doc_embs,
        'relevance_scores': relevance_scores,
        'truncation_points': truncation_points
    }


class SyntheticDataset(Dataset):
    """Synthetic dataset for testing"""
    
    def __init__(self, num_samples=1000, list_len=50, feature_dim=512):
        self.num_samples = num_samples
        self.list_len = list_len
        self.feature_dim = feature_dim
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate random query embedding
        query_emb = torch.randn(self.feature_dim)
        
        # Generate document embeddings with some correlation to query
        doc_embs = []
        relevance_scores = []
        
        for i in range(self.list_len):
            # Create document embedding correlated with query
            noise = torch.randn(self.feature_dim) * 0.3
            doc_emb = query_emb + noise
            doc_embs.append(doc_emb)
            
            # Generate relevance score (higher for more similar docs)
            similarity = torch.cosine_similarity(query_emb.unsqueeze(0), doc_emb.unsqueeze(0))
            relevance = int((similarity.item() + 1) * 2)  # Scale to 0-4
            relevance_scores.append(relevance)
        
        # Sort by relevance (descending)
        sorted_indices = torch.argsort(torch.tensor(relevance_scores), descending=True)
        doc_embs = [doc_embs[i] for i in sorted_indices]
        relevance_scores = [relevance_scores[i] for i in sorted_indices]
        
        # Determine truncation point (first position with relevance <= 1)
        trunc_point = self.list_len - 1
        for i, rel in enumerate(relevance_scores):
            if rel <= 1:
                trunc_point = i
                break
        
        return {
            'query_emb': query_emb,
            'doc_embs': torch.stack(doc_embs),
            'relevance_scores': torch.FloatTensor(relevance_scores),
            'truncation_point': torch.LongTensor([trunc_point])[0]
        }

