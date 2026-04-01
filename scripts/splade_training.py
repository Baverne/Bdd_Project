"""
SPLADE training using synthetic triplets with Margin Ranking Loss + FLOPS regularization
Trains on triplets extracted from QA pairs to improve medical information retrieval
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
import argparse
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TripletDataset(Dataset):
    """Load triplets from JSONL and retrieve chunk texts"""
    
    def __init__(self, triplet_file, chunks_file):
        self.triplets = []
        self.chunks = {}
        
        # Load all chunks with their indices
        logger.info("Loading chunks...")
        with open(chunks_file, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                chunk = json.loads(line)
                self.chunks[idx] = chunk.get('text', chunk.get('content', ''))
        
        logger.info(f"Loaded {len(self.chunks)} chunks")
        
        # Load triplets
        logger.info("Loading triplets...")
        with open(triplet_file, 'r', encoding='utf-8') as f:
            for line in f:
                triplet = json.loads(line)
                self.triplets.append({
                    'query': triplet['query'],
                    'pos_idx': triplet['positive_doc_idx'],
                    'neg_idx': triplet['negative_doc_idx']
                })
        
        logger.info(f"Loaded {len(self.triplets)} triplets")
    
    def __len__(self):
        return len(self.triplets)
    
    def __getitem__(self, idx):
        triplet = self.triplets[idx]
        return {
            'query': triplet['query'],
            'pos_doc': self.chunks[triplet['pos_idx']],
            'neg_doc': self.chunks[triplet['neg_idx']]
        }


class MarginRankingLoss(nn.Module):
    """Margin Ranking Loss optimized for triplet learning"""
    
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, pos_scores, neg_scores):
        """
        Maximize pos_score - neg_score by margin
        Loss = max(0, margin + neg_score - pos_score)
        """
        loss = torch.clamp(self.margin + neg_scores - pos_scores, min=0.0)
        return loss.mean()


class FLOPSRegularization(nn.Module):
    """Regularize SPLADE to use fewer active dimensions (FLOPS reduction)"""
    
    def __init__(self, lambda_flops=0.1):
        super().__init__()
        self.lambda_flops = lambda_flops
    
    def forward(self, sparse_logits):
        """
        Penalize high activations and encourage sparsity
        sparse_logits shape: (batch_size, vocab_size)
        """
        # Count active dimensions (dimensions with activation > 0)
        # Encourage sparsity by penalizing activations
        return self.lambda_flops * torch.sum(torch.relu(sparse_logits))


class SPLADETrainer:
    """Train SPLADE model on medical triplets"""
    
    def __init__(self, model_name='distilbert-base-uncased', device='cpu'):
        self.device = device
        self.model_name = model_name
        
        try:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.base_model = AutoModel.from_pretrained(model_name).to(device)
        except ImportError:
            logger.error("transformers library required: pip install transformers")
            raise
        
        # Freeze base model, only train projection
        for param in self.base_model.parameters():
            param.requires_grad = False
        
        # SPLADE projection layer: project to vocab size for sparse representation
        hidden_dim = self.base_model.config.hidden_size
        vocab_size = len(self.tokenizer)
        self.projection = nn.Linear(hidden_dim, vocab_size).to(device)
        
        # Loss functions
        self.margin_loss = MarginRankingLoss(margin=1.0)
        self.flops_reg = FLOPSRegularization(lambda_flops=0.1)
        
        # Optimizer (only optimize projection layer)
        self.optimizer = optim.AdamW(
            self.projection.parameters(),
            lr=1e-4,
            weight_decay=0.01
        )
        
        logger.info(f"SPLADE model initialized on {device}")
    
    def get_sparse_representation(self, texts):
        """
        Get sparse representation using max pooling over token activations
        Returns: sparse_logits (batch_size, vocab_size)
        """
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        # Get dense representations
        with torch.no_grad():
            outputs = self.base_model(**inputs)
        
        # Last hidden state: (batch_size, seq_len, hidden_dim)
        last_hidden = outputs.last_hidden_state
        
        # Project to vocabulary: (batch_size, seq_len, vocab_size)
        logits = self.projection(last_hidden)
        
        # ReLU activation
        logits = torch.relu(logits)
        
        # Max pooling over sequence: (batch_size, vocab_size)
        # Keep only maximum activation for each vocabulary dimension
        sparse_logits = torch.max(logits, dim=1)[0]
        
        return sparse_logits
    
    def score(self, texts):
        """Score texts using SPLADE (dot product with itself gives relevance signal)"""
        sparse_repr = self.get_sparse_representation(texts)
        # L2 normalize for fair comparison
        sparse_repr = torch.nn.functional.normalize(sparse_repr, p=2, dim=1)
        return sparse_repr
    
    def compute_triplet_loss(self, query, pos_doc, neg_doc):
        """Compute loss for a triplet"""
        # Get representations
        q_sparse = self.score([query])
        pos_sparse = self.score([pos_doc])
        neg_sparse = self.score([neg_doc])
        
        # Compute dot product scores
        pos_score = torch.sum(q_sparse * pos_sparse)
        neg_score = torch.sum(q_sparse * neg_sparse)
        
        # Margin ranking loss
        loss = self.margin_loss(pos_score.unsqueeze(0), neg_score.unsqueeze(0))
        
        # FLOPS regularization (encourage sparsity)
        flops_loss = self.flops_reg(q_sparse) + self.flops_reg(pos_sparse) + self.flops_reg(neg_sparse)
        
        total_loss = loss + flops_loss
        return total_loss
    
    def train_epoch(self, dataloader):
        """Train for one epoch"""
        self.projection.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc='Training')):
            self.optimizer.zero_grad()
            
            query = batch['query']
            pos_doc = batch['pos_doc']
            neg_doc = batch['neg_doc']
            
            loss = self.compute_triplet_loss(query, pos_doc, neg_doc)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 50 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                logger.info(f"Batch {batch_idx+1}/{len(dataloader)}, Loss: {avg_loss:.4f}")
        
        return total_loss / len(dataloader)
    
    def save_model(self, output_path):
        """Save trained projection layer"""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save projection weights
        torch.save({
            'projection_state': self.projection.state_dict(),
            'vocab_size': len(self.tokenizer),
            'hidden_dim': self.base_model.config.hidden_size,
            'model_name': self.model_name
        }, output_path / 'splade_checkpoint.pt')
        
        logger.info(f"Model saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train SPLADE on medical triplets')
    parser.add_argument('--triplet-file', default='outputs/rag/training_triplets_qwen_1000_exact.jsonl',
                        help='Path to triplet JSONL file')
    parser.add_argument('--chunks-file', default='outputs/rag/chunks.jsonl',
                        help='Path to chunks JSONL file')
    parser.add_argument('--output-dir', default='outputs/rag/splade_model',
                        help='Directory to save trained model')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size for training (reduce if memory issues)')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--device', default='cpu',
                        help='Device to use (cpu or cuda)')
    parser.add_argument('--model-name', default='distilbert-base-uncased',
                        help='HuggingFace model name')
    
    args = parser.parse_args()
    
    # Check if GPU available
    device = 'cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load dataset
    dataset = TripletDataset(args.triplet_file, args.chunks_file)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Initialize trainer
    trainer = SPLADETrainer(model_name=args.model_name, device=device)
    
    # Training loop
    logger.info(f"Starting training for {args.epochs} epochs")
    start_time = datetime.now()
    
    for epoch in range(args.epochs):
        logger.info(f"\n=== Epoch {epoch+1}/{args.epochs} ===")
        avg_loss = trainer.train_epoch(dataloader)
        logger.info(f"Epoch {epoch+1} completed - Avg Loss: {avg_loss:.4f}")
    
    elapsed = datetime.now() - start_time
    logger.info(f"\nTraining completed in {elapsed}")
    
    # Save model
    trainer.save_model(args.output_dir)


if __name__ == '__main__':
    main()
