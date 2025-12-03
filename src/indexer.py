import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TFIDFIndexer:
    def __init__(self, max_features: int = 10000, min_df: int = 2, max_df: float = 0.8):
        """Initialize TF-IDF indexer."""
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            stop_words='english',
            ngram_range=(1, 2)  # Unigrams and bigrams
        )
        self.tfidf_matrix = None
        self.documents = None
        self.feature_names = None
        
    def build_index(self, documents: List[str]) -> np.ndarray:
        """Build TF-IDF index from documents."""
        logger.info(f"Building TF-IDF index for {len(documents)} documents...")
        
        # Fit and transform documents
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        self.documents = documents
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        logger.info(f"Index built. Matrix shape: {self.tfidf_matrix.shape}")
        logger.info(f"Vocabulary size: {len(self.feature_names)}")
        
        return self.tfidf_matrix
    
    def save_index(self, output_dir: str):
        """Save index and vectorizer to disk."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save vectorizer
        vectorizer_path = output_path / "vectorizer.pkl"
        joblib.dump(self.vectorizer, vectorizer_path)
        
        # Save TF-IDF matrix
        matrix_path = output_path / "tfidf_matrix.pkl"
        joblib.dump(self.tfidf_matrix, matrix_path)
        
        # Save feature names
        features_path = output_path / "feature_names.pkl"
        joblib.dump(self.feature_names, features_path)
        
        logger.info(f"Index saved to {output_dir}")
        
    def load_index(self, input_dir: str):
        """Load index from disk."""
        input_path = Path(input_dir)
        
        # Load vectorizer
        vectorizer_path = input_path / "vectorizer.pkl"
        self.vectorizer = joblib.load(vectorizer_path)
        
        # Load TF-IDF matrix
        matrix_path = input_path / "tfidf_matrix.pkl"
        self.tfidf_matrix = joblib.load(matrix_path)
        
        # Load feature names
        features_path = input_path / "feature_names.pkl"
        self.feature_names = joblib.load(features_path)
        
        logger.info(f"Index loaded. Matrix shape: {self.tfidf_matrix.shape}")
        
    def get_top_terms(self, doc_index: int, top_n: int = 10) -> List[Tuple[str, float]]:
        """Get top N terms for a document by TF-IDF score."""
        if self.tfidf_matrix is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        doc_vector = self.tfidf_matrix[doc_index].toarray().flatten()
        top_indices = np.argsort(doc_vector)[-top_n:][::-1]
        
        top_terms = []
        for idx in top_indices:
            if doc_vector[idx] > 0:
                top_terms.append((self.feature_names[idx], doc_vector[idx]))
        
        return top_terms
    
    def get_document_stats(self) -> Dict:
        """Get statistics about the index."""
        if self.tfidf_matrix is None:
            raise ValueError("Index not built.")
        
        stats = {
            "num_documents": self.tfidf_matrix.shape[0],
            "num_features": self.tfidf_matrix.shape[1],
            "matrix_density": self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1]),
            "average_nonzero_per_doc": self.tfidf_matrix.nnz / self.tfidf_matrix.shape[0]
        }
        
        return stats

def main():
    parser = argparse.ArgumentParser(description="TF-IDF Index Builder")
    parser.add_argument('--data', type=str, required=True, help='Processed data pickle file')
    parser.add_argument('--model', type=str, required=True, help='Output directory for model files')
    parser.add_argument('--max_features', type=int, default=10000, help='Maximum number of features')
    parser.add_argument('--min_df', type=int, default=2, help='Minimum document frequency')
    parser.add_argument('--max_df', type=float, default=0.8, help='Maximum document frequency')
    
    args = parser.parse_args()
    
    # Load processed data
    logger.info(f"Loading processed data from {args.data}")
    with open(args.data, 'rb') as f:
        processed_df = pickle.load(f)
    
    # Initialize indexer
    indexer = TFIDFIndexer(
        max_features=args.max_features,
        min_df=args.min_df,
        max_df=args.max_df
    )
    
    # Build index
    documents = processed_df['processed_text'].tolist()
    indexer.build_index(documents)
    
    # Save index
    indexer.save_index(args.model)
    
    # Print statistics
    stats = indexer.get_document_stats()
    print("\n=== Index Statistics ===")
    print(f"Number of documents: {stats['num_documents']}")
    print(f"Number of features: {stats['num_features']}")
    print(f"Matrix density: {stats['matrix_density']:.4%}")
    print(f"Average non-zero terms per document: {stats['average_nonzero_per_doc']:.2f}")
    
    # Show top terms for first few documents
    print("\n=== Top Terms for Sample Documents ===")
    for i in range(min(3, len(documents))):
        heading = processed_df.iloc[i]['Heading'][:50] + "..." if len(processed_df.iloc[i]['Heading']) > 50 else processed_df.iloc[i]['Heading']
        print(f"\nDocument {i}: {heading}")
        top_terms = indexer.get_top_terms(i, top_n=5)
        for term, score in top_terms:
            print(f"  {term}: {score:.4f}")

if __name__ == "__main__":
    main()