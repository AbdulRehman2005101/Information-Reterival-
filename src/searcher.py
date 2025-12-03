import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import logging
import json
from pathlib import Path
from typing import List, Dict, Tuple, Any
import joblib
from datetime import datetime
from src.preprocessor import TextPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TFIDFSearcher:
    def __init__(self, index_dir: str, metadata_df: pd.DataFrame = None):
        """Initialize TF-IDF searcher."""
        self.index_dir = Path(index_dir)
        self.metadata_df = metadata_df
        self.vectorizer = None
        self.tfidf_matrix = None
        self.feature_names = None
        self.preprocessor = TextPreprocessor()
        
        self.load_index()
        
    def load_index(self):
        """Load TF-IDF index from disk."""
        logger.info(f"Loading index from {self.index_dir}")
        
        # Load vectorizer
        vectorizer_path = self.index_dir / "vectorizer.pkl"
        self.vectorizer = joblib.load(vectorizer_path)
        
        # Load TF-IDF matrix
        matrix_path = self.index_dir / "tfidf_matrix.pkl"
        self.tfidf_matrix = joblib.load(matrix_path)
        
        # Load feature names
        features_path = self.index_dir / "feature_names.pkl"
        self.feature_names = joblib.load(features_path)
        
        logger.info(f"Index loaded. Matrix shape: {self.tfidf_matrix.shape}")
        
    def preprocess_query(self, query: str) -> str:
        """Preprocess query text."""
        return self.preprocessor.preprocess_document(query)
    
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search documents using TF-IDF cosine similarity."""
        # Preprocess query
        processed_query = self.preprocess_query(query)
        
        # Transform query to TF-IDF vector
        query_vector = self.vectorizer.transform([processed_query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get top K results
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Prepare results
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                result = {
                    'doc_id': idx,
                    'score': float(similarities[idx]),
                    'heading': self.metadata_df.iloc[idx]['Heading'] if self.metadata_df is not None else f"Document {idx}",
                    'date': self.metadata_df.iloc[idx]['Date'] if self.metadata_df is not None else None,
                    'snippet': self.get_snippet(idx, query),
                    'article_preview': self.metadata_df.iloc[idx]['Article'][:200] + "..." if self.metadata_df is not None else ""
                }
                results.append(result)
        
        return results
    
    def get_snippet(self, doc_id: int, query: str, snippet_length: int = 150) -> str:
        """Generate a text snippet containing query terms."""
        if self.metadata_df is None:
            return ""
        
        text = self.metadata_df.iloc[doc_id]['Article']
        query_terms = query.lower().split()
        
        # Find first occurrence of any query term
        for term in query_terms:
            if len(term) > 3:  # Only consider meaningful terms
                idx = text.lower().find(term)
                if idx != -1:
                    start = max(0, idx - snippet_length//2)
                    end = min(len(text), idx + snippet_length//2)
                    snippet = text[start:end]
                    if start > 0:
                        snippet = "..." + snippet
                    if end < len(text):
                        snippet = snippet + "..."
                    return snippet
        
        # If no query term found, return beginning
        return text[:snippet_length] + "..."
    
    def explain_score(self, query: str, doc_id: int, top_terms: int = 5) -> Dict:
        """Explain why a document received its score."""
        processed_query = self.preprocess_query(query)
        query_vector = self.vectorizer.transform([processed_query])
        
        # Get document vector
        doc_vector = self.tfidf_matrix[doc_id].toarray().flatten()
        query_vec = query_vector.toarray().flatten()
        
        # Calculate contribution of each term
        contributions = []
        for i, feature in enumerate(self.feature_names):
            if query_vec[i] > 0 and doc_vector[i] > 0:
                contributions.append({
                    'term': feature,
                    'query_tfidf': query_vec[i],
                    'doc_tfidf': doc_vector[i],
                    'product': query_vec[i] * doc_vector[i]
                })
        
        # Sort by contribution
        contributions.sort(key=lambda x: x['product'], reverse=True)
        
        return {
            'doc_id': doc_id,
            'total_score': float(cosine_similarity(query_vector, self.tfidf_matrix[doc_id].reshape(1, -1))[0][0]),
            'top_contributing_terms': contributions[:top_terms]
        }
    
    def batch_search(self, queries: List[str], top_k: int = 10) -> Dict[str, List[Dict]]:
        """Search multiple queries at once."""
        results = {}
        for query in queries:
            results[query] = self.search(query, top_k)
        return results

def save_results(results: List[Dict], query: str, output_dir: str):
    """Save search results to JSON file."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    query_slug = query.replace(" ", "_").lower()[:50]
    filename = f"results_{query_slug}_{timestamp}.json"
    
    filepath = output_path / filename
    
    with open(filepath, 'w') as f:
        json.dump({
            'query': query,
            'timestamp': timestamp,
            'num_results': len(results),
            'results': results
        }, f, indent=2)
    
    logger.info(f"Results saved to {filepath}")
    return filepath

def main():
    parser = argparse.ArgumentParser(description="TF-IDF Search Engine")
    parser.add_argument('--query', type=str, required=True, help='Search query')
    parser.add_argument('--model', type=str, default='models', help='Model directory')
    parser.add_argument('--data', type=str, required=True, help='Processed data pickle file')
    parser.add_argument('--top_k', type=int, default=10, help='Number of results to return')
    parser.add_argument('--output', type=str, default='results/query_results', help='Output directory for results')
    parser.add_argument('--explain', action='store_true', help='Explain scoring for top result')
    
    args = parser.parse_args()
    
    # Load metadata
    logger.info(f"Loading metadata from {args.data}")
    with open(args.data, 'rb') as f:
        metadata_df = pickle.load(f)
    
    # Initialize searcher
    searcher = TFIDFSearcher(args.model, metadata_df)
    
    # Perform search
    logger.info(f"Searching for: '{args.query}'")
    results = searcher.search(args.query, args.top_k)
    
    # Print results
    print(f"\n=== Search Results for: '{args.query}' ===")
    print(f"Found {len(results)} relevant documents\n")
    
    for i, result in enumerate(results, 1):
        print(f"{i}. [Score: {result['score']:.4f}] {result['heading']}")
        print(f"   Date: {result['date']}")
        print(f"   Snippet: {result['snippet']}")
        print()
    
    # Explain scoring if requested
    if args.explain and results:
        explanation = searcher.explain_score(args.query, results[0]['doc_id'])
        print("\n=== Scoring Explanation for Top Result ===")
        print(f"Document ID: {explanation['doc_id']}")
        print(f"Total Score: {explanation['total_score']:.4f}")
        print("\nTop Contributing Terms:")
        for term_info in explanation['top_contributing_terms']:
            print(f"  '{term_info['term']}': query_tfidf={term_info['query_tfidf']:.4f}, "
                  f"doc_tfidf={term_info['doc_tfidf']:.4f}, "
                  f"product={term_info['product']:.6f}")
    
    # Save results
    save_results(results, args.query, args.output)

if __name__ == "__main__":
    main()