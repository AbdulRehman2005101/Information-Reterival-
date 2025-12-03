#!/usr/bin/env python3
"""
Complete pipeline for TF-IDF Information Retrieval System
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import subprocess
import pickle

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.preprocessor import TextPreprocessor, load_data
from src.indexer import TFIDFIndexer
from src.searcher import TFIDFSearcher
from src.evaluator import IREvaluator, load_test_queries

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class IRPipeline:
    def __init__(self, data_path: str, output_dir: str = "output"):
        """Initialize IR pipeline."""
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.models_dir = self.output_dir / "models"
        self.results_dir = self.output_dir / "results"
        self.processed_data_path = self.output_dir / "processed_data.pkl"
        
        # Create directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def preprocess(self, use_stemming: bool = True) -> None:
        """Preprocess the data."""
        logger.info("Step 1: Preprocessing data...")
        
        # Load data
        df = load_data(str(self.data_path))
        
        # Initialize preprocessor
        preprocessor = TextPreprocessor(use_stemming=use_stemming)
        
        # Preprocess data
        processed_df = preprocessor.preprocess_dataframe(df)
        
        # Save processed data
        with open(self.processed_data_path, 'wb') as f:
            pickle.dump(processed_df, f)
        
        logger.info(f"Preprocessing complete. Saved to {self.processed_data_path}")
        
        # Print statistics
        print("\n=== Preprocessing Statistics ===")
        print(f"Total documents: {len(processed_df)}")
        print(f"Average document length: {processed_df['doc_length'].mean():.2f} words")
        
        return processed_df
    
    def build_index(self, processed_df, max_features: int = 10000) -> None:
        """Build TF-IDF index."""
        logger.info("Step 2: Building TF-IDF index...")
        
        # Initialize indexer
        indexer = TFIDFIndexer(max_features=max_features)
        
        # Build index
        documents = processed_df['processed_text'].tolist()
        indexer.build_index(documents)
        
        # Save index
        indexer.save_index(str(self.models_dir))
        
        # Print statistics
        stats = indexer.get_document_stats()
        print("\n=== Index Statistics ===")
        print(f"Number of documents: {stats['num_documents']}")
        print(f"Number of features: {stats['num_features']}")
        print(f"Matrix density: {stats['matrix_density']:.4%}")
        
        return indexer
    
    def test_search(self, searcher: TFIDFSearcher, test_queries: list = None) -> None:
        """Test search functionality."""
        logger.info("Step 3: Testing search functionality...")
        
        if test_queries is None:
            test_queries = [
                "oil prices",
                "stock market",
                "China economy",
                "technology innovation"
            ]
        
        print("\n=== Search Test Results ===")
        for query in test_queries:
            results = searcher.search(query, top_k=3)
            print(f"\nQuery: '{query}'")
            for i, result in enumerate(results, 1):
                print(f"  {i}. [Score: {result['score']:.4f}] {result['heading'][:60]}...")
    
    def evaluate(self, searcher: TFIDFSearcher, processed_df) -> None:
        """Evaluate the IR system."""
        logger.info("Step 4: Evaluating system...")
        
        # Create test queries
        test_queries = {
            "oil prices": list(range(0, 10)),  # First 10 documents (adjust as needed)
            "stock market": [5, 12, 15, 18],
            "China economy": [1, 14, 16, 19],
        }
        
        # Initialize evaluator
        evaluator = IREvaluator(searcher, processed_df)
        
        # Run evaluation
        evaluation_results = evaluator.evaluate_batch(test_queries, top_k_values=[5, 10])
        
        # Generate report
        evaluator.generate_report(evaluation_results, str(self.results_dir))
        
        # Print summary
        print("\n=== Evaluation Summary ===")
        for top_k in [5, 10]:
            if top_k in evaluation_results:
                metrics = evaluation_results[top_k]['mean_metrics']
                print(f"\nTop_k = {top_k}:")
                print(f"  Mean Precision@{top_k}: {metrics['mean_precision']:.4f}")
                print(f"  Mean Recall@{top_k}:    {metrics['mean_recall']:.4f}")
    
    def run_complete_pipeline(self, max_features: int = 10000) -> None:
        """Run complete pipeline."""
        logger.info("Starting complete IR pipeline...")
        
        # Step 1: Preprocess
        processed_df = self.preprocess()
        
        # Step 2: Build index
        indexer = self.build_index(processed_df, max_features)
        
        # Step 3: Initialize searcher
        searcher = TFIDFSearcher(str(self.models_dir), processed_df)
        
        # Step 4: Test search
        self.test_search(searcher)
        
        # Step 5: Evaluate
        self.evaluate(searcher, processed_df)
        
        logger.info("Pipeline complete!")
        print(f"\n=== Pipeline Complete ===")
        print(f"Models saved to: {self.models_dir}")
        print(f"Results saved to: {self.results_dir}")
        print(f"Processed data: {self.processed_data_path}")

def main():
    parser = argparse.ArgumentParser(description="TF-IDF IR System Pipeline")
    parser.add_argument('--data', type=str, required=True, help='Input CSV file path')
    parser.add_argument('--output', type=str, default='output', help='Output directory')
    parser.add_argument('--max_features', type=int, default=10000, help='Maximum features for TF-IDF')
    parser.add_argument('--stemming', action='store_true', help='Use stemming in preprocessing')
    
    args = parser.parse_args()
    
    # Run pipeline
    pipeline = IRPipeline(args.data, args.output)
    pipeline.run_complete_pipeline(max_features=args.max_features)

if __name__ == "__main__":
    main()