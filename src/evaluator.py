import pandas as pd
import numpy as np
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import precision_recall_curve, average_precision_score
from src.searcher import TFIDFSearcher
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IREvaluator:
    def __init__(self, searcher: TFIDFSearcher, metadata_df: pd.DataFrame):
        """Initialize IR evaluator."""
        self.searcher = searcher
        self.metadata_df = metadata_df
        
    def evaluate_query(self, query: str, relevant_docs: List[int], top_k: int = 10) -> Dict:
        """Evaluate a single query."""
        # Get search results
        results = self.searcher.search(query, top_k=top_k)
        retrieved_docs = [r['doc_id'] for r in results]
        
        # Calculate metrics
        metrics = self.calculate_metrics(retrieved_docs, relevant_docs, top_k)
        
        return {
            'query': query,
            'retrieved_docs': retrieved_docs,
            'relevant_docs': relevant_docs,
            'metrics': metrics,
            'results': results
        }
    
    def calculate_metrics(self, retrieved: List[int], relevant: List[int], k: int = 10) -> Dict:
        """Calculate IR metrics."""
        retrieved_set = set(retrieved[:k])
        relevant_set = set(relevant)
        
        # True Positives
        tp = len(retrieved_set & relevant_set)
        
        # Precision@k
        precision_at_k = tp / k if k > 0 else 0
        
        # Recall@k
        recall_at_k = tp / len(relevant_set) if len(relevant_set) > 0 else 0
        
        # Average Precision
        ap = self.calculate_average_precision(retrieved, relevant)
        
        # F1 Score
        f1 = 2 * (precision_at_k * recall_at_k) / (precision_at_k + recall_at_k) if (precision_at_k + recall_at_k) > 0 else 0
        
        return {
            'precision@k': precision_at_k,
            'recall@k': recall_at_k,
            'average_precision': ap,
            'f1_score': f1,
            'true_positives': tp,
            'retrieved_count': len(retrieved_set),
            'relevant_count': len(relevant_set)
        }
    
    def calculate_average_precision(self, retrieved: List[int], relevant: List[int]) -> float:
        """Calculate Average Precision (AP)."""
        relevant_set = set(relevant)
        precision_values = []
        tp = 0
        
        for i, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant_set:
                tp += 1
                precision_values.append(tp / i)
        
        if not precision_values:
            return 0.0
        
        return sum(precision_values) / len(relevant_set) if relevant_set else 0.0
    
    def evaluate_batch(self, test_queries: Dict[str, List[int]], top_k_values: List[int] = [5, 10, 20]) -> Dict:
        """Evaluate multiple queries."""
        evaluation_results = {}
        
        for top_k in top_k_values:
            logger.info(f"Evaluating with top_k={top_k}")
            query_results = {}
            
            for query, relevant_docs in test_queries.items():
                result = self.evaluate_query(query, relevant_docs, top_k)
                query_results[query] = result
            
            # Calculate mean metrics
            metrics_list = [r['metrics'] for r in query_results.values()]
            mean_metrics = {
                'mean_precision': np.mean([m['precision@k'] for m in metrics_list]),
                'mean_recall': np.mean([m['recall@k'] for m in metrics_list]),
                'mean_average_precision': np.mean([m['average_precision'] for m in metrics_list]),
                'mean_f1': np.mean([m['f1_score'] for m in metrics_list])
            }
            
            evaluation_results[top_k] = {
                'query_results': query_results,
                'mean_metrics': mean_metrics
            }
        
        return evaluation_results
    
    def generate_report(self, evaluation_results: Dict, output_dir: str):
        """Generate evaluation report and plots."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate summary dataframe
        summary_data = []
        for top_k, results in evaluation_results.items():
            for query, query_result in results['query_results'].items():
                metrics = query_result['metrics']
                summary_data.append({
                    'top_k': top_k,
                    'query': query,
                    'precision': metrics['precision@k'],
                    'recall': metrics['recall@k'],
                    'average_precision': metrics['average_precision'],
                    'f1_score': metrics['f1_score']
                })
        
        summary_df = pd.DataFrame(summary_data)
        
        # Save summary to CSV
        csv_path = output_path / "evaluation_summary.csv"
        summary_df.to_csv(csv_path, index=False)
        logger.info(f"Summary saved to {csv_path}")
        
        # Generate plots
        self.generate_plots(summary_df, output_path)
        
        # Generate detailed report
        self.generate_detailed_report(evaluation_results, output_path)
        
        return summary_df
    
    def generate_plots(self, summary_df: pd.DataFrame, output_path: Path):
        """Generate evaluation plots."""
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Precision@k across different k values
        precision_by_k = summary_df.groupby('top_k')['precision'].mean()
        axes[0, 0].plot(precision_by_k.index, precision_by_k.values, marker='o', linewidth=2)
        axes[0, 0].set_title('Precision@k vs. k', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('k (Number of documents retrieved)', fontsize=12)
        axes[0, 0].set_ylabel('Precision', fontsize=12)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Recall@k across different k values
        recall_by_k = summary_df.groupby('top_k')['recall'].mean()
        axes[0, 1].plot(recall_by_k.index, recall_by_k.values, marker='s', linewidth=2, color='orange')
        axes[0, 1].set_title('Recall@k vs. k', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('k (Number of documents retrieved)', fontsize=12)
        axes[0, 1].set_ylabel('Recall', fontsize=12)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Query-wise performance
        query_performance = summary_df[summary_df['top_k'] == 10].set_index('query')[['precision', 'recall']]
        query_performance.plot(kind='bar', ax=axes[1, 0], width=0.8)
        axes[1, 0].set_title('Query-wise Performance (k=10)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Query', fontsize=12)
        axes[1, 0].set_ylabel('Score', fontsize=12)
        axes[1, 0].legend(loc='upper right')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 4: Precision-Recall curve
        precision_values = []
        recall_values = []
        for top_k in [5, 10, 20]:
            subset = summary_df[summary_df['top_k'] == top_k]
            precision_values.append(subset['precision'].mean())
            recall_values.append(subset['recall'].mean())
        
        axes[1, 1].plot(recall_values, precision_values, marker='^', linewidth=2, color='green', markersize=10)
        axes[1, 1].set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Recall', fontsize=12)
        axes[1, 1].set_ylabel('Precision', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add data labels
        for i, (recall, precision) in enumerate(zip(recall_values, precision_values)):
            axes[1, 1].annotate(f'k={[5,10,20][i]}', (recall, precision), 
                               xytext=(10, 10), textcoords='offset points')
        
        plt.tight_layout()
        
        # Save plots
        plot_path = output_path / "evaluation_plots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Plots saved to {plot_path}")
    
    def generate_detailed_report(self, evaluation_results: Dict, output_path: Path):
        """Generate detailed evaluation report."""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("TF-IDF INFORMATION RETRIEVAL SYSTEM EVALUATION REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        for top_k, results in evaluation_results.items():
            report_lines.append(f"\n{'='*60}")
            report_lines.append(f"EVALUATION FOR top_k = {top_k}")
            report_lines.append(f"{'='*60}\n")
            
            mean_metrics = results['mean_metrics']
            report_lines.append("MEAN METRICS:")
            report_lines.append(f"  Mean Precision@{top_k}: {mean_metrics['mean_precision']:.4f}")
            report_lines.append(f"  Mean Recall@{top_k}:    {mean_metrics['mean_recall']:.4f}")
            report_lines.append(f"  Mean Average Precision: {mean_metrics['mean_average_precision']:.4f}")
            report_lines.append(f"  Mean F1 Score:          {mean_metrics['mean_f1']:.4f}\n")
            
            report_lines.append("QUERY-WISE RESULTS:")
            for query, query_result in results['query_results'].items():
                metrics = query_result['metrics']
                report_lines.append(f"\n  Query: '{query}'")
                report_lines.append(f"    Precision@{top_k}: {metrics['precision@k']:.4f}")
                report_lines.append(f"    Recall@{top_k}:    {metrics['recall@k']:.4f}")
                report_lines.append(f"    Average Precision: {metrics['average_precision']:.4f}")
                report_lines.append(f"    F1 Score:          {metrics['f1_score']:.4f}")
                report_lines.append(f"    Retrieved: {len(query_result['retrieved_docs'])} documents")
                report_lines.append(f"    Relevant:  {len(query_result['relevant_docs'])} documents")
        
        # Add summary table
        report_lines.append(f"\n{'='*80}")
        report_lines.append("SUMMARY TABLE")
        report_lines.append(f"{'='*80}\n")
        
        summary_table = []
        for top_k in sorted(evaluation_results.keys()):
            metrics = evaluation_results[top_k]['mean_metrics']
            summary_table.append([
                top_k,
                f"{metrics['mean_precision']:.4f}",
                f"{metrics['mean_recall']:.4f}",
                f"{metrics['mean_average_precision']:.4f}",
                f"{metrics['mean_f1']:.4f}"
            ])
        
        headers = ["top_k", "Mean P@k", "Mean R@k", "Mean AP", "Mean F1"]
        report_lines.append("  " + " | ".join(headers))
        report_lines.append("  " + "-" * 60)
        for row in summary_table:
            report_lines.append("  " + " | ".join(row))
        
        # Save report
        report_path = output_path / "evaluation_report.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        logger.info(f"Detailed report saved to {report_path}")

def load_test_queries(filepath: str) -> Dict[str, List[int]]:
    """Load test queries with relevant documents."""
    # This is a simplified version. In practice, you'd have a proper test set.
    # For now, we'll create some test queries based on the data
    test_queries = {
        "oil prices": [0, 1, 3, 4, 5, 6, 7, 8, 9, 10],  # Documents about oil
        "stock market": [5, 12, 15, 18, 20],  # Documents about stocks
        "China economy": [1, 14, 16, 19, 21, 22],  # Documents about China
        "technology companies": [12, 13, 14, 16],  # Tech-related documents
        "trade agreements": [17, 19, 21, 23, 25]  # Trade-related documents
    }
    
    # Save test queries for reproducibility
    output_path = Path(filepath).parent / "test_queries.json"
    with open(output_path, 'w') as f:
        json.dump(test_queries, f, indent=2)
    
    return test_queries

def main():
    parser = argparse.ArgumentParser(description="IR System Evaluator")
    parser.add_argument('--model', type=str, default='models', help='Model directory')
    parser.add_argument('--data', type=str, required=True, help='Processed data pickle file')
    parser.add_argument('--queries', type=str, default='data/queries/test_queries.json', help='Test queries file')
    parser.add_argument('--output', type=str, default='results/evaluation', help='Output directory')
    parser.add_argument('--top_k_values', type=int, nargs='+', default=[5, 10, 20], help='Values of k to evaluate')
    
    args = parser.parse_args()
    
    # Load metadata
    logger.info(f"Loading metadata from {args.data}")
    with open(args.data, 'rb') as f:
        metadata_df = pickle.load(f)
    
    # Load or create test queries
    if Path(args.queries).exists():
        with open(args.queries, 'r') as f:
            test_queries = json.load(f)
    else:
        logger.info("Creating test queries...")
        test_queries = load_test_queries(args.queries)
    
    # Initialize searcher
    from src.searcher import TFIDFSearcher
    searcher = TFIDFSearcher(args.model, metadata_df)
    
    # Initialize evaluator
    evaluator = IREvaluator(searcher, metadata_df)
    
    # Run evaluation
    logger.info(f"Running evaluation with {len(test_queries)} test queries")
    evaluation_results = evaluator.evaluate_batch(test_queries, args.top_k_values)
    
    # Generate report
    summary_df = evaluator.generate_report(evaluation_results, args.output)
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    
    for top_k in args.top_k_values:
        if top_k in evaluation_results:
            metrics = evaluation_results[top_k]['mean_metrics']
            print(f"\nTop_k = {top_k}:")
            print(f"  Mean Precision@{top_k}: {metrics['mean_precision']:.4f}")
            print(f"  Mean Recall@{top_k}:    {metrics['mean_recall']:.4f}")
            print(f"  Mean Average Precision: {metrics['mean_average_precision']:.4f}")
            print(f"  Mean F1 Score:          {metrics['mean_f1']:.4f}")

if __name__ == "__main__":
    main()