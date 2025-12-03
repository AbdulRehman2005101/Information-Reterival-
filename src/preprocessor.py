import pandas as pd
import numpy as np
import re
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import nltk
from tqdm import tqdm
import pickle
import argparse
from typing import List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextPreprocessor:
    def __init__(self, use_stemming=True, use_lemmatization=False):
        """Initialize text preprocessor with NLTK tools."""
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer() if use_stemming else None
        self.lemmatizer = WordNetLemmatizer() if use_lemmatization else None
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S*@\S*\s?', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from token list."""
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """Apply stemming to tokens."""
        if self.stemmer:
            return [self.stemmer.stem(token) for token in tokens]
        return tokens
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Apply lemmatization to tokens."""
        if self.lemmatizer:
            return [self.lemmatizer.lemmatize(token) for token in tokens]
        return tokens
    
    def preprocess_document(self, text: str) -> str:
        """Complete preprocessing pipeline for a single document."""
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned_text)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Apply stemming or lemmatization
        if self.stemmer:
            tokens = self.stem_tokens(tokens)
        elif self.lemmatizer:
            tokens = self.lemmatize_tokens(tokens)
        
        # Join tokens back to string
        return ' '.join(tokens)
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str = 'Article') -> pd.DataFrame:
        """Preprocess all documents in a dataframe."""
        logger.info(f"Preprocessing {len(df)} documents...")
        
        processed_docs = []
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            processed_text = self.preprocess_document(row[text_column])
            processed_docs.append(processed_text)
        
        df['processed_text'] = processed_docs
        df['doc_length'] = df['processed_text'].apply(lambda x: len(x.split()))
        
        logger.info(f"Preprocessing complete. Average document length: {df['doc_length'].mean():.2f} words")
        return df

def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV data with encoding detection."""
    logger.info(f"Loading data from {filepath}")
    
    # Try different encodings
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16']
    
    for encoding in encodings:
        try:
            df = pd.read_csv(filepath, encoding=encoding, on_bad_lines='skip')
            logger.info(f"Successfully loaded with {encoding} encoding")
            logger.info(f"Loaded {len(df)} documents")
            logger.info(f"Columns: {df.columns.tolist()}")
            
            # Show sample
            print("\n=== Sample Data ===")
            print(f"First row heading: {df.iloc[0]['Heading'] if 'Heading' in df.columns else 'N/A'}")
            print(f"First row article preview: {df.iloc[0]['Article'][:100] if 'Article' in df.columns else 'N/A'}...")
            
            return df
        except UnicodeDecodeError:
            logger.warning(f"Failed with {encoding} encoding, trying next...")
            continue
        except Exception as e:
            logger.error(f"Error with {encoding} encoding: {str(e)}")
            continue
    
    # If all encodings fail, try with error handling
    logger.warning("All encodings failed, trying with error handling...")
    try:
        df = pd.read_csv(filepath, encoding='utf-8', errors='replace', on_bad_lines='skip')
        logger.info(f"Loaded with error replacement: {len(df)} documents")
        return df
    except Exception as e:
        logger.error(f"Final attempt failed: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Text Preprocessing for IR System")
    parser.add_argument('--input', type=str, required=True, help='Input CSV file path')
    parser.add_argument('--output', type=str, required=True, help='Output pickle file path')
    parser.add_argument('--text_column', type=str, default='Article', help='Column containing text')
    parser.add_argument('--stemming', action='store_true', help='Use stemming')
    parser.add_argument('--lemmatization', action='store_true', help='Use lemmatization')
    
    args = parser.parse_args()
    
    # Load data
    df = load_data(args.input)
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor(
        use_stemming=args.stemming,
        use_lemmatization=args.lemmatization
    )
    
    # Preprocess data
    processed_df = preprocessor.preprocess_dataframe(df, args.text_column)
    
    # Save processed data
    with open(args.output, 'wb') as f:
        pickle.dump(processed_df, f)
    
    logger.info(f"Processed data saved to {args.output}")
    
    # Print statistics
    print("\n=== Preprocessing Statistics ===")
    print(f"Total documents: {len(processed_df)}")
    print(f"Average document length: {processed_df['doc_length'].mean():.2f} words")
    print(f"Vocabulary size (approx): {len(set(' '.join(processed_df['processed_text']).split()))}")

if __name__ == "__main__":
    main()