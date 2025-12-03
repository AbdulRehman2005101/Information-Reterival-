# fix_encoding.py
import pandas as pd
import chardet
import sys

def detect_encoding(filepath):
    """Detect file encoding."""
    with open(filepath, 'rb') as f:
        raw_data = f.read()
        result = chardet.detect(raw_data)
        return result['encoding'], result['confidence']

def fix_csv_encoding(input_file, output_file):
    """Fix CSV encoding issues."""
    print(f"Detecting encoding for {input_file}...")
    encoding, confidence = detect_encoding(input_file)
    print(f"Detected encoding: {encoding} (confidence: {confidence:.2%})")
    
    # Try to read with detected encoding
    try:
        df = pd.read_csv(input_file, encoding=encoding, on_bad_lines='skip')
        print(f"Successfully read {len(df)} rows")
        
        # Save with UTF-8 encoding
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"Saved fixed file to {output_file}")
        
        # Print sample
        print("\n=== Sample from fixed file ===")
        print(f"Columns: {df.columns.tolist()}")
        if len(df) > 0:
            print(f"First row heading: {df.iloc[0]['Heading'] if 'Heading' in df.columns else 'N/A'}")
            print(f"First row article: {df.iloc[0]['Article'][:100] if 'Article' in df.columns else 'N/A'}...")
        
        return df
    except Exception as e:
        print(f"Error: {e}")
        
        # Try with latin-1 as fallback (handles all byte values)
        try:
            print("Trying latin-1 encoding...")
            df = pd.read_csv(input_file, encoding='latin-1', on_bad_lines='skip')
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"Saved with latin-1 → utf-8 conversion: {output_file}")
            return df
        except Exception as e2:
            print(f"Latin-1 also failed: {e2}")
            return None

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python fix_encoding.py <input_csv> <output_csv>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    fix_csv_encoding(input_file, output_file)