#!/usr/bin/env python3
"""
Test script for enhanced text preprocessor
"""

import json
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_text_preprocessor import EnhancedTextPreprocessor, enhanced_clean_text

def test_preprocessor():
    """Test the enhanced text preprocessor with sample bug reports"""
    
    # Sample bug report texts (similar to what you might have in your data)
    sample_texts = [
        # Sample 1: Java exception with stack trace
        """
        Bug: NullPointerException in Spark SQL
        Description: When running query with GROUP BY, getting NPE in org.apache.spark.sql.execution.aggregate.HashAggregateExec.execute()
        Stack trace: at org.apache.spark.sql.execution.aggregate.HashAggregateExec.execute(HashAggregateExec.scala:123)
        Version: 2.4.0
        Component: SQL
        """,
        
        # Sample 2: Python error with code
        """
        Bug: TypeError in PySpark DataFrame operations
        Description: def process_data(df): return df.groupBy("col").agg({"val": "sum"})
        Error: TypeError: 'DataFrame' object is not callable
        Version: 2.3.0
        Component: PySpark
        """,
        
        # Sample 3: General bug description
        """
        Bug: Memory leak in Spark Core
        Description: After running multiple jobs, memory usage keeps increasing and never gets released.
        This causes OutOfMemoryError after several hours of operation.
        Version: 2.2.1
        Component: Spark Core
        """,
        
        # Sample 4: Code-heavy description
        """
        Bug: Incorrect result in SQL join
        Description: 
        SELECT a.id, b.name 
        FROM table1 a 
        JOIN table2 b ON a.id = b.id 
        WHERE a.status = 'active'
        
        Returns wrong results when table2 has duplicate ids.
        Version: 2.1.0
        Component: SQL
        """
    ]
    
    # Initialize preprocessor with default settings
    preprocessor = EnhancedTextPreprocessor(
        use_stopwords=True,
        use_stemming=False,
        use_lemmatization=True,
        clean_code_patterns=True
    )
    
    print("=" * 80)
    print("Enhanced Text Preprocessor Test")
    print("=" * 80)
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n--- Sample {i} ---")
        print("Original text:")
        print(text.strip())
        print("\nCleaned text:")
        cleaned = preprocessor.clean_text(text)
        print(cleaned)
        print("\n" + "-" * 40)
    
    # Test TF-IDF specific preprocessing
    print("\n" + "=" * 80)
    print("TF-IDF Specific Preprocessing Test")
    print("=" * 80)
    
    tfidf_text = """
    Bug: Performance issue in DataFrame operations
    Description: SELECT * FROM large_table WHERE complex_condition = true
    This query takes too long to execute (>30 minutes) for a table with 1M rows.
    Stack trace shows most time spent in org.apache.spark.sql.execution.FilterExec
    """
    
    print("Original text:")
    print(tfidf_text.strip())
    print("\nTF-IDF cleaned text:")
    tfidf_cleaned = preprocessor.preprocess_for_tfidf(tfidf_text)
    print(tfidf_cleaned)
    
    # Test configuration loading
    print("\n" + "=" * 80)
    print("Configuration Test")
    print("=" * 80)
    
    try:
        with open('text_preprocessing_config.json', 'r') as f:
            config = json.load(f)
        
        print("Loaded configuration:")
        print(json.dumps(config, indent=2))
        
        # Create preprocessor with config
        config_preprocessor = EnhancedTextPreprocessor(
            use_stopwords=config['text_preprocessing']['use_stopwords'],
            use_stemming=config['text_preprocessing']['use_stemming'],
            use_lemmatization=config['text_preprocessing']['use_lemmatization'],
            clean_code_patterns=config['text_preprocessing']['clean_code_patterns']
        )
        
        print("\nPreprocessor created with configuration successfully!")
        
    except FileNotFoundError:
        print("Configuration file not found")
    except Exception as e:
        print(f"Error loading configuration: {e}")

if __name__ == "__main__":
    test_preprocessor()
