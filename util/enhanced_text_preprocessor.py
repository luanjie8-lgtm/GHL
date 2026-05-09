"""
Enhanced Text Preprocessor for SABD
Based on HINDbr's text preprocessing methods
"""

import re
import string
from typing import List, Optional
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import nltk

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class EnhancedTextPreprocessor:
    """
    Enhanced text preprocessor combining HINDbr and SABD approaches
    """
    
    def __init__(self, 
                 use_stopwords: bool = True,
                 use_stemming: bool = False,
                 use_lemmatization: bool = True,
                 min_token_length: int = 2,
                 max_token_length: int = 50,
                 remove_numbers: bool = False,
                 remove_punctuation: bool = False,
                 clean_code_patterns: bool = True):
        
        self.use_stopwords = use_stopwords
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.min_token_length = min_token_length
        self.max_token_length = max_token_length
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        self.clean_code_patterns = clean_code_patterns
        
        # Initialize NLTK components
        if self.use_stopwords:
            self.stop_words = set(stopwords.words('english'))
            # Add domain-specific stop words for bug reports
            self.stop_words.update({
                'bug', 'error', 'issue', 'problem', 'fix', 'crash', 'fail', 'exception',
                'null', 'undefined', 'none', 'true', 'false', 'test', 'unit', 'integration'
            })
        
        if self.use_stemming:
            self.stemmer = PorterStemmer()
        
        if self.use_lemmatization:
            self.lemmatizer = WordNetLemmatizer()
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for text cleaning"""
        
        # Code-related patterns (from HINDbr)
        self.java_class_pattern = re.compile(r'class\s+\w+\s*\{[^}]*\}', re.DOTALL)
        self.java_method_pattern = re.compile(r'(public|private|protected)?\s*(static)?\s*\w+\s+\w+\s*\([^)]*\)\s*\{[^}]*\}', re.DOTALL)
        self.java_if_pattern = re.compile(r'if\s*\([^)]*\)\s*\{[^}]*\}', re.DOTALL)
        self.java_variable_pattern = re.compile(r'\w+\s+\w+\s*=\s*[^;]+;', re.DOTALL)
        
        # Time and date patterns
        self.time_pattern = re.compile(r'\b\d{1,2}:\d{2}:\d{2}\b')
        self.date_pattern = re.compile(r'\b\d{1,4}[-/]\d{1,2}[-/]\d{2,4}\b')
        
        # Punctuation patterns
        self.repeated_punct_pattern = re.compile(r'([,:;><!?=_\\\/*\-\.])\1{1,}')
        self.multiple_spaces_pattern = re.compile(r'\s+')
        
        # Code-specific patterns
        self.import_pattern = re.compile(r'import\s+[\w\.]+;?')
        self.package_pattern = re.compile(r'package\s+[\w\.]+;?')
        self.annotation_pattern = re.compile(r'@\w+[^)]*\)?')
        
        # Stack trace patterns
        self.stack_trace_pattern = re.compile(r'at\s+[\w\.$]+\.[\w$]+\([^)]*\)')
        
        # URL patterns
        self.url_pattern = re.compile(r'https?://[^\s]+')
        
        # Email patterns
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    
    def clean_text(self, text: str) -> str:
        """
        Main text cleaning function combining HINDbr and SABD approaches
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Step 1: Basic cleaning
        text = self._basic_cleaning(text)
        
        # Step 2: Code pattern removal (if enabled)
        if self.clean_code_patterns:
            text = self._remove_code_patterns(text)
        
        # Step 3: Advanced cleaning
        text = self._advanced_cleaning(text)
        
        # Step 4: Tokenization and filtering
        tokens = self._tokenize_and_filter(text)
        
        return " ".join(tokens)
    
    def _basic_cleaning(self, text: str) -> str:
        """Basic text cleaning operations"""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = self.url_pattern.sub('', text)
        
        # Remove emails
        text = self.email_pattern.sub('', text)
        
        # Remove time patterns
        text = self.time_pattern.sub('', text)
        
        # Remove date patterns
        text = self.date_pattern.sub('', text)
        
        # Remove repeated punctuation
        text = self.repeated_punct_pattern.sub(r'\1', text)
        
        # Normalize whitespace
        text = self.multiple_spaces_pattern.sub(' ', text)
        
        return text.strip()
    
    def _remove_code_patterns(self, text: str) -> str:
        """Remove code-related patterns"""
        
        # Remove Java patterns
        text = self.java_class_pattern.sub('', text)
        text = self.java_method_pattern.sub('', text)
        text = self.java_if_pattern.sub('', text)
        text = self.java_variable_pattern.sub('', text)
        
        # Remove import/package statements
        text = self.import_pattern.sub('', text)
        text = self.package_pattern.sub('', text)
        
        # Remove annotations
        text = self.annotation_pattern.sub('', text)
        
        # Remove stack traces
        text = self.stack_trace_pattern.sub('', text)
        
        return text
    
    def _advanced_cleaning(self, text: str) -> str:
        """Advanced text cleaning operations"""
        
        # Remove sentences that are too short or too long
        sentences = text.split('.')
        cleaned_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:  # Too short
                continue
            
            # Count tokens in sentence
            tokens = sentence.split()
            if len(tokens) < 3:  # Too few tokens
                continue
            
            # Check if sentence has too many numbers/punctuation
            char_count = len(sentence)
            num_punct_count = sum(1 for c in sentence if c.isnumeric() or c in string.punctuation)
            
            if char_count > 0 and (num_punct_count / char_count) > 0.3:
                continue
            
            cleaned_sentences.append(sentence)
        
        return '. '.join(cleaned_sentences)
    
    def _tokenize_and_filter(self, text: str) -> List[str]:
        """Tokenize text and apply filtering"""
        
        # Split into tokens
        tokens = text.split()
        filtered_tokens = []
        
        for token in tokens:
            # Clean individual token
            token = self._clean_token(token)
            
            # Skip if token is too short or too long
            if len(token) < self.min_token_length or len(token) > self.max_token_length:
                continue
            
            # Skip if token is only numbers (if configured)
            if self.remove_numbers and token.isdigit():
                continue
            
            # Skip if token is only punctuation (if configured)
            if self.remove_punctuation and all(c in string.punctuation for c in token):
                continue
            
            # Skip stop words
            if self.use_stopwords and token.lower() in self.stop_words:
                continue
            
            # Apply stemming
            if self.use_stemming:
                token = self.stemmer.stem(token)
            
            # Apply lemmatization
            if self.use_lemmatization:
                token = self.lemmatizer.lemmatize(token)
            
            if token:
                filtered_tokens.append(token)
        
        return filtered_tokens
    
    def _clean_token(self, token: str) -> str:
        """Clean individual token"""
        
        # Remove leading/trailing punctuation
        token = token.strip(string.punctuation)
        
        # Remove special characters but keep alphanumeric and some symbols
        token = re.sub(r'[^a-zA-Z0-9\-_]', '', token)
        
        return token
    
    def preprocess_bug_report(self, summary: str, description: str = "") -> str:
        """
        Preprocess bug report combining summary and description
        """
        
        # Combine summary and description
        if description:
            text = f"{summary.strip()}. {description.strip()}"
        else:
            text = summary.strip()
        
        return self.clean_text(text)
    
    def preprocess_for_tfidf(self, text: str) -> str:
        """
        Preprocess text specifically for TF-IDF computation
        """
        # Use more aggressive cleaning for TF-IDF
        original_remove_numbers = self.remove_numbers
        original_remove_punctuation = self.remove_punctuation
        
        self.remove_numbers = True
        self.remove_punctuation = True
        
        result = self.clean_text(text)
        
        # Restore original settings
        self.remove_numbers = original_remove_numbers
        self.remove_punctuation = original_remove_punctuation
        
        return result


# Convenience functions for backward compatibility
def enhanced_clean_text(text: str, **kwargs) -> str:
    """Convenience function for text cleaning"""
    preprocessor = EnhancedTextPreprocessor(**kwargs)
    return preprocessor.clean_text(text)


def enhanced_preprocess_bug_report(summary: str, description: str = "", **kwargs) -> str:
    """Convenience function for bug report preprocessing"""
    preprocessor = EnhancedTextPreprocessor(**kwargs)
    return preprocessor.preprocess_bug_report(summary, description)


if __name__ == "__main__":
    # Example usage
    preprocessor = EnhancedTextPreprocessor(
        use_stopwords=True,
        use_stemming=False,
        use_lemmatization=True,
        clean_code_patterns=True
    )
    
    # Test with sample bug report text
    sample_text = """
    Bug: NullPointerException in Spark SQL
    Description: When running query with GROUP BY, getting NPE in org.apache.spark.sql.execution.aggregate.HashAggregateExec.execute()
    Stack trace: at org.apache.spark.sql.execution.aggregate.HashAggregateExec.execute(HashAggregateExec.scala:123)
    Version: 2.4.0
    """
    
    cleaned = preprocessor.clean_text(sample_text)
    print("Original:", sample_text)
    print("Cleaned:", cleaned)

