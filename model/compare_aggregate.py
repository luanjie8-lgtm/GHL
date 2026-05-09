import logging
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Dropout, LayerNorm, BatchNorm1d, Sequential

from data.Embedding import Embedding
from model.attention import DotAttention, SelfAttention, GeneralAttention, ParikhAttention, Tan2016Attention
from model.basic_module import SortedRNNEncoder, CNN, meanVector, maxVector, \
    createEmbeddingLayer, ResidualLayer
from model.comparison_function import SubMultiNN, Mult, NN

# BERT-related imports
try:
    from transformers import AutoTokenizer, AutoModel
except ImportError:
    print("Warning: transformers not installed. BERT functionality will not be available.")
    AutoTokenizer = None
    AutoModel = None


class BERTExtractor(nn.Module):
    """
    BERT encoder; replaces the original linear encoder.
    """
    def __init__(self, model_name='bert-base-uncased', max_length=256, 
                 pooling_strategy='mean', dropout=0.1, freeze_layers=None):
        super(BERTExtractor, self).__init__()
        
        if AutoModel is None:
            raise ImportError("transformers library is required for BERT functionality")
        
        # Load pretrained weights
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.bert = AutoModel.from_pretrained(model_name)
        except Exception as e:
            print(f"Warning: Could not load BERT model from HuggingFace: {e}")
            print("Falling back to linear encoder...")
            # If BERT cannot be loaded, fall back to linear encoder
            raise ImportError("BERT model could not be loaded. Please check network connection or use offline mode.")
        
        # Hyperparameters
        self.max_length = max_length
        self.pooling_strategy = pooling_strategy
        self.dropout = nn.Dropout(dropout)
        
        # Freeze selected layers (default: first 3 for efficiency)
        if freeze_layers is None:
            freeze_layers = [0, 1, 2]
        
        if freeze_layers:
            for layer_idx in freeze_layers:
                if layer_idx < len(self.bert.encoder.layer):
                    for param in self.bert.encoder.layer[layer_idx].parameters():
                        param.requires_grad = False
        
        # Output dimension
        self.output_size = self.bert.config.hidden_size
    
    def forward(self, text_inputs):
        """
        Forward pass.

        Args:
            text_inputs: dict with 'input_ids', 'attention_mask', 'token_type_ids'

        Returns:
            pooled_output: pooled features [batch_size, hidden_size]
        """
        # BERT encoding
        outputs = self.bert(**text_inputs)
        hidden_states = outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        
        # Pooling
        if self.pooling_strategy == 'cls':
            # Use [CLS] token
            pooled_output = hidden_states[:, 0, :]
        elif self.pooling_strategy == 'mean':
            # Mean pooling
            attention_mask = text_inputs['attention_mask']
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask
        elif self.pooling_strategy == 'max':
            # Max pooling
            attention_mask = text_inputs['attention_mask']
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            hidden_states_masked = hidden_states * mask_expanded
            pooled_output = torch.max(hidden_states_masked, 1)[0]
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
        
        # Dropout
        pooled_output = self.dropout(pooled_output)
        
        return pooled_output
    
    def getOutputSize(self):
        """Return output dimension."""
        return self.output_size
    
    def tokenize_text(self, text):
        """
        Tokenize text.

        Args:
            text: input string(s)

        Returns:
            tokenized: tokenizer output dict
        """
        return self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )


class PositionalEncoding(nn.Module):
    """
    Positional encoding for Transformer sequence order.
    """
    
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len  # store max_len
        self.d_model = d_model  # store d_model

        # Build positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Add positional encoding.

        Args:
            x: input [batch_size, seq_len, d_model]

        Returns:
            output: x with position encoding applied
        """
        # Handle variable length: truncate or extend beyond max_len
        seq_len = x.size(1)
        if seq_len <= self.max_len:
            # seq_len within precomputed range
            pe = self.pe[:seq_len, :].transpose(0, 1)
        else:
            # seq_len exceeds precomputed range; build PE on the fly
            pe = torch.zeros(seq_len, self.d_model, device=x.device)
            position = torch.arange(0, seq_len, dtype=torch.float, device=x.device).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, self.d_model, 2, device=x.device).float() * (-math.log(10000.0) / self.d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0).transpose(0, 1)
        
        x = x + pe
        return self.dropout(x)


class TransformerAggregator(nn.Module):
    """
    Transformer aggregator replacing the LSTM aggregation layer.
    Uses multi-head self-attention and positional encoding.
    """
    
    def __init__(self, input_size, hidden_size=300, num_layers=3, num_heads=8, 
                 ffn_size=1200, dropout=0.1, max_length=512, pooling='cls'):
        super(TransformerAggregator, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_size = ffn_size
        self.dropout = dropout
        self.max_length = max_length
        self.pooling = pooling
        
        # Project inputs to Transformer hidden size
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Positional encoding
        self.position_encoding = PositionalEncoding(hidden_size, max_length, dropout)
        
        # Transformer encoder stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=ffn_size,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Project Transformer output back to input (or target) size
        self.output_projection = nn.Linear(hidden_size, input_size)
        
        # Pooling head
        if pooling == 'cls':
            # Prepend a learnable CLS token
            self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_size))
        elif pooling == 'mean':
            self.pooling_layer = None
        elif pooling == 'max':
            self.pooling_layer = None
        elif pooling == 'attention':
            # Learnable attention pooling
            self.attention_pooling = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=1,
                dropout=dropout,
                batch_first=True
            )
            self.pooling_query = nn.Parameter(torch.randn(1, 1, hidden_size))
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(input_size)
        
        # Residual path
        self.use_residual = True
        
    def forward(self, x, mask=None):
        """
        Forward pass.

        Args:
            x: input [batch_size, seq_len, input_size]
            mask: attention mask [batch_size, seq_len]

        Returns:
            output: aggregated features [batch_size, output_size]
        """
        batch_size, seq_len, _ = x.size()

        # Input projection
        x_projected = self.input_projection(x)  # [batch_size, seq_len, hidden_size]
        
        # Prepend CLS when using CLS pooling
        if self.pooling == 'cls':
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x_projected = torch.cat([cls_tokens, x_projected], dim=1)
            seq_len += 1
            if mask is not None:
                # Extend mask for CLS
                cls_mask = torch.ones(batch_size, 1, device=mask.device, dtype=mask.dtype)
                mask = torch.cat([cls_mask, mask], dim=1)
        
        # Positional encoding (handles arbitrary length)
        x_projected = self.position_encoding(x_projected)
        
        # Build attention mask if missing
        if mask is None:
            # All positions valid when no mask given
            mask = torch.ones(batch_size, seq_len, device=x.device, dtype=torch.bool)
        
        # Transformer encoding
        transformer_output = self.transformer_encoder(x_projected, src_key_padding_mask=~mask)
        
        # Pooling
        if self.pooling == 'cls':
            # CLS output
            pooled_output = transformer_output[:, 0, :]  # [batch_size, hidden_size]
        elif self.pooling == 'mean':
            # Mean pooling (respect mask)
            mask_expanded = mask.unsqueeze(-1).expand(transformer_output.size()).float()
            sum_embeddings = torch.sum(transformer_output * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask
        elif self.pooling == 'max':
            # Max pooling (respect mask)
            mask_expanded = mask.unsqueeze(-1).expand(transformer_output.size()).float()
            transformer_output_masked = transformer_output * mask_expanded
            pooled_output = torch.max(transformer_output_masked, 1)[0]
        elif self.pooling == 'attention':
            # Attention pooling
            query = self.pooling_query.expand(batch_size, -1, -1)
            pooled_output, _ = self.attention_pooling(
                query, transformer_output, transformer_output,
                key_padding_mask=~mask
            )
            pooled_output = pooled_output.squeeze(1)  # [batch_size, hidden_size]
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling}")
        
        # Output projection
        output = self.output_projection(pooled_output)  # [batch_size, input_size]
        
        # Residual when input/output dims match
        if self.use_residual and self.input_size == output.size(-1):
            # Mean-pool original x to match output dim
            if mask is not None and self.pooling == 'cls':
                # Strip CLS column from mask for residual on tokens
                original_mask = mask[:, 1:]  # strip CLS from mask
                mask_expanded = original_mask.unsqueeze(-1).expand(x.size()).float()
                sum_embeddings = torch.sum(x * mask_expanded, 1)
                sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                residual = sum_embeddings / sum_mask
            elif mask is not None:
                # Other pooling: use mask as-is
                mask_expanded = mask.unsqueeze(-1).expand(x.size()).float()
                sum_embeddings = torch.sum(x * mask_expanded, 1)
                sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                residual = sum_embeddings / sum_mask
            else:
                residual = torch.mean(x, dim=1)
            output = output + residual
        
        # Layer norm + dropout
        output = self.layer_norm(output)
        output = self.dropout_layer(output)
        
        return output
    
    def getOutputSize(self):
        """Return output dimension."""
        return self.input_size


class CADD(nn.Module):
    """
    Compare-aggregate model for duplicate bug report detection
    """

    def __init__(self, embedding_obj, categorical_encoder, opt, summary_opt, desc_opt, matching_opt, aggregate_opt):
        super(CADD, self).__init__()

        self.categorical_encoder = categorical_encoder
        self.desc_summarization = desc_opt['summarization']
        self.logger = logging.getLogger(CADD.__name__)

        # Extraction Stage
        self.sum_model_type = summary_opt['model_type']

        if summary_opt['model_type'] in ('lstm', 'gru'):
            self.sum_extractor = SortedRNNEncoder(summary_opt["model_type"], embedding_obj, summary_opt["hidden_size"], summary_opt["num_layers"], summary_opt["bidirectional"], summary_opt["update_embedding"], dropout=summary_opt["dropout"])
            sum_out_size = self.sum_extractor.getOutputSize()
            self.logger.info("CADD summary encoder: Sorted RNN")
        elif summary_opt['model_type'] == 'ELMo':
            # from allennlp.modules.elmo import Elmo
            #
            # options_file = "https://allennlp.s3.amazonaws.com/models/elmo/2x4096_512_2048cnn_2xhighway/elmo_2x4096_512_2048cnn_2xhighway_options.json"
            # weight_file = "https://allennlp.s3.amazonaws.com/models/elmo/2x4096_512_2048cnn_2xhighway/elmo_2x4096_512_2048cnn_2xhighway_weights.hdf5"
            #
            # # Compute two different representation for each token.
            # # Each representation is a linear weighted combination for the
            # # 3 layers in ELMo (i.e., charcnn, the outputs of the two BiLSTM))
            # self.sum_extractor = Elmo(options_file, weight_file, 1, dropout=summary_opt["dropout"],
            #                           requires_grad=summary_opt["fine_tune"], do_layer_norm=summary_opt["layer_norm"])
            # sum_out_size = self.sum_extractor.get_output_dim()
            sum_out_size = summary_opt["input_size"]
        elif summary_opt['model_type'] == 'BERT':
            from pytorch_transformers import BertModel
            self.sum_extractor = BertModel.from_pretrained("bert-base-uncased")

            for param in self.sum_extractor.parameters():
                param.requires_grad = summary_opt['fine_tune']

            sum_out_size = 768

            self.logger.info("CADD summary encoder: BERT")
        elif summary_opt['model_type'] == 'word_emd':
            self.sum_extractor, sum_out_size = createEmbeddingLayer(embedding_obj, summary_opt["update_embedding"])

            self.logger.info("CADD summary encoder: Embedding")
        elif summary_opt['model_type'] == 'residual':
            emb, sum_input_size = createEmbeddingLayer(embedding_obj, summary_opt["update_embedding"])
            self.sum_extractor = ResidualLayer(emb, F.tanh)

            sum_out_size = self.sum_extractor.getOutputSize()
            self.logger.info("CADD summary encoder: Residual layer")

        self.sum_dropout = Dropout(summary_opt["dropout"]) if summary_opt["dropout"] > 0.0 else None
        self.summary_norm = LayerNorm(sum_out_size) if summary_opt['layer_norm'] else None

        if not (summary_opt["update_embedding"] or desc_opt["update_embedding"]) and summary_opt['model_type'] not in [
            'ELMo', 'BERT']:
            if isinstance(self.sum_extractor, SortedRNNEncoder):
                # We shared the word embedding between the models, if they are not updating it
                descEmbedding = self.sum_extractor.rnnEncoder.embedding
            elif isinstance(self.sum_extractor, ResidualLayer):
                descEmbedding = self.sum_extractor.embedding
            elif isinstance(self.sum_extractor, torch.nn.modules.sparse.Embedding):
                descEmbedding = self.sum_extractor
            else:
                descEmbedding = None

            self.logger.info("CADD - Sharing embedding")
        else:
            descEmbedding = embedding_obj
            self.logger.info("CADD - Embedding are not shared")

        self.desc_model_type = summary_opt['model_type']

        if desc_opt['model_type'] in ('lstm', 'gru'):
            self.desc_extractor = SortedRNNEncoder(desc_opt["model_type"], descEmbedding, desc_opt["hidden_size"], desc_opt["num_layers"], desc_opt["bidirectional"], desc_opt["update_embedding"], dropout=desc_opt["dropout"])
            desc_out_size = self.desc_extractor.getOutputSize()
            self.logger.info("CADD description encoder: Sorted RNN")
        elif desc_opt['model_type'] == 'ELMo':
            # from allennlp.modules.elmo import Elmo
            #
            # options_file = "https://allennlp.s3.amazonaws.com/models/elmo/2x4096_512_2048cnn_2xhighway/elmo_2x4096_512_2048cnn_2xhighway_options.json"
            # weight_file = "https://allennlp.s3.amazonaws.com/models/elmo/2x4096_512_2048cnn_2xhighway/elmo_2x4096_512_2048cnn_2xhighway_weights.hdf5"
            #
            # # Compute two different representation for each token.
            # # Each representation is a linear weighted combination for the
            # # 3 layers in ELMo (i.e., charcnn, the outputs of the two BiLSTM))
            # self.desc_extractor = Elmo(options_file, weight_file, 1, dropout=desc_opt["dropout"],
            #                           requires_grad=desc_opt["fine_tune"], do_layer_norm=desc_opt["layer_norm"])
            # desc_out_size = self.desc_extractor.get_output_dim()

            desc_extractor = desc_opt["input_size"]
        elif desc_opt['model_type'] == 'BERT':
            # if not (desc_opt['fine_tune'] or summary_opt['fine_tune']) and isinstance(self.sum_extractor,
            #                                                                           BertModel):
            #     self.desc_extractor = self.sum_extractor
            # else:
            #     self.desc_extractor = BertModel.from_pretrained("bert-base-uncased")
            self.desc_extractor = BertModel.from_pretrained("bert-base-uncased")

            for param in self.desc_extractor.parameters():
                param.requires_grad = desc_opt['fine_tune']

            desc_out_size = 768

            self.logger.info("CADD summary encoder: BERT")
        elif desc_opt['model_type'] == 'word_emd':
            self.logger.info("CADD description encoder: Embedding Layer")
            if isinstance(descEmbedding, Embedding):
                self.desc_extractor, desc_out_size = createEmbeddingLayer(descEmbedding, desc_opt["update_embedding"])
            else:
                self.desc_extractor = self.sum_extractor
                desc_out_size = sum_out_size
        elif desc_opt['model_type'] == 'residual':
            if isinstance(descEmbedding, Embedding):
                descEmbedding, desc_input_size = createEmbeddingLayer(embedding_obj, desc_opt["update_embedding"])

            self.desc_extractor = ResidualLayer(descEmbedding, F.tanh)

            desc_out_size = self.desc_extractor.getOutputSize()
            self.logger.info("CADD description encoder: Residual layer")

        self.desc_dropout = Dropout(desc_opt["dropout"]) if desc_opt["dropout"] > 0.0 else None
        self.desc_norm = LayerNorm(desc_out_size) if desc_opt['layer_norm'] else None

        # Matching Stage
        self.categorical_hidden = nn.Linear(categorical_encoder.getOutputSize() * 2, matching_opt['categorical_hidden_layer'])
        self.categorical_dropout = Dropout(matching_opt['categorical_dropout']) if matching_opt['categorical_dropout'] > 0.0 else None

        self.categorical_norm = LayerNorm(matching_opt['categorical_hidden_layer']) if matching_opt[
            'categorical_layer_norm'] else None

        self.onlyCandidate = opt['only_candidate']
        anchor_cand_att = not self.onlyCandidate

        if matching_opt['attention'] is not None and matching_opt['attention'] != 'none':
            self.sum_sum_attention = self.create_attention_layer(matching_opt, sum_out_size, sum_out_size, anchor_cand_att)

            self.sum_sum_matching, sum_sum_size = self.create_matching_layer(matching_opt, sum_out_size)

            self.sum_sum_norm = LayerNorm(sum_sum_size) if matching_opt['layer_norm'] else None

            if matching_opt['cross_attention']:
                self.sum_desc_attention = self.create_attention_layer(matching_opt, sum_out_size, desc_out_size, True)
                self.sum_desc_matching, sum_desc_size = self.create_matching_layer(matching_opt, sum_out_size)

                self.sum_desc_norm = LayerNorm(sum_desc_size) if matching_opt['layer_norm'] else None
            else:
                self.sum_desc_attention = None
                self.sum_desc_matching = None
                sum_desc_size = 0

            self.desc_desc_attention = self.create_attention_layer(matching_opt, desc_out_size, desc_out_size, anchor_cand_att)
            self.desc_desc_matching, desc_desc_size = self.create_matching_layer(matching_opt, desc_out_size)

            self.desc_desc_norm = LayerNorm(desc_desc_size) if matching_opt['layer_norm'] else None

        else:
            self.sum_sum_matching = None
            self.desc_desc_matching = None
            desc_desc_size = desc_out_size
            sum_sum_size = sum_out_size
            sum_desc_size = 0

        self.agg_concat = aggregate_opt['concat']

        sum_matching_out = sum_out_size + sum_sum_size + sum_desc_size if aggregate_opt[
            'concat'] else sum_sum_size + sum_desc_size
        desc_matching_out = desc_out_size + desc_desc_size + sum_desc_size if aggregate_opt[
            'concat'] else desc_desc_size + sum_desc_size

        # Aggregate stage
        if aggregate_opt['model'] == 'cnn':
            self.sum_agg = CNN(sum_matching_out, aggregate_opt['window'], aggregate_opt['nfilters'])
            self.desc_agg = CNN(desc_matching_out, aggregate_opt['window'], aggregate_opt['nfilters'])
            self.min_sentences = max(aggregate_opt['window'])

            self.agg_sum_norm = LayerNorm(self.sum_agg.getOutputSize()) if aggregate_opt['layer_norm'] else None
            self.agg_desc_norm = LayerNorm(self.desc_agg.getOutputSize()) if aggregate_opt['layer_norm'] else None

            agg_out_size = self.sum_agg.getOutputSize() + self.desc_agg.getOutputSize()
        elif aggregate_opt['model'] == 'self_att':
            self.sum_agg = SelfAttention(sum_matching_out, aggregate_opt['hidden_size'])
            self.desc_agg = SelfAttention(desc_matching_out, aggregate_opt['hidden_size'])

            self.agg_sum_norm = LayerNorm(sum_matching_out) if aggregate_opt['layer_norm'] else None
            self.agg_desc_norm = LayerNorm(desc_matching_out) if aggregate_opt['layer_norm'] else None

            agg_out_size = sum_matching_out + desc_matching_out

            self.min_sentences = 0
        elif aggregate_opt['model'] in ['lstm', 'gru']:
            self.sum_agg = SortedRNNEncoder(aggregate_opt["model"], sum_matching_out, aggregate_opt["hidden_size"], aggregate_opt["num_layers"], aggregate_opt["bidirectional"], dropout=aggregate_opt["dropout"])
            self.desc_agg = SortedRNNEncoder(aggregate_opt["model"], desc_matching_out, aggregate_opt["hidden_size"], aggregate_opt["num_layers"], aggregate_opt["bidirectional"], dropout=aggregate_opt["dropout"])
            self.pooling = aggregate_opt["pooling"]

            self.agg_sum_norm = LayerNorm(self.sum_agg.getOutputSize()) if aggregate_opt['layer_norm'] else None
            self.agg_desc_norm = LayerNorm(self.desc_agg.getOutputSize()) if aggregate_opt['layer_norm'] else None

            if aggregate_opt["pooling"] == 'self_att':
                self.sum_pooling = SelfAttention(self.sum_agg.getOutputSize(), aggregate_opt['self_att_hidden'])
                self.desc_pooling = SelfAttention(self.desc_agg.getOutputSize(), aggregate_opt['self_att_hidden'])

                agg_out_size = self.sum_agg.getOutputSize() + self.desc_agg.getOutputSize()
            elif aggregate_opt["pooling"] == 'mean+max':
                agg_out_size = 2 * (self.sum_agg.getOutputSize() + self.desc_agg.getOutputSize())
            else:
                raise Exception('Unknown parameter name %s' % aggregate_opt['pooling'])

            self.min_sentences = 0
        else:
            raise Exception('Unknown parameter name %s' % aggregate_opt['model'])

        self.aggregate_model = aggregate_opt['model']

        # Score stage
        linear_in_size = agg_out_size if self.onlyCandidate else 2 * agg_out_size
        self.matching_dropout = Dropout(matching_opt['dropout']) if matching_opt['dropout'] > 0.0 else None
        self.aggregation_dropout = Dropout(aggregate_opt['dropout']) if aggregate_opt['dropout'] > 0.0 else None
        self.classifier_dropout = Dropout(opt['dropout']) if opt['dropout'] > 0.0 else None

        self.h1 = nn.Linear(matching_opt['categorical_hidden_layer'] + linear_in_size, opt['hidden_size'])
        self.linear_output = nn.Linear(opt['hidden_size'], 2)

        if opt['layer_norm']:
            self.classifier_norm = LayerNorm(opt['hidden_size'])
        elif opt['batch_normalization']:
            self.classifier_norm = BatchNorm1d(opt['hidden_size'])
        else:
            self.classifier_norm = None

    def create_attention_layer(self, matching_opt, input_size, output_size, bidirectional):
        return GeneralAttention(input_size, output_size, bidirectional) if matching_opt["attention"] == 'general' else DotAttention(
            True, scale=1 / math.sqrt(input_size))

    def create_matching_layer(self, matching_opt, input_size):
        if matching_opt['comparison_function'] == 'sub_mult_nn':
            return SubMultiNN(input_size, matching_opt['comparison_hidden_size']), matching_opt[
                'comparison_hidden_size']
        elif matching_opt['name'] == 'mult':
            return torch.mul, input_size

    def encode(self, categorical_input, summary_input, description_input):
        """
        an extraction layer extracts the higher level features from the query and candidate reports.
        :param inputs:
        :return:
        """
        # Generate the representation of categorical data
        categorical_emb = self.categorical_encoder(*categorical_input)

        # Generate the summary embedding of all words
        if self.sum_model_type == 'lstm' or self.sum_model_type == 'gru':
            sumary_emb, _ = self.sum_extractor(*summary_input)

            # The number of words in each summary in the batch
            summary_len = summary_input[2]
        elif self.sum_model_type == 'ELMo':
            sumary_emb, summary_len = summary_input
        elif self.sum_model_type == 'BERT':
            sumary_emb = self.sum_extractor(summary_input[0], attention_mask=summary_input[1])[0]
            summary_len = summary_input[2]
        else:
            sumary_emb = self.sum_extractor(summary_input[0])

            # The number of words in each summary in the batch
            summary_len = summary_input[2]

        if self.sum_dropout is not None:
            sumary_emb = self.sum_dropout(sumary_emb)

        if self.summary_norm is not None:
            sumary_emb = self.summary_norm(sumary_emb)

        if self.desc_summarization:
            # Discontinued
            raise Exception("desc_summarization was discontinued")
            # descriptions, longestDesc, descLengths = description_input
            # outputs = []
            #
            # for ex in descriptions:
            #     descOut, _ = self.desc_rnn(*ex)
            #     descEmb = meanVector(descOut, ex[2])
            #
            #     if self.dropout:
            #         descEmb = self.dropout(descEmb)
            #
            #     # Padding with zero the outputs
            #     descLength = descEmb.size(0)
            #     if descLength < longestDesc:
            #         descEmb = F.pad(descEmb, (0, 0, 0, longestDesc - descLength), "constant", 0)
            #
            #     outputs.append(descEmb)
            #
            # description_emb = torch.stack(outputs, dim=0)
            #
            # if description_emb.size(1) < self.min_sentences:
            #     description_emb = F.pad(description_emb, (0, 0, 0, self.min_sentences - description_emb.size(1)), "constant", 0)
            #
            # description_len = descLengths
        else:
            # Generate the description embedding of all words
            # Generate the summary embedding of all words
            if self.desc_model_type == 'lstm' or self.desc_model_type == 'gru':
                description_emb, _ = self.desc_extractor(*description_input)
                # The number of words in each summary in the batch
                description_len = description_input[2]
            elif self.desc_model_type == 'ELMo':
                description_emb, description_len = description_input
            elif self.desc_model_type == 'BERT':
                description_emb = self.desc_extractor(description_input[0], attention_mask=description_input[1])[0]
                description_len = description_input[2]
            else:
                description_emb = self.desc_extractor(description_input[0])
                # The number of words in each summary in the batch
                description_len = description_input[2]

        if self.desc_dropout is not None:
            description_emb = self.desc_dropout(description_emb)

        if self.desc_norm is not None:
            description_emb = self.desc_norm(description_emb)

        return (sumary_emb, summary_len), (description_emb, description_len), categorical_emb

    def forward(self, anchorInputs, candidateInputs, non_candidate_input=None, labels=None, groups=None):
        # Encode input
        anchor_sum, anchor_desc, anchor_categorical = self.encode(*anchorInputs)
        candidate_sum, candidate_desc, candidate_categorical = self.encode(*candidateInputs)
        return self.similarity(
            anchor_sum, anchor_desc, anchor_categorical,
            candidate_sum, candidate_desc, candidate_categorical)

    def matching(self, attention, matching_layer, anchor, candidate, layer_norm):
        # Calcule the attention between the two outputs
        if attention.bidirectional:
            # Match the candidate and query
            anchor_context, candidate_context, anchor_att, candidate_att = attention(anchor, candidate)

            # Comparison between output and its context. Use the comparison functions proposed by Wang, 2016
            candidate_comparison = matching_layer(candidate, candidate_context)
            anchor_comparison = matching_layer(anchor, anchor_context)

            if layer_norm is not None:
                anchor_comparison = layer_norm(anchor_comparison)
                candidate_comparison = layer_norm(candidate_comparison)

            if self.matching_dropout:
                anchor_comparison = self.matching_dropout(anchor_comparison)
                candidate_comparison = self.matching_dropout(candidate_comparison)
        else:
            # Only match the candidate and its context vectors.
            candidate_context, candidate_att = attention(anchor, candidate)
            candidate_comparison = matching_layer(candidate, candidate_context)

            if layer_norm is not None:
                candidate_comparison = layer_norm(candidate_comparison)

            if self.matching_dropout:
                candidate_comparison = self.matching_dropout(candidate_comparison)

            anchor_comparison = None

        return anchor_comparison, candidate_comparison

    def similarity(self, anchor_sum, anchor_desc, anchor_categorical, candidate_sum, candidate_desc, candidate_categorical):
        anchor_sum_emb, anchor_sum_lengths = anchor_sum
        anchor_desc_emb, anchor_desc_lengths = anchor_desc

        cand_sum_emb, cand_sum_lengths = candidate_sum
        cand_desc_emb, cand_desc_lengths = candidate_desc

        attFtrsSumAnchor = [anchor_sum_emb]
        attFtrsDescAnchor = [anchor_desc_emb]

        attFtrsSumCand = [cand_sum_emb]
        attFtrsDescCand = [cand_desc_emb]

        # Comparison stage
        if self.sum_sum_matching:
            anchor_sum_sum, cand_sum_sum = self.matching(self.sum_sum_attention, self.sum_sum_matching, anchor_sum_emb,
            cand_sum_emb, self.sum_sum_norm)

            anchor_desc_desc, cand_desc_desc = self.matching(self.desc_desc_attention, self.desc_desc_matching,
            anchor_desc_emb, cand_desc_emb, self.desc_desc_norm)

            if self.sum_desc_attention:
                # todo: instead of comparing each of the fields using a different attention layers, we should add an information related to the field in the embeddings
                anchor_sum_desc, cand_desc_sum = self.matching(
                    self.sum_desc_attention, self.sum_desc_matching,
                    anchor_sum_emb, cand_desc_emb, self.sum_desc_norm)
                cand_sum_desc, anchor_desc_sum = self.matching(
                    self.sum_desc_attention, self.sum_desc_matching,
                    cand_sum_emb, anchor_desc_emb, self.sum_desc_norm)

                if anchor_sum_sum is not None:
                    anchor_sum_comparison = torch.cat([anchor_sum_sum, anchor_sum_desc], dim=2)
                    anchor_desc_comparison = torch.cat([anchor_desc_desc, anchor_desc_sum], dim=2)
                else:
                    anchor_sum_comparison = None
                    anchor_desc_comparison = None

                cand_sum_comparison = torch.cat([cand_sum_sum, cand_sum_desc], dim=2)
                cand_desc_comparison = torch.cat([cand_desc_desc, cand_desc_sum], dim=2)
            else:
                anchor_sum_comparison = anchor_sum_sum
                anchor_desc_comparison = anchor_desc_desc

                cand_sum_comparison = cand_sum_sum
                cand_desc_comparison = cand_desc_desc

        else:
            anchor_sum_comparison = anchor_sum_emb
            anchor_desc_comparison = anchor_desc_emb

            cand_sum_comparison = cand_sum_emb
            cand_desc_comparison = cand_desc_emb

        categorical_comparison = F.relu(self.categorical_hidden(torch.cat([anchor_categorical * candidate_categorical, (anchor_categorical - candidate_categorical) ** 2], 1)))

        if self.categorical_norm is not None:
            categorical_comparison = self.categorical_norm(categorical_comparison)

        if self.categorical_dropout is not None:
            categorical_comparison = self.categorical_dropout(categorical_comparison)

        # Aggregate stage
        agg_outputs = [categorical_comparison]

        agg_model = self.aggregate_model

        if self.agg_concat:
            anchor_sum_matching_emb = torch.cat((anchor_sum_emb, anchor_sum_comparison), 2)
            anchor_desc_matching_emb = torch.cat((anchor_desc_emb, anchor_desc_comparison), 2)

            cand_sum_matching_emb = torch.cat((cand_sum_emb, cand_sum_comparison), 2)
            cand_desc_matching_emb = torch.cat((cand_desc_emb, cand_desc_comparison), 2)
        else:
            anchor_sum_matching_emb = anchor_sum_comparison
            anchor_desc_matching_emb = anchor_desc_comparison

            cand_sum_matching_emb = cand_sum_comparison
            cand_desc_matching_emb = cand_desc_comparison

        if agg_model == 'mean+max':
            if anchor_sum_matching_emb is not None:
                # We use the comparison of the query and candidate
                # Aggregation Anchor summary
                sum_agg_emb = torch.cat([meanVector(anchor_sum_matching_emb, anchor_sum_lengths), maxVector(anchor_sum_matching_emb, anchor_sum_lengths)], 1)
                desc_agg_emb = torch.cat([meanVector(anchor_desc_matching_emb, anchor_desc_lengths), maxVector(anchor_desc_matching_emb, anchor_desc_lengths)], 1)
                agg_outputs.append(sum_agg_emb)
                agg_outputs.append(desc_agg_emb)

            sum_agg_emb = torch.cat([meanVector(cand_sum_matching_emb, cand_sum_lengths), maxVector(cand_sum_matching_emb, cand_sum_lengths)], 1)
            desc_agg_emb = torch.cat([meanVector(cand_desc_matching_emb, cand_desc_lengths), maxVector(cand_desc_matching_emb, cand_desc_lengths)], 1)

            agg_outputs.append(sum_agg_emb)
            agg_outputs.append(desc_agg_emb)
        elif agg_model == 'self_att':
            if anchor_sum_matching_emb is not None:
                # We use the comparison of the query and candidate
                # Aggregation anchor summary

                sum_agg_emb = self.sum_agg(anchor_sum_matching_emb)[0]
                desc_agg_emb = self.desc_agg(anchor_desc_matching_emb)[0]

                if self.agg_sum_norm:
                    sum_agg_emb = self.agg_sum_norm(sum_agg_emb)
                    desc_agg_emb = self.agg_desc_norm(desc_agg_emb)

                agg_outputs.append(sum_agg_emb)
                agg_outputs.append(desc_agg_emb)

            sum_agg_emb = self.sum_agg(cand_sum_matching_emb)[0]
            desc_agg_emb = self.desc_agg(cand_desc_matching_emb)[0]

            if self.agg_sum_norm:
                sum_agg_emb = self.agg_sum_norm(sum_agg_emb)
                desc_agg_emb = self.agg_desc_norm(desc_agg_emb)

            agg_outputs.append(sum_agg_emb)
            agg_outputs.append(desc_agg_emb)

        elif agg_model == 'lstm' or agg_model == 'gru':
            if anchor_sum_matching_emb is not None:
                # We use the comparison of the query and candidate
                # Aggregation anchor summary
                sum_agg_rnn_output, _ = self.sum_agg(anchor_sum_matching_emb, None, anchor_sum_lengths, len(anchor_sum_lengths))
                desc_agg_rnn_output, _ = self.desc_agg(anchor_desc_matching_emb, None, anchor_desc_lengths, len(anchor_desc_lengths))

                if self.agg_sum_norm:
                    sum_agg_rnn_output = self.agg_sum_norm(sum_agg_rnn_output)
                    desc_agg_rnn_output = self.agg_desc_norm(desc_agg_rnn_output)

                if self.pooling == 'self_att':
                    agg_outputs.append(self.sum_pooling(sum_agg_rnn_output)[0])
                    agg_outputs.append(self.desc_pooling(desc_agg_rnn_output)[0])
                elif self.pooling == 'mean+max':
                    agg_outputs.append(torch.cat([meanVector(sum_agg_rnn_output, anchor_sum_lengths),
                    maxVector(sum_agg_rnn_output, anchor_sum_lengths)], 1))
                    agg_outputs.append(torch.cat([meanVector(desc_agg_rnn_output, anchor_desc_lengths),
                    maxVector(desc_agg_rnn_output, anchor_desc_lengths)], 1))

            sum_agg_rnn_output, _ = self.sum_agg(cand_sum_matching_emb, None, cand_sum_lengths, len(cand_sum_lengths))
            desc_agg_rnn_output, _ = self.desc_agg(cand_desc_matching_emb, None, cand_desc_lengths, len(cand_desc_lengths))

            if self.agg_sum_norm:
                sum_agg_rnn_output = self.agg_sum_norm(sum_agg_rnn_output)
                desc_agg_rnn_output = self.agg_desc_norm(desc_agg_rnn_output)

            if self.pooling == 'self_att':
                agg_outputs.append(self.sum_pooling(sum_agg_rnn_output)[0])
                agg_outputs.append(self.desc_pooling(desc_agg_rnn_output)[0])
            elif self.pooling == 'mean+max':
                agg_outputs.append(torch.cat([meanVector(sum_agg_rnn_output, cand_sum_lengths), maxVector(sum_agg_rnn_output, cand_sum_lengths)], 1))
                agg_outputs.append(torch.cat([meanVector(desc_agg_rnn_output, cand_desc_lengths), maxVector(desc_agg_rnn_output, cand_desc_lengths)], 1))
        else:
            if anchor_sum_matching_emb is not None:
                # We use the comparison of the query and candidate
                # Aggregation anchor summary
                sum_agg_emb = self.sum_agg(anchor_sum_matching_emb)
                desc_agg_emb = self.desc_agg(anchor_desc_matching_emb)

                if self.agg_sum_norm:
                    sum_agg_emb = self.agg_sum_norm(sum_agg_emb)
                    desc_agg_emb = self.agg_desc_norm(desc_agg_emb)

                agg_outputs.append(sum_agg_emb)
                agg_outputs.append(desc_agg_emb)

            sum_agg_emb = self.sum_agg(cand_sum_matching_emb)
            desc_agg_emb = self.desc_agg(cand_desc_matching_emb)

            if self.agg_sum_norm:
                sum_agg_emb = self.agg_sum_norm(sum_agg_emb)
                desc_agg_emb = self.agg_desc_norm(desc_agg_emb)

            agg_outputs.append(sum_agg_emb)
            agg_outputs.append(desc_agg_emb)

        if self.aggregation_dropout is not None:
            for i in range(1, len(agg_outputs)):
                agg_outputs[i] = self.aggregation_dropout(agg_outputs[i])

        # Score stage
        x = torch.cat(agg_outputs, 1)
        x = F.relu(self.h1(x))

        if self.classifier_norm:
            x = self.classifier_norm(x)

        if self.classifier_dropout:
            x = self.classifier_dropout(x)

        return F.log_softmax(self.linear_output(x), dim=1)

    def getOutputSize(self):
        return self.dense.getOutputSize()


class SABD(nn.Module):
    """
    SABD (Soft Alignment Model for Bug Deduplication): soft-alignment duplicate bug report model.
    Core model using attention for soft alignment between two bug reports.
    """

    def __init__(self, embedding_obj, categorical_encoder, extractor_opt, matching_opt, aggregate_opt, classifier_opt, freq=False):
        """
        Initialize SABD.

        Args:
        - embedding_obj: word embeddings (pretrained vectors)
        - categorical_encoder: encoder for categorical fields (product, component, etc.)
        - extractor_opt: textual feature extractor options
        - matching_opt: matching layer options (attention, etc.)
        - aggregate_opt: aggregation layer options
        - classifier_opt: classifier options
        - freq: whether to use term frequency features
        """
        super(SABD, self).__init__()

        # Keep reference to categorical encoder
        self.categorical_encoder = categorical_encoder
        self.logger = logging.getLogger(CADD.__name__)

        # ========== Word embedding ==========
        # Embedding layer; pretrained weights not updated here
        self.word_embedding, self.word_size = createEmbeddingLayer(embedding_obj, False)
        self.paddingId = self.word_embedding.padding_idx  # padding token id
        # Dropout on embeddings
        self.emb_dropout = Dropout(extractor_opt["emb_dropout"]) if extractor_opt["emb_dropout"] > 0.0 else None

        # Optional term-frequency channel
        self.freq = freq
        freq_pos = 1 if freq else 0  # extra dim when using TF

        # ========== Field-word combination ==========
        # How field ids combine with word embeddings
        self.field_word_combination = extractor_opt['field_word_combination']

        if self.field_word_combination == 'cat':
            # Strategy 1: concat field emb + word emb
            txt_field_emb_size = extractor_opt['txt_field_emb_size']
            self.logger.info("==> Field Word combination: CAT; field_size: {}".format(txt_field_emb_size))
            # Embeddings for 3 text fields (summary, description, other)
            self.txt_field_embedding = nn.Embedding(3, txt_field_emb_size, padding_idx=0)
        elif self.field_word_combination == 'add':
            # Strategy 2: add field emb to word emb
            self.logger.info("==> Field Word combination: ADD; field_size: {}".format(self.word_size + freq_pos))
            self.txt_field_embedding = nn.Embedding(3, self.word_size + freq_pos, padding_idx=0)
            txt_field_emb_size = 0
        elif self.field_word_combination is None or self.field_word_combination == 'none':
            # Strategy 3: no field embeddings
            self.txt_field_embedding = None
            txt_field_emb_size = 0

        # Combined field-word feature size
        self.field_word_size = txt_field_emb_size + self.word_size + freq_pos
        self.extractor_model = extractor_opt['model']

        # ========== Textual extractor ==========
        # Whether to fuse categorical vectors into the textual encoder input
        self.logger.info("==> Textual Encoder: use categorical data={}".format(extractor_opt['use_categorical']))
        self.extractor_use_categorical = extractor_opt['use_categorical']
        # Encoder input = field-word + categorical (if enabled)
        extractor_input_size = self.field_word_size + categorical_encoder.getOutputSize() if extractor_opt[
            'use_categorical'] else self.field_word_size

        self.logger.info("==> Textual Encoder: model={}, input_size={}, output_size={}, use categorical data={}".format(
            extractor_opt['model'], extractor_input_size, self.field_word_size, extractor_opt['use_categorical']))

        # ========== Encoder backbone ==========
        if extractor_opt['model'] in ('lstm', 'gru'):
            # RNN (LSTM/GRU)
            self.encoder = SortedRNNEncoder(extractor_opt["model"], self.field_word_size, extractor_opt["hidden_size"], 1, extractor_opt["bidirectional"])
            self.field_word_size = self.encoder.getOutputSize()  # update output dim
            self.logger.info("==> Encoder: Sorted RNN {} bi={}".format(extractor_opt["model"], extractor_opt["bidirectional"]))
        if extractor_opt['model'] in ('linear+lstm', 'linear+gru'):
            # Linear projection + RNN
            rnn_type =  extractor_opt['model'][-4:]  # RNN type suffix

            # Linear down-projection first
            self.linear_encoder = nn.Linear(extractor_input_size, self.field_word_size)
            # Then RNN
            self.encoder = SortedRNNEncoder(rnn_type, self.field_word_size, extractor_opt["hidden_size"], 1, extractor_opt["bidirectional"])
            self.field_word_size = self.encoder.getOutputSize()
            self.logger.info("==> Encoder: Residual FC + Sorted RNN {} bi={}".format(extractor_opt["model"], extractor_opt["bidirectional"]))
        elif extractor_opt['model'] == 'linear':
            # Linear encoder only
            self.encoder = nn.Linear(extractor_input_size, self.field_word_size)
            self.logger.info("==> Encoder: Residual FC")
        elif extractor_opt['model'] == 'highway':
            # Highway-style gating
            self.encoder = nn.Linear(extractor_input_size, self.field_word_size)
            self.gate = nn.Linear(extractor_input_size, self.field_word_size)  # gate

            self.logger.info("==> Encoder: highway")
        elif extractor_opt['model'] == 'word':
            # Word embeddings only (no extra encoder)
            pass
        elif extractor_opt['model'] == 'bert':
            # BERT encoder
            self.encoder = BERTExtractor(
                model_name='/root/autodl-fs/bert-base-uncased',
                max_length=256,
                pooling_strategy='mean',
                dropout=extractor_opt.get('dropout', 0.1),
                freeze_layers=[0, 1, 2]
            )
            self.field_word_size = self.encoder.getOutputSize()
            self.logger.info("==> Encoder: BERT /root/autodl-fs/bert-base-uncased pooling=mean")
        elif extractor_opt['model'] == 'hybrid':
            # Hybrid: multiple parallel encoders + fusion
            self.hybrid_mode = True

            # ========== Parallel encoders ==========
            # 1. Linear path
            self.linear_encoder = nn.Linear(extractor_input_size, self.field_word_size)
            self.linear_dropout = nn.Dropout(extractor_opt.get('dropout', 0.1))
            
            # 2. LSTM branch
            lstm_hidden_size = extractor_opt.get('lstm_hidden_size', 256)
            lstm_layers = extractor_opt.get('lstm_layers', 2)
            self.lstm_encoder = SortedRNNEncoder(
                'lstm', 
                self.field_word_size, 
                lstm_hidden_size,
                lstm_layers, 
                extractor_opt.get('bidirectional', True)
            )
            self.lstm_dropout = nn.Dropout(extractor_opt.get('dropout', 0.1))
            
            # 3. CNN branch
            cnn_filters = extractor_opt.get('cnn_filters', 256)
            cnn_windows = extractor_opt.get('cnn_windows', [2, 3, 4, 5])
            self.cnn_encoder = CNN(
                inputSize=self.field_word_size,
                windowSizes=cnn_windows,
                nFilters=cnn_filters
            )
            self.cnn_dropout = nn.Dropout(extractor_opt.get('dropout', 0.1))
            self.use_cnn = True
            
            # ========== Attention fusion ==========
            # Branch output sizes
            lstm_output_size = self.lstm_encoder.getOutputSize()
            cnn_output_size = self.cnn_encoder.getOutputSize()
            
            # Multi-head fusion over projected branches
            self.attention_heads = extractor_opt.get('attention_heads', 8)
            self.attention_dim = extractor_opt.get('attention_dim', 256)
            
            # Per-branch projections to common dim
            self.linear_projection = nn.Linear(self.field_word_size, self.attention_dim)
            self.lstm_projection = nn.Linear(lstm_output_size, self.attention_dim)
            self.cnn_projection = nn.Linear(cnn_output_size, self.attention_dim)
            
            # Multi-head attention fusion
            self.multihead_attention = nn.MultiheadAttention(
                embed_dim=self.attention_dim,
                num_heads=self.attention_heads,
                dropout=extractor_opt.get('attention_dropout', 0.1),
                batch_first=True
            )
            
            # Final fusion linear
            self.fusion_layer = nn.Linear(self.attention_dim, self.field_word_size)
            self.fusion_dropout = nn.Dropout(extractor_opt.get('dropout', 0.1))
            
            # Residual path
            self.use_residual = extractor_opt.get('use_residual', True)
            
            # Learnable branch weights (linear, lstm, cnn)
            self.encoder_weights = nn.Parameter(torch.ones(3))  # linear, lstm, cnn

            # No single backbone; hybrid handles forward
            self.encoder = None
            self.logger.info("==> Encoder: Enhanced Hybrid (Linear+LSTM+CNN) with attention fusion")
            self.logger.info("==> LSTM: hidden_size={}, layers={}, bidirectional={}".format(
                lstm_hidden_size, lstm_layers, extractor_opt.get('bidirectional', True)))
            self.logger.info("==> CNN: filters={}, windows={}".format(cnn_filters, cnn_windows))
            self.logger.info("==> Attention: heads={}, dim={}".format(self.attention_heads, self.attention_dim))
        elif extractor_opt['model'] == 'ensemble':
            # Ensemble: multiple encoders + weighted vote
            self.ensemble_mode = True
            self.ensemble_encoders = nn.ModuleList()

            # 1. Linear
            self.ensemble_encoders.append(nn.Linear(extractor_input_size, self.field_word_size))
            
            # 2. LSTM
            self.ensemble_encoders.append(SortedRNNEncoder(
                'lstm', 
                self.field_word_size, 
                150,  # fixed LSTM hidden size
                1, 
                extractor_opt.get('bidirectional', True)
            ))
            
            # 3. Voting weights
            self.ensemble_weights = nn.Parameter(torch.ones(len(self.ensemble_encoders)))

            # Ensemble forward; no single self.encoder
            self.encoder = None
            self.logger.info("==> Encoder: Ensemble (Linear+LSTM) with weighted voting")

        # ========== Post-extraction regularization ==========
        # Dropout after encoder
        self.extraction_dropout = Dropout(extractor_opt["dropout"]) if extractor_opt["dropout"] > 0.0 else None
        # Layer norm
        self.extraction_norm = LayerNorm(extractor_opt) if extractor_opt['layer_norm'] else None

        # ========== Matching stage ==========
        # If true, only candidate-side context in attention
        self.onlyCandidate = classifier_opt['only_candidate']
        anchor_cand_att = not self.onlyCandidate  # anchor-candidate bidirectional attention

        # Matching type + residual
        self.matching_type = matching_opt["type"]
        self.residual = matching_opt["residual"]
        self.logger.info("===> Compare: residual connection={}".format(self.residual))

        # ========== Optional domain-aware gate ==========
        # Scalar gate in (0,1) from categorical pair; scales sequences before attention/compare
        self.domain_aware = matching_opt.get('domain_aware_attention', False) and (categorical_encoder is not None)
        self.domain_gate_mode = matching_opt.get('domain_gate_mode', 'mul')
        self.domain_gate_hidden = matching_opt.get('domain_gate_hidden', 32)
        if self.domain_aware:
            dom_in = categorical_encoder.getOutputSize() * 2
            self.domain_gate = nn.Sequential(
                nn.Linear(dom_in, self.domain_gate_hidden),
                nn.ReLU(),
                nn.Linear(self.domain_gate_hidden, 1),
                nn.Sigmoid()
            )
            self.logger.info("==> Domain-aware attention: enabled (mode={}, hidden={})".format(
                self.domain_gate_mode, self.domain_gate_hidden
            ))
        else:
            self.domain_gate = None

        # ========== Per-field soft alignment ==========
        # Separate strategies for summary / description / categorical
        self.separate_alignment = matching_opt.get('separate_alignment', False)
        if self.separate_alignment:
            self.logger.info("==> Separate soft alignment: enabled")
            
            # Per-head config dict
            separate_config = matching_opt.get('separate_config', {})
            
            # Summary branch
            summary_config = separate_config.get('summary', {})
            self.summary_alignment_strategy = summary_config.get('strategy', 'soft_attention')
            self.summary_attention_hidden = summary_config.get('attention_hidden', self.field_word_size)
            self.summary_comparison_func = summary_config.get('comparison_func', 'submult+nn')
            
            # Description branch
            desc_config = separate_config.get('description', {})
            self.desc_alignment_strategy = desc_config.get('strategy', 'hierarchical_attention')
            self.desc_attention_hidden = desc_config.get('attention_hidden', self.field_word_size)
            self.desc_comparison_func = desc_config.get('comparison_func', 'submult+nn')
            
            # Categorical branch
            cat_config = separate_config.get('categorical', {})
            self.cat_alignment_strategy = cat_config.get('strategy', 'semantic_similarity')
            self.cat_attention_hidden = cat_config.get('attention_hidden', categorical_encoder.getOutputSize() if categorical_encoder else 64)
            
            # Field-specific attention modules
            if self.summary_alignment_strategy == 'soft_attention':
                self.summary_attention = DotAttention(anchor_cand_att, scale=1/math.sqrt(self.summary_attention_hidden))
            elif self.summary_alignment_strategy == 'hierarchical_attention':
                self.summary_attention = SelfAttention(self.field_word_size, self.summary_attention_hidden, 2)
            elif self.summary_alignment_strategy == 'cross_attention':
                self.summary_attention = GeneralAttention(self.field_word_size, self.field_word_size, anchor_cand_att)
            
            if self.desc_alignment_strategy == 'soft_attention':
                self.desc_attention = DotAttention(anchor_cand_att, scale=1/math.sqrt(self.desc_attention_hidden))
            elif self.desc_alignment_strategy == 'hierarchical_attention':
                self.desc_attention = SelfAttention(self.field_word_size, self.desc_attention_hidden, 3)
            elif self.desc_alignment_strategy == 'cross_attention':
                self.desc_attention = GeneralAttention(self.field_word_size, self.field_word_size, anchor_cand_att)
            
            # Field-specific comparison ops
            if self.summary_comparison_func == 'submult+nn':
                self.summary_comparison = SubMultiNN(self.field_word_size, self.field_word_size)
            elif self.summary_comparison_func == 'mult':
                self.summary_comparison = Mult()
            elif self.summary_comparison_func == 'nn':
                self.summary_comparison = NN(self.field_word_size, self.field_word_size)
            
            if self.desc_comparison_func == 'submult+nn':
                self.desc_comparison = SubMultiNN(self.field_word_size, self.field_word_size)
            elif self.desc_comparison_func == 'mult':
                self.desc_comparison = Mult()
            elif self.desc_comparison_func == 'nn':
                self.desc_comparison = NN(self.field_word_size, self.field_word_size)
            
            # Fusion after separate heads — dims fixed lazily at runtime
            # Placeholders until first forward knows concat width
            self.separate_fusion_input_size = None  # resolved on first forward
            self.separate_fusion = None  # built on first forward
            self.separate_fusion_dropout = matching_opt.get('separate_fusion_dropout', 0.1)
            
            # Norm/dropout after separate alignment
            self.separate_norm = LayerNorm(self.field_word_size) if matching_opt.get('separate_layer_norm', False) else None
            self.separate_dropout = Dropout(matching_opt.get('separate_dropout', 0.1)) if matching_opt.get('separate_dropout', 0.1) > 0.0 else None
            
            self.logger.info("==> Summary alignment: strategy={}, comparison={}".format(
                self.summary_alignment_strategy, self.summary_comparison_func))
            self.logger.info("==> Description alignment: strategy={}, comparison={}".format(
                self.desc_alignment_strategy, self.desc_comparison_func))
            self.logger.info("==> Categorical alignment: strategy={}".format(self.cat_alignment_strategy))
        else:
            self.logger.info("==> Separate soft alignment: disabled (using unified alignment)")
            self.summary_attention = None
            self.desc_attention = None
            self.summary_comparison = None
            self.desc_comparison = None
            self.separate_fusion = None
            self.separate_norm = None
            self.separate_dropout = None

        if matching_opt is None or matching_opt["type"] == 'none':
            # No soft-alignment attention
            self.soft_alignment_attention = None
            self.logger.info("==> Without Matching")
        elif matching_opt["type"] == 'mean':
            # Compare using mean-pooled vectors
            self.logger.info("==> Compare with the mean vector of the other report")
            self.soft_alignment_attention = None

            # ========== Comparison function ==========
            if matching_opt['comparison_func'] == 'submult+nn':
                # SubMultiNN: subtract/multiply/MLP
                self.logger.info("===> Compare: SubMultiNN")
                self.cmp_matching_attention = SubMultiNN(self.field_word_size, self.field_word_size)
            elif matching_opt['comparison_func'] == 'mult':
                # MULT: elementwise product
                self.logger.info("===> Compare: MULT")
                self.cmp_matching_attention = Mult()
            elif matching_opt['comparison_func'] == 'nn':
                # NN: MLP compare
                self.logger.info("===> Compare: NN")
                self.cmp_matching_attention = NN(self.field_word_size, self.field_word_size)

            # Matching norm/dropout
            self.matching_norm = LayerNorm(self.field_word_size) if matching_opt['layer_norm'] else None
            self.matching_dropout = Dropout(matching_opt['dropout']) if matching_opt['dropout'] > 0.0 else None

            # Config sanity check
            if not self.residual or not anchor_cand_att:
                raise Exception("matching_type=mean only accepted residual({}) and query+candidate({})".format(self.residual, anchor_cand_att))
        elif matching_opt["type"] == 'partial_compare':
            # ========== Partial compare ==========
            # Attention + comparison function
            attention_opt = matching_opt['attention']
            attention_hidden_size = self.field_word_size if attention_opt == 'dot_product' else matching_opt[
                'attention_hidden_size']
            # Scale for numerical stability in dot-product attention
            scale = 1 / math.sqrt(attention_hidden_size) if matching_opt['scaled_attention'] else None

            # ========== Attention type ==========
            if attention_opt == 'dot_product':
                # Dot-product attention (query-key similarity)
                self.logger.info(
                    "===> Attention: dot_product. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = DotAttention(False, scale)
            elif attention_opt == "tan2016":
                # Tan2016 tanh-based attention
                self.logger.info(
                    "===> Attention: tanh1016. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = Tan2016Attention(self.field_word_size, matching_opt['attention_hidden_size'])
            
            # ========== Comparison function ==========
            if matching_opt['comparison_func'] == 'submult+nn':
                # SubMultiNN: subtract/multiply/MLP for diff + similarity
                self.logger.info("===> Compare: SubMultiNN")
                self.cmp_matching_attention = SubMultiNN(self.field_word_size, self.field_word_size)
            elif matching_opt['comparison_func'] == 'mult':
                # MULT: elementwise product for interactions
                self.logger.info("===> Compare: MULT")
                self.cmp_matching_attention = Mult()
            elif matching_opt['comparison_func'] == 'nn':
                # NN: MLP learns a flexible compare function
                self.logger.info("===> Compare: NN")
                self.cmp_matching_attention = NN(self.field_word_size, self.field_word_size)

            # Matching norm/dropout
            self.matching_norm = LayerNorm(self.field_word_size) if matching_opt['layer_norm'] else None
            self.matching_dropout = Dropout(matching_opt['dropout']) if matching_opt['dropout'] > 0.0 else None

            # Partial compare needs residual + anchor-candidate attention
            if not self.residual or not anchor_cand_att:
                raise Exception(
                    "matching_type=mean only accepted residual({}) and query+candidate({})".format(self.residual, anchor_cand_att))
        elif matching_opt["type"] == 'partial':
            # ========== Partial matching ==========
            # Attention only (no separate compare module)
            attention_opt = matching_opt['attention']
            attention_hidden_size = self.field_word_size if attention_opt == 'dot_product' else matching_opt[
                'attention_hidden_size']
            # Attention scale
            scale = 1 / math.sqrt(attention_hidden_size) if matching_opt['scaled_attention'] else None

            self.logger.info("==> Partial Matching")

            # ========== Attention type ==========
            if attention_opt == 'dot_product':
                # Dot-product attention (query-key similarity)
                self.logger.info(
                    "===> Attention: dot_product. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = DotAttention(False, scale)
            elif attention_opt == "tan2016":
                # Tan2016 tanh-based attention
                self.logger.info(
                    "===> Attention: tanh1016. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = Tan2016Attention(self.field_word_size, matching_opt['attention_hidden_size'])
        elif matching_opt["type"] == 'full':
            # ========== Full matching ==========
            # Full attention stack (core SABD matcher)
            self.logger.info("==> Full Matching")
            attention_opt = matching_opt['attention']
            attention_hidden_size = self.field_word_size if attention_opt == 'dot_product' else matching_opt[
                'attention_hidden_size']
            # Scale for stable dot-product attention
            scale = 1 / math.sqrt(attention_hidden_size) if matching_opt['scaled_attention'] else None

            if attention_opt == 'dot_product':
                # Dot-product attention (query-key similarity)
                self.logger.info(
                    "===> Attention: dot_product. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = DotAttention(anchor_cand_att, scale)
            elif attention_opt == "parikh":
                # Parikh-style attention (mean-based)
                self.logger.info(
                    "===> Attention: parikh. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = ParikhAttention(self.field_word_size, matching_opt['attention_hidden_size'], nn.ReLU(), False,
                                                                anchor_cand_att, scale)
            elif attention_opt == "parikh_linear":
                # Parikh linear (no nonlinearity in projection)
                self.logger.info(
                    "===> Attention: parikh_linear. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = ParikhAttention(self.field_word_size, matching_opt['attention_hidden_size'], None, False, anchor_cand_att, scale)
            elif attention_opt == "query_key":
                # Query-key attention
                self.logger.info(
                    "===> Attention: query_key. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = ParikhAttention(self.field_word_size, matching_opt['attention_hidden_size'], None, True, anchor_cand_att, scale)
            elif attention_opt == "query_key_non_linear":
                # Query-key attention with nonlinearity
                self.logger.info(
                    "===> Attention: query_key_non_linear. scale: {}; hidden_size: {}".format(scale, attention_hidden_size))
                self.soft_alignment_attention = ParikhAttention(self.field_word_size, matching_opt['attention_hidden_size'], nn.ReLU(), True, anchor_cand_att, scale)
            if matching_opt['comparison_func'] == 'submult+nn':
                # SubMultiNN compare
                self.logger.info("===> Compare: SubMultiNN")
                self.cmp_matching_attention = SubMultiNN(self.field_word_size, self.field_word_size)
            elif matching_opt['comparison_func'] == 'mult':
                # MULT compare
                self.logger.info("===> Compare: MULT")
                self.cmp_matching_attention = Mult()
            elif matching_opt['comparison_func'] == 'nn':
                # NN compare
                self.logger.info("===> Compare: NN")
                self.cmp_matching_attention = NN(self.field_word_size, self.field_word_size)

            self.matching_norm = LayerNorm(self.field_word_size) if matching_opt['layer_norm'] else None
            self.matching_dropout = Dropout(matching_opt['dropout']) if matching_opt['dropout'] > 0.0 else None

        # ========== Aggregation ==========
        # Pool sequence of compared features into a fixed-size vector
        if aggregate_opt['model'] == 'cnn':
            # CNN aggregation
            self.logger.info("==> Aggregate: CNN")
            self.agg = CNN(self.field_word_size, aggregate_opt['nfilters'], aggregate_opt['window_sizes'])
            self.agg_out_size = self.agg.getOutputSize()
        elif aggregate_opt['model'] == 'self_att':
            # Self-attention aggregation
            self.logger.info("==> Aggregate: self_att(hidden_size={}, n_hops={})".format(aggregate_opt['hidden_size'], aggregate_opt['n_hops']))
            self.agg = SelfAttention(self.field_word_size, aggregate_opt['hidden_size'], aggregate_opt['n_hops'])
            self.agg_out_size = self.agg.getOutputSize()
            self.min_sentences = 0
        elif aggregate_opt['model'] in ('lstm', 'gru'):
            # RNN aggregation
            self.agg = SortedRNNEncoder(aggregate_opt["model"], self.field_word_size, aggregate_opt['hidden_size'], 1, aggregate_opt["bidirectional"])
            self.agg_out_size = self.agg.getOutputSize() * 2  # bidirectional doubles dim
            self.logger.info("==> Aggregate: Sorted RNN {} bi={}".format(aggregate_opt["model"], aggregate_opt["bidirectional"]))
        elif aggregate_opt['model'] == 'transformer':
            # Transformer aggregation
            self.logger.info("==> Aggregate: Transformer")
            # Read keys directly for Sacred compatibility
            hidden_size = aggregate_opt['hidden_size'] if 'hidden_size' in aggregate_opt else 64
            num_layers = aggregate_opt['num_layers'] if 'num_layers' in aggregate_opt else 1
            num_heads = aggregate_opt['num_heads'] if 'num_heads' in aggregate_opt else 4
            ffn_size = aggregate_opt['ffn_size'] if 'ffn_size' in aggregate_opt else 256
            dropout = aggregate_opt['dropout'] if 'dropout' in aggregate_opt else 0.1
            max_length = aggregate_opt['max_length'] if 'max_length' in aggregate_opt else 128
            pooling = aggregate_opt['pooling'] if 'pooling' in aggregate_opt else 'cls'
            
            self.logger.info("==> Transformer config: hidden_size={}, num_layers={}, num_heads={}, ffn_size={}, dropout={}, max_length={}, pooling={}".format(
                hidden_size, num_layers, num_heads, ffn_size, dropout, max_length, pooling))
            
            self.agg = TransformerAggregator(
                input_size=self.field_word_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                num_heads=num_heads,
                ffn_size=ffn_size,
                dropout=dropout,
                max_length=max_length,
                pooling=pooling
            )
            self.agg_out_size = self.agg.getOutputSize()
            self.min_sentences = 0
        elif aggregate_opt['model'] == 'mean+max':
            # Mean + max pooling aggregation
            self.logger.info("==> Aggregate: mean+max)")
            self.agg_out_size = 2 * self.field_word_size  # concat mean and max
            self.min_sentences = 0
        elif aggregate_opt['model'] == 'none':
            # No aggregation module
            self.logger.info("==> Aggregate: None)")
            self.agg_out_size = self.field_word_size
        else:
            raise Exception('Unknown parameter name %s' % aggregate_opt['model'])

        self.aggregate_model = aggregate_opt['model']

        # ========== Categorical compare path ==========
        # Fuse/compare categorical vectors for the classifier
        if categorical_encoder is not None:
            # Optional Hadamard (elementwise) difference between anchor/candidate cats
            self.hadamard_diff_categorical = classifier_opt["hadamard_diff_categorical"]
            # Input size: concat originals and optional Hadamard diff
            categorical_input_size = categorical_encoder.getOutputSize() * 2 * (int(self.hadamard_diff_categorical) + 1)

            # Dropout on categorical path
            self.categorical_dropout = Dropout(classifier_opt['categorical_dropout']) if classifier_opt['categorical_dropout'] > 0.0 else None

            if classifier_opt['categorical_hidden_layer'] is None or classifier_opt['categorical_hidden_layer'] < 1:
                # No hidden FC on categoricals
                self.categorical_hidden = None
                categorical_cmp_size = categorical_input_size

                self.logger.info("==> Classification: categorical embedding hadamard_diff={}, dropout={}".format(
                    self.hadamard_diff_categorical, classifier_opt['categorical_dropout']))
            else:
                # Hidden FC on categoricals
                self.categorical_hidden = nn.Linear(categorical_input_size, classifier_opt['categorical_hidden_layer'])
                categorical_cmp_size = classifier_opt['categorical_hidden_layer']

                self.logger.info(
                    "==> Classification: Categorical FC({},{}), hadamard_diff={}, dropout={}".format(
                        self.categorical_hidden.in_features, self.categorical_hidden.out_features,
                        self.hadamard_diff_categorical, classifier_opt['categorical_dropout']))
        else:
            # No categorical encoder
            self.categorical_hidden = None
            categorical_cmp_size = 0

        # ========== Textual compare path ==========
        # Fuse aggregated textual embeddings for classifier input
        self.hadamard_diff_textual = classifier_opt['hadamard_diff_textual']
        # Count of Hadamard-diff channels for text
        m = 2 if self.hadamard_diff_textual and not self.onlyCandidate else 0
        # Count of raw embedding channels
        n = 1 if self.onlyCandidate else 2

        # Textual classifier input size
        textual_input_size = n * self.agg_out_size + m * self.agg_out_size

        if classifier_opt['textual_hidden_layer'] is None or classifier_opt['textual_hidden_layer'] < 1 \
                or self.onlyCandidate:
            # No hidden FC on textual path
            self.textual_hidden = None
            textual_cmp_size = textual_input_size

            self.logger.info("==> Classification: report embedding hadamard_diff={},dropout={}".format(
                self.hadamard_diff_textual, aggregate_opt['dropout']))
        else:
            # Hidden FC on textual path
            self.textual_hidden = nn.Linear(textual_input_size, classifier_opt['textual_hidden_layer'])
            textual_cmp_size = classifier_opt['textual_hidden_layer']

            self.logger.info("==> Classification: Textual FC({},{}) hadamard_diff={},dropout={}".format(
                self.textual_hidden.in_features, self.textual_hidden.out_features, self.hadamard_diff_textual,
                aggregate_opt['dropout']))

        # ========== Classifier MLP ==========
        # Dropout after aggregation
        self.aggregation_dropout = Dropout(aggregate_opt['dropout']) if aggregate_opt['dropout'] > 0.0 else None

        # Stack classifier layers
        seq = []
        last = categorical_cmp_size + textual_cmp_size  # categorical + textual
        self.logger.info("==> Only candidate embedding: {}".format(self.onlyCandidate))

        # Hidden blocks
        for currentSize in classifier_opt['hidden_size']:
            seq.append(nn.Linear(last, currentSize))  # linear

            # Norm choice
            if classifier_opt['layer_norm']:
                seq.append(LayerNorm(currentSize))  # layer norm
            elif classifier_opt['batch_normalization']:
                seq.append(BatchNorm1d(currentSize))  # batch norm
            else:
                self.classifier_norm = None

            seq.append(nn.ReLU())  # activation

            # Dropout
            if classifier_opt['dropout'] > 0.0:
                seq.append(nn.Dropout(classifier_opt['dropout']))

            self.logger.info("==> Create Hidden Layer (%d,%d) in the classifier" % (last, currentSize))
            last = currentSize

        # Output logit
        seq.append(nn.Linear(last, 1))

        # Output nonlinearity
        if classifier_opt['output_act'] == 'sigmoid':
            seq.append(nn.Sigmoid())
        elif classifier_opt['output_act'] == 'tanh':
            seq.append(nn.Tanh())

        self.classifier = Sequential(*seq)

        # ========== Classifier flags ==========
        # Mirror only-candidate flag from config
        self.only_candidate = classifier_opt.get('only_candidate', False)

        # Log summary
        self.logger.info("==> SABD Model Configuration")
        self.logger.info("==> Only candidate mode: {}".format(self.only_candidate))

        # ===== Graph enhancement and GNN init =====
        import os as _os
        self.graph_enabled = False
        self.graph_dim = 0
        self.graph_matrix = None
        self.graph_id2idx = None
        self.graph_fuse = None
        self.graph_enhancement = None
        
        # Get graph configuration
        graph_opt = extractor_opt.get('graph') if isinstance(extractor_opt, dict) else None
        gnn_opt = extractor_opt.get('gnn') if isinstance(extractor_opt, dict) else None
        fusion_opt = extractor_opt.get('graph_fusion') if isinstance(extractor_opt, dict) else None
        
        if graph_opt and graph_opt.get('enabled', False):
            try:
                import json as _json
                import numpy as _np
                
                # Load basic graph embeddings
                emb_path = graph_opt.get('emb_path')
                map_path = graph_opt.get('map_path')
                self.graph_dim = int(graph_opt.get('dim', 0) or 0)
                
                if emb_path and map_path and self.graph_dim > 0 and _os.path.exists(emb_path) and _os.path.exists(map_path):
                    with open(map_path, 'r', encoding='utf-8') as f:
                        self.graph_id2idx = _json.load(f)
                    mat = _np.load(emb_path)
                    
                    if mat.ndim == 2 and mat.shape[1] == self.graph_dim:
                        self.graph_matrix = torch.from_numpy(mat).float()
                        self.graph_enabled = True
                        
                        # Initialize graph enhancement module if GNN config is provided
                        if gnn_opt and fusion_opt:
                            try:
                                from model.gnn_module import GraphEnhancementModule
                                
                                # Calculate input dimensions
                                text_dim = self.agg_out_size
                                graph_dim = self.graph_dim
                                output_dim = self.agg_out_size
                                
                                # Initialize graph enhancement module
                                self.graph_enhancement = GraphEnhancementModule(
                                    text_dim=text_dim,
                                    graph_dim=graph_dim,
                                    output_dim=output_dim,
                                    gnn_config=gnn_opt,
                                    fusion_config=fusion_opt
                                )
                                
                                self.logger.info(f"==> Graph enhancement with GNN ON - type: {gnn_opt.get('type', 'unknown')}")
                                self.logger.info(f"==> GNN layers: {gnn_opt.get('layers', 3)}")
                                self.logger.info(f"==> Fusion method: {fusion_opt.get('fusion_method', 'unknown')}")
                                
                            except ImportError as e:
                                self.logger.warning(f"GNN module import failed: {e}")
                                self.logger.info("==> Falling back to basic graph fusion")
                                # Fallback to basic graph fusion
                                self.graph_fuse = nn.Sequential(
                                    nn.Linear(self.agg_out_size + self.graph_dim, self.agg_out_size),
                                    nn.Tanh()
                                )
                        else:
                            # Use basic graph fusion if no GNN config
                            self.graph_fuse = nn.Sequential(
                                nn.Linear(self.agg_out_size + self.graph_dim, self.agg_out_size),
                                nn.Tanh()
                            )
                        
                        # Set up dropout
                        gd = float(graph_opt.get('dropout', 0.0) or 0.0)
                        self.graph_dropout = Dropout(gd) if gd > 0 else None
                        
                        self.logger.info(f"==> Graph fusion ON dim={self.graph_dim}")
                        
                    else:
                        self.logger.warning("Graph emb dim mismatch or invalid shape. Fusion OFF.")
                else:
                    self.logger.info("Graph files missing or dim=0. Fusion OFF.")
            except Exception as e:
                self.logger.warning(f"Graph fusion init failed: {e}")

    def encode(self, *inputs):
        """
        Encode one side (anchor or candidate): categorical + textual features.

        Args:
        - inputs: (categorical_input, textual_input) or textual_input only

        Returns:
        - encoded token sequence and mask for matching/aggregation
        """
        # ========== Parse batch ==========
        if self.categorical_encoder is not None:
            # Split categorical vs textual when encoder exists
            categorical_input, textual_input = inputs
        else:
            # No categorical encoder; text-only batch
            categorical_input = None
            textual_input = inputs[0]

        # Unpack textual batch tuple
        word_input = textual_input[0]      # word ids
        field_info = textual_input[1]      # field ids (summary/desc/other)
        tf_input = textual_input[2]        # optional TF
        lengths = textual_input[3]         # sequence lengths

        # Mask non-padding positions
        mask = (word_input != self.paddingId).float()

        # ========== Categorical encoding ==========
        if categorical_input is not None:
            # Encode structured fields (product, component, version, ...)
            categorical_emb = self.categorical_encoder(*categorical_input)
        else:
            categorical_emb = None

        # ========== Word embeddings ==========
        # ids -> vectors
        word_emb = self.word_embedding(word_input)

        # ========== Field-word fusion ==========
        if self.field_word_combination == 'cat':
            # Strategy 1: concat field + word
            field_emb = self.txt_field_embedding(field_info)
            if self.freq:
                # With TF: concat field emb, word emb, TF
                field_word_emb = torch.cat([field_emb, word_emb, tf_input.unsqueeze(2)], dim=2)
            else:
                # No TF: concat field + word only
                field_word_emb = torch.cat([field_emb, word_emb], dim=2)
        elif self.freq:
            # Strategy 2: no field emb, optional TF channel
            field_word_emb = torch.cat([word_emb, tf_input.unsqueeze(2)], dim=2)
        else:
            # Strategy 3: word embeddings only
            field_word_emb = word_emb

        # ========== Embedding dropout ==========
        if self.emb_dropout is not None:
            # Dropout on embeddings
            field_word_emb = self.emb_dropout(field_word_emb)

        # ========== Encoder forward ==========
        ext_model = self.extractor_model

        # ========== Fuse categorical into tokens ==========
        if self.extractor_use_categorical:
            # Broadcast categorical vector to each token
            expanded_categorical = categorical_emb.unsqueeze(1).expand((-1, field_word_emb.shape[1], -1))
            # Concat categorical + token features
            extractor_input = torch.cat([expanded_categorical, field_word_emb], dim=2)
        else:
            # No categorical fusion
            extractor_input = field_word_emb

        # ========== Backbone encoder ==========
        if ext_model == 'linear':
            # Linear + ReLU + residual to field-word
            encoder_output = F.relu(self.encoder(extractor_input)) + field_word_emb
            apply_mask = True
        elif ext_model == 'highway':
            # Highway gating over token features
            gate = torch.sigmoid(self.gate(extractor_input))
            encoder_output = F.relu(self.encoder(extractor_input)) * gate + (1 - gate) * field_word_emb
            apply_mask = True
        elif ext_model == 'word':
            # Word embeddings only (no extra encoder)
            encoder_output = field_word_emb
            apply_mask = False
        elif ext_model in ('gru', 'lstm'):
            # RNN over tokens
            encoder_output = self.encoder(extractor_input, None, lengths)[0]
            apply_mask = False
        elif ext_model in ('linear+gru', 'linear+lstm'):
            # Linear residual then RNN
            fc_output = F.relu(self.linear_encoder(extractor_input)) + field_word_emb
            encoder_output = self.encoder(fc_output, None, lengths)[0]
            apply_mask = False
        elif ext_model == 'bert':
            # BERT path (expects tokenized dict or falls back)
            # Re-pack textual batch for BERT when needed
            # textual_input[0] may already be a HF-style dict
            if isinstance(textual_input[0], dict):
                # Already BERT token dict
                bert_inputs = textual_input[0]
                encoder_output = self.encoder(bert_inputs)
                # Pool is [B, H] -> broadcast to pseudo-seq [B, 1, H]
                encoder_output = encoder_output.unsqueeze(1)
                apply_mask = False
            else:
                # Legacy id path: real BERT tokenization would go here
                # Fallback: linear+residual like linear encoder
                encoder_output = F.relu(self.encoder(extractor_input)) + field_word_emb
                apply_mask = True
        elif ext_model == 'hybrid':
            # Hybrid parallel branches
            # 1. Linear
            linear_output = F.relu(self.linear_encoder(extractor_input))
            linear_output = self.linear_dropout(linear_output)
            
            # 2. LSTM
            lstm_output = self.lstm_encoder(extractor_input, None, lengths)[0]
            lstm_output = self.lstm_dropout(lstm_output)
            
            # 3. CNN
            if self.use_cnn:
                cnn_output = self.cnn_encoder(extractor_input)
                # CNN is sentence-level; tile across time
                cnn_output = cnn_output.unsqueeze(1).expand(-1, lstm_output.size(1), -1)
                cnn_output = self.cnn_dropout(cnn_output)
            else:
                cnn_output = None
            
            # 4. Attention fusion over branches
            # Project each branch to common dim
            linear_proj = self.linear_projection(linear_output)
            lstm_proj = self.lstm_projection(lstm_output)
            
            if self.use_cnn:
                cnn_proj = self.cnn_projection(cnn_output)
                # Stack projected branches
                query = torch.stack([linear_proj, lstm_proj, cnn_proj], dim=1)  # [batch, 3, seq_len, attention_dim]
            else:
                query = torch.stack([linear_proj, lstm_proj], dim=1)  # [batch, 2, seq_len, attention_dim]
            
            # Multi-head self-attn over stacked branches (memory-aware)
            batch_size, num_encoders, seq_len, attention_dim = query.shape
            
            # Chunked attention along time to save memory
            chunk_size = min(seq_len, 100)  # cap chunk length
            attended_features_list = []
            
            for i in range(0, seq_len, chunk_size):
                end_idx = min(i + chunk_size, seq_len)
                query_chunk = query[:, :, i:end_idx, :]
                query_reshaped = query_chunk.view(batch_size * num_encoders, end_idx - i, attention_dim)
                
                # Self-attention on reshaped chunk
                with torch.cuda.amp.autocast(enabled=False):  # full precision for stability
                    attended_chunk, _ = self.multihead_attention(
                        query_reshaped, query_reshaped, query_reshaped
                    )
                
                attended_chunk = attended_chunk.view(batch_size, num_encoders, end_idx - i, attention_dim)
                attended_features_list.append(attended_chunk)
            
            # Concatenate time chunks
            attended_features = torch.cat(attended_features_list, dim=2)
            
            # Learnable softmax weights over branches
            weights = F.softmax(self.encoder_weights[:num_encoders], dim=0)
            fused_features = torch.sum(attended_features * weights.view(1, -1, 1, 1), dim=1)  # [batch, seq_len, attention_dim]
            
            # Final fusion linear
            encoder_output = self.fusion_layer(fused_features)
            encoder_output = self.fusion_dropout(encoder_output)
            
            # Residual path
            if self.use_residual:
                encoder_output = encoder_output + linear_output
            
            apply_mask = False
        elif ext_model == 'ensemble':
            # Ensemble: weighted blend of branches
            ensemble_outputs = []
            
            # 1. Linear
            linear_output = F.relu(self.ensemble_encoders[0](extractor_input))
            ensemble_outputs.append(linear_output)
            
            # 2. LSTM
            lstm_output = self.ensemble_encoders[1](extractor_input, None, lengths)[0]
            ensemble_outputs.append(lstm_output)
            
            # 3. Weighted sum
            weights = F.softmax(self.ensemble_weights, dim=0)
            encoder_output = sum(w * out for w, out in zip(weights, ensemble_outputs))
            
            apply_mask = False

        # ========== Field embedding add path ==========
        if self.field_word_combination == 'add':
            # Add field embedding to encoder outputs
            encoder_output = encoder_output + self.txt_field_embedding(field_info)

        if apply_mask:
            final_output = encoder_output * mask.unsqueeze(2)
        else:
            final_output = encoder_output

        if self.extraction_norm is not None:
            final_output = self.extraction_norm(final_output)

        if self.extraction_dropout is not None:
            final_output = self.extraction_dropout(final_output)

        # Multi-granularity enhancement removed (raw encoder output)

        return final_output, lengths, categorical_emb, mask

    def forward(self, anchorInputs, candidateInputs, non_candidate_input=None, ids_list=None):
        """
        SABD forward.

        Args:
        - anchorInputs: query (anchor) batch
        - candidateInputs: candidate batch
        - non_candidate_input: optional negative for triplet-style training

        Returns:
        - Pair only: duplicate probability / score
        - With negative: (pos_score, neg_score)
        """
        # ========== Encode ==========
        # Encode query
        anchor, anchor_len, anchor_categorical, anchor_mask = self.encode(*anchorInputs)
        # Encode candidate
        candidate, cand_len, candidate_categorical, cand_mask = self.encode(*candidateInputs)

        # ========== Similarity ==========
        # Query–candidate score
        sim_pair = self.similarity(anchor, anchor_len, anchor_categorical, anchor_mask, 
                                  candidate, cand_len, candidate_categorical, cand_mask)

        # ========== Optional negative ==========
        if non_candidate_input is None:
            # No negative: return query–candidate score only
            return sim_pair

        # Encode negative
        non_candidate, non_cand_len, non_candidate_categorical, non_cand_mask = self.encode(*non_candidate_input)
        # Query–negative score
        sim_neg_pair = self.similarity(anchor, anchor_len, anchor_categorical, anchor_mask, 
                                      non_candidate, non_cand_len, non_candidate_categorical, non_cand_mask)

        # Return (pos, neg) for margin/triplet objectives
        return sim_pair, sim_neg_pair

    def matching(self, attention, matching_layer, anchor, candidate, anchor_mask, cand_mask):
        """
        Attention matching: soft alignment between two encoded reports.

        Args:
        - attention: attention module
        - matching_layer: comparison / matching op
        - anchor: query token states
        - candidate: candidate token states
        - anchor_mask: query padding mask
        - cand_mask: candidate padding mask

        Returns:
        - anchor_comparison, candidate_comparison: per-token match features
        """
        if attention.bidirectional:
            # ========== Bidirectional attention ==========
            # Mutual contexts
            anchor_context, candidate_context, anchor_att, candidate_att = attention(anchor, candidate, anchor_mask, cand_mask)

            # Wang-style compare to aligned context
            # Candidate vs its context from anchor
            candidate_comparison = matching_layer(candidate, candidate_context)
            # Anchor vs its context from candidate
            anchor_comparison = matching_layer(anchor, anchor_context)

            # Mask padded positions
            anchor_comparison = anchor_comparison * anchor_mask.unsqueeze(2)
        else:
            # ========== Unidirectional attention ==========
            # Candidate attends to query only
            candidate_context, candidate_att = attention(anchor, candidate, anchor_mask, cand_mask)
            # Compare candidate tokens to context
            candidate_comparison = matching_layer(candidate, candidate_context)

            # No explicit anchor-side compare tensor
            anchor_comparison = None

        # Mask candidate comparisons
        candidate_comparison = candidate_comparison * cand_mask.unsqueeze(2)

        return anchor_comparison, candidate_comparison

    def similarity(self, anchor, anchor_len, anchor_categorical, anchor_mask, candidate, cand_len, candidate_categorical, candidate_mask, ids_list=None):
        """
        Similarity / duplicate probability between two encoded reports.

        Args:
        - anchor, candidate: token encodings
        - anchor_len, cand_len: lengths (legacy)
        - anchor_categorical, candidate_categorical: categorical vectors
        - anchor_mask, candidate_mask: padding masks

        Returns:
        - Scalar score in [0,1] when classifier ends with sigmoid
        """
        # ========== Optional domain gate ==========
        if self.domain_gate is not None and (anchor_categorical is not None) and (candidate_categorical is not None):
            gate_inp = torch.cat([anchor_categorical, candidate_categorical], dim=1)  # [B, 2*D]
            gate = self.domain_gate(gate_inp).view(-1, 1, 1)  # [B,1,1]
            if self.domain_gate_mode == 'mul':
                anchor = anchor * gate
                candidate = candidate * gate
            # Reserved for bias mode on scores; attention unchanged for now

        # ========== Matching branch ==========
        if self.matching_type is None or self.matching_type == 'none':
            # ========== No matching ==========
            # Pass encoder outputs through
            anchor_after_cmp = anchor
            cand_after_cmp = candidate
            anchor_comparison = None if self.onlyCandidate else True
            
        elif self.matching_type == 'mean':
            # ========== Mean-vector matching ==========
            # Fixed summary vectors via masked mean pooling
            anchor_fixed_representation = meanVector(anchor, anchor_len, True)
            candidate_fixed_representation = meanVector(candidate, cand_len, True)

            # Wang-style compare each side to the other's mean vector
            # Candidate tokens vs query mean
            candidate_comparison = self.cmp_matching_attention(candidate, anchor_fixed_representation)
            # Query tokens vs candidate mean
            anchor_comparison = self.cmp_matching_attention(anchor, candidate_fixed_representation)

            # Mask padding
            anchor_comparison = anchor_comparison * anchor_mask.unsqueeze(2)
            candidate_comparison = candidate_comparison * candidate_mask.unsqueeze(2)

            # Residual: add compare features to token states
            cand_after_cmp  = candidate + candidate_comparison
            anchor_after_cmp = anchor + anchor_comparison

            # ========== Post-matching norm/dropout ==========
            if self.matching_norm is not None:
                # Layer norm
                anchor_after_cmp = self.matching_norm(anchor_after_cmp)
                cand_after_cmp = self.matching_norm(cand_after_cmp)

            if self.matching_dropout is not None:
                # Matching dropout
                anchor_after_cmp = self.matching_dropout(anchor_after_cmp)
                cand_after_cmp = self.matching_dropout(cand_after_cmp)

        elif self.matching_type == 'partial_compare':
            # ========== Partial compare ==========
            # Mean-pooled anchors for attention conditioning
            anchor_fixed_representation = meanVector(anchor, anchor_len, True)
            candidate_fixed_representation = meanVector(candidate, cand_len, True)

            # Soft-alignment contexts from fixed means
            # Candidate tokens attend to query-side mean context
            cand_context, _ = self.soft_alignment_attention(anchor, candidate_fixed_representation, anchor_mask)
            # Query tokens attend to candidate-side mean context
            anchor_context, _ = self.soft_alignment_attention(candidate, anchor_fixed_representation, candidate_mask)

            # Compare tokens to their contexts
            candidate_comparison = self.cmp_matching_attention(candidate, cand_context)
            anchor_comparison = self.cmp_matching_attention(anchor, anchor_context)

            # Mask padding
            anchor_comparison = anchor_comparison * anchor_mask.unsqueeze(2)
            candidate_comparison = candidate_comparison * candidate_mask.unsqueeze(2)

            # Residual: add compare features to token states
            cand_after_cmp = candidate + candidate_comparison
            anchor_after_cmp = anchor + anchor_comparison

            # ========== Post-matching norm/dropout ==========
            if self.matching_norm is not None:
                # Layer norm
                anchor_after_cmp = self.matching_norm(anchor_after_cmp)
                cand_after_cmp = self.matching_norm(cand_after_cmp)

            if self.matching_dropout is not None:
                # Matching dropout
                anchor_after_cmp = self.matching_dropout(anchor_after_cmp)
                cand_after_cmp = self.matching_dropout(cand_after_cmp)

        elif self.matching_type == 'full':
            anchor_comparison, cand_comparison = self.matching(self.soft_alignment_attention, self.cmp_matching_attention, anchor, candidate, anchor_mask, candidate_mask)
            if self.residual:
                cand_after_cmp = candidate + cand_comparison
            else:
                cand_after_cmp = cand_comparison

            if self.matching_norm is not None:
                cand_after_cmp = self.matching_norm(cand_after_cmp)

            if self.matching_dropout is not None:
                cand_after_cmp = self.matching_dropout(cand_after_cmp)

            if anchor_comparison is not None:
                if self.residual:
                    anchor_after_cmp = anchor + anchor_comparison
                else:
                    anchor_after_cmp = anchor_comparison

                if self.matching_norm is not None:
                    anchor_after_cmp = self.matching_norm(anchor_after_cmp)

                if self.matching_dropout is not None:
                    anchor_after_cmp = self.matching_dropout(anchor_after_cmp)
        elif self.matching_type == 'partial':
            # Generate a fixed representation of the candidate and anchor
            anchor_fixed_representation = meanVector(anchor, anchor_len, True)
            candidate_fixed_representation = meanVector(candidate, cand_len, True)

            # Compare the sequence others with the fixed representation. The final embedding of the report will be weighted average of these words.
            anchor_weighted_avg, anchor_att = self.soft_alignment_attention(anchor, candidate_fixed_representation, anchor_mask)
            cand_weighted_avg, candidate_att = self.soft_alignment_attention(candidate, anchor_fixed_representation, candidate_mask)

            anchor_emb = anchor_weighted_avg.squeeze(1)
            cand_emb = cand_weighted_avg.squeeze(1)
            
        elif self.matching_type == 'separate':
            # ========== Per-field soft alignment ==========
            # Field-specific attention/compare heads
            if self.separate_alignment:
                self.logger.info("==> Using separate soft alignment")
                
                # 1. Summary head
                if self.summary_attention is not None:
                    if self.summary_alignment_strategy == 'soft_attention':
                        # Soft-alignment attention
                        anchor_summary_context, candidate_summary_context, anchor_summary_att, candidate_summary_att = self.summary_attention(anchor, candidate, anchor_mask, candidate_mask)
                        anchor_summary_comparison = self.summary_comparison(anchor, anchor_summary_context)
                        candidate_summary_comparison = self.summary_comparison(candidate, candidate_summary_context)
                    elif self.summary_alignment_strategy == 'hierarchical_attention':
                        # Hierarchical self-attention (simplified)
                        anchor_summary_hierarchical = self.summary_attention(anchor, anchor_mask)[0]
                        candidate_summary_hierarchical = self.summary_attention(candidate, candidate_mask)[0]
                        
                        self.logger.info(f"Original anchor_summary_hierarchical shape: {anchor_summary_hierarchical.shape}")
                        self.logger.info(f"Original candidate_summary_hierarchical shape: {candidate_summary_hierarchical.shape}")
                        
                        # Squeeze extra leading dim if present
                        if anchor_summary_hierarchical.dim() == 4:
                            # [batch, 1, seq, feature] -> [batch, seq, feature]
                            anchor_summary_hierarchical = anchor_summary_hierarchical.squeeze(1)
                            self.logger.info(f"After squeeze(1) - anchor: {anchor_summary_hierarchical.shape}")
                        
                        if candidate_summary_hierarchical.dim() == 4:
                            candidate_summary_hierarchical = candidate_summary_hierarchical.squeeze(1)
                            self.logger.info(f"After squeeze(1) - candidate: {candidate_summary_hierarchical.shape}")
                        
                        # Interpolate along time if hierarchical length mismatches
                        if anchor_summary_hierarchical.size(1) != anchor.size(1):
                            self.logger.info(f"Sequence length mismatch: hierarchical={anchor_summary_hierarchical.size(1)}, original={anchor.size(1)}")
                            
                            if anchor_summary_hierarchical.dim() == 3:
                                # Linear interpolate in time
                                anchor_summary_hierarchical = F.interpolate(
                                    anchor_summary_hierarchical.transpose(1, 2), 
                                    size=anchor.size(1), 
                                    mode='linear', 
                                    align_corners=False
                                ).transpose(1, 2)
                                self.logger.info(f"After interpolation - anchor: {anchor_summary_hierarchical.shape}")
                            else:
                                self.logger.warning(f"Unexpected anchor_summary_hierarchical dimension: {anchor_summary_hierarchical.dim()}")
                                anchor_summary_hierarchical = anchor
                        
                        if candidate_summary_hierarchical.size(1) != candidate.size(1):
                            self.logger.info(f"Sequence length mismatch: hierarchical={candidate_summary_hierarchical.size(1)}, original={candidate.size(1)}")
                            
                            if candidate_summary_hierarchical.dim() == 3:
                                candidate_summary_hierarchical = F.interpolate(
                                    candidate_summary_hierarchical.transpose(1, 2), 
                                    size=candidate.size(1), 
                                    mode='linear', 
                                    align_corners=False
                                ).transpose(1, 2)
                                self.logger.info(f"After interpolation - candidate: {candidate_summary_hierarchical.shape}")
                            else:
                                self.logger.warning(f"Unexpected candidate_summary_hierarchical dimension: {candidate_summary_hierarchical.dim()}")
                                candidate_summary_hierarchical = candidate
                        
                        anchor_summary_comparison = self.summary_comparison(anchor, anchor_summary_hierarchical)
                        candidate_summary_comparison = self.summary_comparison(candidate, candidate_summary_hierarchical)
                    elif self.summary_alignment_strategy == 'cross_attention':
                        # Cross attention
                        anchor_summary_context, candidate_summary_context, anchor_summary_att, candidate_summary_att = self.summary_attention(anchor, candidate, anchor_mask, candidate_mask)
                        anchor_summary_comparison = self.summary_comparison(anchor, anchor_summary_context)
                        candidate_summary_comparison = self.summary_comparison(candidate, candidate_summary_context)
                    
                    # Mask padding
                    anchor_summary_comparison = anchor_summary_comparison * anchor_mask.unsqueeze(2)
                    candidate_summary_comparison = candidate_summary_comparison * candidate_mask.unsqueeze(2)
                else:
                    anchor_summary_comparison = anchor
                    candidate_summary_comparison = candidate
                
                # 2. Description head
                if self.desc_attention is not None:
                    if self.desc_alignment_strategy == 'soft_attention':
                        # Soft-alignment attention
                        anchor_desc_context, candidate_desc_context, anchor_desc_att, candidate_desc_att = self.desc_attention(anchor, candidate, anchor_mask, candidate_mask)
                        anchor_desc_comparison = self.desc_comparison(anchor, anchor_desc_context)
                        candidate_desc_comparison = self.desc_comparison(candidate, candidate_desc_context)
                    elif self.desc_alignment_strategy == 'hierarchical_attention':
                        # Hierarchical self-attention (simplified)
                        anchor_desc_hierarchical = self.desc_attention(anchor, anchor_mask)[0]
                        candidate_desc_hierarchical = self.desc_attention(candidate, candidate_mask)[0]
                        
                        self.logger.info(f"Original anchor_desc_hierarchical shape: {anchor_desc_hierarchical.shape}")
                        self.logger.info(f"Original candidate_desc_hierarchical shape: {candidate_desc_hierarchical.shape}")
                        
                        # Squeeze extra leading dim if present
                        if anchor_desc_hierarchical.dim() == 4:
                            # [batch, 1, seq, feature] -> [batch, seq, feature]
                            anchor_desc_hierarchical = anchor_desc_hierarchical.squeeze(1)
                            self.logger.info(f"After squeeze(1) - anchor: {anchor_desc_hierarchical.shape}")
                        
                        if candidate_desc_hierarchical.dim() == 4:
                            candidate_desc_hierarchical = candidate_desc_hierarchical.squeeze(1)
                            self.logger.info(f"After squeeze(1) - candidate: {candidate_desc_hierarchical.shape}")
                        
                        # Interpolate along time if hierarchical length mismatches
                        if anchor_desc_hierarchical.size(1) != anchor.size(1):
                            self.logger.info(f"Sequence length mismatch: hierarchical={anchor_desc_hierarchical.size(1)}, original={anchor.size(1)}")
                            
                            if anchor_desc_hierarchical.dim() == 3:
                                # Linear interpolate in time
                                anchor_desc_hierarchical = F.interpolate(
                                    anchor_desc_hierarchical.transpose(1, 2), 
                                    size=anchor.size(1), 
                                    mode='linear', 
                                    align_corners=False
                                ).transpose(1, 2)
                                self.logger.info(f"After interpolation - anchor: {anchor_desc_hierarchical.shape}")
                            else:
                                self.logger.warning(f"Unexpected anchor_desc_hierarchical dimension: {anchor_desc_hierarchical.dim()}")
                                anchor_desc_hierarchical = anchor
                        
                        if candidate_desc_hierarchical.size(1) != candidate.size(1):
                            self.logger.info(f"Sequence length mismatch: hierarchical={candidate_desc_hierarchical.size(1)}, original={candidate.size(1)}")
                            
                            if candidate_desc_hierarchical.dim() == 3:
                                candidate_desc_hierarchical = F.interpolate(
                                    candidate_desc_hierarchical.transpose(1, 2), 
                                    size=candidate.size(1), 
                                    mode='linear', 
                                    align_corners=False
                                ).transpose(1, 2)
                                self.logger.info(f"After interpolation - candidate: {candidate_desc_hierarchical.shape}")
                            else:
                                self.logger.warning(f"Unexpected candidate_desc_hierarchical dimension: {candidate_desc_hierarchical.dim()}")
                                candidate_desc_hierarchical = candidate
                        
                        anchor_desc_comparison = self.desc_comparison(anchor, anchor_desc_hierarchical)
                        candidate_desc_comparison = self.desc_comparison(candidate, candidate_desc_hierarchical)
                    elif self.desc_alignment_strategy == 'cross_attention':
                        # Cross attention
                        anchor_desc_context, candidate_desc_context, anchor_desc_att, candidate_desc_att = self.desc_attention(anchor, candidate, anchor_mask, candidate_mask)
                        anchor_desc_comparison = self.desc_comparison(anchor, anchor_desc_context)
                        candidate_desc_comparison = self.desc_comparison(candidate, candidate_desc_context)
                    
                    # Mask padding
                    anchor_desc_comparison = anchor_desc_comparison * anchor_mask.unsqueeze(2)
                    candidate_desc_comparison = candidate_desc_comparison * candidate_mask.unsqueeze(2)
                else:
                    anchor_desc_comparison = anchor
                    candidate_desc_comparison = candidate
                
                # 3. Fuse per-field outputs
                if self.separate_alignment:  # separate_alignment enabled
                    # Pool sequence compare tensors to vectors
                    # Mean-pool per field before fusion MLP
                    self.logger.info(f"anchor_summary_comparison shape: {anchor_summary_comparison.shape}")
                    self.logger.info(f"anchor_desc_comparison shape: {anchor_desc_comparison.shape}")
                    self.logger.info(f"anchor_categorical shape: {anchor_categorical.shape}")
                    
                    # Guard ranks before pooling
                    if anchor_summary_comparison.dim() == 3:
                        anchor_summary_pooled = meanVector(anchor_summary_comparison, anchor_len)
                    else:
                        self.logger.warning(f"Unexpected anchor_summary_comparison dimension: {anchor_summary_comparison.dim()}")
                        anchor_summary_pooled = anchor_summary_comparison.mean(dim=0) if anchor_summary_comparison.dim() > 1 else anchor_summary_comparison
                    
                    if anchor_desc_comparison.dim() == 3:
                        anchor_desc_pooled = meanVector(anchor_desc_comparison, anchor_len)
                    else:
                        self.logger.warning(f"Unexpected anchor_desc_comparison dimension: {anchor_desc_comparison.dim()}")
                        anchor_desc_pooled = anchor_desc_comparison.mean(dim=0) if anchor_desc_comparison.dim() > 1 else anchor_desc_comparison
                    
                    if candidate_summary_comparison.dim() == 3:
                        candidate_summary_pooled = meanVector(candidate_summary_comparison, cand_len)
                    else:
                        self.logger.warning(f"Unexpected candidate_summary_comparison dimension: {candidate_summary_comparison.dim()}")
                        candidate_summary_pooled = candidate_summary_comparison.mean(dim=0) if candidate_summary_comparison.dim() > 1 else candidate_summary_comparison
                    
                    if candidate_desc_comparison.dim() == 3:
                        candidate_desc_pooled = meanVector(candidate_desc_comparison, cand_len)
                    else:
                        self.logger.warning(f"Unexpected candidate_desc_comparison dimension: {candidate_desc_comparison.dim()}")
                        candidate_desc_pooled = candidate_desc_comparison.mean(dim=0) if candidate_desc_comparison.dim() > 1 else candidate_desc_comparison
                    
                    self.logger.info(f"After pooling - anchor_summary_pooled: {anchor_summary_pooled.shape}, anchor_desc_pooled: {anchor_desc_pooled.shape}")
                    
                    # Ensure 2D [batch, dim] tensors
                    if anchor_summary_pooled.dim() == 1:
                        anchor_summary_pooled = anchor_summary_pooled.unsqueeze(0)
                    if anchor_desc_pooled.dim() == 1:
                        anchor_desc_pooled = anchor_desc_pooled.unsqueeze(0)
                    if anchor_categorical.dim() == 1:
                        anchor_categorical = anchor_categorical.unsqueeze(0)
                    
                    # Lazily build fusion MLP once dims are known
                    if self.separate_fusion is None:
                        # Concat width = summary + desc + categorical
                        actual_input_size = anchor_summary_pooled.size(1) + anchor_desc_pooled.size(1) + anchor_categorical.size(1)
                        self.logger.info(f"Creating separate_fusion layer with input_size={actual_input_size}, output_size={self.field_word_size}")
                        
                        self.separate_fusion = nn.Sequential(
                            nn.Linear(actual_input_size, self.field_word_size),
                            nn.ReLU(),
                            nn.Dropout(self.separate_fusion_dropout),
                            nn.Linear(self.field_word_size, self.field_word_size)
                        ).to(anchor_summary_pooled.device)  # match device

                        # Cache expected input width
                        self.separate_fusion_input_size = actual_input_size
                    
                    # Fuse anchor side
                    anchor_fused = self.separate_fusion(torch.cat([anchor_summary_pooled, anchor_desc_pooled, anchor_categorical], dim=1))
                    # Fuse candidate side
                    candidate_fused = self.separate_fusion(torch.cat([candidate_summary_pooled, candidate_desc_pooled, candidate_categorical], dim=1))

                    # Optional norm/dropout after fusion
                    if self.separate_norm is not None:
                        anchor_fused = self.separate_norm(anchor_fused)
                        candidate_fused = self.separate_norm(candidate_fused)
                    
                    if self.separate_dropout is not None:
                        anchor_fused = self.separate_dropout(anchor_fused)
                        candidate_fused = self.separate_dropout(candidate_fused)
                    
                    # Broadcast fused vector back to token length for aggregator
                    anchor_after_cmp = anchor_fused.unsqueeze(1).expand_as(anchor)
                    cand_after_cmp = candidate_fused.unsqueeze(1).expand_as(candidate)
                    anchor_comparison = True
                else:
                    # No fusion module: use summary compare tensor as main sequence
                    anchor_after_cmp = anchor_summary_comparison
                    cand_after_cmp = candidate_summary_comparison
                    anchor_comparison = True
            else:
                # Misconfigured separate_alignment — fall back
                self.logger.warning("==> Separate alignment requested but not configured, falling back to default")
                anchor_after_cmp = anchor
                cand_after_cmp = candidate
                anchor_comparison = None

        # ========== Aggregation ==========
        # Pool matched token tensors to fixed-size embeddings
        agg_outputs = []
        agg_model = self.aggregate_model

        if agg_model == 'mean+max':
            # ========== Mean + max pooling ==========
            if anchor_comparison is not None:
                # When anchor side participates, pool anchor tokens
                # Concat masked mean and max over time
                anchor_emb = torch.cat([meanVector(anchor_after_cmp, anchor_len), maxVector(anchor_after_cmp, anchor_len)], 1)
                # Graph enhancement for anchor
                if hasattr(self, 'graph_enabled') and self.graph_enabled:
                    g_anchor = self._graph_lookup(ids_list, which='anchor', device=anchor_emb.device) if ids_list is not None else None
                    if g_anchor is not None:
                        if self.graph_enhancement is not None:
                            # Use advanced graph enhancement with GNN
                            try:
                                # Build graph from features if needed
                                from model.gnn_module import build_graph_from_features
                                edge_index = build_graph_from_features(
                                    g_anchor, 
                                    similarity_threshold=0.3, 
                                    max_neighbors=20
                                )
                                
                                # Apply graph enhancement
                                anchor_emb = self.graph_enhancement(anchor_emb, g_anchor, edge_index)
                                self.logger.debug("==> Applied GNN-based graph enhancement to anchor")
                                
                            except Exception as e:
                                self.logger.warning(f"GNN enhancement failed, falling back to basic fusion: {e}")
                                if self.graph_fuse is not None:
                                    if self.graph_dropout: g_anchor = self.graph_dropout(g_anchor)
                                    anchor_emb = anchor_emb + self.graph_fuse(torch.cat([anchor_emb, g_anchor], dim=1))
                        elif self.graph_fuse is not None:
                            # Fallback to basic graph fusion
                            if self.graph_dropout: g_anchor = self.graph_dropout(g_anchor)
                            anchor_emb = anchor_emb + self.graph_fuse(torch.cat([anchor_emb, g_anchor], dim=1))
                agg_outputs.append(anchor_emb)

            # Candidate side: concat mean and max pools
            cand_emb = torch.cat([meanVector(cand_after_cmp, cand_len), maxVector(cand_after_cmp, cand_len)], 1)
            if hasattr(self, 'graph_enabled') and self.graph_enabled:
                g_cand = self._graph_lookup(ids_list, which='candidate', device=cand_emb.device) if ids_list is not None else None
                if g_cand is not None:
                    if self.graph_enhancement is not None:
                        # Use advanced graph enhancement with GNN
                        try:
                            # Build graph from features if needed
                            from model.gnn_module import build_graph_from_features
                            edge_index = build_graph_from_features(
                                g_cand, 
                                similarity_threshold=0.3, 
                                max_neighbors=20
                            )
                            
                            # Apply graph enhancement
                            cand_emb = self.graph_enhancement(cand_emb, g_cand, edge_index)
                            self.logger.debug("==> Applied GNN-based graph enhancement to candidate")
                            
                        except Exception as e:
                            self.logger.warning(f"GNN enhancement failed, falling back to basic fusion: {e}")
                            if self.graph_fuse is not None:
                                if self.graph_dropout: g_cand = self.graph_dropout(g_cand)
                                cand_emb = cand_emb + self.graph_fuse(torch.cat([cand_emb, g_cand], dim=1))
                    elif self.graph_fuse is not None:
                        # Fallback to basic graph fusion
                        if self.graph_dropout: g_cand = self.graph_dropout(g_cand)
                        cand_emb = cand_emb + self.graph_fuse(torch.cat([cand_emb, g_cand], dim=1))
            agg_outputs.append(cand_emb)
            
        elif agg_model == 'self_att':
            # ========== Self-attention aggregation ==========
            if anchor_comparison is not None:
                # Self-attention over anchor tokens
                anchor_emb = self.agg(anchor_after_cmp, anchor_mask)[0].view(anchor_after_cmp.size(0), self.agg_out_size) 
                agg_outputs.append(anchor_emb)

            # Self-attention over candidate tokens
            cand_emb = self.agg(cand_after_cmp, candidate_mask)[0].view(cand_after_cmp.size(0), self.agg_out_size)
            agg_outputs.append(cand_emb)
    
        elif agg_model in ('lstm','gru'):
            # ========== RNN aggregation ==========
            if anchor_comparison is not None:
                # RNN over anchor sequence
                rnn_output = self.agg(anchor_after_cmp,None, anchor_len)[0]
                # Concat mean and max over time
                anchor_emb = torch.cat([meanVector(rnn_output, anchor_len),
                                        maxVector(rnn_output, anchor_len)], 1)
                agg_outputs.append(anchor_emb)

            # RNN over candidate sequence
            rnn_output = self.agg(cand_after_cmp, None, cand_len)[0]
            cand_emb = torch.cat([meanVector(rnn_output, cand_len),
                                    maxVector(rnn_output, cand_len)], 1)
            agg_outputs.append(cand_emb)
            
        elif agg_model == 'transformer':
            # ========== Transformer aggregation ==========
            if anchor_comparison is not None:
                # Transformer pool over anchor
                anchor_mask_bool = (anchor_mask > 0).bool()
                anchor_emb = self.agg(anchor_after_cmp, anchor_mask_bool)
                agg_outputs.append(anchor_emb)

            # Transformer pool over candidate
            candidate_mask_bool = (candidate_mask > 0).bool()
            cand_emb = self.agg(cand_after_cmp, candidate_mask_bool)
            agg_outputs.append(cand_emb)
            
        elif agg_model == 'cnn':
            # ========== CNN aggregation ==========
            if anchor_comparison is not None:
                # CNN over anchor tokens
                anchor_emb = self.agg(anchor_after_cmp)
                agg_outputs.append(anchor_emb)

            # CNN over candidate tokens
            cand_emb = self.agg(cand_after_cmp)
            agg_outputs.append(cand_emb)
            
        elif agg_model == 'none' or agg_model is None:
            # ========== No aggregation ==========
            # Use last computed embeddings as-is
            agg_outputs.append(anchor_emb)
            agg_outputs.append(cand_emb)

        # ========== Textual aggregation dropout ==========
        # Dropout on pooled text vectors
        if self.aggregation_dropout is not None:
            for i in range(len(agg_outputs)):
                agg_outputs[i] = self.aggregation_dropout(agg_outputs[i])

        # ========== Categorical branch ==========
        if self.categorical_encoder is None:
            # No categorical encoder
            categorical_input = None
        else:
            # Stack anchor/candidate categorical vectors
            categorical_input = [anchor_categorical, candidate_categorical]

            # Dropout on categoricals
            if self.categorical_dropout is not None:
                for i in range(len(categorical_input)):
                    categorical_input[i] = self.categorical_dropout(categorical_input[i])

            # Optional Hadamard-style interaction terms
            if self.hadamard_diff_categorical:
                # Elementwise product
                categorical_input.append(anchor_categorical * candidate_categorical)
                # Squared difference
                categorical_input.append((anchor_categorical - candidate_categorical) ** 2)

        # ========== Categorical MLP ==========
        if self.categorical_hidden is not None:
            # Hidden FC on concatenated categoricals
            categorical_comparison = [F.relu(self.categorical_hidden(torch.cat(categorical_input, 1)))]
        else:
            # Raw concatenated categoricals
            categorical_comparison = categorical_input

        # ========== Textual interaction terms ==========
        # Hadamard-style text diffs when comparing both sides
        if self.hadamard_diff_textual and anchor_comparison is not None:
            # Squared difference of pooled embeddings
            agg_outputs.append((anchor_emb - cand_emb) ** 2)
            # Elementwise product
            agg_outputs.append(anchor_emb * cand_emb)

        # ========== Textual MLP ==========
        if self.textual_hidden is None:
            # No hidden FC: pass pooled vectors through
            textual_comparison = agg_outputs
        else:
            # Hidden FC on textual path
            textual_comparison = [F.relu(self.textual_hidden(torch.cat(agg_outputs, 1)))]

        # ========== Final classifier ==========
        # Build MLP input list
        classification_inputs = textual_comparison
        if categorical_comparison is not None:
            # Append categorical tensors
            classification_inputs.extend(categorical_comparison)

        # Concatenate all parts
        x = torch.cat(classification_inputs, 1)

        # Classifier forward
        return self.classifier(x)

    def _graph_lookup(self, ids_list, which='anchor', device=None):
        try:
            if not self.graph_enabled or self.graph_matrix is None or self.graph_id2idx is None:
                return None
            # ids_list: list of tuples (anchor_id, cand_id)
            sel = 0 if which == 'anchor' else 1
            idxs = []
            for pair in ids_list:
                rid = pair[sel]
                idxs.append(self.graph_id2idx.get(str(rid), -1))
            idxs = torch.tensor([i if i is not None and i >= 0 else -1 for i in idxs], dtype=torch.long)
            emb = torch.zeros((len(idxs), self.graph_dim), dtype=torch.float32)
            valid = idxs >= 0
            if valid.any():
                emb[valid] = self.graph_matrix[idxs[valid]].to(emb.dtype)
            if device is not None:
                emb = emb.to(device)
            return emb
        except Exception:
            return None

    def extract_character_features(self, text_tokens):
        """
        Extract character-level features (simplified char CNN path).

        Args:
        - text_tokens: token ids [batch_size, seq_len]

        Returns:
        - char_features: pooled char CNN features [batch_size, char_hidden_dim]
        """
        batch_size, seq_len = text_tokens.shape

        # Treat token ids as pseudo-char ids (simplified)
        char_sequences = text_tokens.view(batch_size * seq_len, -1)

        # Char embedding lookup
        char_embeddings = self.char_embedding(char_sequences)  # [batch_size * seq_len, max_char_len, char_embedding_dim]

        # Restore batch/time layout
        char_embeddings = char_embeddings.view(batch_size, seq_len, -1, self.char_embedding_dim)

        # Per-token char CNN
        char_features_list = []
        for i in range(seq_len):
            token_chars = char_embeddings[:, i, :, :]  # [batch_size, max_char_len, char_embedding_dim]

            # NCHW layout for Conv1d
            token_chars = token_chars.transpose(1, 2)  # [batch_size, char_embedding_dim, max_char_len]

            # Multi-scale CNN
            cnn_outputs = []
            for cnn_layer in self.char_cnn:
                cnn_out = F.relu(cnn_layer(token_chars))
                cnn_out = F.max_pool1d(cnn_out, cnn_out.size(2))  # global max pool over width
                cnn_out = cnn_out.squeeze(2)  # [batch_size, char_hidden_dim]
                cnn_outputs.append(cnn_out)

            # Fuse CNN scales
            token_char_features = self.char_fusion(torch.cat(cnn_outputs, dim=1))
            char_features_list.append(token_char_features)

        # Mean over tokens
        char_features = torch.stack(char_features_list, dim=1)  # [batch_size, seq_len, char_hidden_dim]
        char_features = torch.mean(char_features, dim=1)  # [batch_size, char_hidden_dim]
        
        return char_features

    def extract_phrase_features(self, word_embeddings):
        """
        Extract phrase-level features via multi-scale CNN over word embeddings.

        Args:
        - word_embeddings: [batch_size, seq_len, embedding_dim]

        Returns:
        - phrase_features: [batch_size, hidden_size]
        """
        # NCHW for Conv1d
        word_embeddings = word_embeddings.transpose(1, 2)  # [batch_size, embedding_dim, seq_len]

        # Multi-scale CNN
        cnn_outputs = []
        for cnn_layer in self.phrase_cnn:
            cnn_out = F.relu(cnn_layer(word_embeddings))
            cnn_out = F.max_pool1d(cnn_out, cnn_out.size(2))  # global max pool
            cnn_out = cnn_out.squeeze(2)  # [batch_size, hidden_size]
            cnn_outputs.append(cnn_out)

        # Average CNN branch outputs
        phrase_features = torch.mean(torch.stack(cnn_outputs, dim=1), dim=1)  # [batch_size, hidden_size]
        
        return phrase_features

    def apply_multi_scale_attention(self, features):
        """
        Multi-scale self-attention with per-head pooling and fusion.

        Args:
        - features: [batch_size, seq_len, hidden_size]

        Returns:
        - attended_features: fused vector [batch_size, hidden_size]
        """
        attention_outputs = []

        for attention_layer in self.multi_scale_attention:
            # Self-attention block
            attended, _ = attention_layer(features, features, features)
            # Global mean over time
            attended_pooled = torch.mean(attended, dim=1)  # [batch_size, hidden_size]
            attention_outputs.append(attended_pooled)

        # Concat heads then fusion linear
        multi_scale_features = torch.cat(attention_outputs, dim=1)  # [batch_size, 3 * hidden_size]
        fused_features = self.attention_fusion(multi_scale_features)  # [batch_size, hidden_size]
        
        return fused_features

    def getOutputSize(self):
        """
        Return classifier output size (delegates to dense head if present).

        Returns:
        - scalar output dimension
        """
        return self.dense.getOutputSize()