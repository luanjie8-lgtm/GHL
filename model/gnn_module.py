import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv
from torch_geometric.data import Data, Batch
import numpy as np


class GraphSAGE(nn.Module):
    """GraphSAGE implementation for bug report graph processing"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, 
                 dropout=0.2, activation='relu', aggregation='mean', 
                 residual_connections=True, normalization='batch_norm'):
        super(GraphSAGE, self).__init__()
        
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.residual_connections = residual_connections
        
        # Activation function
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        else:
            self.activation = F.relu
        
        # Normalization
        if normalization == 'batch_norm':
            self.norms = nn.ModuleList([
                nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)
            ])
        elif normalization == 'layer_norm':
            self.norms = nn.ModuleList([
                nn.LayerNorm(hidden_dim) for _ in range(num_layers)
            ])
        else:
            self.norms = None
        
        # GraphSAGE layers
        self.convs = nn.ModuleList()
        
        # Input layer
        if num_layers > 0:
            self.convs.append(SAGEConv(input_dim, hidden_dim, aggr=aggregation))
            
            # Hidden layers
            for _ in range(num_layers - 1):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggregation))
            
            # Output layer
            self.convs.append(SAGEConv(hidden_dim, output_dim, aggr=aggregation))
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)
        
        # Projection layers for residual connections
        if residual_connections and input_dim != output_dim:
            self.input_proj = nn.Linear(input_dim, output_dim)
            self.hidden_proj = nn.Linear(hidden_dim, output_dim)
        else:
            self.input_proj = None
            self.hidden_proj = None
    
    def forward(self, x, edge_index, batch=None):
        """
        Forward pass through GraphSAGE
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            batch: Batch assignment for nodes [num_nodes]
            
        Returns:
            Updated node features [num_nodes, output_dim]
        """
        if self.num_layers == 0:
            return x
        
        # Store intermediate representations for residual connections
        intermediate_reprs = [x]
        
        # Process through GraphSAGE layers
        for i, conv in enumerate(self.convs[:-1]):
            # Apply convolution
            x = conv(x, edge_index)
            
            # Apply normalization if specified
            if self.norms is not None:
                x = self.norms[i](x)
            
            # Apply activation
            x = self.activation(x)
            
            # Apply dropout
            x = self.dropout_layer(x)
            
            # Store for residual connection
            intermediate_reprs.append(x)
        
        # Final layer
        x = self.convs[-1](x, edge_index)
        
        # Apply residual connections if enabled
        if self.residual_connections:
            if self.input_proj is not None and len(intermediate_reprs) > 0:
                # Add input projection
                x = x + self.input_proj(intermediate_reprs[0])
            
            if self.hidden_proj is not None and len(intermediate_reprs) > 1:
                # Add hidden layer projection
                x = x + self.hidden_proj(intermediate_reprs[-1])
        
        return x


class GAT(nn.Module):
    """Graph Attention Network implementation"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3,
                 dropout=0.2, activation='relu', attention_heads=8, 
                 attention_dropout=0.1, residual_connections=True):
        super(GAT, self).__init__()
        
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.attention_heads = attention_heads
        self.residual_connections = residual_connections
        
        # Activation function
        if activation == 'relu':
            self.activation = F.relu
        else:
            self.activation = F.relu
        
        # GAT layers
        self.convs = nn.ModuleList()
        
        # Input layer
        if num_layers > 0:
            self.convs.append(GATConv(input_dim, hidden_dim, heads=attention_heads, 
                                    dropout=attention_dropout, concat=True))
            
            # Hidden layers
            for _ in range(num_layers - 1):
                self.convs.append(GATConv(hidden_dim * attention_heads, hidden_dim, 
                                        heads=attention_heads, dropout=attention_dropout, 
                                        concat=True))
            
            # Output layer
            self.convs.append(GATConv(hidden_dim * attention_heads, output_dim, 
                                    heads=1, dropout=attention_dropout, concat=False))
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)
        
        # Projection for residual connections
        if residual_connections and input_dim != output_dim:
            self.input_proj = nn.Linear(input_dim, output_dim)
        else:
            self.input_proj = None
    
    def forward(self, x, edge_index, batch=None):
        """
        Forward pass through GAT
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            batch: Batch assignment for nodes [num_nodes]
            
        Returns:
            Updated node features [num_nodes, output_dim]
        """
        if self.num_layers == 0:
            return x
        
        # Store input for residual connection
        input_x = x
        
        # Process through GAT layers
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.activation(x)
            x = self.dropout_layer(x)
        
        # Final layer
        x = self.convs[-1](x, edge_index)
        
        # Apply residual connection if enabled
        if self.residual_connections and self.input_proj is not None:
            x = x + self.input_proj(input_x)
        
        return x


class GraphEnhancementModule(nn.Module):
    """Main graph enhancement module that integrates GNN with text features"""
    
    def __init__(self, text_dim, graph_dim, output_dim, gnn_config, fusion_config):
        super(GraphEnhancementModule, self).__init__()
        
        self.text_dim = text_dim
        self.graph_dim = graph_dim
        self.output_dim = output_dim
        
        # GNN configuration
        self.gnn_type = gnn_config.get('type', 'graphsage')
        self.gnn_layers = gnn_config.get('layers', 3)
        self.gnn_hidden_dim = gnn_config.get('hidden_dim', 256)
        self.gnn_output_dim = gnn_config.get('output_dim', 256)
        self.gnn_dropout = gnn_config.get('dropout', 0.2)
        self.gnn_activation = gnn_config.get('activation', 'relu')
        self.gnn_aggregation = gnn_config.get('aggregation', 'mean')
        self.gnn_normalization = gnn_config.get('normalization', 'batch_norm')
        self.gnn_residual = gnn_config.get('residual_connections', True)
        self.gnn_attention_heads = gnn_config.get('attention_heads', 8)
        self.gnn_attention_dropout = gnn_config.get('attention_dropout', 0.1)
        
        # Fusion configuration
        self.fusion_method = fusion_config.get('fusion_method', 'adaptive_gate')
        self.fusion_weights = fusion_config.get('fusion_weights', {'text_features': 0.6, 'graph_features': 0.4})
        self.attention_mechanism = fusion_config.get('attention_mechanism', 'cross_attention')
        self.normalization = fusion_config.get('normalization', 'layer_norm')
        
        # Initialize GNN
        if self.gnn_type == 'graphsage':
            self.gnn = GraphSAGE(
                input_dim=graph_dim,
                hidden_dim=self.gnn_hidden_dim,
                output_dim=self.gnn_output_dim,
                num_layers=self.gnn_layers,
                dropout=self.gnn_dropout,
                activation=self.gnn_activation,
                aggregation=self.gnn_aggregation,
                residual_connections=self.gnn_residual,
                normalization=self.gnn_normalization
            )
        elif self.gnn_type == 'gat':
            self.gnn = GAT(
                input_dim=graph_dim,
                hidden_dim=self.gnn_hidden_dim,
                output_dim=self.gnn_output_dim,
                num_layers=self.gnn_layers,
                dropout=self.gnn_dropout,
                activation=self.gnn_activation,
                attention_heads=self.gnn_attention_heads,
                attention_dropout=self.gnn_attention_dropout,
                residual_connections=self.gnn_residual
            )
        else:
            raise ValueError(f"Unsupported GNN type: {self.gnn_type}")
        
        # Feature fusion network
        if self.fusion_method == 'adaptive_gate':
            gate_hidden_layers = fusion_config.get('gate_network', {}).get('hidden_layers', [128, 64])
            gate_activation = fusion_config.get('gate_network', {}).get('activation', 'relu')
            gate_dropout = fusion_config.get('gate_network', {}).get('dropout', 0.1)
            
            # Gate network for adaptive fusion
            gate_layers = []
            input_dim = text_dim + graph_dim
            
            for hidden_dim in gate_hidden_layers:
                gate_layers.extend([
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU() if gate_activation == 'relu' else nn.Tanh(),
                    nn.Dropout(gate_dropout)
                ])
                input_dim = hidden_dim
            
            gate_layers.append(nn.Linear(input_dim, 2))  # 2 outputs: text_weight, graph_weight
            gate_layers.append(nn.Softmax(dim=-1))
            
            self.gate_network = nn.Sequential(*gate_layers)
        
        # Cross-attention mechanism
        if self.attention_mechanism == 'cross_attention':
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=output_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=True
            )
        
        # Normalization
        if self.normalization == 'layer_norm':
            self.norm = nn.LayerNorm(output_dim)
        else:
            self.norm = None
        
        # Final projection
        self.final_projection = nn.Linear(text_dim + self.gnn_output_dim, output_dim)
    
    def forward(self, text_features, graph_features, edge_index=None, batch=None):
        """
        Forward pass through graph enhancement module
        
        Args:
            text_features: Text features [batch_size, text_dim]
            graph_features: Graph features [num_nodes, graph_dim]
            edge_index: Edge indices [2, num_edges] (optional)
            batch: Batch assignment [num_nodes] (optional)
            
        Returns:
            Enhanced features [batch_size, output_dim]
        """
        batch_size = text_features.size(0)
        
        # Process graph features through GNN if edge_index is provided
        if edge_index is not None and edge_index.size(1) > 0:
            enhanced_graph_features = self.gnn(graph_features, edge_index, batch)
        else:
            enhanced_graph_features = graph_features
        
        # Ensure graph features have the right batch dimension
        if enhanced_graph_features.size(0) != batch_size:
            # If graph features don't match batch size, use mean pooling or other strategy
            enhanced_graph_features = enhanced_graph_features.mean(dim=0, keepdim=True).expand(batch_size, -1)
        
        # Feature fusion
        if self.fusion_method == 'adaptive_gate':
            # Concatenate features for gate computation
            combined_features = torch.cat([text_features, enhanced_graph_features], dim=-1)
            
            # Compute adaptive weights
            gate_weights = self.gate_network(combined_features)  # [batch_size, 2]
            text_weight = gate_weights[:, 0:1]  # [batch_size, 1]
            graph_weight = gate_weights[:, 1:2]  # [batch_size, 1]
            
            # Apply weights
            weighted_text = text_features * text_weight
            weighted_graph = enhanced_graph_features * graph_weight
            
            # Concatenate weighted features
            fused_features = torch.cat([weighted_text, weighted_graph], dim=-1)
        
        else:
            # Simple concatenation
            fused_features = torch.cat([text_features, enhanced_graph_features], dim=-1)
        
        # Final projection
        output_features = self.final_projection(fused_features)
        
        # Apply normalization if specified
        if self.norm is not None:
            output_features = self.norm(output_features)
        
        return output_features


def build_graph_from_features(features, similarity_threshold=0.3, max_neighbors=20):
    """
    Build graph from feature similarity
    
    Args:
        features: Feature matrix [num_nodes, feature_dim]
        similarity_threshold: Threshold for edge creation
        max_neighbors: Maximum number of neighbors per node
        
    Returns:
        edge_index: Edge indices [2, num_edges]
    """
    num_nodes = features.size(0)
    
    # Compute cosine similarity
    features_norm = F.normalize(features, p=2, dim=1)
    similarity_matrix = torch.mm(features_norm, features_norm.t())
    
    # Create edges based on similarity threshold
    edges = []
    for i in range(num_nodes):
        # Get similarities for current node
        similarities = similarity_matrix[i]
        
        # Find nodes above threshold (excluding self)
        above_threshold = (similarities > similarity_threshold) & (torch.arange(num_nodes) != i)
        above_threshold_indices = torch.where(above_threshold)[0]
        
        # Sort by similarity and take top max_neighbors
        if above_threshold_indices.size(0) > 0:
            node_similarities = similarities[above_threshold_indices]
            sorted_indices = torch.argsort(node_similarities, descending=True)
            top_indices = above_threshold_indices[sorted_indices[:max_neighbors]]
            
            # Add edges
            for j in top_indices:
                edges.append([i.item(), j.item()])
                edges.append([j.item(), i.item()])  # Undirected graph
    
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t()
    else:
        # If no edges, create self-loops
        edge_index = torch.stack([
            torch.arange(num_nodes),
            torch.arange(num_nodes)
        ], dim=0)
    
    return edge_index
