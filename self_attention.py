import torch
import torch.nn as nn
import math
import torch.nn.functional as F

def calculate_attention(
    values: torch.Tensor,
    keys: torch.Tensor,
    query: torch.Tensor
):
    attention_scores = torch.matmul(query, keys.transpose(-2, -1))
    attention_scores = attention_scores / math.sqrt(keys.shape[-1])
    attention_scores = F.softmax(attention_scores, dim=1)
    attention = torch.matmul(attention_scores, values)
    return attention, attention_scores

class FeedForward(nn.Module):
    def __init__(self, embed_size: int):
        super().__init__()
        
        self.layer1 = nn.Linear(embed_size, embed_size)
        self.layer2 = nn.Linear(embed_size, embed_size)
        
    def forward(self, x):
        x = self.layer1(x)
        x = F.gelu(x)
        x = self.layer2(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size: int, num_heads: int):
        super().__init__()
        assert(
            embed_size % num_heads == 0
        ), "Embedding size must be divisble by the number of heads"

        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        # Single linear layer for each of the Q, K , V that will be split into heads
        self.query_dense = nn.Linear(embed_size, embed_size)
        self.key_dense = nn.Linear(embed_size, embed_size)
        self.value_dense = nn.Linear(embed_size, embed_size)

        # Output linear projection
        self.output_linear = nn.Linear(embed_size, embed_size)

    def forward(self, embeddings: torch.Tensor):
        batch_size, seq_len, embed_size = embeddings.shape

        # Generate Q, K, V
        queries = self.query_dense(embeddings)  # (batch_size, seq_len, embed_size)
        keys = self.key_dense(embeddings)       # (batch_size, seq_len, embed_size)
        values = self.value_dense(embeddings)   # (batch_size, seq_len, embed_size)

        # Reshape for multi-head: (batch_size, seq_len, num_heads, head_dim)
        queries = queries.view(batch_size, seq_len, self.num_heads, self.head_dim)
        keys = keys.view(batch_size, seq_len, self.num_heads, self.head_dim)
        values = values.view(batch_size, seq_len, self.num_heads, self.head_dim)

        # Transpose to (batch_size, num_heads, seq_len, head_dim)
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute attention for all heads simultaneously
        attention, _ = calculate_attention(values, keys, queries)

        # Concatenate heads: (batch_size, num_heads, seq_len, head_dim) -> (batch_size, seq_len, embed_size)
        attention = attention.transpose(1, 2).contiguous()
        attention = attention.view(batch_size, seq_len, embed_size)

        # Final linear projection
        output = self.output_linear(attention)

        return output
        
    
class SelfAttentionLayer(nn.Module):
    def __init__(self, embed_size: int):
        super().__init__()
        self.embed_size = embed_size
        self.query_dense = nn.Linear(embed_size, embed_size)
        self.key_dense = nn.Linear(embed_size, embed_size)
        self.value_dense = nn.Linear(embed_size, embed_size)
    
    def forward(self, embeddings: torch.Tensor):
        query = self.query_dense(embeddings)
        key = self.key_dense(embeddings)
        value = self.value_dense(embeddings)
        attention, _ = calculate_attention(value, key, query)
        return attention
    

class TransformerBlock(nn.Module):
    def __init__(self, embed_size: int):
        super().__init__()
        self.attention_layer = SelfAttentionLayer(embed_size)
        self.feed_forward = FeedForward(embed_size)
        self.layer_norm1 = nn.LayerNorm(embed_size)
        
    def forward(self, x: torch.Tensor):
        context = self.attention_layer(x)
        context = self.layer_norm1(context)
        context = self.feed_forward(context)
        context = F.gelu(context)
        output = context+x
        return output

class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, embed_size: int, max_seq_length: int):
        super().__init__()
        position = torch.arange(max_seq_length).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_size, 2) * (-math.log(10000.0) / embed_size)
        )
        pe = torch.zeros(max_seq_length, embed_size)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("positional_embedding", pe)
        
    def forward(self, x: torch.Tensor):
        return x + self.positional_embedding[: x.size(1), :]
        

class Transformer(nn.Module):
    def __init__(self, embed_size: int, num_layers: int, max_seq_length: int):
        super().__init__()
        self.positional_encoding = SinusoidalPositionEncoding(
            embed_size, max_seq_length
        )
        
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(embed_size) for _ in range(num_layers)]
        )
    
    def forward(self, x: torch.Tensor):
        x = self.positional_encoding(x)
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)
        return x
    
if __name__ == "__main__":
     transformer = Transformer(embed_size=128, num_layers=3, max_seq_length=15)
     x = torch.randn(2, 10, 128)
     print(transformer(x).shape)