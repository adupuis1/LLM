import torch
import torch.nn as nn

class SelfAttention_v1(nn.Module):

    
    def __init__(self, d_in, d_out):
        super().__init__()
        # note ch03.26

        '''
            Turns a token into a query: 
            The current token uses its query 
            to score how relevant every other token is.
        '''
        self.W_query = nn.Parameter(torch.rand(d_in, d_out)) # "what am I looking for?"  
        
        '''
            Scores are the dot product of one token's query 
            with every token's key, so a high score means the 
            key matches what the query is looking for.
        '''
        self.W_key = nn.Parameter(torch.rand(d_in, d_out)) # "what do I contain?"

        '''
            turns each token into a value: "what information 
            do I pass along?" Once softmax turns the scores 
            into weights, the context vector is the 
            weighted sum of the values.
        '''
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))


    def forward(self, x):

        # note ch03.27
        keys = x @ self.W_key
        queries = x @ self.W_key
        values = x @ self.W_value   
        attn_scores = queries @ keys.T #omega
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )

        # note ch03.28

        context_vec = attn_weights @ values
        return context_vec



class SelfAttention_v2(nn.Module):

    # note ch03.29

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_key(x)
        values = self.W_value(x)   
        attn_scores = queries @ keys.T #omega
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        context_vec = attn_weights @ values
        return context_vec


class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length,
                 dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)

        # note ch03.30
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length),
            diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(
            self.mask.bool() [:num_tokens, :num_tokens], -torch.inf
        ) # operations with trailing _ are performed in-place so no unnecessary memory copies
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec

class MultiHeadAttentionWrapper(nn.Module):

    '''
        Stacks multiple instances of CausalAttention
    '''

    def __init__(self, d_in, d_out, context_length,
                 dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList(
            [CausalAttention(
                d_in, d_out, context_length, dropout, qkv_bias
            )
            for _ in range(num_heads)]
        )

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim =-1)


class MultiHeadAttention(nn.Module):
    # note ch03.31
    def __init__(self, d_in, d_out, context_length,
                 dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads ==0), \
            "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # reduces the projection dim to match the desired output dim
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out) # use a Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length),
            diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        '''
            Implicitly split the matrix by adding a num_heads dimension.
            Then we unroll the las dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim).
        '''
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(
            b, num_tokens, self.num_heads, self.head_dim
        )

        '''
            Transpose from shape (b, num_tokens, num_heads, head_dim) to
            (b, num_heads, num_tokens, head_dim)
        '''
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        '''
            Compute dot product for each head
        '''
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool() [:num_tokens, :num_tokens] # mask truncated to the number of tokens

        attn_scores.masked_fill_(mask_bool, -torch.inf) # uses mask to fill attn_scores

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2) # Tensor shape: (b,num_tokens,n_heads,head_dim)
        # Combines heads, wehre self.d_out = self.num_heads * self_head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) #adds an optional linea projection
        return context_vec