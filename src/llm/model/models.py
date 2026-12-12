import torch
import torch.nn as nn
from .self_attention import MultiHeadAttention
'''
    GPT backbone
'''

class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # Use placeholders for TransformerBlock
        self.tr_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg)
            for _ in range(cfg["n_layers"])]
        )
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.tr_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):
        return x

class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()

    def forward(self, x):
        return x

class LayerNorm(nn.Module):
    '''
        Operates on the last dimension of input tensor x, 
        which represents the embedding dimension (emb_dim).

        eps is a small constant epsilon added to teh variance to prevent division by 0.

        The scale and shift are 2 trainable params that the LLM automatically
        adjusts during training if it is determined that doing so woudl improve 
        the model's performance on its training task.
        This allows the model to lean appropriate scaling and shifting that best
        suite the data it is processing
    '''

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

class GELU(nn.Module):
    '''
        GELU activation function.

        can lead to better optimization properties during training, this 
        allows for more nuanced adjustments to the model's params.

        Allows for small, non-zero output for negative values. 
        Means that during training, neurons that recieve a negative neuron
        can contribute to the learning process.
    '''
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))

class FeedForward(nn.Module):
    '''
        A small nueral network consisting of 2 Linear layers and a GELU activation function. 
    '''
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)

class ExampleDeepNeuralNetwork(nn.Module):
    '''
       A deep neural network with 5 layers.
    '''
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList ([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]),
            GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]),
            GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]),
            GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]),
            GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]),
            GELU()),
        ])

    def forward(self, x):
        '''
            Iteratively pass the input through the layers and optionally add the shortcut 
            connecitons if the self.use_shorctu attribute is set to True.
        '''
         
        for layer in self.layers:
            layer_output = layer(x)
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x

def print_gradient(model, x):
    '''
        loss function that computes how close the model output and a user-specified target are.
    '''
    output = model(x)               # forward pass
    target = torch.tensor([[0.]])     

    loss = nn.MSELoss()
    loss = loss(output, target)    # calculate loss based on how close the target and output are

    loss.backward() # backward pass to calculate the gradients
    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)

        # Pre-LayerNorm
        # regulize the model prevent from overfitting
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"]) # regulize the model prevent from overfitting

    def forward(self, x):


        # ---- half 1: attention ----
        # Shortcut connection for attention block
        shortcut = x                # save the input
        x = self.norm1(x)           # 1. LayerNorm: rescale each token's numbers to mean 0, variance 1
        x = self.att(x)             # 2. attention: each token pulls in info from earlier tokens
        x = self.drop_shortcut(x)   # 3. dropout: randomly zero some values (training only)
        x = x + shortcut            # 4. shortcut: add the original input back

        # ---- half 2: feed forward ----
        shortcut = x                # shorcut connection for feed forward block. save the result of the first half
        x = self.norm2(x)
        x = self.ff(x)              # each token processes what it gathered, on its own
        x = self.drop_shortcut(x)
        x = x + shortcut            # add the original input back
        return x

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)

        # The device setting will allow us to train the model on a CPU or GPU,
        # depending on which device the input data sits on.
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

def generate_text_simple(model, idx,                        # idx is a (batch, n_tokens) arrau off indices in the current context
                         max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]                    # crops the context if it exceeds the supported context size, e.g. supported_context size = 5, current context = 10, then use last 5 tokens as context
        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]                            # focuses only on the last time sep, so (batch, n_token, vocab_size) becomes (batch, vocab_size)
        probas = torch.softmax(logits, dim=-1)               # has shape (batch, vocab_size)    
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)# idx_next has shape (batch, 1)   
        idx = torch.cat((idx, idx_next), dim=1)              # Append sampled index to teh running sequence, where idx has shape (batch, n_tokens+1) 

    return idx