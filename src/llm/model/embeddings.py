import torch
from ..data.gpt_dataset import create_datalaoder_v1

class Embedder:
    def __init__(self, vocab_size, output_dim, context_length):
        super().__init__()
        self.token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
        self.pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
        self.context_length = context_length

    def forward(self, inputs):
        token_embeddings = self.token_embedding_layer(inputs)
        pos_embeddings = self.pos_embedding_layer(torch.arange(self.context_length)) 
        return token_embeddings + pos_embeddings


    

