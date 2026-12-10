from importlib.metadata import version
import tiktoken


class BPETokenizer : 
    def __init__(self, encoder="gpt2"):
        self.encoder = encoder
        print("tiktoken version:", version("tiktoken"))
        self.tokenizer = tiktoken.get_encoding(self.encoder)
        
    def encode(self, text):
        integers = self.tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        return integers

    def decode(self, integers):
        strings = self.tokenizer.decode(integers)
        return strings