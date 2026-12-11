from ..data.downloader import DataHandler
from ..tokenizers.bpe import BPETokenizer
from ..data.gpt_dataset import create_datalaoder_v1
from ..model.embeddings import Embedder
import torch

def main():
    data_handler = DataHandler()
    
    data_type = "reading"
    reading = "the-verdict.txt"
    path = data_handler.download(
        data_type=data_type,
        url="https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt",   
    )
    raw_text = data_handler.get_data(
        data_type=data_type,
        file_name=reading,
    )

    tokenizer = BPETokenizer()
    enc_text = tokenizer.encode(raw_text)
    print("encoded text count:", len(enc_text))

    enc_sample = enc_text[50:]

    context_size = 4
    x = enc_sample[:context_size]
    y = enc_sample[1:context_size+1]
    print(f"x:  {x}")
    print(f"y:      {y}")

    for i in range(1, context_size+1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        print(context, "----->", desired)

    for i in range(1, context_size+1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        print(tokenizer.decode(context), "------>", tokenizer.decode([desired]))

    dataloader = create_datalaoder_v1(
        raw_text, batch_size=8, max_length=4, stride=4, shuffle=False
    )
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)
    print("Inputs:\n", inputs)
    print("\nTargets\n", targets)


    max_length = 4
    embedder = Embedder(vocab_size=50257, output_dim=256, context_length=max_length)
    dataloader = create_datalaoder_v1(
            raw_text, batch_size=8, max_length=max_length, stride=max_length, shuffle=False
        )
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)
    print("Token IDs:\n", inputs)
    print("\nInput Shapes:\n", inputs.shape)
    print(embedder.forward(inputs=inputs).shape)

if __name__ == "__main__":
    main()