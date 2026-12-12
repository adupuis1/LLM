
import torch
import torch.nn as nn
import tiktoken
from ..model.models import DummyGPTModel, LayerNorm, GELU, FeedForward, ExampleDeepNeuralNetwork, print_gradient, TransformerBlock, GPTModel, generate_text_simple
import matplotlib.pyplot as plt

def main():

    GPT_CONFIG_124M =  {
        "vocab_size": 50257,    #vocabulary size
        "context_length": 1024, # Context Length 
        "emb_dim": 768,         # Embedding dimension
        "n_heads": 12,          # Number of attention heads
        "n_layers": 12,          # Number of layers
        "drop_rate": 0.1,       # Dropout rate
        "qkv_bias": False       # Query-Key-Value bias
    }


    '''
    4.1 A placeholder GPT model architecture class
    '''
    # Step 1. Prepare the input data and initialize a new GPT model to illustrate DummyGPTModel usage
    tokenizer = tiktoken.get_encoding("gpt2")
    batch = []
    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"

    batch.append(torch.tensor(tokenizer.encode(txt1)))
    batch.append(torch.tensor(tokenizer.encode(txt2)))
    batch = torch.stack(batch, dim=0)
    print(batch)

    # Step 2. Initialize a new 124-million-parameter DummyGPTModel instance and feed it the tokenized batch.
    torch.manual_seed(123)
    model = DummyGPTModel(GPT_CONFIG_124M)
    logits = model(batch)
    print("output shape:", logits.shape)
    print("logits:\n", logits)

    '''
        4.2 Normalizing activations with layer normalization
    '''

    # implement nn with 5 inputs and 6 outputs
    torch.manual_seed(123)
    batch_example = torch.randn(2, 5)
    layer = nn.Sequential(nn.Linear(5,6), nn.ReLU())
    out = layer(batch_example)
    print(out)
    
    # find mean and variance:
    mean = out.mean(dim=-1, keepdim=True)
    var = out.var(dim=-1, keepdim=True)
    print("Mean:\n", mean)
    print("Variance:\n", var)

    '''
        dim=-1 refers to last dimension. dim=-1 == dim=1. 
        Avoid a change frm dim=1 to dim=2.

        Apply layer normalization to the layer outputs:
    '''
    #subtract mean and / sqrt(variance)
    out_norm = (out - mean) / torch.sqrt((var))
    mean = out_norm.mean(dim=-1, keepdim=True)
    var = out_norm.var(dim=-1, keepdim=True)
    print("normalized layer outputs:\n", out_norm)
    print("Mean:\n", mean)
    print("Variance:\n", var)

    '''
        -.9605e-08  is very close to 0. not exactly 0 due to small numerical errors.
        To improve readability, turn off scientific notation.
    '''
    torch.set_printoptions(sci_mode=False)
    print("Mean (sci_mode=False):\n", mean)
    print("Variance (sci_mode=False):\n", var)

    '''
        Trying LayerNorm:
    '''
    ln = LayerNorm(emb_dim=5)
    out_ln = ln(batch_example)
    mean = out_ln.mean(dim=-1, keepdim=True)
    var = out_ln.var(dim=-1, unbiased=False, keepdim=True)
    print("Mean (LayerNorm):\n", mean)
    print("Variance (LayerNorm):\n", var)


    '''
        4.3 Implementing a feed forward network with GELU activations

        GELU = Gaussian error linear unit

        More smooth and complex activation functions than ReLU.

    '''
    '''
        Comparing GELU and ReLU side by side:
    '''
    gelu, relu = GELU(), nn.ReLU()

    x = torch.linspace(-3, 3, 100) # Creates 100 sample data points in the range -3 to 3
    y_gelu, y_relu =  gelu(x), relu(x)
    plt.figure(figsize=(8,3))
    for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
        plt.subplot(1, 2, i)
        plt.plot(x, y)
        plt.title(f"{label} activation function")
        plt.xlabel("x")
        plt.ylabel("f{label}(x)")
        plt.grid(True)
    plt.tight_layout()
    #plt.show()

    '''
        Initializing a new FeedFoward module:
    '''
    ffn = FeedForward(GPT_CONFIG_124M)
    x = torch.rand(2, 3, 768) # create sample inpt wht batch dimension 2, token embedding size of 768
    out = ffn(x)
    print("Feedforward shape:", out.shape)

    '''
        4.4 Adding shortcut connections
    '''
    '''
        initialize expample nn withou shortcut connections:
    '''
    layer_sizes = [3, 3, 3, 3, 3, 1]
    sample_input = torch.tensor([[1., 0., -1.]])
    torch.manual_seed(123)
    model_without_shortcut = ExampleDeepNeuralNetwork(
        layer_sizes, use_shortcut=False
    )

    '''
        loss function that computes how close the model output and a user-specified target are.
    '''
    print_gradient(model_without_shortcut, sample_input)
    '''
        output:

        layers.0.0.weight has gradient mean of 0.00020173584925942123
        layers.1.0.weight has gradient mean of 0.00012011159560643137
        layers.2.0.weight has gradient mean of 0.0007152040489017963
        layers.3.0.weight has gradient mean of 0.0013988736318424344
        layers.4.0.weight has gradient mean of 0.005049645435065031

        vanishing gradient problem: gradients become smaller as we progress 
        from the last layer (layer.4.0),
        to the first layer (layer.0.0). 
    '''
    '''
        compare a model with skips (use_shortcut=True)
    '''
    torch.manual_seed(123)
    model_with_shortcut = ExampleDeepNeuralNetwork(
        layer_sizes, use_shortcut=True
    )
    print_gradient(model_with_shortcut, sample_input)
    '''
            output:
    
            layers.0.0.weight has gradient mean of 0.22169791162014008
            layers.1.0.weight has gradient mean of 0.20694105327129364
            layers.2.0.weight has gradient mean of 0.32896995544433594
            layers.3.0.weight has gradient mean of 0.2665732204914093
            layers.4.0.weight has gradient mean of 1.3258540630340576
    '''

    '''
        4.5 Connecting attention and linear layers in a transformer block
    '''
    '''
        Instatnitate a transformer block and feed it some sample data:
    '''
    torch.manual_seed(123)
    x = torch.rand(2, 4, 768) # (batch_size, num_tokens, emb_dim)
    block = TransformerBlock(GPT_CONFIG_124M)
    output = block(x)

    print("Transformer Block:\nInput shape:", x.shape)
    print("Output shape:", output.shape)
    '''
        output:
        Transformer Block:
        Input shape: torch.Size([2, 4, 768])
        Output shape: torch.Size([2, 4, 768])

        transformer block maintains the input dimension in its ouput. 
        Each output vector directly corresponds to an input vector, maintaining 
        a one-to-one relationship. 

        The phsyical dimensions of the sequence reamains unchanged as it passes through the
        transformer block, the content of each output vector is re-encoded o 
        integrate contextual information from across the entire input sequence 
    '''

    '''
        4.6 Coding the GPT model
    '''
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    out = model(batch)
    print("GPTMode:\nInput batch:", batch)
    print("output.shape:", out.shape)
    print(out)

    '''
        Using the numel() method, "number of elements", we can get the total num 
        of param in teh model's param tensors:
    '''
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total num of params: {total_params:,}")
    '''
        output:
        Total num of params: 163,009,536
        num_of_params > gpt2's 123m params. 
        The reason is called weight tying, usied in original gpt2 architecture.
        GPT-2 architecutre reuses the weights ffromt he token
        embedding layer in its output layer.

        Weight tying reduces the overall memory footprint and computational complexity 
        of the model.
        However, using seperate token emebedding and output layers results in better
        training and model performance.
    '''
    print("Token embedding layer shape:", model.tok_emb.weight.shape)
    print("Output layer shape:", model.out_head.weight.shape)

    total_params_gpt2 = (
        total_params - sum(p.numel()
        for p in model.out_head.parameters())
    )
    print(f"number of trainable parameters "
          f"considering weight tying: {total_params_gpt2:,}")



    '''
        Calculate memory requiremtn of a the 163 million param 
        in GPTModel object:
    '''
    total_size_bytes = total_params * 4
    total_size_mb = total_size_bytes / (1024 * 1024)
    print(f"Total size of the model: {total_size_mb: .2f}mb")


    '''
        4.7 Generating text
    
        In each step:

        1. The model outputs a matrix with vectors representing potential next tokens

        2. The vector corresponding to the next token is extracted and converted
            into a probability distribution via the softmax function.

        3. Within the vector containing the resulting probability scores,
            the index of the highest value is located, which transaltes to the token ID.
            
        4. This token ID is then decoded back into text, producingthe next token in 
            the sequence

        5. This token is appeneded to the previous input, forming a new input sequence
            for the subsequent iteration.
    '''
    print("Hello, I am: ")
    start_context = "Hello, I am"
    encoded = tokenizer.encode(start_context)
    print("encoded:", encoded)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # adds batch dimension
    print("encoded_tensor.shape:", encoded_tensor.shape)


    model.eval() # diables dropout since we are not training the model
    out = generate_text_simple(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=6,
        context_size=GPT_CONFIG_124M["context_length"]
    )
    print("generated_text_simple output:", out)
    print("Output length:", len(out[0]))

    decoded_text = tokenizer.decode(out.squeeze(0).tolist())
    print("decoded_text:", decoded_text)
    '''
        output: 
        decoded_text: Hello, I am Featureiman Byeswickattribute argue

        The reason the model generated gibberish is that we have not trained it yet.
    '''



if __name__ == "__name__":
    main()