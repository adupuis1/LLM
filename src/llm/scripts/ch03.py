import torch
from ..model.self_attention import SelfAttention_v1, SelfAttention_v2, CausalAttention, MultiHeadAttentionWrapper, MultiHeadAttention
def main():
    '''
        3.3.1 Simple self-attention mechanism without trainable weights
    '''

    # note ch03.02
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],    # Your      (x^1)
         [0.55, 0.87, 0.66],    # journey   (x^2)
         [0.57, 0.85, 0.64],    # starts    (x^3)
         [0.22, 0.58, 0.33],    # with      (x^4)
         [0.77, 0.25, 0.10],    # one       (x^5)
         [0.05, 0.80, 0.55]]    # step      (x^6)
    )

    # note ch03.03
    query = inputs[1] # The secon input token serves as the query.
    attn_scores_2 = torch.empty(inputs.shape[0])
    for i, x_i in enumerate(inputs):
        attn_scores_2[i] = torch.dot(x_i, query)
    print("attn_scores_2", attn_scores_2)

    # note ch03.04
    attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
    print("Attention weights:", attn_weights_2_tmp)
    print("Sum:", attn_weights_2_tmp.sum())

    # note ch03.05
    def softmax(x):
        return torch.exp(x) /torch.exp(x).sum(dim=0)

    attn_weights_2_naive = softmax(attn_scores_2)
    print("Attention weights(softmax):", attn_weights_2_naive)
    print("Sum(softmax):", attn_weights_2_naive.sum())

    # note ch03.06
    attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
    print("Attention weights(torch.softmax):", attn_weights_2)
    print("Sum(torch.softmax):", attn_weights_2.sum())

    # note ch03.07
    query = inputs[1]
    context_vector_2 = torch.zeros(query.shape)
    for i,x_i in enumerate(inputs):
        context_vector_2 += attn_weights_2[i]*x_i
    print("context_vector_2",context_vector_2)


    '''
        3.3.2 Computing attention weights for all input tokens
    '''
    # note ch03.08
    attn_scores = torch.empty(6, 6)
    for i, x_i in enumerate(inputs):
        for j, x_j in enumerate(inputs):
            attn_scores[i, j] = torch.dot(x_i, x_j)
    print("attn_scores:",attn_scores)

    # note ch03.09
    attn_scores = inputs @ inputs.T
    print(attn_scores)

    # note ch03.10
    # dim=-1 -> instructing the function to apply the 
    # normalization along the last dimension
    attn_weights = torch.softmax(attn_scores, dim=-1) 
    print(attn_weights)
    
    # note ch03.11
    row_2_sum = sum([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
    print("Row 2 sum:", row_2_sum)
    print("All rows sums:", attn_weights.sum(dim=-1))

    # note ch03.12
    all_context_vecs = attn_weights @ inputs
    print(all_context_vecs)
    print("Previous 2nd context vector:", context_vector_2)


    '''
        3.4 Implementing self-attention with trainable weights
        3.4.1 Computing the attention weights step by step
    '''
    # note ch03.13
    # input and output dimensions are usually the same
    # but to better follow the computation, we wil use diffeneret 
    # dimenstions.
    x_2 = inputs[1]         # The second input element
    d_in = inputs.shape[1]  # The input embedding size
    d_out = 2               # The output embedding size


    torch.manual_seed(123)

    # We set requires_grad=False to reduce clutter in the outputs.
    # If we were to use the weight matrices for model training,
    # we set to True to update these matrices during model training.
    W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
    W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
    W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)


    # note ch03.14
    query_2 = x_2 @ W_query
    key_2 = x_2 @ W_key
    value_2 = x_2 @ W_value
    print("query_2:",query_2)

    # note ch03.15
    keys = inputs @ W_key
    values = inputs @ W_value
    print("keys,shape:", keys.shape)
    print("values.shape:", values.shape)


    # note ch03.16
    keys_2 = keys[1]
    attn_scores_22 = query_2.dot(keys_2)
    print("attention score for w_22:", attn_scores_22)

    # note ch03.17
    attn_scores_2 = query_2 @ keys.T
    print("attn_scores_2:", attn_scores_2)

    # note ch03.18
    d_k = keys.shape[-1]
    attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
    print("attn_weights_2:", attn_weights_2)

    # note ch03.19

    # note ch03.20
    context_vec_2 = attn_weights_2 @ values
    print("context_vec_2:",context_vec_2)


    '''
        3.4.2 A compact self-attention class
    '''
    '''
        Using class SelfAttention_v1:
    '''
    torch.manual_seed(123)
    sa_v1 = SelfAttention_v1(d_in, d_out)
    print("sa_v1(inputs):",sa_v1(inputs))

    '''
        Using class SelfAttention_v2:
    '''
    torch.manual_seed(780)
    sa_v2 = SelfAttention_v2(d_in, d_out)
    print("sa_v2(inputs)", sa_v2(inputs))


    '''
        3.5 Hiding future words with causal attention
    '''
    # note ch03.21


    '''
        3.5.1 Applying a causal attention mask
    '''
    # note ch03.22
    # Step 1: compute the attn_weights 
    queries = sa_v2.W_query(inputs)
    keys = sa_v2.W_key(inputs)
    attn_scores = queries @ keys.T
    attn_weights = torch.softmax(
        attn_scores / keys.shape[-1]**0.5,
        dim=-1
        )

    # Step 2: Use PyTorch's tril function to create a 
    # mask where the values above the diagonal are 0
    context_length = attn_scores.shape[0]
    mask_simple = torch.tril(torch.ones(context_length, context_length))
    print("mask simple:\n", mask_simple)

    # Step 3: Multiply mask by attention weights
    masked_simple = attn_weights*mask_simple
    print("masked simple:\n",masked_simple)

    # step 4: Renormalize the attn weights to sum up 
    # to 1 again in each row.
    row_sums = masked_simple.sum(dim=-1, keepdim=True)
    masked_simple_norm = masked_simple / row_sums
    print("masked_simple_norm:\n", masked_simple_norm)
    
    # note ch03.23
    # Step 5: Improve implementation
    mask = torch.triu(
        torch.ones(context_length, context_length),
        diagonal=1
        )
    masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
    print("masked:\n", masked)

    # Step 5.2 apply softmax function to these masked results
    attn_weights = torch.softmax(
        masked / keys.shape[-1]**0.5, 
        dim=1
        )
    print("attn_weights:\n", attn_weights)


    '''
        3.5.2 Masking additional attention weights with dropout.
    '''
    # note ch03.24

    # applying 50% dropout rate (masking out half of attn_weights)
    torch.manual_seed(123)
    dropout = torch.nn.Dropout(0.5)
    example = torch.ones(6, 6)
    print("dropout implementation on a 6x6 vector:\n", dropout(example))

    # Step 6: appply dropout to atten weight matrix
    torch.manual_seed(123)
    print("Dropout on attn_weights:\n",dropout(attn_weights))


    '''
        3.5.3 Implmenting a compact causal attention class
    '''

    # ensuring the code can handle atches consisteing of more than one input
    batch = torch.stack((inputs, inputs), dim=0)
    print("batch shape:\n", batch.shape)

    torch.manual_seed(123)
    context_length = batch.shape[1]
    ca = CausalAttention(d_in, d_out, context_length, 0.0)
    context_vecs = ca(batch)
    print("context_vecs.shape:", context_vecs.shape)


    '''
        3.6 Extending single-head attention to multi-head attention
    '''
    # note ch03.25


    '''
        3.6.1 Stacking multiple single-head attention layers
    '''
    torch.manual_seed(123)
    context_length = batch.shape[1] # Number of tokens
    d_in, d_out = 3, 2
    mha = MultiHeadAttentionWrapper(
        d_in, d_out, context_length, 0.0, num_heads=2
    )
    context_vecs = mha(batch)
    print("mha context_vecs:\n", context_vecs)
    print("mha context_vecs.shape", context_vecs.shape) # ([2, 6, 4]) 2 inputs, 6 tokens each, 4-d embedding of each token


    '''
        3.6.2 Implementing multi-head attention with weight splits
    '''
    """
        Testing MultiHeadAttention class
    """
    torch.manual_seed(123)
    batch_size, context_length, d_in = batch.shape
    d_out = 2
    mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
    context_vecs = mha(batch)
    print("multi_head context_vecs\n:", context_vecs)
    print("multi_head context_vecs.shape:", context_vecs.shape)






if __name__ == "__main__":
    main()  