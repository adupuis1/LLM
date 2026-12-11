import torch

def main():
    '''note ch03.01'''

    '''note ch03.02'''
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],    # Your      (x^1)
         [0.55, 0.87, 0.66],    # journey   (x^2)
         [0.57, 0.85, 0.64],    # starts    (x^3)
         [0.22, 0.58, 0.33],    # with      (x^4)
         [0.77, 0.25, 0.10],    # one       (x^5)
         [0.05, 0.80, 0.55]]    # step      (x^6)
    )

    '''note ch03.03'''
    query = inputs[1] # The secon input token serves as the query.
    attn_scores_2 = torch.empty(inputs.shape[0])
    for i, x_i in enumerate(inputs):
        attn_scores_2[i] = torch.dot(x_i, query)
    print("attn_scores_2", attn_scores_2)

    '''note ch03.04'''
    attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
    print("Attention weights:", attn_weights_2_tmp)
    print("Sum:", attn_weights_2_tmp.sum())

    '''note ch03.05'''
    def softmax(x):
        return torch.exp(x) /torch.exp(x).sum(dim=0)

    attn_weights_2_naive = softmax(attn_scores_2)
    print("Attention weights(softmax):", attn_weights_2_naive)
    print("Sum(softmax):", attn_weights_2_naive.sum())

    '''note ch03.06'''
    attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
    print("Attention weights(torch.softmax):", attn_weights_2)
    print("Sum(torch.softmax):", attn_weights_2.sum())

    '''note ch03.07'''
    query = inputs[1]
    context_vector_2 = torch.zeros(query.shape)
    for i,x_i in enumerate(inputs):
        context_vector_2 += attn_weights_2[i]*x_i
    print("context_vector_2",context_vector_2)

    '''note ch03.08'''
    attn_scores = torch.empty(6, 6)
    for i, x_i in enumerate(inputs):
        for j, x_j in enumerate(inputs):
            attn_scores[i, j] = torch.dot(x_i, x_j)
    print("attn_scores:",attn_scores)

    '''note ch03.09'''
    attn_scores = inputs @ inputs.T
    print(attn_scores)

    '''note ch03.10'''
    # dim=-1 -> instructing the function to apply the 
    # normalization along the last dimension
    attn_weights = torch.softmax(attn_scores, dim=-1) 
    print(attn_weights)
    
    '''note ch03.11'''
    row_2_sum = sum([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
    print("Row 2 sum:", row_2_sum)
    print("All rows sums:", attn_weights.sum(dim=-1))

    '''note ch03.12'''
    all_context_vecs = attn_weights @ inputs
    print(all_context_vecs)
    print("Previous 2nd context vector:", context_vector_2)

    '''note ch03.13'''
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


    '''note ch03.14'''
    query_2 = x_2 @ W_query
    key_2 = x_2 @ W_key
    value_2 = x_2 @ W_value
    print("query_2:",query_2)

    '''note ch03.15'''
    keys = inputs @ W_key
    values = inputs @ W_value
    print("keys,shape:", keys.shape)
    print("values.shape:", values.shape)


    '''note ch03.16'''
    keys_2 = keys[1]
    attn_scores_22 = query_2.dot(keys_2)
    print("attention score for w_22:", attn_scores_22)

    '''note ch03.17'''
    attn_scores_2 = query_2 @ keys.T
    print("attn_scores_2:", attn_scores_2)

    '''note ch03.18'''
    d_k = keys.shape[-1]
    attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
    print("attn_weights_2:", attn_weights_2)

    '''note ch03.19'''

    '''note ch03.20'''
    context_vec_2 = attn_weights_2 @ values
    print("context_vec_2:",context_vec_2)

if __name__ == "__main__":
    main()  