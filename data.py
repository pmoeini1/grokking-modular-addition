import torch

P = 53
EQ_TOKEN = P         
VOCAB_SIZE = P + 1    


def make_all_pairs(p=P):
    # integer pairs (a,b) as model inputs; plus correct answer (a+b mod 53) as label
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)

    inputs = torch.stack([a, b, eq], dim=1)  
    labels = (a + b) % p                     
    return inputs, labels


def train_test_split(inputs, labels, train_frac, seed):
    # shuffled train-test split
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(inputs), generator=generator)  
    n_train = round(train_frac * len(inputs))
    train_idx, test_idx = perm[:n_train], perm[n_train:]
    train = (inputs[train_idx], labels[train_idx])
    test = (inputs[test_idx], labels[test_idx])
    return train, test

def get_data(train_frac=0.4, seed=0, p=P):
    inputs, labels = make_all_pairs(p)
    return train_test_split(inputs, labels, train_frac, seed)
