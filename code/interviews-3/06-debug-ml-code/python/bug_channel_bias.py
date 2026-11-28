

def add_channel_bias(x, bias):
    """x (N, C, H, W) feature maps, bias (C,): one offset per channel."""
    return x + bias
