

def add_channel_bias(x, bias):
    """x (N, C, H, W) feature maps, bias (C,): one offset per channel."""
    return x + bias.view(1, -1, 1, 1)  # align with axis 1, not with the last axis
