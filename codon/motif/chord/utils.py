def make_layer_pattern(num_layers: int, ratio: int = 4) -> list:
    assert num_layers % ratio == 0, f'num_layers={num_layers} must be a multiple of {ratio}'
    return (['gdn'] * (ratio - 1) + ['gqa']) * (num_layers // ratio)