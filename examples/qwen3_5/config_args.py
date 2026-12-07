"""Translate a dense Qwen3.5 Hugging Face config to the Megatron hybrid stack."""
import json
import sys
from pathlib import Path


def model_args(path):
    path = Path(path)
    config = json.loads((path / 'config.json' if path.is_dir() else path).read_text())
    c = config.get('text_config', config)
    if c['model_type'] != 'qwen3_5_text':
        raise ValueError('Expected a dense Qwen3.5 text configuration')
    symbols = {'linear_attention': 'M-', 'full_attention': '*-'}
    pattern = ''.join(symbols[t] for t in c['layer_types'])
    if len(pattern) != 2 * c['num_hidden_layers'] or c['linear_conv_kernel_dim'] != 4:
        raise ValueError('Invalid layer count or unsupported convolution width')
    rope = c['rope_parameters']
    values = {
        'num-layers': len(pattern), 'hybrid-override-pattern': pattern,
        'hybrid-attention-ratio': pattern.count('*') / len(pattern), 'hybrid-mlp-ratio': 0.5,
        'hidden-size': c['hidden_size'], 'ffn-hidden-size': c['intermediate_size'],
        'num-attention-heads': c['num_attention_heads'], 'num-query-groups': c['num_key_value_heads'],
        'kv-channels': c['head_dim'], 'max-position-embeddings': c['max_position_embeddings'],
        'rotary-base': rope['rope_theta'], 'rotary-percent': rope['partial_rotary_factor'],
        'padded-vocab-size': c['vocab_size'], 'norm-epsilon': c['rms_norm_eps'],
        'mamba-state-dim': c['linear_key_head_dim'], 'mamba-head-dim': c['linear_value_head_dim'],
        'mamba-num-groups': c['linear_num_key_heads'], 'mamba-num-heads': c['linear_num_value_heads'],
        'position-embedding-type': 'rope', 'normalization': 'RMSNorm',
        'attention-dropout': c['attention_dropout'], 'hidden-dropout': 0,
    }
    args = [item for key, value in values.items() for item in ('--' + key, str(value))]
    args.extend(['--is-hybrid-model', '--group-query-attention', '--apply-layernorm-1p',
                 '--swiglu', '--disable-bias-linear', '--qk-layernorm'])
    if not c.get('tie_word_embeddings', config.get('tie_word_embeddings', False)):
        args.append('--untie-embeddings-and-output-weights')
    return args


if __name__ == '__main__':
    print('\n'.join(model_args(sys.argv[1])))
